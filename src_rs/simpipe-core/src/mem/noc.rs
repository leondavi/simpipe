//! On-chip interconnect between the cores and the slices of the shared L3.
//!
//! Messages travel over a crossbar, a bidirectional ring or a 2-D mesh.
//! Every link (a crossbar output port, a ring or mesh link in one
//! direction) carries `link_bytes` per cycle; a message of `b` bytes is
//! `ceil(b / link_bytes)` flits and occupies each link of its path for that
//! many consecutive cycles (wormhole switching: the head flit advances one
//! hop per `hop_latency` cycles, the tail follows). Links are reserved with
//! the same per-cycle calendars as cache ports, so contention between
//! messages is modelled whatever order the latency-returning memory model
//! issues them in, and results are deterministic.
//!
//! Placement: on a ring or mesh, core `c` and L3 slice `s` sit on tiles
//! `c * tiles / cores` and `s * tiles / slices`, where `tiles = max(cores,
//! slices)` (a mesh is completed to a full rectangle of routers); a message
//! between a core and the slice on its own tile uses no link. On a
//! crossbar every core and every slice has its own port and every message
//! makes exactly one traversal. Mesh routing is dimension-ordered (X then
//! Y); ring messages take the shorter direction (clockwise on a tie).

use serde::{Deserialize, Serialize};

use super::calendar::Calendar;
use crate::types::Cycle;

/// Interconnect topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Topology {
    /// No interconnect model: a monolithic L3 whose hit latency includes
    /// getting there (the model of earlier versions).
    #[default]
    None,
    Crossbar,
    Ring,
    Mesh,
}

impl Topology {
    pub fn name(self) -> &'static str {
        match self {
            Topology::None => "none",
            Topology::Crossbar => "crossbar",
            Topology::Ring => "ring",
            Topology::Mesh => "mesh",
        }
    }
}

/// `mem.noc`: the interconnect and the slicing of the L3.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NocConfig {
    pub topology: Topology,
    /// L3 slices, interleaved by cache-line address. 0 = one per core when a
    /// topology is set, else a single (monolithic) L3. The L3's size (in
    /// whole KiB, rounded down) and MSHRs are divided among the slices; each
    /// slice has `mem.l3.ports`.
    pub l3_slices: u32,
    /// Cycles for one hop (router and link) on a ring or mesh, or for the
    /// traversal of the crossbar.
    pub hop_latency: u32,
    /// Bytes a link carries per cycle (the flit size).
    pub link_bytes: u32,
    /// Mesh columns; 0 = the smallest near-square grid that holds the tiles.
    pub mesh_columns: u32,
}

impl Default for NocConfig {
    fn default() -> Self {
        NocConfig { topology: Topology::None, l3_slices: 0, hop_latency: 2, link_bytes: 32, mesh_columns: 0 }
    }
}

/// Bytes of a request, invalidation or acknowledgement message.
pub const CTRL_BYTES: u32 = 8;

/// Interconnect statistics.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct NocStats {
    pub topology: String,
    pub messages: u64,
    /// Messages carrying a cache line.
    pub data_messages: u64,
    pub flits: u64,
    /// Links traversed, summed over messages.
    pub hops: u64,
    /// Cycles from injection to the arrival of the last flit, summed.
    pub latency_cycles: u64,
    /// Cycles messages waited for busy links, summed.
    pub contention_cycles: u64,
    /// Flits carried by each link (crossbar: per output port; ring: the
    /// clockwise links, then the counter-clockwise ones; mesh: four per
    /// router, east, west, north, south).
    pub link_flits: Vec<u64>,
}

impl NocStats {
    pub fn avg_hops(&self) -> f64 {
        self.hops as f64 / self.messages.max(1) as f64
    }
    pub fn avg_latency(&self) -> f64 {
        self.latency_cycles as f64 / self.messages.max(1) as f64
    }
}

/// Where a message starts or ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endpoint {
    Core(usize),
    Slice(usize),
}

#[derive(Clone)]
pub struct Noc {
    cfg: NocConfig,
    cores: usize,
    slices: usize,
    tiles: usize,
    cols: usize,
    links: Vec<Calendar>,
    path: Vec<usize>,
    pub stats: NocStats,
}

impl Noc {
    pub fn new(cfg: &NocConfig, cores: usize, slices: usize) -> Self {
        let (cores, slices) = (cores.max(1), slices.max(1));
        let ends = cores.max(slices);
        let (tiles, cols, nlinks) = match cfg.topology {
            Topology::Crossbar => (cores + slices, 1, cores + slices),
            Topology::Ring => (ends, 1, 2 * ends),
            Topology::Mesh => {
                let cols = match cfg.mesh_columns {
                    0 => (1..).find(|c| c * c >= ends).unwrap_or(1),
                    c => (c as usize).min(ends),
                };
                let rows = ends.div_ceil(cols);
                (cols * rows, cols, 4 * cols * rows)
            }
            Topology::None => (ends, 1, 0),
        };
        Noc {
            cfg: cfg.clone(),
            cores,
            slices,
            tiles,
            cols,
            links: (0..nlinks).map(|_| Calendar::new(1)).collect(),
            path: Vec::new(),
            stats: NocStats { topology: cfg.topology.name().into(), link_flits: vec![0; nlinks], ..Default::default() },
        }
    }

    /// The router (crossbar: port) of an endpoint.
    pub fn tile(&self, e: Endpoint) -> usize {
        let ends = self.cores.max(self.slices);
        match (self.cfg.topology, e) {
            (Topology::Crossbar, Endpoint::Core(c)) => c,
            (Topology::Crossbar, Endpoint::Slice(s)) => self.cores + s,
            (_, Endpoint::Core(c)) => c * ends / self.cores,
            (_, Endpoint::Slice(s)) => s * ends / self.slices,
        }
    }

    /// Links from tile `a` to tile `b`, in order, into `self.path`.
    fn route(&mut self, a: usize, b: usize) {
        self.path.clear();
        if a == b {
            return;
        }
        match self.cfg.topology {
            Topology::None => {}
            Topology::Crossbar => self.path.push(b),
            Topology::Ring => {
                let n = self.tiles;
                let cw = (b + n - a) % n;
                let mut t = a;
                if cw <= n - cw {
                    for _ in 0..cw {
                        self.path.push(t);
                        t = (t + 1) % n;
                    }
                } else {
                    for _ in 0..n - cw {
                        self.path.push(n + t);
                        t = (t + n - 1) % n;
                    }
                }
            }
            Topology::Mesh => {
                let c = self.cols;
                let (mut x, mut y) = (a % c, a / c);
                let (bx, by) = (b % c, b / c);
                while x != bx {
                    let t = y * c + x;
                    if bx > x {
                        self.path.push(4 * t);
                        x += 1;
                    } else {
                        self.path.push(4 * t + 1);
                        x -= 1;
                    }
                }
                while y != by {
                    let t = y * c + x;
                    if by > y {
                        self.path.push(4 * t + 3);
                        y += 1;
                    } else {
                        self.path.push(4 * t + 2);
                        y -= 1;
                    }
                }
            }
        }
    }

    /// Hops between two endpoints (for tests and reports).
    pub fn hops(&mut self, a: Endpoint, b: Endpoint) -> usize {
        let (ta, tb) = (self.tile(a), self.tile(b));
        self.route(ta, tb);
        self.path.len()
    }

    /// Send `bytes` from `a` to `b`, injected at cycle `t` (never earlier
    /// than `floor`, the memory system's promise that no earlier request
    /// will come). Returns the cycle the last flit arrives.
    pub fn send(&mut self, a: Endpoint, b: Endpoint, bytes: u32, t: Cycle, floor: Cycle) -> Cycle {
        let (ta, tb) = (self.tile(a), self.tile(b));
        self.route(ta, tb);
        let flits = bytes.div_ceil(self.cfg.link_bytes.max(1)).max(1);
        let s = &mut self.stats;
        s.messages += 1;
        if bytes > CTRL_BYTES {
            s.data_messages += 1;
        }
        if self.path.is_empty() {
            return t;
        }
        s.flits += flits as u64;
        s.hops += self.path.len() as u64;
        let hop = self.cfg.hop_latency as Cycle;
        let mut head = t;
        for &l in &self.path {
            let cal = &mut self.links[l];
            cal.set_floor(floor);
            let start = cal.reserve_span(head, flits);
            s.contention_cycles += start - head;
            s.link_flits[l] += flits as u64;
            head = start + hop;
        }
        let arrive = head + flits as Cycle - 1;
        s.latency_cycles += arrive - t;
        arrive
    }

    /// Forget link reservations (after functional warm-up).
    pub fn reset_timing(&mut self) {
        for l in self.links.iter_mut() {
            *l = Calendar::new(1);
        }
    }

    pub fn reset_stats(&mut self) {
        let n = self.stats.link_flits.len();
        self.stats =
            NocStats { topology: self.cfg.topology.name().into(), link_flits: vec![0; n], ..Default::default() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noc(topology: Topology, cores: usize, slices: usize) -> Noc {
        Noc::new(&NocConfig { topology, hop_latency: 2, link_bytes: 32, ..Default::default() }, cores, slices)
    }

    #[test]
    fn hop_counts_follow_the_topology() {
        let mut x = noc(Topology::Crossbar, 4, 4);
        assert_eq!(x.hops(Endpoint::Core(0), Endpoint::Slice(0)), 1);
        assert_eq!(x.hops(Endpoint::Core(3), Endpoint::Slice(1)), 1);
        // Ring of 8 tiles: shortest direction, at most 4 hops.
        let mut r = noc(Topology::Ring, 8, 8);
        assert_eq!(r.hops(Endpoint::Core(2), Endpoint::Slice(2)), 0);
        assert_eq!(r.hops(Endpoint::Core(0), Endpoint::Slice(3)), 3);
        assert_eq!(r.hops(Endpoint::Core(0), Endpoint::Slice(6)), 2);
        assert_eq!(r.hops(Endpoint::Core(1), Endpoint::Slice(5)), 4);
        // 4x4 mesh: Manhattan distance.
        let mut m = noc(Topology::Mesh, 16, 16);
        assert_eq!(m.hops(Endpoint::Core(0), Endpoint::Slice(15)), 6);
        assert_eq!(m.hops(Endpoint::Core(5), Endpoint::Slice(6)), 1);
        assert_eq!(m.hops(Endpoint::Core(12), Endpoint::Slice(3)), 6);
    }

    #[test]
    fn latency_is_hops_times_hop_latency_plus_serialization() {
        let mut m = noc(Topology::Mesh, 16, 16);
        // 6 hops x 2 cycles; a 72-byte data message is 3 flits of 32 bytes.
        assert_eq!(m.send(Endpoint::Core(0), Endpoint::Slice(15), CTRL_BYTES, 100, 0), 112);
        assert_eq!(m.send(Endpoint::Core(1), Endpoint::Slice(14), 72, 1000, 0), 1000 + 4 * 2 + 2);
        let mut x = noc(Topology::Crossbar, 2, 2);
        assert_eq!(x.send(Endpoint::Core(0), Endpoint::Slice(1), CTRL_BYTES, 10, 0), 12);
    }

    #[test]
    fn a_shared_link_serializes_messages() {
        // Two cores send a line each to the same slice port in one cycle:
        // the second waits for the first one's three flits.
        let mut x = noc(Topology::Crossbar, 2, 1);
        let a = x.send(Endpoint::Core(0), Endpoint::Slice(0), 72, 0, 0);
        let b = x.send(Endpoint::Core(1), Endpoint::Slice(0), 72, 0, 0);
        assert_eq!((a, b), (4, 7));
        assert_eq!(x.stats.contention_cycles, 3);
        assert_eq!(x.stats.link_flits[2], 6);
        // Messages to different ports do not interfere.
        let mut y = noc(Topology::Crossbar, 2, 2);
        let a = y.send(Endpoint::Core(0), Endpoint::Slice(0), 72, 0, 0);
        let b = y.send(Endpoint::Core(1), Endpoint::Slice(1), 72, 0, 0);
        assert_eq!((a, b), (4, 4));
    }

    #[test]
    fn ring_directions_use_separate_links() {
        let mut r = noc(Topology::Ring, 4, 4);
        // 0 -> 1 clockwise and 1 -> 0 counter-clockwise share no link.
        let a = r.send(Endpoint::Core(0), Endpoint::Slice(1), 72, 0, 0);
        let b = r.send(Endpoint::Core(1), Endpoint::Slice(0), 72, 0, 0);
        assert_eq!(a, b);
        assert_eq!(r.stats.contention_cycles, 0);
    }
}
