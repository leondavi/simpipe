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
//!
//! Memory controllers: by default they sit behind the L3 slices and a DRAM
//! request takes no network hops (the model of earlier versions). With
//! `mc_placement`, there is one controller per DRAM channel on the network:
//! on a mesh at its corners or spread along its edges, on a ring spread
//! evenly around it, on a crossbar each on a port of its own. A slice's
//! miss then crosses the network to the controller of the line's channel
//! and the data comes back, and write-backs to memory travel the same way.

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

/// Where the memory controllers sit on the interconnect (`mem.noc.mc_placement`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum McPlacement {
    /// Behind the L3 slices: DRAM requests take no network hops.
    #[default]
    None,
    /// Mesh: the four corners (first two diagonally opposite); ring: spread
    /// evenly from tile 0; crossbar: a port each.
    Corners,
    /// Mesh: the middles of the top, bottom, left and right edges (more
    /// than four spread evenly along the perimeter); ring: spread evenly,
    /// half a spacing from tile 0; crossbar: a port each.
    Edges,
}

impl McPlacement {
    pub fn name(self) -> &'static str {
        match self {
            McPlacement::None => "none",
            McPlacement::Corners => "corners",
            McPlacement::Edges => "edges",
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
    /// Memory controllers (one per DRAM channel) on the network: `none`
    /// (behind the slices, no hops), `corners` or `edges`.
    pub mc_placement: McPlacement,
}

impl Default for NocConfig {
    fn default() -> Self {
        NocConfig {
            topology: Topology::None,
            l3_slices: 0,
            hop_latency: 2,
            link_bytes: 32,
            mesh_columns: 0,
            mc_placement: McPlacement::None,
        }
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
    /// Routers (tiles) of the network: a ring's or mesh's tiles, or the
    /// crossbar's ports (cores, then slices, then memory controllers).
    pub tiles: u32,
    /// Mesh columns (1 for a ring or crossbar).
    pub columns: u32,
    /// Router of each L3 slice and of each core (for drawing and reports).
    pub slice_tiles: Vec<u32>,
    pub core_tiles: Vec<u32>,
    /// Router of each memory controller on the network (empty: the
    /// controllers sit behind the slices).
    pub mc_tiles: Vec<u32>,
    /// Messages to and from the memory controllers, and their hops.
    pub mc_messages: u64,
    pub mc_hops: u64,
}

impl NocStats {
    pub fn avg_hops(&self) -> f64 {
        self.hops as f64 / self.messages.max(1) as f64
    }
    pub fn avg_latency(&self) -> f64 {
        self.latency_cycles as f64 / self.messages.max(1) as f64
    }

    /// A short name for link `l` (see `link_flits`): `c3`, `s2` or `m0` for
    /// the crossbar port of core 3, slice 2 or controller 0; `4>5` for the
    /// ring link from tile 4 to tile 5; `(1,2)E` for the east link of the
    /// mesh router in column 1, row 2.
    pub fn link_name(&self, l: usize) -> String {
        let tiles = self.tiles as usize;
        match self.topology.as_str() {
            "crossbar" => {
                let (c, s) = (self.core_tiles.len(), self.slice_tiles.len());
                match l {
                    l if l < c => format!("c{l}"),
                    l if l < c + s => format!("s{}", l - c),
                    l => format!("m{}", l - c - s),
                }
            }
            "ring" if tiles > 0 => {
                let t = l % tiles;
                if l < tiles {
                    format!("{t}>{}", (t + 1) % tiles)
                } else {
                    format!("{t}>{}", (t + tiles - 1) % tiles)
                }
            }
            "mesh" => {
                let c = self.columns.max(1) as usize;
                let t = l / 4;
                format!("({},{}){}", t % c, t / c, ["E", "W", "N", "S"][l % 4])
            }
            _ => format!("{l}"),
        }
    }

    /// Fraction of `cycles` link `l` carried a flit.
    pub fn link_utilization(&self, l: usize, cycles: u64) -> f64 {
        self.link_flits.get(l).copied().unwrap_or(0) as f64 / cycles.max(1) as f64
    }

    /// Links that exist (a mesh's edge routers have no outward links; the
    /// counters of those stay at zero).
    pub fn real_links(&self) -> usize {
        match self.topology.as_str() {
            "mesh" => {
                let c = self.columns.max(1) as usize;
                let r = (self.tiles as usize).div_ceil(c);
                2 * (c.saturating_sub(1) * r + r.saturating_sub(1) * c)
            }
            _ => self.link_flits.len(),
        }
    }

    /// The `n` busiest links, busiest first: (link, flits). Idle links are
    /// left out.
    pub fn busiest_links(&self, n: usize) -> Vec<(usize, u64)> {
        let mut v: Vec<(usize, u64)> = self.link_flits.iter().copied().enumerate().filter(|&(_, f)| f > 0).collect();
        v.sort_by_key(|&(l, f)| (std::cmp::Reverse(f), l));
        v.truncate(n);
        v
    }
}

/// Where a message starts or ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endpoint {
    Core(usize),
    Slice(usize),
    /// A memory controller (one per DRAM channel) placed on the network.
    Mc(usize),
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
    /// Router of each memory controller on the network (crossbar: its port).
    mcs: Vec<usize>,
    /// The memory-system node of each L3 slice (for DRAM requests).
    slice_nodes: Vec<usize>,
    pub stats: NocStats,
}

/// Routers of `mcs` memory controllers placed by `p` on a network of
/// `tiles` routers in `cols` columns (a ring has one column).
pub fn mc_tiles(topology: Topology, p: McPlacement, tiles: usize, cols: usize, mcs: usize) -> Vec<usize> {
    if p == McPlacement::None || mcs == 0 || tiles == 0 {
        return Vec::new();
    }
    // Evenly spread over `n` positions, offset by `half` a spacing.
    let spread = |n: usize, half: bool| -> Vec<usize> {
        (0..mcs).map(|i| if half { (2 * i + 1) * n / (2 * mcs) } else { i * n / mcs } % n).collect()
    };
    match topology {
        Topology::Ring => spread(tiles, p == McPlacement::Edges),
        Topology::Mesh => {
            let c = cols.max(1);
            let r = tiles.div_ceil(c);
            if r == 1 || c == 1 {
                // A one-row (or one-column) mesh is a line: its ends, or
                // spread along it.
                return match p {
                    McPlacement::Corners => (0..mcs).map(|i| if i % 2 == 0 { 0 } else { tiles - 1 }).collect(),
                    _ => spread(tiles, true),
                };
            }
            let at = |x: usize, y: usize| y * c + x;
            match p {
                McPlacement::Corners => {
                    let corners = [at(0, 0), at(c - 1, r - 1), at(c - 1, 0), at(0, r - 1)];
                    (0..mcs).map(|i| corners[i % 4]).collect()
                }
                _ if mcs <= 4 => {
                    // The middles of the edges: top, bottom, left, right
                    // (each pair symmetric about the centre).
                    let mids = [at((c - 1) / 2, 0), at(c / 2, r - 1), at(0, r / 2), at(c - 1, (r - 1) / 2)];
                    mids[..mcs].to_vec()
                }
                _ => {
                    // Spread along the perimeter, clockwise from the
                    // top-left corner.
                    let mut ring = Vec::new();
                    ring.extend((0..c).map(|x| at(x, 0)));
                    ring.extend((1..r).map(|y| at(c - 1, y)));
                    ring.extend((0..c - 1).rev().map(|x| at(x, r - 1)));
                    ring.extend((1..r - 1).rev().map(|y| at(0, y)));
                    spread(ring.len(), true).into_iter().map(|i| ring[i]).collect()
                }
            }
        }
        // A crossbar port each (numbered after the cores and slices).
        Topology::Crossbar => (0..mcs).collect(),
        Topology::None => Vec::new(),
    }
}

impl Noc {
    pub fn new(cfg: &NocConfig, cores: usize, slices: usize) -> Self {
        Self::with_mcs(cfg, cores, slices, 0)
    }

    /// A network with `mcs` memory controllers placed by `cfg.mc_placement`
    /// (none with `McPlacement::None`).
    pub fn with_mcs(cfg: &NocConfig, cores: usize, slices: usize, mcs: usize) -> Self {
        let (cores, slices) = (cores.max(1), slices.max(1));
        let mcs = if cfg.mc_placement == McPlacement::None { 0 } else { mcs };
        let ends = cores.max(slices);
        let (tiles, cols, nlinks) = match cfg.topology {
            Topology::Crossbar => (cores + slices + mcs, 1, cores + slices + mcs),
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
        let mut mcs = mc_tiles(cfg.topology, cfg.mc_placement, tiles, cols, mcs);
        if cfg.topology == Topology::Crossbar {
            for m in mcs.iter_mut() {
                *m += cores + slices;
            }
        }
        let mut n = Noc {
            cfg: cfg.clone(),
            cores,
            slices,
            tiles,
            cols,
            links: (0..nlinks).map(|_| Calendar::new(1)).collect(),
            path: Vec::new(),
            mcs,
            slice_nodes: Vec::new(),
            stats: NocStats::default(),
        };
        n.reset_stats();
        n
    }

    /// Whether memory controllers sit on the network.
    pub fn has_mcs(&self) -> bool {
        !self.mcs.is_empty()
    }

    /// The controller of DRAM channel `ch`.
    pub fn mc_of(&self, ch: usize) -> usize {
        ch % self.mcs.len().max(1)
    }

    /// Tell the network which memory-system nodes are the L3 slices.
    pub(super) fn set_slice_nodes(&mut self, nodes: Vec<usize>) {
        self.slice_nodes = nodes;
    }

    /// The slice that memory-system node `node` is, if any.
    pub(super) fn slice_of(&self, node: usize) -> Option<usize> {
        self.slice_nodes.iter().position(|&n| n == node)
    }

    /// The router (crossbar: port) of an endpoint.
    pub fn tile(&self, e: Endpoint) -> usize {
        let ends = self.cores.max(self.slices);
        match (self.cfg.topology, e) {
            (Topology::Crossbar, Endpoint::Core(c)) => c,
            (Topology::Crossbar, Endpoint::Slice(s)) => self.cores + s,
            (_, Endpoint::Mc(m)) => self.mcs[m],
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
        if matches!(a, Endpoint::Mc(_)) || matches!(b, Endpoint::Mc(_)) {
            s.mc_messages += 1;
            s.mc_hops += self.path.len() as u64;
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
        let tile = |e| self.tile(e) as u32;
        self.stats = NocStats {
            topology: self.cfg.topology.name().into(),
            link_flits: vec![0; self.links.len()],
            tiles: self.tiles as u32,
            columns: self.cols as u32,
            core_tiles: (0..self.cores).map(|c| tile(Endpoint::Core(c))).collect(),
            slice_tiles: (0..self.slices).map(|s| tile(Endpoint::Slice(s))).collect(),
            mc_tiles: (0..self.mcs.len()).map(|m| tile(Endpoint::Mc(m))).collect(),
            ..Default::default()
        };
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

    #[test]
    fn link_names_utilization_and_the_busiest_links() {
        let mut m = noc(Topology::Mesh, 16, 16);
        // 0 -> 15: east along row 0, then south down column 3.
        m.send(Endpoint::Core(0), Endpoint::Slice(15), 72, 0, 0);
        m.send(Endpoint::Core(1), Endpoint::Slice(2), CTRL_BYTES, 0, 0);
        let s = &m.stats;
        assert_eq!((s.tiles, s.columns), (16, 4));
        // A 4x4 mesh has 2 x (3 x 4 + 3 x 4) = 48 links.
        assert_eq!(s.real_links(), 48);
        let top = s.busiest_links(2);
        assert_eq!(s.link_name(top[0].0), "(1,0)E");
        assert_eq!(top[0].1, 3 + 1);
        assert!((s.link_utilization(top[0].0, 8) - 0.5).abs() < 1e-9);
        assert_eq!(s.link_name(4 * 7 + 3), "(3,1)S");
        let r = noc(Topology::Ring, 4, 4);
        assert_eq!((r.stats.link_name(3), r.stats.link_name(4)), ("3>0".to_string(), "0>3".to_string()));
        let x = Noc::with_mcs(
            &NocConfig { topology: Topology::Crossbar, mc_placement: McPlacement::Edges, ..Default::default() },
            2,
            2,
            2,
        );
        assert_eq!(x.stats.mc_tiles, vec![4, 5]);
        assert_eq!(
            (x.stats.link_name(1), x.stats.link_name(2), x.stats.link_name(5)),
            ("c1".into(), "s0".into(), "m1".into())
        );
    }
}
