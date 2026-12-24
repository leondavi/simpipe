//! The "uncore": cache coherence between the cores' private caches, the
//! slices of the shared L3 and the interconnect between them.
//!
//! # Coherence
//!
//! In a multithreaded run (`sim.multithreaded` on more than one core) the
//! cores share addresses, and their private caches (L1I, L1D, L2) are kept
//! coherent by a directory at the shared level, with the MESI or MOESI
//! protocol. Coherence is a *timing* model: functional memory remains the
//! single source of truth for every value (see [`crate::threads`]), and the
//! directory decides what each access costs and which cached copies it
//! invalidates.
//!
//! The directory is sparse and unbounded (one entry per line ever cached,
//! no back-invalidations); an entry records the cores that may hold the line
//! and, if one core holds it exclusively, that core and whether its copy is
//! clean (E), dirty (M) or dirty and shared (O, MOESI only). Clean copies
//! are evicted silently, so the sharer set may name cores that no longer
//! hold the line: invalidating them is a harmless probe, and an owner that
//! no longer holds its line no longer supplies it.
//!
//! A miss of the private hierarchy is a request to the line's home: the L3
//! slice it maps to (with no L3, a directory next to the memory controller,
//! `mem.coherence.dir_latency` cycles away). The directory lookup takes the
//! slice's hit latency. Then:
//! - a read of a line another core owns is a cache-to-cache transfer: the
//!   home forwards the request to the owner, which looks the line up (its
//!   last private level's hit latency) and sends the data to the requester.
//!   The owner keeps a shared copy: E becomes S; M becomes S after writing
//!   the line back to the L3 (MESI) or O without a write-back (MOESI);
//! - any other read gets the data from the L3 (or memory), and the line in
//!   E if no other core shares it;
//! - a write (or an atomic) needs ownership: the data comes from the owner
//!   or the L3 as for a read, and every other copy is invalidated: each
//!   sharer probes its caches (its last private level's hit latency) and
//!   acknowledges to the requester; the access completes when the data and
//!   all acknowledgements have arrived;
//! - a write that hits a line the core does not own exclusively (S or O)
//!   sends an upgrade request and waits for the grant and the
//!   acknowledgements; a write to an E line becomes M silently. A line
//!   invalidated while the core's own miss on it is in flight keeps its
//!   MSHR until the data arrives, but later accesses do not merge into that
//!   miss: they miss and request the line again.
//!
//! The directory handles one ownership transaction per line at a time: a
//! request for a line whose previous transfer, upgrade or invalidation has
//! not completed waits for it (the transient states of a real protocol), so
//! a contended line moves between cores at most once per transaction
//! latency. The directory state itself changes when the request is
//! simulated (accesses are simulated in nearly increasing time order, cycle
//! by cycle).
//!
//! Misses on a line this core lost to another core's write are coherence
//! misses. They are classified at 8-byte granularity: if the core now uses
//! a word another core wrote since the invalidation it is a true-sharing
//! miss, otherwise a false-sharing miss (the line moved only because
//! unrelated data shares it).
//!
//! # Interconnect and L3 slices
//!
//! With a topology (`mem.noc.topology`), the L3 is split into address-
//! interleaved slices (consecutive lines go to consecutive slices; each
//! slice indexes its sets with the line address divided by the slice
//! count, so all of its sets are used) and every request, data response,
//! write-back, forward, invalidation and acknowledgement crosses the
//! [`super::noc`] network, with hop latency and link contention.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::cache::{AccessKind, Cache, MemSystem};
use super::guest::FastMap;
use super::noc::{Endpoint, Noc, NocStats, Topology, CTRL_BYTES};
use crate::types::{Addr, Cycle};

/// Coherence protocol of the private caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Protocol {
    #[default]
    Mesi,
    Moesi,
    /// No coherence: private copies are never invalidated (timing only;
    /// values stay correct).
    None,
}

impl Protocol {
    pub fn name(self) -> &'static str {
        match self {
            Protocol::Mesi => "mesi",
            Protocol::Moesi => "moesi",
            Protocol::None => "none",
        }
    }
}

/// `mem.coherence`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CoherenceConfig {
    /// Protocol of a multithreaded run on several cores (`mesi`, `moesi`,
    /// `none`). Runs of independent program copies share no data and need
    /// no coherence.
    pub protocol: Protocol,
    /// Directory lookup latency when there is no L3 (with an L3 the lookup
    /// takes the slice's hit latency).
    pub dir_latency: u32,
}

impl Default for CoherenceConfig {
    fn default() -> Self {
        CoherenceConfig { protocol: Protocol::Mesi, dir_latency: 20 }
    }
}

/// Coherence statistics.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CoherenceStats {
    pub protocol: String,
    /// Private-hierarchy misses and upgrades that reached the directory.
    pub dir_requests: u64,
    /// Misses served by another core's cache.
    pub c2c_transfers: u64,
    /// Copies invalidated in other cores' caches.
    pub invalidations: u64,
    /// Owners that kept only a shared (or owned) copy after another core read.
    pub downgrades: u64,
    /// Dirty lines written back to the L3 by a downgrade (MESI).
    pub downgrade_writebacks: u64,
    /// Writes that hit a line their core held shared (or owned, MOESI) and
    /// requested ownership without a miss of the private caches.
    pub upgrades: u64,
    /// Misses on a line the core had lost to another core's write.
    pub coherence_misses: u64,
    /// Coherence misses that use a word another core wrote.
    pub true_sharing_misses: u64,
    /// Coherence misses that use no word another core wrote (8-byte words).
    pub false_sharing_misses: u64,
    /// Coherence misses of each core.
    pub core_coherence_misses: Vec<u64>,
    /// The lines with the most false-sharing misses: (address, misses),
    /// most first (at most 8).
    pub false_sharing_lines: Vec<(u64, u64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Own {
    /// Exclusive, clean.
    E,
    /// Exclusive, dirty.
    M,
    /// Dirty, possibly shared (MOESI).
    O,
}

#[derive(Clone, Default)]
struct DirEntry {
    /// Cores that may hold the line (the owner included).
    sharers: u64,
    owner: Option<(u8, Own)>,
    /// Cores that lost the line to a write, with the 8-byte words other
    /// cores have written since.
    lost: Vec<(u8, u64)>,
    /// When the line's last ownership transaction completes: the directory
    /// handles one transaction per line at a time (transient states).
    busy: Cycle,
}

/// The demand access in progress (set by the top-level access).
#[derive(Clone, Copy)]
struct Req {
    core: usize,
    line: u64,
    /// Needs ownership (write or atomic).
    rfo: bool,
    word: u32,
    /// The private hierarchy missed and the boundary request handled it.
    done: bool,
}

/// Coherence directory, L3 slices and interconnect of a memory system.
#[derive(Clone)]
pub struct Uncore {
    /// Owning core of each cache node (`None`: a shared level).
    node_core: Vec<Option<usize>>,
    /// Private cache nodes of each core.
    core_nodes: Vec<Vec<usize>>,
    /// Each core's last private level (it answers forwarded requests).
    boundary: Vec<usize>,
    /// L3 slice nodes (empty: no L3).
    slices: Vec<usize>,
    protocol: Protocol,
    dir_latency: Cycle,
    line_shift: u32,
    line_bytes: u32,
    words: u32,
    dir: FastMap<u64, DirEntry>,
    noc: Option<Noc>,
    cur: Option<Req>,
    stats: CoherenceStats,
    fs_lines: BTreeMap<u64, u64>,
}

/// L3 slices of a configuration (1 = monolithic).
pub fn l3_slices(cfg: &crate::config::SimConfig) -> u32 {
    match (cfg.mem.noc.l3_slices, cfg.mem.noc.topology) {
        (0, Topology::None) => 1,
        (0, _) => cfg.cores,
        (n, _) => n,
    }
}

/// Whether the private caches of a configuration are kept coherent.
pub fn coherent(cfg: &crate::config::SimConfig) -> bool {
    cfg.sim.multithreaded && cfg.cores > 1 && cfg.mem.coherence.protocol != Protocol::None && !cfg.mem.perfect
}

/// Check `mem.coherence` and `mem.noc` (part of `SimConfig::validate`).
pub fn check(cfg: &crate::config::SimConfig, errs: &mut Vec<String>) {
    let m = &cfg.mem;
    let n = &m.noc;
    if n.topology != Topology::None {
        if m.l3.is_none() {
            errs.push(format!("mem.noc.topology = {} needs an L3 (mem.l3) to connect to", n.topology.name()));
        }
        if n.hop_latency == 0 {
            errs.push("mem.noc.hop_latency must be >= 1".into());
        }
        if n.link_bytes == 0 {
            errs.push("mem.noc.link_bytes must be >= 1".into());
        }
    }
    if n.l3_slices > 256 {
        errs.push(format!("mem.noc.l3_slices must be <= 256 (got {})", n.l3_slices));
    }
    if n.mesh_columns > 256 {
        errs.push(format!("mem.noc.mesh_columns must be <= 256 (got {})", n.mesh_columns));
    }
    let slices = l3_slices(cfg);
    if let (Some(l3), true) = (&m.l3, slices > 1) {
        let slice_lines = (l3.size_kb / slices) as u64 * 1024 / l3.line_bytes.max(1) as u64;
        if slice_lines / (l3.assoc.max(1) as u64) == 0 {
            errs.push(format!(
                "mem.l3.size_kb ({} KiB) is too small for {slices} slices of at least one set each",
                l3.size_kb
            ));
        }
    }
    if coherent(cfg) {
        if cfg.cores > 64 {
            errs.push(format!("coherence tracks at most 64 cores (cores = {})", cfg.cores));
        }
        let line = m.l1d.line_bytes;
        let mut levels = vec![("mem.l1i", &m.l1i)];
        levels.extend(m.l2.as_ref().map(|c| ("mem.l2", c)));
        levels.extend(m.l3.as_ref().map(|c| ("mem.l3", c)));
        for (k, c) in levels {
            if c.line_bytes != line {
                errs.push(format!(
                    "{k}.line_bytes ({}) must equal mem.l1d.line_bytes ({line}): coherence keeps one line size",
                    c.line_bytes
                ));
            }
        }
        if line > 512 {
            errs.push(format!("mem.l1d.line_bytes must be <= 512 with coherence (got {line})"));
        }
    }
}

/// Add the uncore to a memory system built for `cfg` when it needs one:
/// coherence (a multithreaded run on several cores), an interconnect or a
/// sliced L3. `cache_core` maps each cache node to the core that owns it
/// (`None`: shared); slices added here are appended to it. Without any of
/// these the memory system is left exactly as it was.
pub fn attach(mem: &mut MemSystem, cfg: &crate::config::SimConfig, cache_core: &mut Vec<Option<usize>>) {
    let topology = cfg.mem.noc.topology;
    let coherent = coherent(cfg);
    let nslices = l3_slices(cfg) as usize;
    if cfg.mem.perfect || (!coherent && topology == Topology::None && nslices <= 1) {
        return;
    }
    let cores = cfg.cores as usize;
    let mut slices = Vec::new();
    if let Some(l3) = (0..mem.caches.len()).find(|&n| cache_core.get(n).copied().flatten().is_none()) {
        if nslices > 1 {
            let base = mem.caches[l3].cfg.clone();
            for s in 0..nslices {
                let mut c = base.clone();
                c.size_kb = base.size_kb / nslices as u32;
                c.mshrs = (base.mshrs / nslices as u32).max(1);
                c.name = format!("{}.{s}", base.name);
                let node = if s == 0 {
                    mem.caches[l3] = Cache::new(c, None);
                    l3
                } else {
                    mem.add_cache(c, None)
                };
                mem.caches[node].set_index_divisor(nslices as u64);
                // Every slice serves the cores' last private levels (for
                // inclusive back-invalidation and exclusive fills).
                mem.uppers[node] = mem.uppers[l3].clone();
                slices.push(node);
            }
            cache_core.resize(mem.caches.len(), None);
            mem.l3_slices = slices.clone();
        } else {
            slices.push(l3);
        }
    }
    let core_nodes: Vec<Vec<usize>> =
        (0..cores).map(|c| (0..mem.caches.len()).filter(|&n| cache_core[n] == Some(c)).collect()).collect();
    // The last private level: the private node whose next level is shared.
    let boundary = core_nodes
        .iter()
        .map(|nodes| {
            nodes
                .iter()
                .copied()
                .find(|&n| mem.caches[n].next.is_none_or(|x| cache_core[x].is_none()))
                .unwrap_or(nodes[0])
        })
        .collect();
    let line_bytes = cfg.mem.l1d.line_bytes.max(8).next_power_of_two();
    let noc = (topology != Topology::None).then(|| Noc::new(&cfg.mem.noc, cores, slices.len()));
    let protocol = if coherent { cfg.mem.coherence.protocol } else { Protocol::None };
    mem.uncore = Some(Box::new(Uncore {
        node_core: cache_core.clone(),
        core_nodes,
        boundary,
        slices,
        protocol,
        dir_latency: cfg.mem.coherence.dir_latency as Cycle,
        line_shift: line_bytes.trailing_zeros(),
        line_bytes,
        words: (line_bytes / 8).min(64),
        dir: FastMap::default(),
        noc,
        cur: None,
        stats: CoherenceStats {
            protocol: protocol.name().into(),
            core_coherence_misses: vec![0; cores],
            ..Default::default()
        },
        fs_lines: BTreeMap::new(),
    }));
}

impl Uncore {
    /// The home slice of a line (`None`: no L3).
    fn home(&self, line: u64) -> Option<usize> {
        match self.slices.len() {
            0 => None,
            n => Some((line % n as u64) as usize),
        }
    }

    /// The core owning cache `node`, if `node` is the boundary towards a
    /// shared level `next` (or memory).
    fn boundary_core(&self, node: usize, next: Option<usize>) -> Option<usize> {
        let core = self.node_core.get(node).copied().flatten()?;
        match next {
            Some(n) if self.node_core.get(n).copied().flatten().is_some() => None,
            _ => Some(core),
        }
    }

    fn send(&mut self, a: Endpoint, b: Endpoint, bytes: u32, t: Cycle, floor: Cycle) -> Cycle {
        match self.noc.as_mut() {
            Some(n) => n.send(a, b, bytes, t, floor),
            None => t,
        }
    }

    fn data_bytes(&self) -> u32 {
        self.line_bytes + CTRL_BYTES
    }

    /// Record a write of `word` of `line` by `core` for the false-sharing
    /// classification of the cores that lost the line.
    fn note_write(&mut self, core: usize, line: u64, word: u32) {
        if let Some(e) = self.dir.get_mut(&line) {
            for (v, m) in e.lost.iter_mut() {
                if *v as usize != core {
                    *m |= 1 << word;
                }
            }
        }
    }

    /// If `core` lost the line to another core's write since it last had
    /// it, this access is a coherence miss: count it (if `demand`) as true
    /// or false sharing, by whether another core wrote `word` since.
    fn coherence_miss(&mut self, e: &mut DirEntry, core: usize, word: u32, line_base: Addr, demand: bool) {
        let Some(i) = e.lost.iter().position(|&(c, _)| c as usize == core) else { return };
        let (_, written) = e.lost.swap_remove(i);
        if demand {
            self.stats.coherence_misses += 1;
            self.stats.core_coherence_misses[core] += 1;
            if written >> word & 1 != 0 {
                self.stats.true_sharing_misses += 1;
            } else {
                self.stats.false_sharing_misses += 1;
                *self.fs_lines.entry(line_base).or_default() += 1;
            }
        }
    }

    /// Coherence statistics (`None` without coherence).
    pub fn coherence_stats(&self) -> Option<CoherenceStats> {
        if self.protocol == Protocol::None {
            return None;
        }
        let mut s = self.stats.clone();
        let mut top: Vec<(u64, u64)> = self.fs_lines.iter().map(|(&a, &n)| (a, n)).collect();
        top.sort_by_key(|&(a, n)| (std::cmp::Reverse(n), a));
        top.truncate(8);
        s.false_sharing_lines = top;
        Some(s)
    }

    /// Interconnect statistics (`None` without an interconnect).
    pub fn noc_stats(&self) -> Option<NocStats> {
        self.noc.as_ref().map(|n| n.stats.clone())
    }

    pub(super) fn reset_stats(&mut self) {
        let cores = self.core_nodes.len();
        self.stats = CoherenceStats {
            protocol: self.protocol.name().into(),
            core_coherence_misses: vec![0; cores],
            ..Default::default()
        };
        self.fs_lines.clear();
        if let Some(n) = self.noc.as_mut() {
            n.reset_stats();
        }
    }

    pub(super) fn reset_timing(&mut self) {
        if let Some(n) = self.noc.as_mut() {
            n.reset_timing();
        }
    }
}

impl MemSystem {
    /// A core's access through the uncore: the private caches as usual,
    /// then ownership for a write (or `exclusive` read) that hit a line the
    /// core does not own.
    pub(super) fn access_coherent(
        &mut self,
        node: usize,
        addr: Addr,
        kind: AccessKind,
        pc: Addr,
        now: Cycle,
        exclusive: bool,
    ) -> Cycle {
        let u = self.uncore.as_mut().expect("uncore");
        let Some(core) = u.node_core.get(node).copied().flatten() else {
            return self.access_inner(node, addr, kind, pc, now, false, false);
        };
        let line = addr >> u.line_shift;
        let write = kind == AccessKind::Write;
        let rfo = (write || exclusive) && u.protocol != Protocol::None;
        let word = ((addr >> 3) as u32) & (u.words - 1);
        if write && u.protocol != Protocol::None {
            u.note_write(core, line, word);
        }
        u.cur = Some(Req { core, line, rfo, word, done: false });
        let t = self.access_inner(node, addr, kind, pc, now, false, false);
        let mut u = self.uncore.take().expect("uncore");
        let req = u.cur.take().expect("request");
        let t = if rfo && !req.done { t.max(self.upgrade(&mut u, core, line, word, t)) } else { t };
        self.uncore = Some(u);
        t
    }

    /// The miss path of cache `node` towards `next` (None: memory). At the
    /// boundary between a core's private caches and the shared level this
    /// is a coherence request over the interconnect.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fetch_line(
        &mut self,
        node: usize,
        next: Option<usize>,
        line_base: Addr,
        bytes: u32,
        pc: Addr,
        t: Cycle,
        prefetch: bool,
    ) -> Cycle {
        let core = self.uncore.as_ref().and_then(|u| u.boundary_core(node, next));
        let Some(core) = core else {
            // Through the crossbar of a sliced level when one routes it
            // (`access_via` is a plain access otherwise).
            return match next {
                Some(n) => self.access_via(node, n, line_base, AccessKind::Read, bytes, pc, t, prefetch),
                None => self.dram.access(line_base, bytes, false, t),
            };
        };
        let mut u = self.uncore.take().expect("uncore");
        let r = self.boundary_fetch(&mut u, core, line_base, bytes, pc, t, prefetch);
        self.uncore = Some(u);
        r
    }

    /// Read `line_base` from its home slice of the L3 (or from memory).
    #[allow(clippy::too_many_arguments)]
    fn read_home(
        &mut self,
        u: &Uncore,
        home: Option<usize>,
        line_base: Addr,
        bytes: u32,
        pc: Addr,
        t: Cycle,
        pf: bool,
    ) -> Cycle {
        match home {
            Some(s) => self.access_inner(u.slices[s], line_base, AccessKind::Read, pc, t, false, pf),
            None => self.dram.access(line_base, bytes, false, t),
        }
    }

    fn write_home(&mut self, u: &Uncore, home: Option<usize>, line_base: Addr, bytes: u32, t: Cycle) {
        match home {
            Some(s) => self.writeback(u.slices[s], line_base, t),
            None => self.dram.write(line_base, bytes, t),
        }
    }

    fn holds(&self, u: &Uncore, core: usize, line_base: Addr) -> bool {
        u.core_nodes[core].iter().any(|&n| self.caches[n].contains(line_base))
    }

    fn dirty_in(&self, u: &Uncore, core: usize, line_base: Addr) -> bool {
        u.core_nodes[core].iter().any(|&n| self.caches[n].is_dirty(line_base) == Some(true))
    }

    fn invalidate_in(&mut self, u: &Uncore, core: usize, line_base: Addr) {
        for &n in &u.core_nodes[core] {
            self.caches[n].invalidate_addr(line_base);
        }
    }

    /// Invalidate the copies of `others` (a core bit set) for `core`'s
    /// write of `word`: invalidations leave the home at `t_dir`, each sharer
    /// probes its caches (its last private level's hit latency) and
    /// acknowledges to the requester. Returns when the last
    /// acknowledgement arrives.
    #[allow(clippy::too_many_arguments)]
    fn invalidate_sharers(
        &mut self,
        u: &mut Uncore,
        e: &mut DirEntry,
        others: u64,
        core: usize,
        home: Endpoint,
        word: u32,
        line_base: Addr,
        t_dir: Cycle,
    ) -> Cycle {
        let floor = self.floor;
        let mut done = t_dir;
        for s in (0..64).filter(|s| others >> s & 1 != 0) {
            let ti = u.send(home, Endpoint::Core(s), CTRL_BYTES, t_dir, floor);
            let probe = ti + self.caches[u.boundary[s]].cfg.hit_latency as Cycle;
            let ack = u.send(Endpoint::Core(s), Endpoint::Core(core), CTRL_BYTES, probe, floor);
            done = done.max(ack);
            // A sharer that evicted its clean copy silently only answers
            // the probe: nothing is invalidated and it loses nothing.
            if self.holds(u, s, line_base) {
                self.invalidate_in(u, s, line_base);
                u.stats.invalidations += 1;
                if !e.lost.iter().any(|&(c, _)| c as usize == s) {
                    e.lost.push((s as u8, 1 << word));
                }
            }
        }
        done
    }

    #[allow(clippy::too_many_arguments)]
    fn boundary_fetch(
        &mut self,
        u: &mut Uncore,
        core: usize,
        line_base: Addr,
        bytes: u32,
        pc: Addr,
        t: Cycle,
        prefetch: bool,
    ) -> Cycle {
        let floor = self.floor;
        let line = line_base >> u.line_shift;
        let me = Endpoint::Core(core);
        let home = u.home(line);
        let hep = Endpoint::Slice(home.unwrap_or(0));
        let data = u.data_bytes();
        // The demand access in progress, unless this is a prefetch.
        let req = u.cur.filter(|r| !prefetch && r.core == core && r.line == line);
        if req.is_some() {
            if let Some(r) = u.cur.as_mut() {
                r.done = true;
            }
        }
        let t_req = u.send(me, hep, CTRL_BYTES, t, floor);
        if u.protocol == Protocol::None {
            let r = self.read_home(u, home, line_base, bytes, pc, t_req, prefetch);
            return u.send(hep, me, data, r, floor);
        }
        let rfo = req.is_some_and(|r| r.rfo);
        let word = req.map_or(0, |r| r.word);
        u.stats.dir_requests += 1;
        let mut e = u.dir.remove(&line).unwrap_or_default();
        let dir_lat = match home {
            Some(s) => self.caches[u.slices[s]].cfg.hit_latency as Cycle,
            None => u.dir_latency,
        };
        // A request waits for the line's transaction in progress.
        let t_req = t_req.max(e.busy.saturating_sub(dir_lat));
        let t_dir = t_req + dir_lat;
        let bit = 1u64 << core;
        u.coherence_miss(&mut e, core, word, line_base, req.is_some());
        // An owner that no longer holds the line (a silent eviction, or this
        // core's own line coming back) no longer owns it.
        if let Some((o, _)) = e.owner {
            if o as usize == core || !self.holds(u, o as usize, line_base) {
                e.owner = None;
            }
        }
        let transfer = e.owner.is_some() || (rfo && e.sharers & !bit != 0);
        let t_data = match e.owner {
            Some((o, own)) => {
                // Cache-to-cache transfer from the owner.
                let o = o as usize;
                let oep = Endpoint::Core(o);
                let t_fwd = u.send(hep, oep, CTRL_BYTES, t_dir, floor);
                let t_src = t_fwd + self.caches[u.boundary[o]].cfg.hit_latency as Cycle;
                u.stats.c2c_transfers += 1;
                if rfo {
                    self.invalidate_in(u, o, line_base);
                    u.stats.invalidations += 1;
                    e.lost.push((o as u8, 1 << word));
                    e.sharers &= !(1 << o);
                    e.owner = None;
                } else {
                    u.stats.downgrades += 1;
                    let dirty = own == Own::O || self.dirty_in(u, o, line_base);
                    if dirty && u.protocol == Protocol::Moesi {
                        e.owner = Some((o as u8, Own::O));
                    } else {
                        if dirty {
                            // MESI: the dirty line goes back to the L3.
                            for &n in &u.core_nodes[o] {
                                self.caches[n].clean(line_base);
                            }
                            u.stats.downgrade_writebacks += 1;
                            let tw = u.send(oep, hep, data, t_src, floor);
                            self.write_home(u, home, line_base, bytes, tw);
                        }
                        e.owner = None;
                    }
                }
                u.send(oep, me, data, t_src, floor)
            }
            None => {
                let r = self.read_home(u, home, line_base, bytes, pc, t_req, prefetch);
                u.send(hep, me, data, r, floor)
            }
        };
        let ready = if rfo {
            let others = e.sharers & !bit;
            let acks = self.invalidate_sharers(u, &mut e, others, core, hep, word, line_base, t_dir);
            e.sharers = bit;
            e.owner = Some((core as u8, Own::M));
            t_data.max(acks)
        } else {
            let alone = e.sharers & !bit == 0 && e.owner.is_none();
            e.sharers |= bit;
            if alone {
                e.owner = Some((core as u8, Own::E));
            }
            t_data
        };
        if transfer || rfo {
            e.busy = e.busy.max(ready);
        }
        u.dir.insert(line, e);
        ready
    }

    /// Ownership for a write that hit `core`'s private caches at `t`.
    fn upgrade(&mut self, u: &mut Uncore, core: usize, line: u64, word: u32, t: Cycle) -> Cycle {
        let mut e = u.dir.remove(&line).unwrap_or_default();
        // (A core that lost the line misses instead of reaching here; this
        // only keeps the bookkeeping consistent.)
        u.coherence_miss(&mut e, core, word, line << u.line_shift, true);
        let ready = match e.owner {
            Some((o, Own::E | Own::M)) if o as usize == core => t,
            _ => {
                let floor = self.floor;
                u.stats.upgrades += 1;
                u.stats.dir_requests += 1;
                let me = Endpoint::Core(core);
                let home = u.home(line);
                let hep = Endpoint::Slice(home.unwrap_or(0));
                let t_req = u.send(me, hep, CTRL_BYTES, t, floor);
                let dir_lat = match home {
                    Some(s) => self.caches[u.slices[s]].cfg.hit_latency as Cycle,
                    None => u.dir_latency,
                };
                let t_dir = (t_req + dir_lat).max(e.busy);
                let grant = u.send(hep, me, CTRL_BYTES, t_dir, floor);
                let owner_bit = e.owner.map_or(0, |(o, _)| 1u64 << o);
                let others = (e.sharers | owner_bit) & !(1u64 << core);
                let line_base = line << u.line_shift;
                let acks = self.invalidate_sharers(u, &mut e, others, core, hep, word, line_base, t_dir);
                let done = grant.max(acks);
                e.busy = e.busy.max(done);
                done
            }
        };
        e.sharers = 1u64 << core;
        e.owner = Some((core as u8, Own::M));
        u.dir.insert(line, e);
        ready
    }

    /// A line leaving `from` towards `next`: at the boundary of a core's
    /// private caches, the core gives up the line if it no longer holds it,
    /// and the line crosses the interconnect to its home slice. Returns the
    /// uncore (taken out), the home slice and the arrival cycle, or `None`
    /// if this is not such a boundary.
    fn leave_private(
        &mut self,
        from: usize,
        next: Option<usize>,
        addr: Addr,
        t: Cycle,
    ) -> Option<(Box<Uncore>, Option<usize>, Cycle)> {
        let core = self.uncore.as_ref().and_then(|u| u.boundary_core(from, next))?;
        let mut u = self.uncore.take().expect("uncore");
        let line = addr >> u.line_shift;
        if u.protocol != Protocol::None && !self.holds(&u, core, addr) {
            if let Some(e) = u.dir.get_mut(&line) {
                if e.owner.is_some_and(|(o, _)| o as usize == core) {
                    e.owner = None;
                }
                e.sharers &= !(1u64 << core);
            }
        }
        let home = u.home(line);
        let floor = self.floor;
        let data = u.data_bytes();
        let ta = u.send(Endpoint::Core(core), Endpoint::Slice(home.unwrap_or(0)), data, t, floor);
        Some((u, home, ta))
    }

    /// A dirty write-back from `from` towards `next`, through the uncore at
    /// the boundary of a core's private caches. Returns false if this is
    /// not such a write-back.
    pub(super) fn writeback_shared(
        &mut self,
        from: usize,
        next: Option<usize>,
        addr: Addr,
        bytes: u32,
        t: Cycle,
    ) -> bool {
        let Some((u, home, ta)) = self.leave_private(from, next, addr, t) else { return false };
        self.write_home(&u, home, addr, bytes, ta);
        self.uncore = Some(u);
        true
    }

    /// A clean line replaced in `from` put into an exclusive shared level:
    /// into its home slice, through the uncore. Returns false if `from` is
    /// not a core's last private level.
    pub(super) fn victim_fill_shared(&mut self, from: usize, next: usize, addr: Addr, pc: Addr, t: Cycle) -> bool {
        let Some((u, home, ta)) = self.leave_private(from, Some(next), addr, t) else { return false };
        if let Some(h) = home {
            self.victim_fill(u.slices[h], addr, pc, ta);
        }
        self.uncore = Some(u);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SimConfig;
    use crate::mem::{CacheConfig, DramConfig};

    /// Two (or more) cores with private L1D and L2 and a shared L3, as the
    /// simulator builds them; returns the memory system and the L1Ds.
    fn system(cores: u32, protocol: Protocol, topology: Topology) -> (MemSystem, Vec<usize>) {
        let mut cfg = SimConfig { cores, ..Default::default() };
        cfg.sim.multithreaded = true;
        cfg.mem.coherence.protocol = protocol;
        cfg.mem.noc.topology = topology;
        let mut m = MemSystem::new(DramConfig::default());
        let l3c = CacheConfig {
            name: "l3".into(),
            size_kb: 1024,
            assoc: 16,
            hit_latency: 30,
            mshrs: 32,
            ..Default::default()
        };
        let l3 = m.add_cache(l3c, None);
        let mut cache_core = vec![None];
        let mut l1s = vec![];
        for c in 0..cores as usize {
            let l2c =
                CacheConfig { name: format!("l2.{c}"), size_kb: 256, hit_latency: 12, mshrs: 16, ..Default::default() };
            let l2 = m.add_cache(l2c, Some(l3));
            let l1c =
                CacheConfig { name: format!("l1d.{c}"), size_kb: 32, hit_latency: 4, mshrs: 8, ..Default::default() };
            let l1 = m.add_cache(l1c, Some(l2));
            cache_core.extend([Some(c), Some(c)]);
            l1s.push(l1);
        }
        attach(&mut m, &cfg, &mut cache_core);
        (m, l1s)
    }

    fn stats(m: &MemSystem) -> CoherenceStats {
        m.uncore.as_ref().unwrap().coherence_stats().unwrap()
    }

    const A: Addr = 0x10_0000;

    /// Closed-form latencies without an interconnect: an L3 hit costs
    /// L1 (4) + L2 (12) + L3 (30); a cache-to-cache transfer costs the L1
    /// and L2 lookups, the directory lookup (30) and the owner's L2 lookup.
    #[test]
    fn cache_to_cache_transfer_latency_is_closed_form() {
        let (mut m, l1) = system(2, Protocol::Mesi, Topology::None);
        // Core 0 writes the line (cold: memory), then core 1 reads it.
        let t0 = m.access(l1[0], A, AccessKind::Write, 0, 0);
        let start = t0 + 1000;
        let t1 = m.access(l1[1], A, AccessKind::Read, 0, start);
        assert_eq!(t1 - start, 4 + 12 + 30 + 12, "read of a remote M line");
        let s = stats(&m);
        assert_eq!((s.c2c_transfers, s.downgrades, s.downgrade_writebacks), (1, 1, 1));
        // Both now share it: a read by core 0 hits in its L1.
        assert_eq!(m.access(l1[0], A + 8, AccessKind::Read, 0, start + 2000) - (start + 2000), 4);
        // A write by core 0 to the shared line is an upgrade: L1 hit, then
        // the directory round trip (30) and core 1's copy is invalidated.
        let w = start + 3000;
        assert_eq!(m.access(l1[0], A, AccessKind::Write, 0, w) - w, 4 + 30 + 12);
        let s = stats(&m);
        assert_eq!((s.upgrades, s.invalidations), (1, 1));
        // Core 1 re-reads the word core 0 wrote: a true-sharing coherence
        // miss served by core 0.
        let r = start + 4000;
        assert_eq!(m.access(l1[1], A, AccessKind::Read, 0, r) - r, 4 + 12 + 30 + 12);
        let s = stats(&m);
        assert_eq!((s.coherence_misses, s.true_sharing_misses, s.false_sharing_misses), (1, 1, 0));
    }

    #[test]
    fn exclusive_lines_upgrade_silently_and_reads_of_shared_lines_use_the_l3() {
        let (mut m, l1) = system(2, Protocol::Mesi, Topology::None);
        let t0 = m.access(l1[0], A, AccessKind::Read, 0, 0);
        // E: a write needs no request.
        let w = t0 + 100;
        assert_eq!(m.access(l1[0], A, AccessKind::Write, 0, w) - w, 4);
        assert_eq!(stats(&m).upgrades, 0);
        // A clean line read by two cores: the second read comes from the L3
        // once the first core's E copy is downgraded... here the line is M,
        // so the second read is a transfer; a third core-free read of a
        // clean line shared by both comes from the L3.
        let b = A + 0x4000;
        let tb = m.access(l1[0], b, AccessKind::Read, 0, 10_000);
        let r1 = tb + 100;
        // Core 0 holds b in E (clean): core 1's read is still forwarded to
        // core 0 (E -> S), with no write-back.
        assert_eq!(m.access(l1[1], b, AccessKind::Read, 0, r1) - r1, 4 + 12 + 30 + 12);
        assert_eq!(stats(&m).downgrade_writebacks, 0);
    }

    #[test]
    fn false_sharing_is_told_apart_from_true_sharing() {
        let (mut m, l1) = system(2, Protocol::Mesi, Topology::None);
        let mut t = 0;
        // Cores 0 and 1 write different words of one line in turn: after
        // the two cold misses, every write misses on a line the core lost.
        for k in 0..10 {
            let c = k % 2;
            t = m.access(l1[c], A + 8 * c as u64, AccessKind::Write, 0, t + 50);
        }
        let s = stats(&m);
        assert_eq!(s.coherence_misses, 8);
        assert_eq!((s.false_sharing_misses, s.true_sharing_misses), (8, 0));
        assert_eq!(s.false_sharing_lines, vec![(A, 8)]);
        // Writing the same word is true sharing.
        let b = A + 0x1000;
        for k in 0..10 {
            t = m.access(l1[k % 2], b, AccessKind::Write, 0, t + 50);
        }
        assert_eq!(stats(&m).true_sharing_misses, 8);
    }

    #[test]
    fn moesi_keeps_dirty_lines_shared_without_writebacks() {
        let run = |p: Protocol| {
            let (mut m, l1) = system(4, p, Topology::None);
            let mut t = m.access(l1[0], A, AccessKind::Write, 0, 0);
            for &l in &l1[1..] {
                t = m.access(l, A, AccessKind::Read, 0, t + 10);
            }
            stats(&m)
        };
        let (mesi, moesi) = (run(Protocol::Mesi), run(Protocol::Moesi));
        // MESI: the first reader causes the write-back, the others read the
        // clean line from the L3. MOESI: core 0 keeps supplying it.
        assert_eq!((mesi.c2c_transfers, mesi.downgrade_writebacks), (1, 1));
        assert_eq!((moesi.c2c_transfers, moesi.downgrade_writebacks), (3, 0));
    }

    #[test]
    fn rfo_waits_for_every_invalidation_acknowledgement() {
        // A ring of 4: invalidations to farther cores take longer.
        let (mut m, l1) = system(4, Protocol::Mesi, Topology::Ring);
        let mut t = 0;
        for &l in &l1 {
            t = m.access(l, A, AccessKind::Read, 0, t + 100);
        }
        let w = t + 1000;
        let lat = m.access(l1[0], A, AccessKind::Write, 0, w) - w;
        let s = stats(&m);
        assert_eq!(s.invalidations, 3);
        // Line A maps to slice 0 (tile 0, core 0's own tile): the upgrade
        // request is local; the farthest sharer (core 2) is 2 hops away,
        // probes its L2 (12) and acknowledges over 2 more hops: 4 hops x 2
        // cycles after the directory lookup (30) that follows the L1 hit (4).
        // Its invalidation leaves on the clockwise link 0 -> 1 in the same
        // cycle as core 1's: one cycle of contention.
        assert_eq!(lat, 4 + 30 + 2 * 2 + 12 + 2 * 2 + 1);
        assert_eq!(m.uncore.as_ref().unwrap().noc_stats().unwrap().contention_cycles, 1);
    }

    #[test]
    fn noc_adds_hops_to_l3_accesses() {
        let (mut m, l1) = system(4, Protocol::Mesi, Topology::Ring);
        // Line A + 64 lives in slice 1 (one hop from core 0); a cold read
        // goes request -> slice 1 (1 hop) -> memory -> back (1 hop, 3 flits).
        let a = A + 64;
        let (mut plain, l1p) = system(4, Protocol::Mesi, Topology::None);
        let base = plain.access(l1p[0], a, AccessKind::Read, 0, 0);
        let t = m.access(l1[0], a, AccessKind::Read, 0, 0);
        // The slice is a quarter of the L3 but a cold miss costs the same
        // there; the difference is the interconnect: 2 + (2 + 2) cycles.
        assert_eq!(t - base, 2 + 2 + 2);
        let n = m.uncore.as_ref().unwrap().noc_stats().unwrap();
        assert_eq!(n.hops, 2);
    }

    /// A sharer that evicted its clean copy silently is only probed: it is
    /// not counted as invalidated, and its next miss is not a coherence miss.
    #[test]
    fn silently_evicted_sharers_are_not_invalidated() {
        let (mut m, l1) = system(2, Protocol::Mesi, Topology::None);
        let t = m.access(l1[0], A, AccessKind::Read, 0, 0);
        let t = m.access(l1[1], A, AccessKind::Read, 0, t + 10);
        // Core 1 drops its clean copy from every private level.
        let nodes = m.uncore.as_ref().unwrap().core_nodes[1].clone();
        for n in nodes {
            m.caches[n].invalidate_addr(A);
        }
        let t = m.access(l1[0], A, AccessKind::Write, 0, t + 10);
        assert_eq!(stats(&m).invalidations, 0);
        m.access(l1[1], A, AccessKind::Read, 0, t + 10);
        assert_eq!(stats(&m).coherence_misses, 0);
    }

    /// A write that finds its line invalidated while its own miss is still
    /// in flight requests the line again (a coherence miss with a transfer
    /// from the new owner), instead of merging into the stale miss.
    #[test]
    fn invalidation_during_a_miss_forces_a_new_request() {
        let (mut m, l1) = system(2, Protocol::Mesi, Topology::None);
        // Core 0 misses on A (memory latency); core 1 takes A for writing
        // while that miss is in flight; core 0 then writes A again.
        let t0 = m.access(l1[0], A, AccessKind::Write, 0, 0);
        m.access(l1[1], A + 8, AccessKind::Write, 0, 5);
        let before = stats(&m);
        let t = m.access(l1[0], A, AccessKind::Write, 0, 10);
        let after = stats(&m);
        assert_eq!(after.c2c_transfers, before.c2c_transfers + 1, "{after:?}");
        assert_eq!(after.coherence_misses, before.coherence_misses + 1);
        assert_eq!(after.upgrades, before.upgrades);
        assert!(t > t0, "the new request completes after the stale one");
    }

    /// The prefetcher of a slice of a sliced L3 puts each line into the
    /// line's home slice.
    #[test]
    fn slice_prefetches_go_to_the_home_slice() {
        let mut cfg = SimConfig { cores: 4, ..Default::default() };
        cfg.mem.noc.topology = Topology::Crossbar;
        let mut m = MemSystem::new(DramConfig::default());
        let l3 = m.add_cache(
            CacheConfig {
                name: "l3".into(),
                size_kb: 256,
                assoc: 8,
                mshrs: 64,
                prefetcher: crate::mem::Prefetcher::NextLine { degree: 2 },
                ..Default::default()
            },
            None,
        );
        let mut cc = vec![None];
        for c in 0..4 {
            m.add_cache(CacheConfig { size_kb: 4, ..Default::default() }, Some(l3));
            cc.push(Some(c));
        }
        attach(&mut m, &cfg, &mut cc);
        let slices = m.uncore.as_ref().unwrap().slices.clone();
        let mut t = 0;
        for i in 0..400u64 {
            t = m.access(1, 0x40_0000 + i * 64, AccessKind::Read, 0, t + 200);
        }
        let mut useful = 0;
        for (k, &s) in slices.iter().enumerate() {
            useful += m.caches[s].stats.useful_prefetches;
            for i in 0..402u64 {
                let a = 0x40_0000 + i * 64;
                if m.caches[s].contains(a) {
                    assert_eq!(((a >> 6) % 4) as usize, k, "line {a:#x} in slice {k}");
                }
            }
        }
        assert!(useful > 300, "{useful} useful prefetches");
    }

    #[test]
    fn independent_copies_get_no_uncore() {
        let cfg = SimConfig { cores: 4, ..Default::default() };
        let mut m = MemSystem::new(DramConfig::default());
        let mut cc = vec![None];
        m.add_cache(CacheConfig::default(), None);
        attach(&mut m, &cfg, &mut cc);
        assert!(m.uncore.is_none());
    }

    #[test]
    fn slices_interleave_lines_and_use_all_their_sets() {
        let mut cfg = SimConfig { cores: 4, ..Default::default() };
        cfg.mem.noc.topology = Topology::Crossbar;
        let mut m = MemSystem::new(DramConfig::default());
        let l3 = m.add_cache(CacheConfig { name: "l3".into(), size_kb: 64, assoc: 4, ..Default::default() }, None);
        let mut cc = vec![None];
        for c in 0..4 {
            m.add_cache(CacheConfig::default(), Some(l3));
            cc.push(Some(c));
        }
        attach(&mut m, &cfg, &mut cc);
        let u = m.uncore.as_ref().unwrap();
        assert_eq!(u.slices.len(), 4);
        let names: Vec<&str> = u.slices.iter().map(|&s| m.caches[s].cfg.name.as_str()).collect();
        assert_eq!(names, ["l3.0", "l3.1", "l3.2", "l3.3"]);
        // 64 KiB / 4 = 16 KiB per slice: 64 sets of 4 ways, 1024 lines in
        // all. A stream of 1024 consecutive lines fills every set of every
        // slice exactly (256 lines each); were the slices indexed by the
        // plain line address, each would use a quarter of its sets and the
        // second pass would miss.
        let core0 = 1;
        let mut t = 0;
        for pass in 0..2 {
            for i in 0..1024u64 {
                t = m.access(core0, i * 64, AccessKind::Read, 0, t + 1);
            }
            for &s in &m.uncore.as_ref().unwrap().slices {
                assert_eq!(m.caches[s].stats.misses, 256, "pass {pass}, slice {}", m.caches[s].cfg.name);
            }
        }
    }
}
