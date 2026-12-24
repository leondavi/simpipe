//! Timing model of a memory hierarchy: set-associative caches with MSHRs,
//! replacement policies and prefetchers, in front of the DRAM model of
//! [`super::dram`].
//!
//! The model is *latency-returning*: an access made at cycle `t` returns
//! the cycle at which its data is available. Contention is modelled through
//! MSHR occupancy (miss-under-miss limits, hit-on-miss merging), per-cache
//! port bandwidth and the DRAM controller (bank state, timing constraints,
//! scheduling, write queue and channel bus occupancy).
//!
//! Resources are tracked with per-cycle reservation calendars so requests
//! that arrive out of time order (common in a latency-returning model, e.g.
//! a miss that waited for an MSHR) are handled correctly.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::calendar::Calendar;
pub use super::dram::{Dram, DramConfig, DramMapping, DramScheduler, DramStats, PagePolicy};
use super::guest::FastMap;
use crate::types::{Addr, Cycle};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Replacement {
    Lru,
    /// Tree pseudo-LRU (assoc must be a power of two; falls back to LRU otherwise).
    Plru,
    /// Static re-reference interval prediction (2-bit RRPV).
    Srrip,
    Random,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum Prefetcher {
    None,
    /// Tagged next-line prefetcher: prefetch the next `degree` lines on a
    /// demand miss or on the first demand hit to a prefetched line.
    NextLine {
        degree: u32,
    },
    /// PC-indexed stride prefetcher.
    Stride {
        degree: u32,
        table: u32,
    },
}

/// What a cache does on a write miss.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WriteMiss {
    /// Write-allocate: fetch the line, then write it (classic CPU caches).
    #[default]
    Fetch,
    /// Write-validate: allocate the line dirty without fetching it (GPU L2
    /// with byte masks, full-line streaming stores).
    Validate,
    /// No-write-allocate: forward the write to the next level.
    NoAllocate,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CacheConfig {
    pub name: String,
    pub size_kb: u32,
    pub assoc: u32,
    pub line_bytes: u32,
    /// Tag+data access latency in cycles.
    pub hit_latency: u32,
    /// Outstanding misses supported.
    pub mshrs: u32,
    /// Accesses accepted per cycle.
    pub ports: u32,
    pub replacement: Replacement,
    pub prefetcher: Prefetcher,
    pub write_miss: WriteMiss,
    /// Throttle the next-line prefetcher by its measured accuracy (a light
    /// form of feedback-directed prefetching): every 256 prefetches, below
    /// 25% useful it issues on every 4th, then every 16th trigger, and above
    /// 50% it steps back up.
    pub prefetch_throttle: bool,
}

impl Default for CacheConfig {
    fn default() -> Self {
        CacheConfig {
            name: "cache".into(),
            size_kb: 32,
            assoc: 8,
            line_bytes: 64,
            hit_latency: 4,
            mshrs: 8,
            ports: 2,
            replacement: Replacement::Lru,
            prefetcher: Prefetcher::None,
            write_miss: WriteMiss::Fetch,
            prefetch_throttle: true,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct CacheStats {
    pub accesses: u64,
    pub reads: u64,
    pub writes: u64,
    pub hits: u64,
    pub misses: u64,
    /// Misses that merged into an in-flight MSHR (hit-on-miss).
    pub mshr_merges: u64,
    /// Cycles demand accesses waited because all MSHRs were busy.
    pub mshr_stall_cycles: u64,
    /// Cycles accesses waited for a free port.
    pub port_stall_cycles: u64,
    pub writebacks: u64,
    /// Prefetches issued by this cache's prefetcher.
    pub prefetches: u64,
    /// Prefetched lines later used by a demand access (timely or late).
    pub useful_prefetches: u64,
    /// Useful prefetches whose data had not yet arrived when demanded.
    pub late_prefetches: u64,
    /// Prefetches dropped because no MSHR was free and the prefetch queue
    /// was full.
    pub dropped_prefetches: u64,
    /// Requests from an upper level's prefetcher (not demand accesses).
    #[serde(default)]
    pub prefetch_requests: u64,
    /// Upper-level prefetch requests that missed here.
    #[serde(default)]
    pub prefetch_request_misses: u64,
    /// Write-backs from an upper level that missed here (counted in
    /// `misses`; they allocate without fetching).
    #[serde(default)]
    pub writeback_misses: u64,
    /// Prefetched lines first used by an upper level's prefetch request
    /// (useful, but not to a demand access of this level).
    #[serde(default)]
    pub upper_prefetch_hits: u64,
    /// MSHR occupancy: the sum over allocated MSHRs of the cycles each one
    /// is held (allocation to fill), booked when the miss is sent. Divided
    /// by `cycles x mshrs` it is the mean MSHR utilization.
    #[serde(default)]
    pub mshr_busy_cycles: u64,
}

impl CacheStats {
    pub fn miss_rate(&self) -> f64 {
        if self.accesses == 0 {
            0.0
        } else {
            self.misses as f64 / self.accesses as f64
        }
    }
}

const INVALID: u64 = u64::MAX;

#[derive(Clone, Copy)]
struct Line {
    tag: u64,
    stamp: u32,
    rrpv: u8,
    dirty: bool,
    prefetched: bool,
}

const EMPTY_LINE: Line = Line { tag: INVALID, stamp: 0, rrpv: 3, dirty: false, prefetched: false };

#[derive(Clone, Copy)]
struct MshrEntry {
    line: u64,
    /// Cycle the entry was allocated (the miss left for the next level).
    alloc: Cycle,
    /// Cycle the data arrives and the entry is freed.
    ready: Cycle,
    /// Allocated by this cache's prefetcher.
    prefetch: bool,
}

/// Prefetches per throttle window.
const PF_WINDOW: u32 = 256;

/// Prefetches that may wait for a free MSHR at once (the prefetch queue);
/// further prefetches are dropped while it is full.
const PREFETCH_QUEUE: usize = 8;

#[derive(Clone)]
pub struct Cache {
    pub cfg: CacheConfig,
    sets: usize,
    ways: usize,
    line_shift: u32,
    lines: Vec<Line>,
    plru: Vec<u64>,
    clock: u32,
    rng: u64,
    /// In-flight misses, indexed by line; each line's entries in allocation
    /// order. Entries live until their data arrives.
    mshr: FastMap<u64, Vec<MshrEntry>>,
    /// Number of entries in `mshr`.
    mshr_n: usize,
    /// The entries ordered by (ready, alloc), and a multiset of their
    /// allocation times (kept in step with `mshr`, for `mshr_slot`).
    mshr_by_ready: BTreeSet<(Cycle, Cycle, u64, u64)>,
    mshr_allocs: BTreeMap<Cycle, u32>,
    /// Tie-breaker making `mshr_by_ready` keys unique.
    mshr_seq: u64,
    /// Port reservations per cycle.
    ports: Calendar,
    stride_table: Vec<(u64, u64, i64, u8)>, // (pc tag, last addr, stride, confidence)
    /// Prefetch throttle: prefetches issued and used in the current window,
    /// the aggressiveness level (2 = every trigger, 1 = every 4th, 0 = every
    /// 16th) and a trigger counter.
    pf_issued: u32,
    pf_used: u32,
    pf_level: u8,
    pf_tick: u32,
    pub stats: CacheStats,
    /// Index of the next level in the hierarchy (None => DRAM).
    pub next: Option<usize>,
}

impl Cache {
    pub fn new(cfg: CacheConfig, next: Option<usize>) -> Self {
        let line = cfg.line_bytes.max(4).next_power_of_two() as usize;
        let total = (cfg.size_kb.max(1) as usize) * 1024;
        let ways = cfg.assoc.max(1) as usize;
        // Exact set count (non-power-of-two sizes are indexed by modulo).
        let sets = (total / line / ways).max(1);
        let stride_entries = match cfg.prefetcher {
            Prefetcher::Stride { table, .. } => table.max(1) as usize,
            _ => 0,
        };
        Cache {
            sets,
            ways,
            line_shift: line.trailing_zeros(),
            lines: vec![EMPTY_LINE; sets * ways],
            plru: vec![0; sets],
            clock: 0,
            rng: 0x2545_F491_4F6C_DD1D,
            mshr: FastMap::default(),
            mshr_n: 0,
            mshr_by_ready: BTreeSet::new(),
            mshr_allocs: BTreeMap::new(),
            mshr_seq: 0,
            ports: Calendar::new(cfg.ports),
            stride_table: vec![(INVALID, 0, 0, 0); stride_entries],
            pf_issued: 0,
            pf_used: 0,
            pf_level: 2,
            pf_tick: 0,
            stats: CacheStats::default(),
            next,
            cfg,
        }
    }

    #[inline]
    pub fn line_addr(&self, a: Addr) -> u64 {
        a >> self.line_shift
    }
    pub fn line_bytes(&self) -> u32 {
        1 << self.line_shift
    }
    pub fn num_sets(&self) -> usize {
        self.sets
    }

    #[inline]
    fn set_of(&self, line: u64) -> usize {
        if self.sets.is_power_of_two() {
            (line as usize) & (self.sets - 1)
        } else {
            (line % self.sets as u64) as usize
        }
    }

    #[inline]
    fn find(&self, line: u64) -> Option<usize> {
        let base = self.set_of(line) * self.ways;
        (base..base + self.ways).find(|&i| self.lines[i].tag == line)
    }

    fn touch(&mut self, idx: usize) {
        self.clock = self.clock.wrapping_add(1);
        let set = idx / self.ways;
        let way = idx % self.ways;
        let l = &mut self.lines[idx];
        l.stamp = self.clock;
        l.rrpv = 0;
        if self.ways.is_power_of_two() && self.ways <= 64 {
            // Tree-PLRU: set bits along the path to point away from `way`.
            let mut node = 1usize;
            let levels = self.ways.trailing_zeros();
            let bits = &mut self.plru[set];
            for lvl in (0..levels).rev() {
                let dir = (way >> lvl) & 1;
                if dir == 0 {
                    *bits |= 1 << node;
                } else {
                    *bits &= !(1 << node);
                }
                node = node * 2 + dir;
            }
        }
    }

    fn victim(&mut self, set: usize) -> usize {
        let base = set * self.ways;
        if let Some(i) = (base..base + self.ways).find(|&i| self.lines[i].tag == INVALID) {
            return i;
        }
        match self.cfg.replacement {
            Replacement::Lru => {
                (base..base + self.ways).max_by_key(|&i| self.clock.wrapping_sub(self.lines[i].stamp)).unwrap()
            }
            Replacement::Plru if self.ways.is_power_of_two() && self.ways <= 64 => {
                let bits = self.plru[set];
                let mut node = 1usize;
                let mut way = 0usize;
                for _ in 0..self.ways.trailing_zeros() {
                    let dir = ((bits >> node) & 1) as usize;
                    way = way * 2 + dir;
                    node = node * 2 + dir;
                }
                base + way
            }
            Replacement::Plru => {
                (base..base + self.ways).max_by_key(|&i| self.clock.wrapping_sub(self.lines[i].stamp)).unwrap()
            }
            Replacement::Srrip => loop {
                if let Some(i) = (base..base + self.ways).find(|&i| self.lines[i].rrpv >= 3) {
                    break i;
                }
                for i in base..base + self.ways {
                    self.lines[i].rrpv += 1;
                }
            },
            Replacement::Random => {
                self.rng ^= self.rng << 13;
                self.rng ^= self.rng >> 7;
                self.rng ^= self.rng << 17;
                base + (self.rng as usize) % self.ways
            }
        }
    }

    /// Install a line, returning the evicted dirty line address (if any).
    fn install(&mut self, line: u64, dirty: bool, prefetched: bool) -> Option<u64> {
        let set = self.set_of(line);
        let v = self.victim(set);
        let old = self.lines[v];
        self.lines[v] = Line { tag: line, stamp: 0, rrpv: 2, dirty, prefetched };
        if prefetched {
            // Prefetched lines are inserted with low priority.
            self.clock = self.clock.wrapping_add(1);
            self.lines[v].stamp = self.clock.wrapping_sub(1 << 20);
            self.lines[v].rrpv = 3;
            if self.ways.is_power_of_two() && self.ways <= 64 {
                // Leave the PLRU tree pointing at this way.
            }
        } else {
            self.touch(v);
            self.lines[v].rrpv = 2;
        }
        if old.tag != INVALID && old.dirty {
            Some(old.tag)
        } else {
            None
        }
    }

    /// Reserve a port at or after `now`; returns the cycle the access starts.
    #[inline]
    fn reserve_port(&mut self, now: Cycle, floor: Cycle) -> Cycle {
        self.ports.set_floor(floor);
        let start = self.ports.reserve_one(now);
        self.stats.port_stall_cycles += start - now;
        start
    }

    /// Earliest cycle >= `now` at which an MSHR is available. Entries are
    /// never removed before their data arrives, and occupy their MSHR only
    /// from their allocation on (requests are not simulated in time order).
    #[inline]
    fn mshr_slot(&mut self, now: Cycle) -> Cycle {
        self.mshr_expire(now);
        let n = self.cfg.mshrs.max(1) as usize;
        if self.mshr_n < n {
            return now;
        }
        // The misses live at `t` (alloc <= t < ready; every entry has
        // alloc <= ready) number #{alloc <= t} - #{ready <= t}.
        let (by_ready, allocs) = (&self.mshr_by_ready, &self.mshr_allocs);
        let mut t = now;
        // Each step moves to the next completion; a long backlog of future
        // allocations is resolved approximately after a bounded number.
        for _ in 0..=self.mshr_n.min(32) {
            let after = (t + 1, 0, 0, 0);
            let first = by_ready.range(..after).count();
            let live = allocs.range(..=t).map(|(_, &c)| c as usize).sum::<usize>() - first;
            if live < n {
                break;
            }
            // Wait until (live - n + 1) of the live misses have completed:
            // the (live - n)-th smallest completion among the live misses.
            let k = live - n;
            t = by_ready
                .range(after..)
                .filter(|&&(_, a, _, _)| a <= t)
                .nth(k)
                .map(|&(r, _, _, _)| r)
                .expect("live misses are among the pending ones");
        }
        t
    }

    /// Free the entries whose data arrived by `now`.
    #[inline]
    fn mshr_expire(&mut self, now: Cycle) {
        while let Some(&(r, a, _, line)) = self.mshr_by_ready.first() {
            if r > now {
                break;
            }
            self.mshr_by_ready.pop_first();
            if let Some(c) = self.mshr_allocs.get_mut(&a) {
                *c -= 1;
                if *c == 0 {
                    self.mshr_allocs.remove(&a);
                }
            }
            if let Some(v) = self.mshr.get_mut(&line) {
                v.retain(|e| e.ready > now);
                if v.is_empty() {
                    self.mshr.remove(&line);
                }
            }
            self.mshr_n -= 1;
        }
    }

    fn mshr_push(&mut self, e: MshrEntry) {
        self.stats.mshr_busy_cycles += e.ready.saturating_sub(e.alloc);
        debug_assert!(e.ready >= e.alloc);
        self.mshr_seq += 1;
        self.mshr_by_ready.insert((e.ready, e.alloc, self.mshr_seq, e.line));
        *self.mshr_allocs.entry(e.alloc).or_insert(0) += 1;
        self.mshr.entry(e.line).or_default().push(e);
        self.mshr_n += 1;
    }

    fn mshr_clear(&mut self) {
        self.mshr.clear();
        self.mshr_n = 0;
        self.mshr_by_ready.clear();
        self.mshr_allocs.clear();
        self.mshr_seq = 0;
    }

    /// An upper level's prefetch found a line this level prefetched.
    fn upper_prefetch_hit(&mut self, line: u64) {
        if let Some(i) = self.find(line) {
            if self.lines[i].prefetched {
                self.lines[i].prefetched = false;
                self.stats.upper_prefetch_hits += 1;
                self.pf_used += 1;
            }
        }
    }

    /// End of a throttle window: adjust the aggressiveness by the accuracy.
    fn throttle_update(&mut self) {
        let acc = self.pf_used as f64 / self.pf_issued.max(1) as f64;
        if acc < 0.25 {
            self.pf_level = self.pf_level.saturating_sub(1);
        } else if acc > 0.5 {
            self.pf_level = (self.pf_level + 1).min(2);
        }
        (self.pf_issued, self.pf_used) = (0, 0);
    }

    /// Whether a prefetch trigger issues under the throttle.
    fn throttle_allows(&mut self) -> bool {
        if !self.cfg.prefetch_throttle {
            return true;
        }
        self.pf_tick = self.pf_tick.wrapping_add(1);
        match self.pf_level {
            2 => true,
            1 => self.pf_tick.is_multiple_of(4),
            _ => self.pf_tick.is_multiple_of(16),
        }
    }

    /// Prefetches allocated for a future cycle (waiting in the prefetch queue).
    #[inline]
    fn queued_prefetches(&self, now: Cycle) -> usize {
        self.mshr.values().flatten().filter(|e| e.prefetch && e.alloc > now).count()
    }

    /// Probe without changing state (for inspection).
    pub fn contains(&self, a: Addr) -> bool {
        self.find(self.line_addr(a)).is_some()
    }

    pub fn reset_stats(&mut self) {
        self.stats = CacheStats::default();
    }

    pub fn flush(&mut self) {
        self.lines.fill(EMPTY_LINE);
        self.mshr_clear();
    }
}

/// How the addresses the cores issue (each core's private address space at
/// `core << 48`) are placed in physical memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PhysAlloc {
    /// Physical address = address: every core's copy of a program uses the
    /// same cache sets as the others (the core bits are above every index).
    #[default]
    Identity,
    /// Each 4 KiB page lands on a pseudo-random frame (a fixed keyed
    /// permutation of the page number, so runs are deterministic), as an OS
    /// allocator scatters pages: physically indexed caches (L2, L3) and DRAM
    /// banks see page-random placement, and copies of a program on
    /// different cores no longer collide set for set. L1 caches whose way
    /// size is at most 4 KiB index within the page and are unaffected.
    #[serde(rename = "random_4k")]
    Random4k,
}

/// A bijection on page numbers (four Feistel rounds over 2 x 26 bits).
fn scatter_page(vpn: u64) -> u64 {
    const HALF: u32 = 26;
    const MASK: u64 = (1 << HALF) - 1;
    let (mut l, mut r) = ((vpn >> HALF) & MASK, vpn & MASK);
    for k in [0x9E37_79B9_7F4A_7C15u64, 0xBF58_476D_1CE4_E5B9, 0x94D0_49BB_1331_11EB, 0xD6E8_FEB8_6659_FD93] {
        let mut f = (r ^ k).wrapping_mul(0x2545_F491_4F6C_DD1D);
        f ^= f >> 29;
        (l, r) = (r, l ^ (f & MASK));
    }
    (vpn & !((1 << (2 * HALF)) - 1)) | (l << HALF) | r
}

/// A tree of caches terminating in DRAM.
#[derive(Clone)]
pub struct MemSystem {
    pub caches: Vec<Cache>,
    pub dram: Dram,
    /// No request will arrive before this cycle (see [`MemSystem::advance`]).
    floor: Cycle,
    phys: PhysAlloc,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessKind {
    Read,
    Write,
    Fetch,
}

impl MemSystem {
    pub fn new(dram: DramConfig) -> Self {
        MemSystem { caches: Vec::new(), dram: Dram::new(dram), floor: 0, phys: PhysAlloc::Identity }
    }

    /// Choose how [`MemSystem::access`] places addresses in physical memory.
    pub fn set_phys_alloc(&mut self, phys: PhysAlloc) {
        self.phys = phys;
    }

    /// The physical address of `addr`.
    #[inline]
    pub fn phys_addr(&self, addr: Addr) -> Addr {
        match self.phys {
            PhysAlloc::Identity => addr,
            PhysAlloc::Random4k => (scatter_page(addr >> 12) << 12) | (addr & 0xfff),
        }
    }

    /// Promise that no future access is made at a cycle earlier than `now`.
    /// Reservation calendars then forget their past, which keeps them small
    /// and fast. Timing results do not depend on it as long as the promise
    /// holds; simulators call it once per simulated cycle.
    #[inline]
    pub fn advance(&mut self, now: Cycle) {
        // Calendars pick the floor up lazily when they are next used.
        self.floor = self.floor.max(now);
        self.dram.floor = self.floor;
    }

    /// Add a cache whose misses go to `next` (None => DRAM). Returns its index.
    pub fn add_cache(&mut self, cfg: CacheConfig, next: Option<usize>) -> usize {
        self.caches.push(Cache::new(cfg, next));
        self.caches.len() - 1
    }

    /// Perform a timed access starting at cache `node`. Returns the cycle at
    /// which the requested data is available to the requester.
    pub fn access(&mut self, node: usize, addr: Addr, kind: AccessKind, pc: Addr, now: Cycle) -> Cycle {
        let addr = self.phys_addr(addr);
        self.access_inner(node, addr, kind, pc, now, false, false)
    }

    /// One access at one level. `is_prefetch` marks this level's own
    /// prefetches (they bypass port and demand statistics); `upper_prefetch`
    /// marks a request sent on behalf of an upper level's prefetcher, which
    /// uses a port but is not a demand access: it is counted separately, does
    /// not promote the line and does not train this level's prefetcher.
    #[allow(clippy::too_many_arguments)]
    fn access_inner(
        &mut self,
        node: usize,
        addr: Addr,
        kind: AccessKind,
        pc: Addr,
        now: Cycle,
        is_prefetch: bool,
        upper_prefetch: bool,
    ) -> Cycle {
        let write = kind == AccessKind::Write;
        let demand = !is_prefetch && !upper_prefetch;
        let floor = self.floor;
        let c = &mut self.caches[node];
        let line = c.line_addr(addr);
        let start = if is_prefetch { now } else { c.reserve_port(now, floor) };
        let hit_lat = c.cfg.hit_latency as u64;
        if upper_prefetch {
            c.stats.prefetch_requests += 1;
        }
        if demand {
            c.stats.accesses += 1;
            if write {
                c.stats.writes += 1;
            } else {
                c.stats.reads += 1;
            }
        }
        // In-flight miss to the same line: merge.
        if let Some(ready) = c.mshr.get(&line).and_then(|v| v.iter().find(|e| e.ready > start)).map(|e| e.ready) {
            let mut trigger = false;
            if demand {
                c.stats.misses += 1;
                c.stats.mshr_merges += 1;
                if let Some(i) = c.find(line) {
                    if c.lines[i].prefetched {
                        c.stats.useful_prefetches += 1;
                        c.stats.late_prefetches += 1;
                        c.lines[i].prefetched = false;
                        c.pf_used += 1;
                        trigger = true;
                    }
                    if write {
                        c.lines[i].dirty = true;
                    }
                }
            } else if upper_prefetch {
                c.upper_prefetch_hit(line);
            }
            let done = ready.max(start + hit_lat);
            if trigger {
                self.maybe_prefetch(node, addr, pc, now, true);
            }
            return done;
        }
        if let Some(i) = c.find(line) {
            let mut trigger = false;
            if upper_prefetch {
                c.upper_prefetch_hit(line);
            }
            if demand {
                c.stats.hits += 1;
                if c.lines[i].prefetched {
                    c.stats.useful_prefetches += 1;
                    c.lines[i].prefetched = false;
                    c.pf_used += 1;
                    trigger = true;
                }
                c.touch(i);
                if write {
                    c.lines[i].dirty = true;
                }
            }
            if demand {
                self.maybe_prefetch(node, addr, pc, now, trigger);
            }
            return start + hit_lat;
        }
        // ---------------- miss
        let next = c.next;
        let line_bytes = c.line_bytes();
        let line_base = line << c.line_shift;
        if is_prefetch {
            // A prefetch waits for an MSHR in the prefetch queue, and is
            // dropped only when that queue is full.
            if c.mshr_slot(start) > start && c.queued_prefetches(start) >= PREFETCH_QUEUE {
                c.stats.dropped_prefetches += 1;
                return start;
            }
            c.stats.prefetches += 1;
            c.pf_issued += 1;
            if c.pf_issued >= PF_WINDOW {
                c.throttle_update();
            }
        } else if demand {
            c.stats.misses += 1;
        } else {
            c.stats.prefetch_request_misses += 1;
        }
        if write && !is_prefetch && c.cfg.write_miss != WriteMiss::Fetch {
            // No fetch: either allocate dirty (write-validate) or forward.
            let done = start + hit_lat;
            if c.cfg.write_miss == WriteMiss::Validate {
                if let Some(v) = c.install(line, true, false) {
                    c.stats.writebacks += 1;
                    let vaddr = v << c.line_shift;
                    self.writeback_to(next, vaddr, line_bytes, done);
                }
            } else {
                self.writeback_to(next, line_base, line_bytes, done);
            }
            self.maybe_prefetch(node, addr, pc, now, false);
            return done;
        }
        let slot = c.mshr_slot(start);
        if demand {
            c.stats.mshr_stall_cycles += slot - start;
        }
        let req_time = slot + hit_lat;
        let ready = match next {
            Some(n) => {
                self.access_inner(n, line_base, AccessKind::Read, pc, req_time, false, is_prefetch || upper_prefetch)
            }
            None => self.dram.access(line_base, line_bytes, false, req_time),
        };
        let c = &mut self.caches[node];
        c.mshr_push(MshrEntry { line, alloc: slot, ready, prefetch: is_prefetch });
        if let Some(v) = c.install(line, write, is_prefetch) {
            c.stats.writebacks += 1;
            let vaddr = v << c.line_shift;
            self.writeback_to(next, vaddr, line_bytes, req_time);
        }
        if demand {
            self.maybe_prefetch(node, addr, pc, now, true);
        }
        ready
    }

    fn writeback_to(&mut self, next: Option<usize>, addr: Addr, bytes: u32, now: Cycle) {
        match next {
            Some(n) => self.writeback(n, addr, now),
            None => self.dram.write(addr, bytes, now),
        }
    }

    /// Write back a dirty line into `node` (posted; uses a port, off the
    /// critical path).
    fn writeback(&mut self, node: usize, addr: Addr, now: Cycle) {
        let c = &mut self.caches[node];
        let start = c.reserve_port(now, self.floor);
        c.stats.writes += 1;
        c.stats.accesses += 1;
        let line = c.line_addr(addr);
        if let Some(i) = c.find(line) {
            // A write-back hit marks the line dirty without promoting it: the
            // line has just left the upper level, which says nothing about
            // its reuse (as in ChampSim's replacement policies).
            c.stats.hits += 1;
            c.lines[i].dirty = true;
            return;
        }
        c.stats.misses += 1;
        c.stats.writeback_misses += 1;
        // Write-backs of whole lines never need a fetch.
        let next = c.next;
        let lb = c.line_bytes();
        if let Some(v) = c.install(line, true, false) {
            c.stats.writebacks += 1;
            let vaddr = v << c.line_shift;
            self.writeback_to(next, vaddr, lb, start);
        }
    }

    /// Train the prefetcher of `node` on a demand access and issue prefetches.
    /// `miss_or_tag` is true on a demand miss or a first hit to a prefetched line.
    fn maybe_prefetch(&mut self, node: usize, addr: Addr, pc: Addr, now: Cycle, miss_or_tag: bool) {
        let pf = self.caches[node].cfg.prefetcher;
        match pf {
            Prefetcher::None => {}
            Prefetcher::NextLine { degree } => {
                if !miss_or_tag || !self.caches[node].throttle_allows() {
                    return;
                }
                let c = &self.caches[node];
                let line = c.line_addr(addr);
                let lb = c.line_bytes() as u64;
                for d in 1..=degree as u64 {
                    let pa = (line + d) * lb;
                    if !self.caches[node].contains(pa) {
                        self.access_inner(node, pa, AccessKind::Read, pc, now, true, false);
                    }
                }
            }
            Prefetcher::Stride { degree, .. } => {
                let c = &mut self.caches[node];
                let n = c.stride_table.len();
                if n == 0 {
                    return;
                }
                let idx = ((pc >> 2) as usize) % n;
                let e = &mut c.stride_table[idx];
                let mut targets = [0u64; 8];
                let mut nt = 0;
                if e.0 == pc {
                    let stride = addr as i64 - e.1 as i64;
                    if stride != 0 && stride == e.2 {
                        e.3 = (e.3 + 1).min(3);
                    } else {
                        e.3 = e.3.saturating_sub(1);
                        e.2 = stride;
                    }
                    e.1 = addr;
                    if e.3 >= 2 {
                        for d in 1..=(degree.min(8) as i64) {
                            targets[nt] = (addr as i64 + e.2 * d) as u64;
                            nt += 1;
                        }
                    }
                } else {
                    *e = (pc, addr, 0, 0);
                }
                for &t in &targets[..nt] {
                    if !self.caches[node].contains(t) {
                        self.access_inner(node, t, AccessKind::Read, pc, now, true, false);
                    }
                }
            }
        }
    }

    pub fn reset_stats(&mut self) {
        for c in &mut self.caches {
            c.reset_stats();
        }
        self.dram.stats = DramStats::default();
    }

    /// Clear all timing state (MSHRs, ports, DRAM banks) but keep contents.
    /// Used after functional warm-up, which runs on its own clock.
    pub fn reset_timing(&mut self) {
        for c in &mut self.caches {
            c.mshr_clear();
            c.ports = Calendar::new(c.cfg.ports);
        }
        self.dram.reset_timing();
        self.floor = 0;
        self.dram.floor = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sys() -> (MemSystem, usize) {
        let mut m = MemSystem::new(DramConfig::default());
        let l2 = m.add_cache(
            CacheConfig { name: "l2".into(), size_kb: 256, assoc: 8, hit_latency: 12, mshrs: 16, ..Default::default() },
            None,
        );
        let l1 = m.add_cache(CacheConfig { name: "l1".into(), size_kb: 4, assoc: 2, ..Default::default() }, Some(l2));
        (m, l1)
    }

    #[test]
    fn hit_after_miss() {
        let (mut m, l1) = sys();
        let t1 = m.access(l1, 0x1000, AccessKind::Read, 0, 0);
        assert!(t1 > 50, "cold miss should go to DRAM: {t1}");
        let t2 = m.access(l1, 0x1008, AccessKind::Read, 0, t1);
        assert_eq!(t2, t1 + 4);
        assert_eq!(m.caches[l1].stats.hits, 1);
        assert_eq!(m.caches[l1].stats.misses, 1);
    }

    #[test]
    fn mshr_merge() {
        let (mut m, l1) = sys();
        let t1 = m.access(l1, 0x2000, AccessKind::Read, 0, 0);
        let t2 = m.access(l1, 0x2010, AccessKind::Read, 0, 1);
        assert_eq!(t1, t2);
        assert_eq!(m.caches[l1].stats.mshr_merges, 1);
    }

    #[test]
    fn full_mshrs_never_evict_inflight_misses() {
        let mut m = MemSystem::new(DramConfig::default());
        let l1 = m.add_cache(CacheConfig { mshrs: 1, ..Default::default() }, None);
        let ta = m.access(l1, 0x1000, AccessKind::Read, 0, 0);
        let tb = m.access(l1, 0x9000, AccessKind::Read, 0, 1);
        assert!(tb > ta, "second miss must wait for the only MSHR");
        // Re-accessing A while it is still in flight must merge, not hit.
        let ta2 = m.access(l1, 0x1000, AccessKind::Read, 0, 2);
        assert!(ta2 >= ta, "in-flight line returned at {ta2} before its data ({ta})");
    }

    #[test]
    fn capacity_eviction_lru() {
        let (mut m, l1) = sys();
        // 4KB, 2-way, 64B lines -> 32 sets. Three lines mapping to set 0.
        let stride = 32 * 64;
        let mut t = 0;
        for a in [0u64, stride, 2 * stride] {
            t = m.access(l1, a, AccessKind::Read, 0, t);
        }
        assert!(!m.caches[l1].contains(0));
        assert!(m.caches[l1].contains(stride));
        assert!(m.caches[l1].contains(2 * stride));
    }

    #[test]
    fn exact_non_power_of_two_sets() {
        let c = Cache::new(CacheConfig { size_kb: 3072, assoc: 16, ..Default::default() }, None);
        assert_eq!(c.num_sets(), 3072 * 1024 / 64 / 16);
    }

    #[test]
    fn late_prefetches_are_credited() {
        let mut m = MemSystem::new(DramConfig::default());
        let l1 = m.add_cache(
            CacheConfig { prefetcher: Prefetcher::NextLine { degree: 1 }, mshrs: 16, ..Default::default() },
            None,
        );
        // One access every 20 cycles: prefetches are late (DRAM latency is
        // longer) but still useful, and never exhaust the MSHRs.
        for i in 0..200u64 {
            m.access(l1, 0x10_0000 + i * 64, AccessKind::Read, 0, i * 20);
        }
        let s = &m.caches[l1].stats;
        assert!(s.useful_prefetches > 150, "useful {} of {} prefetches", s.useful_prefetches, s.prefetches);
    }

    #[test]
    fn upper_level_prefetches_are_not_l2_demand_accesses() {
        let mut m = MemSystem::new(DramConfig::default());
        let l2 = m.add_cache(CacheConfig { name: "l2".into(), size_kb: 256, mshrs: 32, ..Default::default() }, None);
        let l1 = m.add_cache(
            CacheConfig { prefetcher: Prefetcher::NextLine { degree: 2 }, mshrs: 16, ..Default::default() },
            Some(l2),
        );
        for i in 0..400u64 {
            m.access(l1, 0x10_0000 + i * 64, AccessKind::Read, 0, i * 40);
        }
        let (a, b) = (m.caches[l1].stats.clone(), m.caches[l2].stats.clone());
        assert!(a.prefetches > 300);
        // Demand traffic reaching L2 = L1 demand misses that allocated.
        assert_eq!(b.accesses, a.misses - a.mshr_merges);
        assert_eq!(b.prefetch_requests, a.prefetches);
        assert_eq!(b.hits + b.misses, b.accesses);
    }

    #[test]
    fn prefetches_wait_for_an_mshr_instead_of_being_dropped() {
        let mut m = MemSystem::new(DramConfig::default());
        let l1 = m.add_cache(
            CacheConfig { prefetcher: Prefetcher::NextLine { degree: 1 }, mshrs: 1, ..Default::default() },
            None,
        );
        // The demand miss holds the only MSHR; the prefetch of the next line
        // queues behind it instead of being dropped.
        let t0 = m.access(l1, 0x4000, AccessKind::Read, 0, 0);
        let s = &m.caches[l1].stats;
        assert_eq!((s.prefetches, s.dropped_prefetches), (1, 0));
        m.access(l1, 0x4040, AccessKind::Read, 0, 4 * t0);
        assert_eq!(m.caches[l1].stats.useful_prefetches, 1);
    }

    #[test]
    fn writeback_hits_do_not_promote_the_line() {
        let mut m = MemSystem::new(DramConfig::default());
        // One set of 16 ways, LRU.
        let l2 = m.add_cache(CacheConfig { size_kb: 1, assoc: 16, line_bytes: 64, ..Default::default() }, None);
        let ways = 16u64;
        let mut t = 0;
        for k in 0..ways {
            t = m.access(l2, k * 64, AccessKind::Read, 0, t);
        }
        // Line 0 is LRU; a write-back hit on it must not make it MRU.
        m.writeback(l2, 0, t);
        m.access(l2, ways * 64, AccessKind::Read, 0, t + 1);
        assert!(!m.caches[l2].contains(0), "written-back line was promoted to MRU");
        assert!(m.caches[l2].contains(64));
    }

    #[test]
    fn mshr_occupancy_starts_at_allocation() {
        let mut m = MemSystem::new(DramConfig::default());
        let l1 = m.add_cache(CacheConfig { mshrs: 1, ..Default::default() }, None);
        // A miss simulated first but issued at cycle 10000 must not hold the
        // only MSHR at cycle 0.
        let late = m.access(l1, 0x1000, AccessKind::Read, 0, 10_000);
        let early = m.access(l1, 0x9000, AccessKind::Read, 0, 0);
        assert!(early < 1000, "early miss waited for a later one: {early} (late {late})");
        assert_eq!(m.caches[l1].stats.mshr_stall_cycles, 0);
    }

    #[test]
    fn write_validate_avoids_fetch() {
        let mut m = MemSystem::new(DramConfig::default());
        let l2 = m.add_cache(CacheConfig { write_miss: WriteMiss::Validate, ..Default::default() }, None);
        for i in 0..64u64 {
            m.access(l2, i * 64, AccessKind::Write, 0, i);
        }
        assert_eq!(m.dram.stats.reads, 0);
    }

    /// A three-level hierarchy with prefetchers at L1 (stride) and L2/L3
    /// (next-line), as in the CPU presets.
    fn three_levels() -> (MemSystem, [usize; 3]) {
        let mut m = MemSystem::new(DramConfig::default());
        let pf = Prefetcher::NextLine { degree: 1 };
        let l3 = m.add_cache(
            CacheConfig { name: "l3".into(), size_kb: 512, assoc: 16, mshrs: 64, prefetcher: pf, ..Default::default() },
            None,
        );
        let l2 = m.add_cache(
            CacheConfig { name: "l2".into(), size_kb: 64, mshrs: 32, prefetcher: pf, ..Default::default() },
            Some(l3),
        );
        let l1 = m.add_cache(
            CacheConfig {
                name: "l1".into(),
                size_kb: 8,
                mshrs: 16,
                prefetcher: Prefetcher::Stride { degree: 2, table: 64 },
                ..Default::default()
            },
            Some(l2),
        );
        (m, [l1, l2, l3])
    }

    /// Demand misses, prefetches and write-backs all reach the next level
    /// and are counted there: what a level sends down equals what the level
    /// below receives, down to DRAM.
    #[test]
    fn every_request_is_counted_at_every_level() {
        let (mut m, [l1, l2, l3]) = three_levels();
        let mut x = 7u64;
        for i in 0..20_000u64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // Streams (prefetchable) mixed with random reads and writes.
            let (addr, kind) = match i % 4 {
                0 => (0x100_0000 + i * 16, AccessKind::Read),
                1 => ((x % (8 << 20)) & !7, AccessKind::Read),
                2 => (0x900_0000 + i * 8, AccessKind::Write),
                _ => ((x % (2 << 20)) & !7, AccessKind::Write),
            };
            m.access(l1, addr, kind, 0x400 + (i % 4) * 4, i * 20);
        }
        let s: Vec<CacheStats> = [l1, l2, l3].iter().map(|&c| m.caches[c].stats.clone()).collect();
        for (k, c) in s.iter().enumerate() {
            assert_eq!(c.hits + c.misses, c.accesses, "level {k}");
            assert_eq!(c.reads + c.writes, c.accesses, "level {k}");
        }
        for k in 0..2 {
            let (up, down) = (&s[k], &s[k + 1]);
            // Fetching demand misses, plus write-backs, are demand accesses below.
            let fetches = up.misses - up.mshr_merges - up.writeback_misses;
            assert_eq!(down.accesses, fetches + up.writebacks, "level {k} -> {}", k + 1);
            // Prefetches (own, or forwarded from above) arrive as prefetch requests.
            assert_eq!(down.prefetch_requests, up.prefetches + up.prefetch_request_misses, "level {k} -> {}", k + 1);
        }
        let (d, last) = (&m.dram.stats, &s[2]);
        assert_eq!(d.writes, last.writebacks);
        assert!(s[0].prefetches > 1000 && s[1].prefetches > 100 && s[2].prefetch_requests > 100, "{s:?}");
        // DRAM reads: L3 fetches for demand misses, prefetch requests and
        // its own prefetches.
        let fetches = last.misses - last.mshr_merges - last.writeback_misses;
        assert_eq!(d.reads, fetches + last.prefetch_request_misses + last.prefetches);
        assert_eq!(s[0].writeback_misses, 0);
    }

    #[test]
    fn secondary_misses_merge_into_the_primary() {
        let (mut m, l1) = sys();
        let t1 = m.access(l1, 0x7000, AccessKind::Read, 0, 0);
        // Later requests to the line while it is in flight get its data at
        // the same cycle (not earlier, not a second fetch).
        for (k, off) in [8u64, 16, 40].iter().enumerate() {
            assert_eq!(m.access(l1, 0x7000 + off, AccessKind::Read, 0, 1 + k as u64), t1);
        }
        let s = &m.caches[l1].stats;
        assert_eq!((s.misses, s.mshr_merges, s.hits), (4, 3, 0));
        assert_eq!(m.caches[m.caches[l1].next.unwrap()].stats.accesses, 1);
        // Once the data is there it is a hit.
        assert_eq!(m.access(l1, 0x7008, AccessKind::Read, 0, t1), t1 + 4);
        assert_eq!(m.caches[l1].stats.hits, 1);
    }

    #[test]
    fn dirty_evictions_write_back_once() {
        let (mut m, l1) = sys();
        let l2 = m.caches[l1].next.unwrap();
        // 4 KiB 2-way L1: three lines of one set, all written.
        let stride = 32 * 64;
        let mut t = 0;
        for a in [0u64, stride, 2 * stride] {
            t = m.access(l1, a, AccessKind::Write, 0, t);
        }
        assert_eq!(m.caches[l1].stats.writebacks, 1);
        // The L2 received the write-back as a write hit (the line came from it).
        let s2 = &m.caches[l2].stats;
        assert_eq!((s2.writes, s2.hits), (1, 1));
        // Clean evictions write nothing back.
        for a in [3 * stride, 4 * stride, 5 * stride] {
            t = m.access(l1, a + 8, AccessKind::Read, 0, t);
        }
        assert_eq!(m.caches[l1].stats.writebacks, 3);
        for a in [6 * stride, 7 * stride] {
            t = m.access(l1, a, AccessKind::Read, 0, t);
        }
        assert_eq!(m.caches[l1].stats.writebacks, 3, "clean lines were written back");
    }

    /// The hierarchy is non-inclusive non-exclusive: an L2 eviction leaves
    /// the line in L1.
    #[test]
    fn levels_are_non_inclusive() {
        let (mut m, l1) = sys();
        let l2 = m.caches[l1].next.unwrap();
        let t = m.access(l1, 0x40, AccessKind::Read, 0, 0);
        // Evict it from the 8-way L2 set (256 KiB / 64 B / 8 = 512 sets).
        let mut t2 = t;
        for k in 1..=8u64 {
            t2 = m.access(l2, 0x40 + k * 512 * 64, AccessKind::Read, 0, t2);
        }
        assert!(!m.caches[l2].contains(0x40));
        assert!(m.caches[l1].contains(0x40));
    }

    #[test]
    fn ports_serialize_accesses_of_one_cycle() {
        let mut m = MemSystem::new(DramConfig::default());
        let l1 = m.add_cache(CacheConfig { ports: 1, ..Default::default() }, None);
        let t0 = m.access(l1, 0x100, AccessKind::Read, 0, 0);
        let hits: Vec<u64> = (0..4).map(|_| m.access(l1, 0x100, AccessKind::Read, 0, t0)).collect();
        assert_eq!(hits, (0..4).map(|k| t0 + k + 4).collect::<Vec<_>>());
        assert_eq!(m.caches[l1].stats.port_stall_cycles, 1 + 2 + 3);
    }

    /// A constant-stride stream: after two training accesses every demand
    /// line has been prefetched (accuracy and coverage near 100%); with
    /// accesses too close for the DRAM latency, the prefetches are late.
    #[test]
    fn stride_prefetcher_accuracy_coverage_and_lateness() {
        for (gap, late) in [(400u64, false), (20, true)] {
            let mut m = MemSystem::new(DramConfig::default());
            let l1 = m.add_cache(
                CacheConfig {
                    mshrs: 32,
                    prefetcher: Prefetcher::Stride { degree: 4, table: 16 },
                    ..Default::default()
                },
                None,
            );
            let n = 500u64;
            for i in 0..n {
                m.access(l1, 0x20_0000 + i * 192, AccessKind::Read, 0x80, i * gap);
            }
            let s = &m.caches[l1].stats;
            let used = s.useful_prefetches as f64 / s.prefetches as f64;
            let covered = s.useful_prefetches as f64 / n as f64;
            assert!(used > 0.98 && covered > 0.98, "gap {gap}: accuracy {used:.3} coverage {covered:.3}");
            let late_frac = s.late_prefetches as f64 / s.useful_prefetches as f64;
            assert_eq!(late_frac > 0.5, late, "gap {gap}: late {late_frac:.2}");
        }
    }

    /// The next-line prefetcher is accurate on a sequential stream and is
    /// throttled on random accesses, where it would be useless.
    #[test]
    fn next_line_prefetcher_is_throttled_when_useless() {
        let run = |sequential: bool, throttle: bool| {
            let mut m = MemSystem::new(DramConfig::default());
            let l2 = m.add_cache(
                CacheConfig {
                    size_kb: 256,
                    mshrs: 32,
                    prefetcher: Prefetcher::NextLine { degree: 1 },
                    prefetch_throttle: throttle,
                    ..Default::default()
                },
                None,
            );
            let mut x = 1u64;
            for i in 0..20_000u64 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let a = if sequential { i * 64 } else { (x >> 20) & 0xfff_ffc0 };
                m.access(l2, a, AccessKind::Read, 0, i * 50);
            }
            m.caches[l2].stats.clone()
        };
        let seq = run(true, true);
        assert!(seq.prefetches > 9000 && seq.useful_prefetches * 100 > seq.prefetches * 99, "{seq:?}");
        let (wild, tamed) = (run(false, false), run(false, true));
        assert!(wild.prefetches > 15_000 && wild.useful_prefetches < 100);
        assert!(tamed.prefetches * 8 < wild.prefetches, "throttled {} vs {}", tamed.prefetches, wild.prefetches);
    }

    /// An upper level's prefetch that finds a line this level prefetched
    /// credits it as used (it is not a demand hit).
    #[test]
    fn upper_prefetch_hits_credit_lower_prefetches() {
        let (mut m, [l1, l2, _]) = three_levels();
        for i in 0..2000u64 {
            m.access(l1, 0x300_0000 + i * 64, AccessKind::Read, 0x44, i * 30);
        }
        let s2 = &m.caches[l2].stats;
        assert!(s2.upper_prefetch_hits > 0, "{s2:?}");
        assert!(s2.useful_prefetches + s2.upper_prefetch_hits <= s2.prefetches);
    }

    #[test]
    fn random_4k_frames_are_a_deterministic_bijection() {
        let mut m = MemSystem::new(DramConfig::default());
        m.set_phys_alloc(PhysAlloc::Random4k);
        let mut seen = std::collections::HashSet::new();
        for core in 0..4u64 {
            for page in 0..4096u64 {
                let a = (core << 48) + (page << 12) + 0x123;
                let p = m.phys_addr(a);
                assert_eq!(p & 0xfff, 0x123);
                assert!(seen.insert(p >> 12), "two pages share a frame");
                assert_eq!(p, m.phys_addr(a));
            }
        }
        // Copies of a page on different cores get different page colours
        // (the set-index bits above the page offset of a 4 MiB, 1024-colour
        // cache), unlike with the identity placement.
        let colour = |a: u64| (m.phys_addr(a) >> 12) & 1023;
        let same = (0..1024u64).filter(|&p| colour(p << 12) == colour((1 << 48) | (p << 12))).count();
        assert!(same < 16, "{same} of 1024 pages share a colour across cores");
    }
}
