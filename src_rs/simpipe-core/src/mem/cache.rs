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

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

use serde::{Deserialize, Serialize};

use super::calendar::Calendar;
pub use super::dram::{Dram, DramConfig, DramMapping, DramScheduler, DramStats, PagePolicy};
use super::guest::FastMap;
use crate::types::{Addr, Cycle};

pub use super::prefetch::Prefetcher;
use super::prefetch::{self, PrefetchPolicy, Throttle};
pub use super::replacement::Replacement;
use super::replacement::{self as policy, Geometry, LineAccess, ReplacementPolicy};

/// How a cache level relates to the levels above it (the caches whose
/// misses it serves).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Inclusion {
    /// Neither inclusive nor exclusive: lines are filled at every level on
    /// the way up and each level replaces its own lines independently.
    #[default]
    NonInclusive,
    /// Every line of the levels above is also here: replacing a line here
    /// invalidates it above (back-invalidation; a dirty copy above is
    /// written back with it).
    Inclusive,
    /// No line of the levels above is here: a miss above that hits here
    /// moves the line up, a miss above that misses here is filled above
    /// only, and lines replaced above (clean or dirty) are put here, so the
    /// levels hold distinct lines (a victim cache). The level's prefetcher
    /// trains on the misses from above and fills this level; its
    /// replacement policy learns from those misses and inserts the victims
    /// (PC-based policies see the PC that first brought each line in).
    Exclusive,
}

/// What a cache does on a write miss.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WriteMiss {
    /// Write-allocate: fetch the line, then write it (classic CPU caches).
    #[default]
    Fetch,
    /// Write-validate: allocate the line dirty without fetching it (GPU L2
    /// with byte masks, full-line streaming stores). The cache remembers
    /// which bytes of such a line were written: a read of a line that a
    /// partial store installed misses and fetches the line from the next
    /// level, after which the whole line is valid.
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
    /// Relation to the levels above (L2 and L3 only).
    pub inclusion: Inclusion,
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
            inclusion: Inclusion::NonInclusive,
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
    /// Lines of upper levels invalidated because this inclusive level
    /// replaced them.
    #[serde(default)]
    pub back_invalidations: u64,
    /// Clean lines replaced by an upper level and put here (exclusive
    /// levels; dirty ones arrive as write-backs and are counted in `writes`).
    #[serde(default)]
    pub victim_fills: u64,
    /// Most MSHR entries live at once.
    #[serde(default)]
    pub mshr_peak_live: u64,
    /// Misses whose MSHR made more than `mshrs` entries live at some cycle:
    /// requested early but simulated after misses booked ahead of them,
    /// they overlap those bookings (see the MSHR rule in the memory docs).
    #[serde(default)]
    pub mshr_overruns: u64,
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
    /// Low bits of the PC of the request that brought the line into the
    /// hierarchy (0: unknown), handed on with the line when it moves to an
    /// exclusive level so PC-based policies can learn there.
    pc: u32,
    dirty: bool,
    prefetched: bool,
}

const EMPTY_LINE: Line = Line { tag: INVALID, pc: 0, dirty: false, prefetched: false };

/// A valid line a fill replaced.
#[derive(Clone, Copy)]
struct Victim {
    line: u64,
    dirty: bool,
    /// The PC that brought it in ([`Line::pc`]).
    pc: Addr,
}

#[derive(Clone, Copy)]
struct MshrEntry {
    line: u64,
    /// Cycle the entry was allocated (the miss left for the next level).
    alloc: Cycle,
    /// Cycle the data arrives and the entry is freed.
    ready: Cycle,
    /// Allocated by this cache's prefetcher.
    prefetch: bool,
    /// Cache levels below this one the line's fetch missed (its depth
    /// below this level): a request merging into the entry missed them too,
    /// since its data comes from where the fetch found it.
    depth: u8,
}

/// The in-flight misses to one line, in allocation order: the first inline
/// (a line almost never has more than one), any later ones in `rest`.
#[derive(Clone)]
struct MshrLine {
    first: MshrEntry,
    rest: Vec<MshrEntry>,
}

impl MshrLine {
    #[inline]
    fn iter(&self) -> impl Iterator<Item = &MshrEntry> {
        std::iter::once(&self.first).chain(self.rest.iter())
    }
}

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
    /// Replacement policy (owns its per-line state).
    policy: Box<dyn ReplacementPolicy>,
    /// In-flight misses, indexed by line; each line's entries in allocation
    /// order. Entries live until their data arrives.
    mshr: FastMap<u64, MshrLine>,
    /// Number of entries held (including those of lines invalidated while
    /// in flight, which keep their MSHR but are no longer in `mshr`).
    mshr_n: usize,
    /// Every held entry as `(ready, alloc, line)`, soonest data first: frees
    /// the entries when their data arrives, and is what `mshr_slot` scans.
    mshr_by_ready: BinaryHeap<Reverse<(Cycle, Cycle, u64)>>,
    /// Scratch buffer of `note_mshr_overlap`.
    mshr_events: Vec<(Cycle, i32)>,
    /// The cycle the last wait for an MSHR ended at and the completion
    /// times of the entries live then (kept up to date as entries are
    /// added), from which the next wait that reaches it continues.
    mshr_frontier: Option<(Cycle, BinaryHeap<Reverse<Cycle>>)>,
    /// The held entries indexed by allocation and by data arrival, kept
    /// from `MSHR_INDEX_ON` held entries on until fewer than
    /// `MSHR_INDEX_OFF` remain (fewer are scanned).
    mshr_ix: Option<Box<MshrIndex>>,
    /// Disjoint intervals `start -> end` known to have every MSHR held at
    /// every cycle (learnt by the requests that waited through them), which
    /// later requests skip in one step.
    mshr_full: BTreeMap<Cycle, Cycle>,
    /// The cycle the last `mshr_slot` request asked for, and the entries
    /// live at the slot it got when it had to wait.
    mshr_asked: Cycle,
    mshr_live_at_slot: usize,
    /// Port reservations per cycle.
    ports: Calendar,
    /// Prefetcher (None: no prefetching), its accuracy feedback and a
    /// buffer for the addresses it proposes.
    prefetcher: Option<Box<dyn PrefetchPolicy>>,
    throttle: Throttle,
    pf_out: Vec<Addr>,
    pub stats: CacheStats,
    /// Index of the next level in the hierarchy (None => DRAM).
    pub next: Option<usize>,
    /// Slice of a sliced level (see `mem::xbar`): `(slices, interleave in
    /// lines)`; the set index skips the slice-select digits.
    slicing: Option<(u64, u64)>,
    /// Resident lines that only partly hold valid data (installed by a
    /// partial store under write-validate, without a fetch): the mask of
    /// their valid bytes, one bit per byte (per `line_bytes / 128` bytes
    /// for lines longer than 128 bytes). Empty in every other cache.
    partial: FastMap<u64, u128>,
}

/// Held MSHR entries from which a cache indexes them (see `MshrIndex`),
/// and below which it drops the index again.
const MSHR_INDEX_ON: usize = 256;
const MSHR_INDEX_OFF: usize = 64;

/// The entries allocated after some cycle, in allocation order, from the
/// index or from a sorted list.
enum Later<'a> {
    Index(std::iter::Peekable<std::collections::btree_map::Range<'a, (Cycle, Cycle, u64), u32>>),
    Sorted(usize),
}

impl Later<'_> {
    /// Hand `f(ready, count)` the entries allocated by `t`, and move past them.
    fn take_until(&mut self, t: Cycle, sorted: &[(Cycle, Cycle)], mut f: impl FnMut(Cycle, usize)) {
        match self {
            Later::Index(it) => {
                while let Some((&(a, r, _), &k)) = it.peek() {
                    if a > t {
                        break;
                    }
                    f(r, k as usize);
                    it.next();
                }
            }
            Later::Sorted(i) => {
                while let Some(&(a, r)) = sorted.get(*i) {
                    if a > t {
                        break;
                    }
                    f(r, 1);
                    *i += 1;
                }
            }
        }
    }
}

/// The held MSHR entries by allocation, `(alloc, ready, line)`, and by data
/// arrival, `(ready, alloc, line)`, with their multiplicity.
#[derive(Clone, Default)]
struct MshrIndex {
    by_alloc: BTreeMap<(Cycle, Cycle, u64), u32>,
    by_ready: BTreeMap<(Cycle, Cycle, u64), u32>,
}

impl MshrIndex {
    fn add(&mut self, a: Cycle, r: Cycle, line: u64) {
        *self.by_alloc.entry((a, r, line)).or_insert(0) += 1;
        *self.by_ready.entry((r, a, line)).or_insert(0) += 1;
    }

    fn remove(&mut self, a: Cycle, r: Cycle, line: u64) {
        for (map, key) in [(&mut self.by_alloc, (a, r, line)), (&mut self.by_ready, (r, a, line))] {
            match map.get_mut(&key) {
                Some(k) if *k > 1 => *k -= 1,
                _ => {
                    map.remove(&key);
                }
            }
        }
    }
}

impl Cache {
    pub fn new(cfg: CacheConfig, next: Option<usize>) -> Self {
        let line = cfg.line_bytes.max(4).next_power_of_two() as usize;
        let total = (cfg.size_kb.max(1) as usize) * 1024;
        let ways = cfg.assoc.max(1) as usize;
        // Exact set count (non-power-of-two sizes are indexed by modulo).
        let sets = (total / line / ways).max(1);
        let g = Geometry { sets, ways, line_bytes: line as u32 };
        let prefetcher = prefetch::build(&cfg.prefetcher, &g)
            .unwrap_or_else(|e| panic!("{}: {e} (validate the configuration first)", cfg.name));
        Cache {
            sets,
            ways,
            line_shift: line.trailing_zeros(),
            lines: vec![EMPTY_LINE; sets * ways],
            policy: policy::build(cfg.replacement.name(), &g),
            mshr: FastMap::default(),
            mshr_n: 0,
            mshr_by_ready: BinaryHeap::new(),
            mshr_events: Vec::new(),
            mshr_frontier: None,
            mshr_ix: None,
            mshr_full: BTreeMap::new(),
            mshr_asked: 0,
            mshr_live_at_slot: 0,
            ports: Calendar::new(cfg.ports),
            prefetcher,
            throttle: Throttle::new(cfg.prefetch_throttle),
            pf_out: Vec::new(),
            stats: CacheStats::default(),
            next,
            slicing: None,
            partial: FastMap::default(),
            cfg,
        }
    }

    /// Bits of a line's valid mask (one per byte up to 128-byte lines).
    #[inline]
    fn mask_bits(&self) -> u32 {
        1 << self.line_shift.min(7)
    }

    /// The valid mask of a fully valid line.
    #[inline]
    fn full_mask(&self) -> u128 {
        match self.mask_bits() {
            128 => u128::MAX,
            n => (1u128 << n) - 1,
        }
    }

    /// The part of line `line` that a store of the bytes `m` (bit `i`: byte
    /// `a + i`) writes, as a valid mask of the line: a bit is set when all
    /// of its bytes are written.
    fn store_mask(&self, line: u64, a: Addr, m: u128) -> u128 {
        let base = line << self.line_shift;
        let lb = 1u64 << self.line_shift;
        if lb <= 128 {
            let lm = if a >= base {
                let d = a - base;
                if d >= 128 {
                    0
                } else {
                    m << d
                }
            } else {
                let d = base - a;
                if d >= 128 {
                    0
                } else {
                    m >> d
                }
            };
            return lm & self.full_mask();
        }
        // Lines longer than 128 bytes: one bit per `lb / 128` bytes.
        let chunk = lb / 128;
        let mut out = 0u128;
        for c in 0..128u64 {
            let (lo, hi) = (base + c * chunk, base + (c + 1) * chunk);
            if lo >= a && hi <= a + 128 {
                let bits = (u128::MAX >> (128 - chunk)) << (lo - a);
                if m & bits == bits {
                    out |= 1 << c;
                }
            }
        }
        out
    }

    /// Record that a store wrote `lm` (a valid mask) of resident line
    /// `line`: a partly valid line becomes fully valid once every byte has
    /// been written. `fresh`: the line was installed by this store.
    fn note_store(&mut self, line: u64, lm: u128, fresh: bool) {
        let full = self.full_mask();
        if fresh {
            if lm != full {
                self.partial.insert(line, lm);
            }
        } else if let Some(v) = self.partial.get_mut(&line) {
            *v |= lm;
            if *v == full {
                self.partial.remove(&line);
            }
        }
    }

    /// Whether resident line `line` is only partly valid.
    #[inline]
    fn is_partial(&self, line: u64) -> bool {
        !self.partial.is_empty() && self.partial.contains_key(&line)
    }

    /// Index sets by `line / d`: for a slice of a cache interleaved over `d`
    /// slices by line address, so that the slice uses all of its sets.
    pub fn set_index_divisor(&mut self, d: u64) {
        self.set_slicing(d, 1);
    }

    /// Make this cache one of `slices` address-interleaved slices of a
    /// level, `interleave` lines per slice in turn (see `mem::xbar`).
    pub(crate) fn set_slicing(&mut self, slices: u64, interleave: u64) {
        self.slicing = (slices > 1).then_some((slices, interleave.max(1)));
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
        let line = match self.slicing {
            Some((n, il)) => line / (il * n) * il + line % il,
            None => line,
        };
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

    /// A demand hit on line `idx`: promote it.
    #[inline]
    fn touch(&mut self, idx: usize, pc: Addr) {
        let a = LineAccess { line: self.lines[idx].tag, pc, prefetch: false, writeback: false };
        self.policy.on_hit(idx / self.ways, idx % self.ways, &a);
    }

    /// Install a line, returning the line it replaced (address and dirty
    /// bit), if a valid one.
    fn install(&mut self, a: &LineAccess, dirty: bool) -> Option<Victim> {
        let set = self.set_of(a.line);
        let base = set * self.ways;
        let way = match (0..self.ways).find(|&w| self.lines[base + w].tag == INVALID) {
            Some(w) => w,
            None => {
                let w = self.policy.victim(set, a);
                self.policy.on_evict(set, w);
                w
            }
        };
        let old = self.lines[base + way];
        if old.tag != INVALID && !self.partial.is_empty() {
            self.partial.remove(&old.tag);
        }
        self.lines[base + way] = Line { tag: a.line, pc: a.pc as u32, dirty, prefetched: a.prefetch };
        self.policy.on_fill(set, way, a);
        (old.tag != INVALID).then_some(Victim { line: old.tag, dirty: old.dirty, pc: old.pc as Addr })
    }

    /// Remove `line` if present; returns whether it was there and dirty.
    fn invalidate(&mut self, line: u64) -> Option<bool> {
        let i = self.find(line)?;
        let dirty = self.lines[i].dirty;
        self.policy.on_evict(i / self.ways, i % self.ways);
        self.lines[i] = EMPTY_LINE;
        if !self.partial.is_empty() {
            self.partial.remove(&line);
        }
        Some(dirty)
    }

    /// Reserve a port at or after `now`; returns the cycle the access starts.
    #[inline]
    fn reserve_port(&mut self, now: Cycle, floor: Cycle) -> Cycle {
        self.ports.set_floor(floor);
        let start = self.ports.reserve_one(now);
        self.stats.port_stall_cycles += start - now;
        start
    }

    /// Cycle at which a miss requested at `now` allocates its MSHR: the
    /// earliest cycle >= `now` at which fewer than `mshrs` entries are live.
    /// Entries are never removed before their data arrives and occupy their
    /// MSHR only from their allocation on. Requests are not simulated in
    /// time order and are resolved at their allocation cycle: a miss
    /// requested early but simulated after misses booked ahead of it may
    /// take an MSHR that is free then and still be in flight when they
    /// allocate (counted in `mshr_overruns`).
    #[inline]
    fn mshr_slot(&mut self, now: Cycle) -> Cycle {
        self.mshr_expire(now);
        self.mshr_asked = now;
        let n = self.cfg.mshrs.max(1) as usize;
        if self.mshr_n < n {
            return now;
        }
        self.mshr_wait(now, n)
    }

    /// [`Cache::mshr_slot`] when at least `n` (the MSHRs) entries are held.
    /// From `t = now`, each step moves `t` to the completion that leaves
    /// `n - 1` of the entries live at `t` (those allocated by `t` count),
    /// until fewer than `n` are live. Only the `n - 1` latest completions
    /// can still be live after a step, so a step costs O(n) plus the entries
    /// it sees allocated; a stretch known to be fully held is crossed in one
    /// step.
    #[inline(never)]
    fn mshr_wait(&mut self, now: Cycle, n: usize) -> Cycle {
        if self.mshr_ix.is_none() && self.mshr_n >= MSHR_INDEX_ON {
            let mut ix = MshrIndex::default();
            for &Reverse((r, a, line)) in self.mshr_by_ready.iter() {
                ix.add(a, r, line);
            }
            self.mshr_ix = Some(Box::new(ix));
        }
        let ix = self.mshr_ix.as_deref();
        let heap = &self.mshr_by_ready;
        let full = &self.mshr_full;
        let skip = |t: Cycle| full.range(..=t).next_back().filter(|&(_, &e)| t < e).map(|(_, &e)| e);
        // The completion times of the entries live at `t`: from the index,
        // whichever part visits fewer (at `now` every held entry completes
        // later, so those allocated by then; past a fully held stretch,
        // those completing after it), or from a pass over the few entries.
        let start_at = |t: Cycle, jumped: bool, live: &mut BinaryHeap<Reverse<Cycle>>| {
            live.clear();
            match ix {
                Some(ix) if jumped => {
                    for (&(r, a, _), &k) in ix.by_ready.range((t + 1, 0, 0)..) {
                        if a <= t {
                            live.extend(std::iter::repeat_n(Reverse(r), k as usize));
                        }
                    }
                }
                Some(ix) => {
                    for (&(_, r, _), &k) in ix.by_alloc.range(..=(t, Cycle::MAX, u64::MAX)) {
                        if r > t {
                            live.extend(std::iter::repeat_n(Reverse(r), k as usize));
                        }
                    }
                }
                None => live.extend(
                    heap.iter().filter(|&&Reverse((r, a, _))| a <= t && r > t).map(|&Reverse((r, _, _))| Reverse(r)),
                ),
            }
        };
        // The entries allocated after `t`, by allocation.
        let mut ahead: Vec<(Cycle, Cycle)> = Vec::new();
        fn later_from<'a>(
            ix: Option<&'a MshrIndex>,
            heap: &BinaryHeap<Reverse<(Cycle, Cycle, u64)>>,
            t: Cycle,
            ahead: &mut Vec<(Cycle, Cycle)>,
        ) -> Later<'a> {
            match ix {
                Some(ix) => Later::Index(ix.by_alloc.range((t + 1, 0, 0)..).peekable()),
                None => {
                    ahead.clear();
                    ahead.extend(heap.iter().filter(|&&Reverse((_, a, _))| a > t).map(|&Reverse((r, a, _))| (a, r)));
                    ahead.sort_unstable();
                    Later::Sorted(0)
                }
            }
        }
        let (frontier, mut live) = match self.mshr_frontier.take() {
            Some((f, live)) => (Some(f), live),
            None => (None, BinaryHeap::new()),
        };
        let mut t = now;
        match skip(t) {
            // The usual case in a burst: the stretch ends where the last
            // wait did, whose live entries are at hand.
            Some(e) if frontier == Some(e) => t = e,
            Some(e) => {
                t = e;
                start_at(t, true, &mut live);
            }
            None if frontier == Some(now) => {}
            None => start_at(t, false, &mut live),
        }
        let mut later = later_from(ix, heap, t, &mut ahead);
        while live.len() >= n {
            // Wait until (live - n + 1) of the live misses have completed:
            // the (live - n)-th smallest completion among the live misses.
            for _ in 0..=live.len() - n {
                t = live.pop().expect("live entries").0;
            }
            while live.peek().is_some_and(|r| r.0 <= t) {
                live.pop();
            }
            if let Some(e) = skip(t) {
                t = e;
                start_at(t, true, &mut live);
                later = later_from(ix, heap, t, &mut ahead);
                continue;
            }
            // Live at the new `t`: the completions after it and the entries
            // allocated by then.
            later.take_until(t, &ahead, |r, k| {
                if r > t {
                    live.extend(std::iter::repeat_n(Reverse(r), k));
                }
            });
        }
        self.mshr_live_at_slot = live.len();
        self.mshr_frontier = Some((t, live));
        if t > now {
            // Every MSHR is held over [now, t): remember it.
            let (mut lo, mut hi) = (now, t);
            let touching: Vec<(Cycle, Cycle)> =
                self.mshr_full.range(..=hi).rev().take_while(|&(_, &e)| e >= lo).map(|(&s, &e)| (s, e)).collect();
            for (s, e) in touching {
                self.mshr_full.remove(&s);
                lo = lo.min(s);
                hi = hi.max(e);
            }
            self.mshr_full.insert(lo, hi);
        }
        t
    }

    /// Free the entries whose data arrived by `now`.
    #[inline]
    fn mshr_expire(&mut self, now: Cycle) {
        while let Some(&Reverse((r, _, line))) = self.mshr_by_ready.peek() {
            if r > now {
                break;
            }
            let Some(Reverse((_, a, _))) = self.mshr_by_ready.pop() else { break };
            self.mshr_n -= 1;
            if self.mshr_ix.is_some() || !self.mshr_full.is_empty() {
                self.untrack_mshr(a, r, line, now);
            }
            if self.mshr_frontier.as_ref().is_some_and(|&(t, _)| r > t) {
                // It was live at the frontier, which is behind `now`.
                self.mshr_frontier = None;
            }
            if let Some(l) = self.mshr.get_mut(&line) {
                l.rest.retain(|e| e.ready > now);
                if l.first.ready <= now {
                    if l.rest.is_empty() {
                        self.mshr.remove(&line);
                    } else {
                        l.first = l.rest.remove(0);
                    }
                }
            }
        }
    }

    /// Drop an entry freed at `now` from the index (and the index once fewer
    /// than half the MSHRs are held), and forget what the fully held
    /// stretches say about cycles before `now`.
    #[inline(never)]
    fn untrack_mshr(&mut self, a: Cycle, r: Cycle, line: u64, now: Cycle) {
        if self.mshr_n < MSHR_INDEX_OFF {
            self.mshr_ix = None;
        } else if let Some(ix) = self.mshr_ix.as_mut() {
            ix.remove(a, r, line);
        }
        while let Some((&s, &e)) = self.mshr_full.first_key_value() {
            if s >= now {
                break;
            }
            self.mshr_full.remove(&s);
            if e > now {
                self.mshr_full.insert(now, e);
                break;
            }
        }
    }

    fn mshr_push(&mut self, e: MshrEntry) {
        self.stats.mshr_busy_cycles += e.ready.saturating_sub(e.alloc);
        debug_assert!(e.ready >= e.alloc);
        let n = self.cfg.mshrs.max(1) as usize;
        if self.mshr_n >= n
            || self.mshr_n as u64 + 1 > self.stats.mshr_peak_live
            || self.mshr_ix.is_some()
            || self.mshr_frontier.is_some()
        {
            self.track_push(e.alloc, e.ready, e.line, n);
        }
        self.mshr_by_ready.push(Reverse((e.ready, e.alloc, e.line)));
        match self.mshr.get_mut(&e.line) {
            Some(l) => l.rest.push(e),
            None => {
                self.mshr.insert(e.line, MshrLine { first: e, rest: Vec::new() });
            }
        }
        self.mshr_n += 1;
    }

    /// The statistics, the index and the frontier of the waits, for an
    /// entry live over `[a, r)` about to be held.
    #[inline(never)]
    fn track_push(&mut self, a: Cycle, r: Cycle, line: u64, n: usize) {
        if self.mshr_n >= n || self.mshr_n as u64 + 1 > self.stats.mshr_peak_live {
            self.note_mshr_overlap(a, r, n);
        }
        if let Some(ix) = self.mshr_ix.as_mut() {
            ix.add(a, r, line);
        }
        if let Some((t, live)) = self.mshr_frontier.as_mut() {
            if a <= *t && r > *t {
                live.push(Reverse(r));
            }
        }
    }

    /// Before an entry live over `[a, r)` is added: raise the peak of live
    /// entries to what it makes, and count an overrun if it makes more than
    /// `n` (the MSHRs) live at some cycle.
    #[inline(never)]
    fn note_mshr_overlap(&mut self, a: Cycle, r: Cycle, n: usize) {
        // Without a booking that allocates while the new entry is live, the
        // live entries only decrease over [a, r): the most are at `a`,
        // fewer than `n` (the slot's rule).
        let starts_inside = match self.mshr_ix.as_deref() {
            Some(ix) => ix.by_alloc.range((a + 1, 0, 0)..(r, 0, 0)).next().is_some(),
            None => self.mshr_by_ready.iter().any(|&Reverse((_, ai, _))| ai > a && ai < r),
        };
        if !starts_inside {
            let at_slot = if a > self.mshr_asked {
                self.mshr_live_at_slot
            } else {
                // Every held entry completes after `a` (the request's cycle):
                // those allocated by then are live.
                let ahead: usize = match self.mshr_ix.as_deref() {
                    Some(ix) => ix.by_alloc.range((a + 1, 0, 0)..).map(|(_, &k)| k as usize).sum(),
                    None => self.mshr_by_ready.iter().filter(|&&Reverse((_, ai, _))| ai > a).count(),
                };
                self.mshr_n - ahead
            };
            debug_assert!(at_slot < n);
            self.stats.mshr_peak_live = self.stats.mshr_peak_live.max(at_slot as u64 + 1);
            return;
        }
        let mut ev = std::mem::take(&mut self.mshr_events);
        ev.clear();
        let mut add = |ai: Cycle, ri: Cycle| {
            if ai < r && ri > a {
                ev.push((ai.max(a), 1));
                ev.push((ri.min(r), -1));
            }
        };
        match self.mshr_ix.as_deref() {
            // A miss that waited: the entries completing after its slot (the
            // ones before were freed at earlier cycles); one that did not:
            // those allocated before its data arrives (every held entry
            // completes after `now`).
            Some(ix) if a > self.mshr_asked => {
                for (&(ri, ai, _), &k) in ix.by_ready.range((a + 1, 0, 0)..) {
                    for _ in 0..k {
                        add(ai, ri);
                    }
                }
            }
            Some(ix) => {
                for (&(ai, ri, _), &k) in ix.by_alloc.range(..(r, 0, 0)) {
                    for _ in 0..k {
                        add(ai, ri);
                    }
                }
            }
            None => {
                for &Reverse((ri, ai, _)) in self.mshr_by_ready.iter() {
                    add(ai, ri);
                }
            }
        }
        ev.sort_unstable(); // a release at a cycle sorts before an allocation there
        let (mut live, mut peak) = (0i64, 0i64);
        for &(_, d) in &ev {
            live += d as i64;
            peak = peak.max(live);
        }
        self.mshr_events = ev;
        self.stats.mshr_peak_live = self.stats.mshr_peak_live.max(peak as u64 + 1);
        if peak as usize >= n {
            self.stats.mshr_overruns += 1;
        }
    }

    fn mshr_clear(&mut self) {
        self.mshr.clear();
        self.mshr_n = 0;
        self.mshr_by_ready.clear();
        self.mshr_ix = None;
        self.mshr_full.clear();
        self.mshr_frontier = None;
    }

    /// An upper level's prefetch found a line this level prefetched.
    fn upper_prefetch_hit(&mut self, line: u64) {
        if let Some(i) = self.find(line) {
            if self.lines[i].prefetched {
                self.lines[i].prefetched = false;
                self.stats.upper_prefetch_hits += 1;
                self.throttle.used();
            }
        }
    }

    /// Prefetches allocated for a future cycle (waiting in the prefetch queue).
    #[inline]
    fn queued_prefetches(&self, now: Cycle) -> usize {
        self.mshr.values().flat_map(MshrLine::iter).filter(|e| e.prefetch && e.alloc > now).count()
    }

    /// Probe without changing state (for inspection).
    pub fn contains(&self, a: Addr) -> bool {
        self.find(self.line_addr(a)).is_some()
    }

    /// Whether the line holding `a` is dirty (`None`: not present).
    pub fn is_dirty(&self, a: Addr) -> Option<bool> {
        self.find(self.line_addr(a)).map(|i| self.lines[i].dirty)
    }

    /// Drop the line holding `a` (a coherence invalidation). Returns whether
    /// it was dirty (`None`: not present). A miss on the line still in
    /// flight keeps its MSHR until its data arrives, but later accesses no
    /// longer merge into it: they miss and request the line again.
    pub fn invalidate_addr(&mut self, a: Addr) -> Option<bool> {
        let line = self.line_addr(a);
        self.mshr.remove(&line);
        self.invalidate(line)
    }

    /// Mark the line holding `a` clean (its data was written back).
    pub fn clean(&mut self, a: Addr) {
        if let Some(i) = self.find(self.line_addr(a)) {
            self.lines[i].dirty = false;
        }
    }

    pub fn reset_stats(&mut self) {
        self.stats = CacheStats::default();
    }

    pub fn flush(&mut self) {
        self.drop_all_lines();
        self.mshr_clear();
    }

    /// Empty every line, telling the replacement policy about each valid
    /// one that leaves (policies that learn from evictions, such as SHiP,
    /// train on them as on any other eviction).
    fn drop_all_lines(&mut self) {
        for (i, l) in self.lines.iter().enumerate() {
            if l.tag != INVALID {
                self.policy.on_evict(i / self.ways, i % self.ways);
            }
        }
        self.lines.fill(EMPTY_LINE);
        self.partial.clear();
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
    pub(super) floor: Cycle,
    phys: PhysAlloc,
    /// Coherence, L3 slices and interconnect of a multi-core system (see
    /// [`super::coherence`]); `None`: a plain tree of caches.
    pub uncore: Option<Box<super::coherence::Uncore>>,
    /// Crossbar in front of a sliced level, if any (see [`MemSystem::set_crossbar`]).
    pub xbar: Option<Box<super::xbar::Crossbar>>,
    /// Demand misses of every cache level together: the difference across
    /// one access is how many levels it missed, whichever slice or path
    /// served it. A demand access that merges into an in-flight miss counts
    /// the levels below that the miss's own fetch missed as well.
    pub demand_misses: u64,
    /// The same count for prefetch requests sent down by upper levels (the
    /// depth of a prefetch's fetch, recorded in its MSHR).
    prefetch_misses: u64,
    /// The caches whose misses each cache serves (its upper levels).
    pub(super) uppers: Vec<Vec<usize>>,
    /// Set when an exclusive level hands a dirty line up to the requester
    /// (read by the requester right after the request returns).
    moved_dirty: bool,
    /// The slices of a sliced L3 (interleaved by line address; see
    /// [`super::coherence`]): a slice's prefetches go to their home slice.
    pub(super) l3_slices: Vec<usize>,
    /// The on-chip interconnect between the cores, the L3 slices and
    /// (optionally) the memory controllers (see [`super::noc`]).
    pub(super) noc: Option<Box<super::noc::Noc>>,
    /// The bytes the store being simulated writes, `(first byte, mask)`
    /// (see [`MemSystem::store_from`]); `None`: a whole line.
    pub(super) store_bytes: Option<(Addr, u128)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessKind {
    Read,
    Write,
    Fetch,
}

impl MemSystem {
    pub fn new(dram: DramConfig) -> Self {
        MemSystem {
            caches: Vec::new(),
            dram: Dram::new(dram),
            floor: 0,
            phys: PhysAlloc::Identity,
            uppers: Vec::new(),
            moved_dirty: false,
            l3_slices: Vec::new(),
            uncore: None,
            xbar: None,
            demand_misses: 0,
            prefetch_misses: 0,
            noc: None,
            store_bytes: None,
        }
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

    /// The cycle no request arrives before (see [`MemSystem::advance`]).
    pub(crate) fn floor(&self) -> Cycle {
        self.floor
    }

    /// Add a cache whose misses go to `next` (None => DRAM). Returns its index.
    pub fn add_cache(&mut self, cfg: CacheConfig, next: Option<usize>) -> usize {
        self.caches.push(Cache::new(cfg, next));
        self.uppers.push(Vec::new());
        let n = self.caches.len() - 1;
        if let Some(up) = next.and_then(|x| self.uppers.get_mut(x)) {
            up.push(n);
        }
        n
    }

    /// Perform a timed access starting at cache `node`. Returns the cycle at
    /// which the requested data is available to the requester.
    pub fn access(&mut self, node: usize, addr: Addr, kind: AccessKind, pc: Addr, now: Cycle) -> Cycle {
        let addr = self.phys_addr(addr);
        let t = if self.uncore.is_some() {
            self.access_coherent(node, addr, kind, pc, now, false)
        } else {
            self.access_inner(node, addr, kind, pc, now, false, false)
        };
        self.moved_dirty = false;
        t
    }

    /// A read that also obtains ownership of the line (the read of an
    /// atomic read-modify-write). Without coherence it is a plain read.
    pub fn access_exclusive(&mut self, node: usize, addr: Addr, pc: Addr, now: Cycle) -> Cycle {
        let addr = self.phys_addr(addr);
        let t = if self.uncore.is_some() {
            self.access_coherent(node, addr, AccessKind::Read, pc, now, true)
        } else {
            self.access_inner(node, addr, AccessKind::Read, pc, now, false, false)
        };
        self.moved_dirty = false;
        t
    }

    /// One access at one level. `is_prefetch` marks this level's own
    /// prefetches (they bypass port and demand statistics); `upper_prefetch`
    /// marks a request sent on behalf of an upper level's prefetcher, which
    /// uses a port but is not a demand access: it is counted separately, does
    /// not promote the line and does not train this level's prefetcher.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn access_inner(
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
        // The bytes a partial store writes (only the first level it reaches).
        let cover = if write { self.store_bytes.take() } else { None };
        // An exclusive level serving an upper level: the line moves up.
        let moves_up =
            !is_prefetch && self.caches[node].cfg.inclusion == Inclusion::Exclusive && !self.uppers[node].is_empty();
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
        if let Some((ready, below)) =
            c.mshr.get(&line).and_then(|v| v.iter().find(|e| e.ready > start)).map(|e| (e.ready, e.depth as u64))
        {
            let mut trigger = false;
            if demand {
                c.stats.misses += 1;
                c.stats.mshr_merges += 1;
                self.demand_misses += 1 + below;
                if let Some(i) = c.find(line) {
                    if c.lines[i].prefetched {
                        c.stats.useful_prefetches += 1;
                        c.stats.late_prefetches += 1;
                        c.lines[i].prefetched = false;
                        c.throttle.used();
                        trigger = true;
                    }
                    if write {
                        c.lines[i].dirty = true;
                    }
                }
            } else if upper_prefetch {
                c.upper_prefetch_hit(line);
                self.prefetch_misses += 1 + below;
            }
            // The line moves up; its dirty bit travels with the reply (kept
            // apart from this level's own prefetches, which use the same
            // channel).
            let handed = moves_up && self.caches[node].invalidate(line).unwrap_or(false);
            let done = ready.max(start + hit_lat);
            if trigger {
                self.maybe_prefetch(node, addr, pc, now, true);
            }
            self.moved_dirty = handed;
            return done;
        }
        // A read of a line that a partial store installed without a fetch
        // misses: the line is fetched from the next level and stays (dirty).
        let refill = !write && c.is_partial(line);
        if let Some(i) = c.find(line).filter(|_| !refill) {
            let mut trigger = false;
            if write {
                let lm = match cover {
                    Some((a, m)) => c.store_mask(line, a, m),
                    None => c.full_mask(),
                };
                c.note_store(line, lm, false);
            }
            if upper_prefetch {
                c.upper_prefetch_hit(line);
            }
            if demand {
                c.stats.hits += 1;
                if c.lines[i].prefetched {
                    c.stats.useful_prefetches += 1;
                    c.lines[i].prefetched = false;
                    c.throttle.used();
                    trigger = true;
                }
                c.touch(i, pc);
                if write {
                    c.lines[i].dirty = true;
                }
            }
            let handed = moves_up && self.caches[node].invalidate(line).unwrap_or(false);
            if demand {
                self.maybe_prefetch(node, addr, pc, now, trigger);
            }
            self.moved_dirty = handed;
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
            c.throttle.issued();
        } else if demand {
            c.stats.misses += 1;
            self.demand_misses += 1;
        } else {
            c.stats.prefetch_request_misses += 1;
            self.prefetch_misses += 1;
        }
        let fill = LineAccess { line, pc, prefetch: is_prefetch, writeback: false };
        if refill {
            // The line stays where it is: a demand access promotes it.
            if demand {
                let i = c.find(line).expect("a partly valid line is resident");
                c.touch(i, pc);
            }
        } else if demand {
            let set = c.set_of(line);
            c.policy.on_miss(set, &fill);
        }
        if write && !is_prefetch && c.cfg.write_miss != WriteMiss::Fetch {
            // No fetch: either allocate dirty (write-validate) or forward.
            let done = start + hit_lat;
            if c.cfg.write_miss == WriteMiss::Validate {
                let lm = match cover {
                    Some((a, m)) => c.store_mask(line, a, m),
                    None => c.full_mask(),
                };
                let v = c.install(&fill, true);
                c.note_store(line, lm, true);
                if let Some(v) = v {
                    self.evicted(node, v, done);
                }
            } else {
                self.writeback_to(node, next, line_base, line_bytes, done);
            }
            self.maybe_prefetch(node, addr, pc, now, false);
            return done;
        }
        let slot = c.mshr_slot(start);
        if demand {
            c.stats.mshr_stall_cycles += slot - start;
        }
        let req_time = slot + hit_lat;
        let before = if demand { self.demand_misses } else { self.prefetch_misses };
        let ready = self.fetch_line(node, next, line_base, line_bytes, pc, req_time, is_prefetch || upper_prefetch);
        let after = if demand { self.demand_misses } else { self.prefetch_misses };
        let depth = after.wrapping_sub(before).min(u8::MAX as u64) as u8;
        // A dirty line handed up by an exclusive level below.
        let dirty_below = std::mem::take(&mut self.moved_dirty);
        let c = &mut self.caches[node];
        c.mshr_push(MshrEntry { line, alloc: slot, ready, prefetch: is_prefetch, depth });
        if let Some(pf) = c.prefetcher.as_mut() {
            pf.on_fill(line, ready, is_prefetch);
        }
        if moves_up {
            // Filled above only; the dirty data travels on to the requester.
            // The miss still trains this level's prefetcher, whose
            // prefetches fill this level, where the next upper miss finds
            // them and takes them up.
            if demand {
                self.maybe_prefetch(node, addr, pc, now, true);
            }
            let here = refill && self.caches[node].invalidate(line).unwrap_or(false);
            self.moved_dirty = dirty_below || here;
            return ready;
        }
        if refill {
            // The fill completes the line, which keeps its dirty bit.
            c.partial.remove(&line);
            if dirty_below {
                if let Some(i) = c.find(line) {
                    c.lines[i].dirty = true;
                }
            }
        } else if let Some(v) = c.install(&fill, write || dirty_below) {
            self.evicted(node, v, req_time);
        }
        if demand {
            self.maybe_prefetch(node, addr, pc, now, true);
        }
        ready
    }

    /// Cache `node` replaced line `victim` (`dirty` if modified) at `now`:
    /// an inclusive cache invalidates its copies above, then the line goes
    /// down: to an exclusive next level always, else only when dirty.
    fn evicted(&mut self, node: usize, v: Victim, now: Cycle) {
        let mut dirty = v.dirty;
        let c = &self.caches[node];
        let (next, shift, lb) = (c.next, c.line_shift, c.line_bytes());
        let addr = v.line << shift;
        if c.cfg.inclusion == Inclusion::Inclusive {
            dirty |= self.back_invalidate(node, addr, lb);
        }
        if dirty {
            self.caches[node].stats.writebacks += 1;
            self.writeback_to(node, next, addr, lb, now);
        } else if let Some(n) = next.filter(|&n| self.caches[n].cfg.inclusion == Inclusion::Exclusive) {
            if self.uncore.is_none() || !self.victim_fill_shared(node, n, addr, v.pc, now) {
                self.victim_fill(n, addr, v.pc, now);
            }
        }
    }

    /// Invalidate the bytes `[addr, addr + bytes)` in every cache above
    /// `node`, counting each line removed; returns whether one was dirty.
    fn back_invalidate(&mut self, node: usize, addr: Addr, bytes: u32) -> bool {
        let (mut dirty, mut removed) = (false, 0);
        let mut stack = self.uppers[node].clone();
        while let Some(u) = stack.pop() {
            stack.extend_from_slice(&self.uppers[u]);
            let c = &mut self.caches[u];
            let step = c.line_bytes() as u64;
            let mut a = addr & !(step - 1);
            while a < addr + bytes as u64 {
                if let Some(d) = c.invalidate(c.line_addr(a)) {
                    dirty |= d;
                    removed += 1;
                }
                a += step;
            }
        }
        self.caches[node].stats.back_invalidations += removed;
        dirty
    }

    /// A clean line replaced by an upper level is put into the exclusive
    /// cache `node` (uses a port, off the critical path). `pc` is the PC
    /// that first brought the line in (0 if unknown).
    pub(super) fn victim_fill(&mut self, node: usize, addr: Addr, pc: Addr, now: Cycle) {
        let c = &mut self.caches[node];
        let start = c.reserve_port(now, self.floor);
        let line = c.line_addr(addr);
        if c.find(line).is_some() {
            return;
        }
        c.stats.victim_fills += 1;
        if let Some(v) = c.install(&LineAccess { line, pc, prefetch: false, writeback: true }, false) {
            self.evicted(node, v, start);
        }
    }

    /// Write a dirty line evicted from `from` back to `next` (None: DRAM).
    fn writeback_to(&mut self, from: usize, next: Option<usize>, addr: Addr, bytes: u32, now: Cycle) {
        if self.uncore.is_some() && self.writeback_shared(from, next, addr, bytes, now) {
            return;
        }
        match next {
            Some(n) => self.writeback_via(from, n, addr, bytes, now),
            None => self.dram_write(from, addr, bytes, now),
        }
    }

    /// Write back a dirty line into `node` (posted; uses a port, off the
    /// critical path).
    pub(super) fn writeback(&mut self, node: usize, addr: Addr, now: Cycle) {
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
            if !c.partial.is_empty() {
                c.partial.remove(&line);
            }
            return;
        }
        c.stats.misses += 1;
        c.stats.writeback_misses += 1;
        // Write-backs of whole lines never need a fetch.
        if let Some(v) = c.install(&LineAccess { line, pc: 0, prefetch: false, writeback: true }, true) {
            self.evicted(node, v, start);
        }
    }

    /// Train the prefetcher of `node` on a demand access and issue prefetches.
    /// `miss_or_tag` is true on a demand miss or a first hit to a prefetched line.
    fn maybe_prefetch(&mut self, node: usize, addr: Addr, pc: Addr, now: Cycle, miss_or_tag: bool) {
        let c = &mut self.caches[node];
        let Some(pf) = c.prefetcher.as_mut() else {
            return;
        };
        let mut out = std::mem::take(&mut c.pf_out);
        out.clear();
        let a =
            prefetch::Access { addr, line: addr >> c.line_shift, pc, now, miss_or_tag, line_bytes: 1 << c.line_shift };
        pf.on_access(&a, &mut c.throttle, &mut out);
        let shift = c.line_shift;
        // With random 4 KiB frames the neighbouring physical frames belong
        // to unrelated pages: prefetches stay in the page of the access, as
        // a physically addressed prefetcher's do.
        let page = (self.phys == PhysAlloc::Random4k).then_some(addr >> 12);
        for &t in &out {
            if page.is_some_and(|p| t >> 12 != p) {
                continue;
            }
            // A slice of a sliced L3 prefetches into the line's home slice.
            let home = match self.l3_slices.len() {
                n if n > 1 && self.l3_slices.contains(&node) => self.l3_slices[((t >> shift) % n as u64) as usize],
                _ => node,
            };
            if !self.caches[home].contains(t) {
                self.access_inner(home, t, AccessKind::Read, pc, now, true, false);
            }
        }
        self.caches[node].pf_out = out;
    }

    /// Write every dirty line of cache `node` back to its next level (or to
    /// DRAM) at `now`. The lines stay valid and become clean. Returns the
    /// number of lines written back.
    pub fn write_back_dirty(&mut self, node: usize, now: Cycle) -> u64 {
        let c = &mut self.caches[node];
        let (next, lb, shift) = (c.next, c.line_bytes(), c.line_shift);
        let mut addrs: Vec<Addr> = Vec::new();
        for l in c.lines.iter_mut().filter(|l| l.tag != INVALID && l.dirty) {
            l.dirty = false;
            addrs.push(l.tag << shift);
        }
        c.stats.writebacks += addrs.len() as u64;
        // Address order: the DRAM sees the lines of a row together.
        addrs.sort_unstable();
        for &a in &addrs {
            self.writeback_to(node, next, a, lb, now);
        }
        addrs.len() as u64
    }

    /// Mark the line of cache `node` holding `addr` dirty, if it is
    /// present (the write half of a read-modify-write performed in that
    /// cache, such as a GPU atomic at the L2). Returns whether it was.
    pub fn mark_dirty(&mut self, node: usize, addr: Addr) -> bool {
        let addr = self.phys_addr(addr);
        let c = &mut self.caches[node];
        match c.find(c.line_addr(addr)) {
            Some(i) => {
                c.lines[i].dirty = true;
                true
            }
            None => false,
        }
    }

    /// Invalidate every line of cache `node` (its contents only: misses in
    /// flight keep their MSHRs). Dirty lines are dropped, so this is meant
    /// for write-through caches.
    pub fn invalidate_all(&mut self, node: usize) {
        self.caches[node].drop_all_lines();
    }

    pub fn reset_stats(&mut self) {
        for c in &mut self.caches {
            c.reset_stats();
        }
        self.dram.stats = DramStats::default();
        if let Some(u) = self.uncore.as_mut() {
            u.reset_stats();
        }
        if let Some(x) = &mut self.xbar {
            x.reset_stats();
        }
        if let Some(n) = self.noc.as_mut() {
            n.reset_stats();
        }
    }

    /// Clear all timing state (MSHRs, ports, DRAM banks) but keep contents.
    /// Used after functional warm-up, which runs on its own clock.
    pub fn reset_timing(&mut self) {
        for c in &mut self.caches {
            c.mshr_clear();
            c.ports = Calendar::new(c.cfg.ports);
        }
        self.dram.reset_timing();
        if let Some(x) = &mut self.xbar {
            x.reset_timing();
        }
        self.floor = 0;
        self.dram.floor = 0;
        if let Some(u) = self.uncore.as_mut() {
            u.reset_timing();
        }
        if let Some(n) = self.noc.as_mut() {
            n.reset_timing();
        }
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

    /// A demand access merging into an in-flight miss is served from where
    /// that miss's fetch found the line: it missed the levels below too.
    #[test]
    fn mshr_merges_count_the_depth_of_the_fetch() {
        // Demand into a demand miss: L1 merge + L2 miss = 2 levels.
        let (mut m, l1) = sys();
        m.access(l1, 0x2000, AccessKind::Read, 0, 0);
        let before = m.demand_misses;
        m.access(l1, 0x2010, AccessKind::Read, 0, 1);
        assert_eq!(m.demand_misses - before, 2);
        // Demand into a late L1 prefetch that went to memory.
        let mut m = MemSystem::new(DramConfig::default());
        let l2 = m.add_cache(
            CacheConfig { name: "l2".into(), size_kb: 256, hit_latency: 12, mshrs: 16, ..Default::default() },
            None,
        );
        let l1 = m.add_cache(
            CacheConfig { name: "l1".into(), prefetcher: Prefetcher::NextLine { degree: 1 }, ..Default::default() },
            Some(l2),
        );
        m.access(l1, 0x4000, AccessKind::Read, 0, 0);
        assert_eq!(m.caches[l1].stats.prefetches, 1);
        let before = m.demand_misses;
        m.access(l1, 0x4040, AccessKind::Read, 0, 2);
        assert_eq!(m.caches[l1].stats.late_prefetches, 1);
        assert_eq!(m.demand_misses - before, 2, "the prefetch missed the L2: memory");
        // Once its data has arrived it is an L1 hit.
        let before = m.demand_misses;
        m.access(l1, 0x4048, AccessKind::Read, 0, 10_000);
        assert_eq!(m.demand_misses - before, 0);
        // A late prefetch that hit the L2 is an L2 hit for the demand.
        m.access(l2, 0x8040, AccessKind::Read, 0, 10_000);
        m.access(l1, 0x8000, AccessKind::Read, 0, 20_000);
        let before = m.demand_misses;
        m.access(l1, 0x8040, AccessKind::Read, 0, 20_002);
        assert_eq!(m.demand_misses - before, 1);
    }

    /// The held entries' most live at once over `[a, r)` (all of time by
    /// default), by a sweep.
    fn live_peak(c: &Cache, a: Cycle, r: Cycle) -> usize {
        let mut ev: Vec<(Cycle, i32)> = Vec::new();
        for &Reverse((ri, ai, _)) in c.mshr_by_ready.iter() {
            if ai < r && ri > a {
                ev.extend([(ai.max(a), 1), (ri.min(r), -1)]);
            }
        }
        ev.sort_unstable(); // a release at a cycle sorts before an allocation there
        let mut live = 0;
        ev.iter()
            .map(|&(_, d)| {
                live += d;
                live
            })
            .max()
            .unwrap_or(0) as usize
    }

    /// The MSHR rule by definition: from `now`, step to the completion that
    /// leaves `n - 1` of the live entries, until fewer than `n` are live.
    fn slot_by_scan(c: &Cache, now: Cycle) -> Cycle {
        let n = c.cfg.mshrs.max(1) as usize;
        let mut t = now;
        loop {
            let mut live: Vec<Cycle> = c
                .mshr_by_ready
                .iter()
                .filter(|&&Reverse((r, a, _))| a <= t && r > t)
                .map(|&Reverse((r, _, _))| r)
                .collect();
            if live.len() < n {
                return t;
            }
            let k = live.len() - n;
            t = *live.select_nth_unstable(k).1;
        }
    }

    /// Random misses: bursts and quiet stretches, a share requested ahead
    /// of the others (`ahead`) or behind them, as the timing models make
    /// them. Checks each slot against the definition, the statistics
    /// against a sweep, and returns them.
    fn mshr_run(mshrs: u32, n_req: u64, ahead: bool) -> (Cache, u64, bool) {
        let mut c = Cache::new(CacheConfig { mshrs, ..Default::default() }, None);
        let mut seed = 12345u64 + mshrs as u64;
        let mut rnd = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let (mut now, mut waits, mut overruns, mut peak, mut indexed) = (1000, 0, 0, 0, false);
        for i in 0..n_req {
            now += if (i / 500) % 2 == 0 { rnd(2) } else { rnd(80) };
            let at = match rnd(8) {
                0 | 1 if ahead => now + rnd(400),
                2 if ahead => now.saturating_sub(rnd(30)),
                _ => now,
            };
            c.mshr_expire(at);
            let want = slot_by_scan(&c, at);
            let slot = c.mshr_slot(at);
            assert_eq!(slot, want, "{mshrs} MSHRs, request {i} at {at}");
            waits += (slot > at) as u64;
            let ready = slot + 20 + rnd(400);
            let before = live_peak(&c, slot, ready);
            overruns += (before >= mshrs as usize) as u64;
            peak = peak.max(before + 1);
            c.mshr_push(MshrEntry { line: rnd(64), alloc: slot, ready, prefetch: false, depth: 1 });
            indexed |= c.mshr_ix.is_some();
            assert_eq!(c.stats.mshr_overruns, overruns, "{mshrs} MSHRs, request {i}");
            assert_eq!(c.stats.mshr_peak_live, peak as u64, "{mshrs} MSHRs, request {i}");
        }
        (c, waits, indexed)
    }

    #[test]
    fn time_ordered_misses_never_hold_more_than_the_mshrs() {
        for mshrs in [1, 2, 8, 64, 300] {
            let (mut c, waits, indexed) = mshr_run(mshrs, 3000, false);
            assert!(indexed || mshrs < 256, "{mshrs} MSHRs: indexed while many are held");
            assert!(waits > 100, "{mshrs} MSHRs: the bursts filled them ({waits} waits)");
            assert_eq!(c.stats.mshr_overruns, 0);
            assert_eq!(c.stats.mshr_peak_live, mshrs as u64);
            c.mshr_expire(u64::MAX);
            assert!(c.mshr_ix.is_none() && c.mshr_full.is_empty() && c.mshr_n == 0, "{mshrs} MSHRs: tracking stops");
        }
    }

    #[test]
    fn misses_out_of_time_order_follow_the_rule_and_count_overruns() {
        for mshrs in [1, 2, 8, 64] {
            let (c, waits, _) = mshr_run(mshrs, 3000, true);
            assert!(
                waits > 0 && c.stats.mshr_overruns > 0,
                "{mshrs} MSHRs: {waits} waits, {} overruns",
                c.stats.mshr_overruns
            );
            assert!(c.stats.mshr_peak_live > mshrs as u64);
        }
    }

    #[test]
    fn statistics_saved_before_the_mshr_counters_still_load() {
        let s: CacheStats = serde_json::from_str(
            r#"{"accesses":3,"reads":3,"writes":0,"hits":1,"misses":2,
            "mshr_merges":0,"mshr_stall_cycles":5,"port_stall_cycles":0,"writebacks":0,"prefetches":0,
            "useful_prefetches":0,"late_prefetches":0,"dropped_prefetches":0}"#,
        )
        .unwrap();
        assert_eq!((s.misses, s.mshr_peak_live, s.mshr_overruns), (2, 0, 0));
    }

    #[test]
    fn a_burst_larger_than_the_mshrs_serializes() {
        // Two MSHRs, misses of 100 cycles: five at cycle 0 take their MSHRs
        // two by two.
        let push = |c: &mut Cache, line: u64, at: Cycle, lat: Cycle| {
            let s = c.mshr_slot(at);
            c.mshr_push(MshrEntry { line, alloc: s, ready: s + lat, prefetch: false, depth: 1 });
            s
        };
        let mut c = Cache::new(CacheConfig { mshrs: 2, ..Default::default() }, None);
        let slots: Vec<Cycle> = (0..5).map(|l| push(&mut c, l, 0, 100)).collect();
        assert_eq!(slots, [0, 0, 100, 100, 200]);
        assert_eq!((c.stats.mshr_peak_live, c.stats.mshr_overruns), (2, 0));
        // One MSHR and forty misses at cycle 0: a chain of forty bookings,
        // each waiting for the one before (with no limit on the steps).
        let mut c = Cache::new(CacheConfig { mshrs: 1, ..Default::default() }, None);
        let slots: Vec<Cycle> = (0..40).map(|l| push(&mut c, l, 0, 10)).collect();
        assert_eq!(slots, (0..40).map(|k| 10 * k).collect::<Vec<_>>());
        assert_eq!((c.stats.mshr_peak_live, c.stats.mshr_overruns), (1, 0));
        // A miss requested before a booking ahead takes the MSHR free at its
        // cycle; still in flight when the booking allocates, it overruns.
        let mut c = Cache::new(CacheConfig { mshrs: 1, ..Default::default() }, None);
        assert_eq!(push(&mut c, 1, 500, 100), 500);
        assert_eq!(push(&mut c, 2, 450, 70), 450);
        assert_eq!((c.stats.mshr_peak_live, c.stats.mshr_overruns), (2, 1));
        assert_eq!(push(&mut c, 3, 460, 10), 600, "both held at 460: wait until both are free");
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

    /// Write-validate remembers the bytes a store wrote: a read of a line
    /// that partial stores did not complete misses and fetches it (once:
    /// the line is then valid), whole-line stores need no fetch, and partly
    /// valid dirty lines are written back like any other dirty line.
    #[test]
    fn write_validate_tracks_partial_lines() {
        let mut m = MemSystem::new(DramConfig::default());
        let line = |name: &str, wm| CacheConfig {
            name: name.into(),
            size_kb: 16,
            line_bytes: 32,
            write_miss: wm,
            ..Default::default()
        };
        let l2 = m.add_cache(line("l2", WriteMiss::Validate), None);
        let l1 = m.add_cache(line("l1", WriteMiss::NoAllocate), Some(l2));
        let mut t = 0;
        let mut step = || {
            t += 1000;
            t
        };
        // Lines 0..8: one 4-byte word written, then read twice.
        for i in 0..8u64 {
            m.store_from(l1, l2, i * 32 + 8, 0xf, 0, step());
        }
        for i in 0..8u64 {
            m.access_from(l1, l2, i * 32, AccessKind::Read, 0, step());
            m.access_from(l1, l2, i * 32 + 16, AccessKind::Read, 0, step());
        }
        assert_eq!(m.dram.stats.reads, 8, "one fill per partly written line");
        // Lines 8..16: written whole by one store; lines 16..24 by two halves.
        for i in 8..16u64 {
            m.store_from(l1, l2, i * 32, u32::MAX as u128, 0, step());
        }
        for i in 16..24u64 {
            m.store_from(l1, l2, i * 32, 0xffff, 0, step());
            m.store_from(l1, l2, i * 32 + 16, 0xffff, 0, step());
        }
        // A plain write (no byte mask) writes the whole line.
        m.access_from(l1, l2, 24 * 32, AccessKind::Write, 0, step());
        for i in 8..25u64 {
            m.access_from(l1, l2, i * 32, AccessKind::Read, 0, step());
        }
        assert_eq!(m.dram.stats.reads, 8, "complete lines hit");
        // Lines 32..36 stay partly valid and dirty: each is written back once.
        for i in 32..36u64 {
            m.store_from(l1, l2, i * 32, 0x1, 0, step());
        }
        assert_eq!(m.write_back_dirty(l2, step()), 25 + 4);
        assert_eq!(m.dram.stats.writes, 29);
        // Clean but still partly valid: a read still has to fetch.
        m.access_from(l1, l2, 32 * 32, AccessKind::Read, 0, step());
        assert_eq!(m.dram.stats.reads, 9);
        assert!(m.caches[l2].partial.len() == 3);
    }

    /// A three-level hierarchy with prefetchers at L1 (stride) and L2/L3
    /// (next-line), as in the CPU presets.
    fn three_levels() -> (MemSystem, [usize; 3]) {
        let mut m = MemSystem::new(DramConfig::default());
        let pf = Prefetcher::NextLine { degree: 1 };
        let l3 = m.add_cache(
            CacheConfig {
                name: "l3".into(),
                size_kb: 512,
                assoc: 16,
                mshrs: 64,
                prefetcher: pf.clone(),
                ..Default::default()
            },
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

    /// A loop over 1.5x the capacity of a cache: LRU misses on every
    /// access, DRRIP keeps part of the loop resident.
    #[test]
    fn drrip_beats_lru_on_a_loop_larger_than_the_cache() {
        let run = |replacement: Replacement| {
            let mut m = MemSystem::new(DramConfig::default());
            let c =
                m.add_cache(CacheConfig { size_kb: 64, assoc: 16, replacement, mshrs: 64, ..Default::default() }, None);
            let lines = 64 * 1024 / 64 * 3 / 2;
            let mut t = 0;
            for _ in 0..30 {
                for l in 0..lines {
                    t = m.access(c, l * 64, AccessKind::Read, 0x400, t) + 1;
                }
            }
            m.caches[c].stats.clone()
        };
        let (lru, drrip) = (run(Replacement::Lru), run(Replacement::Drrip));
        assert_eq!(lru.hits, 0);
        assert!(drrip.hits * 3 > drrip.accesses, "drrip hit rate {:.3}", 1.0 - drrip.miss_rate());
    }

    fn one_cache(prefetcher: Prefetcher) -> (MemSystem, usize) {
        let mut m = MemSystem::new(DramConfig::default());
        let c =
            m.add_cache(CacheConfig { mshrs: 32, prefetcher, prefetch_throttle: false, ..Default::default() }, None);
        (m, c)
    }

    /// The stream prefetcher covers ascending and descending sequential
    /// scans after three training misses, with every prefetch used.
    #[test]
    fn stream_prefetcher_covers_sequential_scans() {
        for descending in [false, true] {
            let (mut m, c) = one_cache(Prefetcher::Stream { degree: 4, distance: 16, streams: 8 });
            let n = 2000u64;
            for i in 0..n {
                let line = if descending { 1_000_000 - i } else { 1_000_000 + i };
                m.access(c, line * 64 + 8, AccessKind::Read, 0x80, i * 100);
            }
            let s = &m.caches[c].stats;
            // Late prefetches merge into their MSHR; only the training
            // misses fetch.
            assert_eq!(s.misses - s.mshr_merges, 3, "descending {descending}: {s:?}");
            assert_eq!(s.useful_prefetches, n - 3);
            // Prefetches past the end of the scan are the only unused ones.
            assert!(s.prefetches <= n - 3 + 16, "{s:?}");
        }
        // Two interleaved streams, 32 sets apart, are tracked separately and
        // both covered. (Streams that cross in the same set evict each
        // other's unused prefetches, which enter at the LRU position.)
        let (mut m, c) = one_cache(Prefetcher::Stream { degree: 2, distance: 8, streams: 4 });
        for i in 0..1000u64 {
            m.access(c, (5_000_000 + i) * 64, AccessKind::Read, 0x80, i * 200);
            m.access(c, (9_000_032 + i) * 64, AccessKind::Read, 0x84, i * 200 + 100);
        }
        let s = &m.caches[c].stats;
        assert_eq!(s.misses - s.mshr_merges, 6, "{s:?}");
    }

    /// The best-offset prefetcher learns a fixed stride of three lines (a
    /// next-line prefetcher would fetch only useless lines) and then
    /// prefetches every line of the stream.
    #[test]
    fn best_offset_prefetcher_finds_a_fixed_stride() {
        let (mut m, c) = one_cache(Prefetcher::BestOffset { degree: 1 });
        let stride = 3 * 64;
        let mut t = 0;
        for i in 0..3000u64 {
            t = m.access(c, 0x4000_0000 + i * stride, AccessKind::Read, 0x80, t) + 50;
        }
        m.reset_stats();
        for i in 3000..5000u64 {
            t = m.access(c, 0x4000_0000 + i * stride, AccessKind::Read, 0x80, t) + 50;
        }
        let s = &m.caches[c].stats;
        assert!(s.useful_prefetches >= 1990, "{s:?}");
        assert!(s.useful_prefetches * 100 >= s.prefetches * 98, "{s:?}");
        assert!(s.misses - s.mshr_merges <= 10, "{s:?}");
    }

    /// Two levels sharing one set each (fully associative, LRU): 1 KiB
    /// upper and 2 KiB lower.
    fn pair(inclusion: Inclusion) -> (MemSystem, usize, usize) {
        let mut m = MemSystem::new(DramConfig::default());
        let l2 = m.add_cache(
            CacheConfig { name: "l2".into(), size_kb: 2, assoc: 32, mshrs: 32, inclusion, ..Default::default() },
            None,
        );
        let l1 = m.add_cache(
            CacheConfig { name: "l1".into(), size_kb: 1, assoc: 16, mshrs: 16, ..Default::default() },
            Some(l2),
        );
        (m, l1, l2)
    }

    /// The pair of [`pair`] with a prefetcher and a replacement policy at
    /// the lower level.
    fn pair_with(inclusion: Inclusion, prefetcher: Prefetcher, replacement: Replacement) -> (MemSystem, usize, usize) {
        let mut m = MemSystem::new(DramConfig::default());
        let l2 = m.add_cache(
            CacheConfig {
                name: "l2".into(),
                size_kb: 2,
                assoc: 32,
                mshrs: 32,
                inclusion,
                prefetcher,
                replacement,
                prefetch_throttle: false,
                ..Default::default()
            },
            None,
        );
        let l1 = m.add_cache(
            CacheConfig { name: "l1".into(), size_kb: 1, assoc: 16, mshrs: 16, ..Default::default() },
            Some(l2),
        );
        (m, l1, l2)
    }

    /// An exclusive level hands a dirty line up to the requester even when
    /// the hit makes its own prefetcher issue a prefetch that misses: the
    /// prefetched line must not take the dirty bit, and the requested line
    /// must stay dirty above, so its data reaches DRAM exactly once.
    #[test]
    fn exclusive_level_prefetches_do_not_take_the_dirty_bit() {
        let pf = Prefetcher::Stride { degree: 2, table: 16 };
        let (mut m, l1, l2) = pair_with(Inclusion::Exclusive, pf, Replacement::Lru);
        let a = 100 * 64;
        let mut t = m.access(l1, a, AccessKind::Write, 0x200, 0);
        // Push the dirty line out of the L1 (16 lines) into the L2.
        for k in 1..=16u64 {
            t = m.access(l1, 0x10_0000 + k * 64, AccessKind::Read, 0x204, t);
        }
        assert_eq!(m.caches[l1].stats.writebacks, 1);
        assert!(m.caches[l2].contains(a) && !m.caches[l1].contains(a));
        // A constant-stride stream from one PC reaching the line: the
        // stride prefetcher at the L2 is confident by the hit on it, and its
        // prefetches miss.
        for l in 97..=100u64 {
            t = m.access(l1, l * 64, AccessKind::Read, 0x80, t);
        }
        assert!(m.caches[l2].stats.prefetches >= 2, "{:?}", m.caches[l2].stats);
        assert!(m.caches[l1].contains(a) && !m.caches[l2].contains(a));
        // The line is still dirty in the L1: evicting it writes it back.
        for k in 1..=16u64 {
            t = m.access(l1, 0x20_0000 + k * 64, AccessKind::Read, 0x204, t);
        }
        assert_eq!(m.caches[l1].stats.writebacks, 2, "the dirty line went up clean");
        // Thrash both levels: exactly one line (this one) was ever dirty.
        for k in 0..64u64 {
            t = m.access(l1, 0x30_0000 + k * 64, AccessKind::Read, 0x204, t);
        }
        assert_eq!(m.dram.stats.writes, 1);
    }

    /// Miss-triggered prefetchers work at an exclusive level: they train on
    /// the misses from above and fill the exclusive level, where the next
    /// upper misses find their lines and take them up.
    #[test]
    fn exclusive_levels_prefetch_on_upper_misses() {
        for pf in [
            Prefetcher::NextLine { degree: 2 },
            Prefetcher::Stream { degree: 4, distance: 16, streams: 4 },
            Prefetcher::BestOffset { degree: 1 },
        ] {
            // 64 sets: a victim from above reaches a prefetched line's set
            // only long after the line is used. (In a single fully
            // associative set every victim would replace the newest
            // prefetch, which enters at the LRU position.)
            let mut m = MemSystem::new(DramConfig::default());
            let l2 = m.add_cache(
                CacheConfig {
                    name: "l2".into(),
                    size_kb: 64,
                    assoc: 16,
                    mshrs: 32,
                    inclusion: Inclusion::Exclusive,
                    prefetcher: pf.clone(),
                    prefetch_throttle: false,
                    ..Default::default()
                },
                None,
            );
            let l1 = m.add_cache(
                CacheConfig { name: "l1".into(), size_kb: 4, assoc: 4, mshrs: 16, ..Default::default() },
                Some(l2),
            );
            let n = 4000u64;
            for i in 0..n {
                m.access(l1, 0x100_0000 + i * 64, AccessKind::Read, 0x80, i * 300);
            }
            let s = &m.caches[l2].stats;
            assert!(s.prefetches > n / 2, "{pf:?}: {s:?}");
            assert!(s.useful_prefetches > n / 2 && s.hits > n / 2, "{pf:?}: {s:?}");
            assert!(m.dram.stats.reads <= s.prefetches + s.misses, "{pf:?}");
        }
    }

    /// A clean victim already present in the exclusive level (its own
    /// prefetch brought it in meanwhile) is not counted as a victim fill.
    #[test]
    fn victim_fills_count_only_lines_put_in() {
        let (mut m, l1, l2) = pair_with(Inclusion::Exclusive, Prefetcher::NextLine { degree: 1 }, Replacement::Lru);
        let mut t = m.access(l1, 10 * 64, AccessKind::Read, 0, 0);
        // The miss on line 9 prefetches line 10 into the L2 while the L1
        // holds it too.
        t = m.access(l1, 9 * 64, AccessKind::Read, 0, t);
        assert!(m.caches[l1].contains(10 * 64) && m.caches[l2].contains(10 * 64));
        // 16 more lines evict lines 10 and 9 from the L1.
        for k in 0..16u64 {
            t = m.access(l1, 0x10_0000 + k * 128, AccessKind::Read, 0, t);
        }
        assert!(!m.caches[l1].contains(10 * 64) && !m.caches[l1].contains(9 * 64));
        assert_eq!(m.caches[l2].stats.victim_fills, 1, "{:?}", m.caches[l2].stats);
        assert!(m.caches[l2].contains(9 * 64));
    }

    /// An exclusive L2 under a loop larger than both levels: with LRU every
    /// victim is replaced before its reuse, while DRRIP, whose selector
    /// learns from the misses from above, switches to bimodal insertion and
    /// keeps part of the loop.
    #[test]
    fn drrip_learns_at_an_exclusive_level() {
        let run = |replacement: Replacement| {
            let mut m = MemSystem::new(DramConfig::default());
            let l2 = m.add_cache(
                CacheConfig {
                    name: "l2".into(),
                    size_kb: 64,
                    assoc: 16,
                    mshrs: 64,
                    inclusion: Inclusion::Exclusive,
                    replacement,
                    ..Default::default()
                },
                None,
            );
            let l1 = m.add_cache(
                CacheConfig { name: "l1".into(), size_kb: 4, assoc: 4, mshrs: 16, ..Default::default() },
                Some(l2),
            );
            let lines = (64 + 4) * 1024 / 64 * 3 / 2;
            let mut t = 0;
            for _ in 0..20 {
                for l in 0..lines {
                    t = m.access(l1, l * 64, AccessKind::Read, 0x400, t) + 1;
                }
            }
            m.caches[l2].stats.clone()
        };
        let (lru, drrip) = (run(Replacement::Lru), run(Replacement::Drrip));
        assert_eq!(lru.hits, 0, "{lru:?}");
        assert!(drrip.hits * 5 > drrip.accesses, "{drrip:?}");
    }

    /// SHiP learns at an exclusive level from the PCs the victims carry: a
    /// working set reused by one PC survives a stream of another PC's lines
    /// that are never reused, unlike under SRRIP.
    #[test]
    fn ship_learns_at_an_exclusive_level() {
        let run = |replacement: Replacement| {
            let (mut m, l1, l2) = pair_with(Inclusion::Exclusive, Prefetcher::None, replacement);
            let (ws, mut stream, mut t, mut hits) = (30u64, 1u64 << 24, 0, 0);
            for round in 0..300 {
                let before = m.caches[l2].stats.hits;
                for l in 0..ws {
                    t = m.access(l1, (1000 + l) * 64, AccessKind::Read, 0x1000, t);
                }
                if round >= 100 {
                    hits += m.caches[l2].stats.hits - before;
                }
                for _ in 0..ws {
                    stream += 1;
                    t = m.access(l1, stream * 64, AccessKind::Read, 0x2000, t);
                }
            }
            hits
        };
        let (srrip, ship) = (run(Replacement::Srrip), run(Replacement::Ship));
        // 30 working-set lines and 30 streamed ones per round through 16 +
        // 32 lines: SRRIP (insertion blind to the PC) lets the stream push
        // the working set out before it returns; SHiP keeps it.
        assert!(srrip < 200 * 5, "srrip {srrip}");
        assert!(ship > 200 * 25, "ship {ship}");
    }

    /// The replacement policy hears about demand misses only: not about the
    /// misses of an upper level's prefetch requests (DRRIP's selector must
    /// not learn from them).
    #[test]
    fn replacement_policies_learn_from_demand_misses_only() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::Arc;
        #[derive(Clone)]
        struct Counting(Box<dyn ReplacementPolicy>, Arc<AtomicU64>);
        impl ReplacementPolicy for Counting {
            fn on_hit(&mut self, s: usize, w: usize, a: &LineAccess) {
                self.0.on_hit(s, w, a)
            }
            fn on_fill(&mut self, s: usize, w: usize, a: &LineAccess) {
                self.0.on_fill(s, w, a)
            }
            fn victim(&mut self, s: usize, a: &LineAccess) -> usize {
                self.0.victim(s, a)
            }
            fn on_miss(&mut self, _: usize, _: &LineAccess) {
                self.1.fetch_add(1, Ordering::Relaxed);
            }
        }
        let mut m = MemSystem::new(DramConfig::default());
        let l2 = m.add_cache(CacheConfig { name: "l2".into(), size_kb: 64, mshrs: 32, ..Default::default() }, None);
        let l1 = m.add_cache(
            CacheConfig { mshrs: 16, prefetcher: Prefetcher::NextLine { degree: 2 }, ..Default::default() },
            Some(l2),
        );
        let n = Arc::new(AtomicU64::new(0));
        let g = Geometry { sets: m.caches[l2].sets, ways: m.caches[l2].ways, line_bytes: 64 };
        m.caches[l2].policy = Box::new(Counting(policy::build("lru", &g), n.clone()));
        for i in 0..2000u64 {
            m.access(l1, 0x40_0000 + i * 64, AccessKind::Read, 0x80, i * 40);
        }
        let s = &m.caches[l2].stats;
        assert!(s.prefetch_request_misses > 1000, "{s:?}");
        assert_eq!(n.load(Ordering::Relaxed), s.misses - s.mshr_merges - s.writeback_misses);
    }

    /// An inclusive level that replaces a line invalidates it above; a
    /// dirty copy above is written back with it.
    #[test]
    fn inclusive_levels_back_invalidate_upper_lines() {
        let (mut m, l1, l2) = pair(Inclusion::Inclusive);
        let mut t = m.access(l1, 0x40, AccessKind::Write, 0, 0);
        t = m.access(l1, 0x80, AccessKind::Read, 0, t);
        // Fill the L2 directly until both lines leave it.
        for k in 0..32u64 {
            t = m.access(l2, 0x10_0000 + k * 64, AccessKind::Read, 0, t);
        }
        assert!(!m.caches[l2].contains(0x40) && !m.caches[l2].contains(0x80));
        assert!(!m.caches[l1].contains(0x40), "inclusive L2 left the line in L1");
        assert!(!m.caches[l1].contains(0x80));
        assert_eq!(m.caches[l2].stats.back_invalidations, 2);
        // The L1's dirty copy reached DRAM; the clean one did not.
        assert_eq!(m.dram.stats.writes, 1);
        assert_eq!(m.caches[l2].stats.writebacks, 1);
        // Non-inclusive levels keep the lines above.
        let (mut m, l1, l2) = pair(Inclusion::NonInclusive);
        let mut t = m.access(l1, 0x40, AccessKind::Write, 0, 0);
        for k in 0..32u64 {
            t = m.access(l2, 0x10_0000 + k * 64, AccessKind::Read, 0, t);
        }
        assert!(m.caches[l1].contains(0x40));
        assert_eq!(m.caches[l2].stats.back_invalidations, 0);
    }

    /// With an exclusive lower level the two levels hold distinct lines: a
    /// loop over 40 lines fits the 16 + 32 lines of both and stops reaching
    /// DRAM, while with a non-inclusive lower level (which duplicates the
    /// upper level's lines) it keeps missing.
    #[test]
    fn exclusive_levels_give_the_combined_capacity() {
        let run = |inclusion: Inclusion| {
            let (mut m, l1, l2) = pair(inclusion);
            let mut t = 0;
            for _ in 0..5 {
                for l in 0..40u64 {
                    t = m.access(l1, l * 64, AccessKind::Read, 0, t);
                }
            }
            let reads = m.dram.stats.reads;
            for _ in 0..20 {
                for l in 0..40u64 {
                    t = m.access(l1, l * 64, AccessKind::Read, 0, t);
                }
            }
            for l in 0..40u64 {
                let (a, b) = (m.caches[l1].contains(l * 64), m.caches[l2].contains(l * 64));
                if inclusion == Inclusion::Exclusive {
                    assert!(a ^ b, "line {l}: in l1 {a}, in l2 {b}");
                }
            }
            (m.dram.stats.reads - reads, m.caches[l2].stats.clone())
        };
        let (excl, s) = run(Inclusion::Exclusive);
        assert_eq!(excl, 0, "{s:?}");
        // Every pass after the first hits the lower level for each line,
        // and every upper miss once the upper level is full sends a victim.
        assert_eq!(s.hits, 24 * 40);
        assert_eq!(s.victim_fills, 24 + 24 * 40);
        let (non, _) = run(Inclusion::NonInclusive);
        assert_eq!(non, 20 * 40);
    }

    /// A dirty line moved up by an exclusive level stays dirty: it is
    /// written back when the upper level replaces it, and never lost.
    #[test]
    fn exclusive_levels_hand_dirty_lines_up() {
        let (mut m, l1, l2) = pair(Inclusion::Exclusive);
        let mut t = m.access(l1, 0x40, AccessKind::Write, 0, 0);
        // Push it out of the L1 (16 lines) into the L2, dirty.
        for k in 1..=16u64 {
            t = m.access(l1, 0x10_0000 + k * 64, AccessKind::Read, 0, t);
        }
        assert!(!m.caches[l1].contains(0x40) && m.caches[l2].contains(0x40));
        // Read it back: it moves up and leaves the L2.
        t = m.access(l1, 0x40, AccessKind::Read, 0, t);
        assert!(m.caches[l1].contains(0x40) && !m.caches[l2].contains(0x40));
        // Thrash both levels: the line must reach DRAM exactly once.
        for k in 0..64u64 {
            t = m.access(l1, 0x20_0000 + k * 64, AccessKind::Read, 0, t);
        }
        assert_eq!(m.dram.stats.writes, 1);
    }

    /// With `random_4k` frames a prefetch never leaves the page of the
    /// access that triggered it (the next frame holds an unrelated page);
    /// with the identity placement it does.
    #[test]
    fn random_4k_prefetches_stay_in_the_page() {
        for (phys, kind) in
            [(PhysAlloc::Identity, "next_line"), (PhysAlloc::Random4k, "next_line"), (PhysAlloc::Random4k, "stride")]
        {
            let mut m = MemSystem::new(DramConfig::default());
            m.set_phys_alloc(phys);
            let prefetcher = if kind == "stride" {
                Prefetcher::Stride { degree: 4, table: 64 }
            } else {
                Prefetcher::NextLine { degree: 4 }
            };
            let l1 = m.add_cache(CacheConfig { prefetcher, mshrs: 64, ..Default::default() }, None);
            // Lines 60..63 of a page, a stride of one line: every prefetch
            // target from the last ones is in the next page.
            let mut t = 0;
            for k in 60..64u64 {
                t = m.access(l1, 0x40_0000 + k * 64, AccessKind::Read, 0x100, t) + 1;
            }
            let page = m.phys_addr(0x40_0000) >> 12;
            let lines: Vec<u64> = m.caches[l1].lines.iter().filter(|l| l.tag != INVALID).map(|l| l.tag << 6).collect();
            let outside = lines.iter().filter(|&&a| a >> 12 != page).count();
            if phys == PhysAlloc::Identity {
                assert!(outside > 0, "{kind}: {lines:x?}");
            } else {
                assert_eq!(outside, 0, "{kind}: {lines:x?}");
                assert!(m.caches[l1].stats.prefetches > 0 || kind == "stride", "{kind}");
            }
        }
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
