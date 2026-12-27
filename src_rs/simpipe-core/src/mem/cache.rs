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
use super::occupancy;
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
    /// Most MSHR entries live at once, over every entry and every cycle
    /// (requests are simulated out of time order: an entry counts at each
    /// cycle from its allocation to its data's arrival, whenever it was
    /// booked).
    #[serde(default)]
    pub mshr_peak_live: u64,
    /// Misses whose MSHR made more than `mshrs` entries live at some cycle,
    /// over every entry. Always 0: a miss that would overlap misses booked
    /// ahead of it waits for a stretch with a free MSHR as long as its
    /// latency (a consistency check of that rule).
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
    /// The valid mask of a line that only partly held valid data
    /// ([`Cache::partial`]); `None`: the whole line.
    valid: Option<u128>,
}

#[derive(Clone, Copy)]
struct MshrEntry {
    line: u64,
    /// Cycle the entry was allocated (the miss left for the next level).
    alloc: Cycle,
    /// Cycle the data arrives and the entry is freed.
    ready: Cycle,
    /// Allocated for a prefetch (this cache's or an upper level's): it
    /// counts in the prefetch queue while it waits for its MSHR.
    prefetch: bool,
    /// Cache levels below this one the line's fetch missed (its depth
    /// below this level): a request merging into the entry missed them too,
    /// since its data comes from where the fetch found it.
    depth: u8,
    /// A store merged into the entry after a later fill had replaced its
    /// line: the line, filled and written, is written back when the data
    /// arrives (once, whatever the stores that merge).
    written_back: bool,
}

/// Allocations inside a new entry's cycles that [`Cache::fits_in_place`]
/// counts one by one (with more, the walk decides).
const MAX_STARTS: usize = 16;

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
    #[inline]
    fn iter_mut(&mut self) -> impl Iterator<Item = &mut MshrEntry> {
        std::iter::once(&mut self.first).chain(self.rest.iter_mut())
    }
}

/// How long a prefetch may wait for its MSHR: one that would be allocated
/// later is dropped, as by a full request queue (bookings far ahead of time
/// would otherwise hold resources that requests simulated later, but made
/// earlier, then wait behind, and book further ahead still).
pub(super) const PREFETCH_HORIZON: Cycle = 2048;

/// Prefetches that may wait for a free MSHR at once (the prefetch queue,
/// shared by a level's own prefetches and those of the levels above);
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
    /// Prefetch entries in `mshr` (an upper bound of the prefetch queue's
    /// length, which most misses then need not count).
    mshr_pf: usize,
    /// Every held entry as `(ready, alloc, line)`, soonest data first: frees
    /// the entries once no request can reach their cycles (their data
    /// arrived by the floor), and is what `mshr_slot` scans.
    mshr_by_ready: BinaryHeap<Reverse<(Cycle, Cycle, u64)>>,
    /// Scratch buffer of the walk of `mshr_refit`.
    mshr_scratch: Vec<(Cycle, i32)>,
    /// The completions of the held entries after `soon_mark`, the latest
    /// cycle `slot_from_soon` was asked for (with no entry allocated after
    /// it, these are the live entries' completions).
    soon: BinaryHeap<Reverse<Cycle>>,
    soon_mark: Cycle,
    /// `soon` is kept up to date (false while fewer than half the MSHRs
    /// are held: it is rebuilt from the held entries once they fill).
    soon_kept: bool,
    /// Misses served by `soon` since the occupancy tree was last used.
    soon_streak: u32,
    /// The slot from which fewer than `n` held entries complete (cleared
    /// when an entry is held).
    few_from: Option<Cycle>,
    /// Scratch of `slot_by_pass`.
    mshr_rs: Vec<Cycle>,
    /// The latest allocation of the entries held (0 when none is; it may
    /// stay above that of the entries still held, a safe bound).
    mshr_latest_alloc: Cycle,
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
    /// The allocation cycles of the entries not yet swept (their releases
    /// are those of the held entries); the entries live at the sweep point,
    /// and the most live and the allocations above `mshrs` up to it: see
    /// [`Cache::mshr_expire`].
    mshr_allocs: BinaryHeap<Reverse<Cycle>>,
    sweep_live: u32,
    sweep_peak: u32,
    sweep_overruns: u64,
    /// Live entries per cycle (see `mem::occupancy`), kept while the index
    /// is, from the first miss that has to be moved on: finds where a miss
    /// fits in O(log) however fragmented the cycles before it are.
    mshr_occ: Option<Box<occupancy::Occupancy>>,
    /// Entries held since the tree was last used, `(alloc, ready)`, added
    /// to it when it is next used (discarded with it if it is dropped
    /// first: a cache that waits in time order rarely uses it).
    occ_pending: Vec<(Cycle, Cycle)>,
    /// Many entries are held (from `MSHR_INDEX_ON`, and 64 more than the
    /// MSHRs, until fewer than `MSHR_INDEX_OFF` or half the MSHRs): waits
    /// and fits use the occupancy tree, and the index only when the tree
    /// cannot serve. Fewer are scanned.
    mshr_many: bool,
    /// The last floor the held entries were freed up to.
    mshr_floor: Cycle,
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

    /// Whether fewer entries are allocated by `alloc_by` than complete after
    /// `ready_after` (walking both in step: twice the shorter).
    fn alloc_side_shorter(&self, alloc_by: Cycle, ready_after: Cycle) -> bool {
        let mut by_alloc = self.by_alloc.range(..=(alloc_by, Cycle::MAX, u64::MAX));
        let mut by_ready = self.by_ready.range((ready_after + 1, 0, 0)..);
        loop {
            if by_alloc.next().is_none() {
                return true;
            }
            if by_ready.next().is_none() {
                return false;
            }
        }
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

/// The first cycle `at >= a` from which `len` cycles hold fewer than `n`
/// entries at every cycle. `live0` entries are live at `a`; `rels` and
/// `allocs` are the releases and the allocations after `a`, `(cycle,
/// count)` in cycle order (at a cycle, releases come before allocations).
/// Returns `at` and the most entries held at once over `[at, at + len)`.
fn first_fit(
    rels: impl Iterator<Item = (Cycle, u32)>,
    allocs: impl Iterator<Item = (Cycle, u32)>,
    a: Cycle,
    len: Cycle,
    n: usize,
    live0: usize,
) -> Fit {
    let (mut rels, mut allocs) = (rels.peekable(), allocs.peekable());
    let mut live = live0 as i64;
    let mut f = Fit { at: a, peak: live0 };
    let mut full = live0 >= n;
    loop {
        let t = match (rels.peek(), allocs.peek()) {
            (Some(&(x, _)), Some(&(y, _))) => x.min(y),
            (Some(&(x, _)), None) => x,
            (None, Some(&(y, _))) => y,
            (None, None) => break,
        };
        if !full && t >= f.at + len {
            break;
        }
        while let Some(&(_, k)) = rels.peek().filter(|e| e.0 == t) {
            live -= k as i64;
            rels.next();
        }
        while let Some(&(_, k)) = allocs.peek().filter(|e| e.0 == t) {
            live += k as i64;
            allocs.next();
        }
        let held = live.max(0) as usize;
        if held >= n {
            full = true;
        } else if full {
            // A fully held stretch ends: the next candidate.
            full = false;
            (f.at, f.peak) = (t, held);
        } else {
            f.peak = f.peak.max(held);
        }
    }
    f
}

/// A result of [`first_fit`].
#[derive(Clone, Copy, Debug)]
struct Fit {
    at: Cycle,
    peak: usize,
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
            mshr_pf: 0,
            mshr_by_ready: BinaryHeap::new(),
            mshr_scratch: Vec::new(),
            soon: BinaryHeap::new(),
            soon_kept: true,
            soon_mark: 0,
            soon_streak: 0,
            few_from: None,

            mshr_rs: Vec::new(),
            mshr_latest_alloc: 0,
            mshr_frontier: None,
            mshr_ix: None,
            mshr_full: BTreeMap::new(),
            mshr_allocs: BinaryHeap::new(),
            sweep_live: 0,
            sweep_peak: 0,
            sweep_overruns: 0,
            mshr_occ: None,
            occ_pending: Vec::new(),
            mshr_many: false,
            mshr_floor: 0,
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
        let valid = if old.tag != INVALID && !self.partial.is_empty() { self.partial.remove(&old.tag) } else { None };
        self.lines[base + way] = Line { tag: a.line, pc: a.pc as u32, dirty, prefetched: a.prefetch };
        self.policy.on_fill(set, way, a);
        (old.tag != INVALID).then_some(Victim { line: old.tag, dirty: old.dirty, pc: old.pc as Addr, valid })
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
    /// time order: a miss requested early but simulated after misses booked
    /// ahead of it may find its slot free and still be in flight when they
    /// allocate, which [`Cache::mshr_fit`] corrects once the miss's latency
    /// is known. For the same reason entries are freed only up to `floor`,
    /// the cycle no request arrives before ([`MemSystem::advance`]), not up
    /// to `now`: an entry whose data arrives between the two is still live
    /// for a request simulated later at an earlier cycle. The held entries
    /// are then every entry live at a cycle a request can still reach.
    #[inline]
    fn mshr_slot(&mut self, now: Cycle, floor: Cycle) -> Cycle {
        debug_assert!(now >= floor, "{}: MSHR request at {now} below the floor {floor}", self.cfg.name);
        self.mshr_floor = self.mshr_floor.max(now.min(floor));
        self.mshr_expire(now.min(floor));
        let n = self.cfg.mshrs.max(1) as usize;
        if self.mshr_n < n {
            return now;
        }
        if let Some(t) = self.slot_from_soon(now, n) {
            return t;
        }
        if self.mshr_latest_alloc <= now && !self.mshr_many {
            return self.slot_by_pass(now, n);
        }
        if !self.mshr_many {
            // Few held: count those live at `now`.
            if self.mshr_by_ready.iter().filter(|&&Reverse((r, a, _))| a <= now && r > now).count() < n {
                return now;
            }
        }
        self.mshr_wait(now, n)
    }

    /// The slot from `soon`, the completions of the held entries after the
    /// latest cycle asked here (`soon_mark`), when `now` is at or after it:
    /// fewer than `n` completing after `now` leaves fewer than `n` live at
    /// every cycle from `now` on (the fit that follows has nothing to check:
    /// `few_from`); with no entry allocated after `now`, they are the live
    /// entries, and exactly `n` of them free an MSHR at the earliest of
    /// their completions. O(log) per miss. `None`: not these cases.
    #[inline]
    fn slot_from_soon(&mut self, now: Cycle, n: usize) -> Option<Cycle> {
        if now < self.soon_mark {
            return None;
        }
        self.soon_mark = now;
        if !self.soon_kept {
            self.soon_kept = true;
            self.soon.clear();
            self.soon.extend(self.mshr_by_ready.iter().filter(|e| e.0 .0 > now).map(|e| Reverse(e.0 .0)));
        }
        while self.soon.peek().is_some_and(|r| r.0 <= now) {
            self.soon.pop();
        }
        let after = self.soon.len();
        let t = if after < n {
            self.few_from = Some(now);
            now
        } else if after == n && self.mshr_latest_alloc <= now {
            self.soon.peek().expect("live entries").0
        } else {
            return None;
        };
        // With many held, the occupancy tree is not needed while this
        // serves: stop keeping it up to date (it is rebuilt when needed).
        if self.mshr_many {
            self.soon_streak += 1;
            if self.soon_streak >= 256 {
                self.drop_occ();
            }
        }
        Some(t)
    }

    /// The slot when no held entry allocates after `now`, by one pass and
    /// a selection: the completion that leaves `n - 1` live.
    #[inline(never)]
    fn slot_by_pass(&mut self, now: Cycle, n: usize) -> Cycle {
        let live = self.mshr_by_ready.iter().filter(|e| e.0 .0 > now).count();
        if live < n {
            return now;
        }
        let mut rs = std::mem::take(&mut self.mshr_rs);
        rs.clear();
        rs.extend(self.mshr_by_ready.iter().map(|e| e.0 .0).filter(|&r| r > now));
        let t = *rs.select_nth_unstable(live - n).1;
        self.mshr_rs = rs;
        t
    }

    /// [`Cache::mshr_slot`] when at least `n` (the MSHRs) entries are held.
    /// From `t = now`, each step moves `t` to the completion that leaves
    /// `n - 1` of the entries live at `t` (those allocated by `t` count),
    /// until fewer than `n` are live. Only the `n - 1` latest completions
    /// can still be live after a step, so a step costs O(n) plus the entries
    /// it sees allocated; a stretch known to be fully held is crossed in one
    /// step. With many entries held, the occupancy tree answers in O(log w)
    /// (requests far out of time order make the steps costly).
    #[inline(never)]
    fn mshr_wait(&mut self, now: Cycle, n: usize) -> Cycle {
        if self.tree_serves(now, n) {
            let o = self.mshr_occ.as_deref_mut().expect("tree");
            // No cycle from `now` on is full: neither the slot nor the fit
            // that follows has anything to wait for.
            if o.suffix_max(now) < n as i32 {
                self.few_from = Some(now);
                return now;
            }
            return o.first_fit(now, 1, n as i32);
        }
        let ix = self.mshr_ix.as_deref();
        let heap = &self.mshr_by_ready;
        let full = &self.mshr_full;
        let skip = |t: Cycle| full.range(..=t).next_back().filter(|&(_, &e)| t < e).map(|(_, &e)| e);
        // The completion times of the entries live at `t`: from the index,
        // whichever part visits fewer (past a fully held stretch, those
        // completing after it; elsewhere those allocated by `t`, some of
        // which completed after the floor, or those completing after `t`,
        // some of which allocate later), or from a pass over the few
        // entries.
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
                Some(ix) if ix.alloc_side_shorter(t, t) => {
                    for (&(_, r, _), &k) in ix.by_alloc.range(..=(t, Cycle::MAX, u64::MAX)) {
                        if r > t {
                            live.extend(std::iter::repeat_n(Reverse(r), k as usize));
                        }
                    }
                }
                Some(ix) => {
                    for (&(r, a, _), &k) in ix.by_ready.range((t + 1, 0, 0)..) {
                        if a <= t {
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
            // Time moved on since the last wait: its live entries, less
            // those completed by `now`, and those allocated since.
            None if ix.is_some() && frontier.is_some_and(|f| f < now) => {
                let (ix, f) = (ix.expect("index"), frontier.expect("frontier"));
                while live.peek().is_some_and(|r| r.0 <= now) {
                    live.pop();
                }
                for (&(_, r, _), &k) in ix.by_alloc.range((f + 1, 0, 0)..=(now, Cycle::MAX, u64::MAX)) {
                    if r > now {
                        live.extend(std::iter::repeat_n(Reverse(r), k as usize));
                    }
                }
            }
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

    /// Whether a held entry is allocated within `(a, r)`.
    fn starts_inside(&self, a: Cycle, r: Cycle) -> bool {
        match self.mshr_ix.as_deref() {
            Some(ix) => ix.by_alloc.range((a + 1, 0, 0)..(r, 0, 0)).next().is_some(),
            None => self.mshr_by_ready.iter().any(|&Reverse((_, ai, _))| ai > a && ai < r),
        }
    }

    /// Where a miss holds its MSHR. [`Cache::mshr_slot`] gave the slot `a`,
    /// and the next level, asked from there, returns the data at `r`. When
    /// the entry held over `[a, r)` keeps every cycle at or below `mshrs`
    /// live entries, that is the answer (always, unless entries booked
    /// earlier allocate within `[a, r)`). Otherwise the entry moves to the
    /// earliest `a' > a` at which an entry of the same length fits, and its
    /// data arrives as much later. Returns the entry's allocation and
    /// data-ready cycles, `(a, r)` or the moved `(a', r + a' - a)`.
    #[inline]
    fn mshr_fit(&mut self, a: Cycle, r: Cycle) -> (Cycle, Cycle) {
        let n = self.cfg.mshrs.max(1) as usize;
        // Fewer than `n` held: never more than `n` with this one.
        if self.mshr_n < n {
            return (a, r);
        }
        // Nothing allocates after `a` (a slot: fewer than `n` live there),
        // so the live entries only decrease while it is held; or fewer than
        // `n` complete after it.
        if self.mshr_latest_alloc <= a || self.few_from == Some(a) {
            return (a, r);
        }
        if !self.mshr_many && self.fits_in_place(a, r, n) {
            return (a, r);
        }
        self.mshr_refit(a, r, n)
    }

    /// With few entries held: whether an entry held over `[a, r)` keeps
    /// every cycle below `n` live where it is, by passes over the held
    /// entries. The most live over `[a, r)` is at `a` or where an entry
    /// allocates inside it; with few such allocations each is counted
    /// directly (false with more: the walk decides).
    #[inline(never)]
    fn fits_in_place(&self, a: Cycle, r: Cycle, n: usize) -> bool {
        let (live0, k) = self.mshr_by_ready.iter().fold((0usize, 0usize), |(l, k), &Reverse((ri, ai, _))| {
            (l + (ai <= a && ri > a) as usize, k + (ai > a && ai < r) as usize)
        });
        if live0 + k < n {
            return true;
        }
        if k > MAX_STARTS || live0 >= n {
            return false;
        }
        self.mshr_by_ready.iter().filter(|&&Reverse((_, ai, _))| ai > a && ai < r).all(|&Reverse((_, t, _))| {
            self.mshr_by_ready.iter().filter(|&&Reverse((ri, ai, _))| ai <= t && ri > t).count() < n
        })
    }

    /// With many entries held: whether the occupancy tree can serve a
    /// request at `a` (built if need be). If it cannot (its window would be
    /// too wide), the index is built instead for the walks.
    fn tree_serves(&mut self, a: Cycle, n: usize) -> bool {
        if self.mshr_n >= MSHR_INDEX_ON.max(n + 64) {
            self.mshr_many = true;
        }
        if !self.mshr_many {
            return false;
        }
        self.flush_occ();
        if self.mshr_occ.is_none() {
            self.build_occupancy(a);
        }
        if self.mshr_occ.as_deref().is_some_and(|o| a >= o.base && o.peak() <= n as i32) {
            self.soon_streak = 0;
            return true;
        }
        if self.mshr_ix.is_none() {
            let mut ix = MshrIndex::default();
            for &Reverse((r, a, line)) in self.mshr_by_ready.iter() {
                ix.add(a, r, line);
            }
            self.mshr_ix = Some(Box::new(ix));
        }
        false
    }

    #[inline(never)]
    fn mshr_refit(&mut self, a: Cycle, r: Cycle, n: usize) -> (Cycle, Cycle) {
        let len = r - a;
        // With many entries held: the occupancy tree answers in O(log w)
        // (at `a` itself unless an entry booked ahead allocates within).
        if self.tree_serves(a, n) {
            let o = self.mshr_occ.as_deref_mut().expect("tree");
            let at = o.first_fit(a, len, n as i32);
            debug_assert!(o.max(at, at + len) < n as i32);
            return (at, at + len);
        }
        if !self.starts_inside(a, r) {
            return (a, r);
        }
        // Otherwise walk the profile: the entries live at `a` (the slot's
        // wait left them at hand), then the releases and allocations after
        // it, in time order.
        let live0 = match (&self.mshr_frontier, self.mshr_ix.as_deref()) {
            (Some((t, live)), _) if *t == a => live.len(),
            (_, Some(ix)) => {
                ix.by_ready.range((a + 1, 0, 0)..).filter(|((_, ai, _), _)| *ai <= a).map(|(_, &k)| k as usize).sum()
            }
            (_, None) => self.mshr_by_ready.iter().filter(|&&Reverse((ri, ai, _))| ai <= a && ri > a).count(),
        };
        let fit = match self.mshr_ix.as_deref() {
            Some(ix) => first_fit(
                ix.by_ready.range((a + 1, 0, 0)..).map(|(&(t, _, _), &k)| (t, k)),
                ix.by_alloc.range((a + 1, 0, 0)..).map(|(&(t, _, _), &k)| (t, k)),
                a,
                len,
                n,
                live0,
            ),
            None => {
                let mut ev = std::mem::take(&mut self.mshr_scratch);
                ev.clear();
                // Releases as (cycle, 0), allocations after `a` as (cycle, 1).
                for &Reverse((ri, ai, _)) in self.mshr_by_ready.iter() {
                    if ri > a {
                        ev.push((ri, 0));
                        if ai > a {
                            ev.push((ai, 1));
                        }
                    }
                }
                ev.sort_unstable();
                let res = first_fit(
                    ev.iter().filter(|e| e.1 == 0).map(|e| (e.0, 1)),
                    ev.iter().filter(|e| e.1 == 1).map(|e| (e.0, 1)),
                    a,
                    len,
                    n,
                    live0,
                );
                self.mshr_scratch = ev;
                res
            }
        };
        debug_assert!(fit.peak < n);
        (fit.at, fit.at + len)
    }

    /// Build the occupancy tree for a request at `a`: a window from a little
    /// before `a` (requests are not in time order) to well past the last
    /// held entry's completion, so it lasts while time moves on.
    #[inline(never)]
    fn build_occupancy(&mut self, a: Cycle) {
        let hi = self.mshr_by_ready.iter().map(|&Reverse((r, _, _))| r).max().unwrap_or(a).max(a);
        let ahead = (hi - a).max(1024);
        // No request comes before the floor.
        let base = a.saturating_sub(ahead / 2).min(self.mshr_floor);
        let entries = self.mshr_by_ready.iter().map(|&Reverse((r, al, _))| (al, r));
        self.mshr_occ = occupancy::Occupancy::build(base, hi - base + 2 * ahead, entries).map(Box::new);
        // It holds every entry.
        self.occ_pending.clear();
    }

    /// Add the entries held since the tree was last used to it. One that
    /// ends past its window drops it: the next miss that needs it rebuilds
    /// it.
    #[inline]
    fn flush_occ(&mut self) {
        let mut pending = std::mem::take(&mut self.occ_pending);
        if let Some(o) = self.mshr_occ.as_deref_mut() {
            if pending.iter().any(|&(_, r)| r > o.end()) {
                self.mshr_occ = None;
            } else {
                for &(a, r) in &pending {
                    o.add(a, r, 1);
                }
            }
        }
        pending.clear();
        self.occ_pending = pending;
    }

    /// Forget the occupancy tree (rebuilt from the held entries when next
    /// needed).
    #[inline]
    fn drop_occ(&mut self) {
        self.mshr_occ = None;
        self.occ_pending.clear();
    }

    /// Free the entries whose data arrived by `now` (the floor: no request
    /// reaches those cycles any more), and count the live entries at every
    /// cycle before it into the statistics: no entry booked from now on is
    /// live there (requests, hence allocations, come at or after the
    /// floor), so those counts are final, and taken over every entry
    /// however late it was booked. A release sorts before an allocation at
    /// the same cycle.
    #[inline]
    fn mshr_expire(&mut self, now: Cycle) {
        while let Some(&Reverse((r, _, line))) = self.mshr_by_ready.peek() {
            if r > now {
                break;
            }
            let Some(Reverse((_, a, _))) = self.mshr_by_ready.pop() else { break };
            self.sweep_allocs_before(r);
            if a < r {
                self.sweep_step(0);
            }
            self.mshr_n -= 1;
            if self.mshr_many || !self.mshr_full.is_empty() {
                self.untrack_mshr(a, r, line, now);
            }
            if self.mshr_frontier.as_ref().is_some_and(|&(t, _)| r > t) {
                // It was live at the frontier, which is behind `now`.
                self.mshr_frontier = None;
            }
            if let Some(l) = self.mshr.get_mut(&line) {
                let mut gone = 0;
                l.rest.retain(|e| {
                    let keep = e.ready > now;
                    gone += (!keep && e.prefetch) as usize;
                    keep
                });
                if l.first.ready <= now {
                    gone += l.first.prefetch as usize;
                    if l.rest.is_empty() {
                        self.mshr.remove(&line);
                    } else {
                        l.first = l.rest.remove(0);
                    }
                }
                self.mshr_pf -= gone;
            }
        }
        self.sweep_allocs_before(now);
        // Completions at or before the floor are popped by the next
        // `slot_from_soon` anyway (it asks at a cycle at or after the
        // floor); dropping them here keeps `soon` bounded in a cache whose
        // MSHRs never fill, where `slot_from_soon` never runs. With no entry
        // held, every one of them is at or before the floor.
        if self.mshr_n == 0 {
            self.soon.clear();
            self.mshr_latest_alloc = 0;
        } else if self.soon.len() > 2 * self.cfg.mshrs as usize + 64 {
            while self.soon.peek().is_some_and(|r| r.0 <= now) {
                self.soon.pop();
            }
        }
    }

    #[inline]
    fn sweep_allocs_before(&mut self, t: Cycle) {
        while self.mshr_allocs.peek().is_some_and(|a| a.0 < t) {
            self.mshr_allocs.pop();
            self.sweep_step(1);
        }
    }

    /// Drop an entry freed at `now` (the floor) from the index (and the
    /// index once fewer than half the MSHRs are held), and forget what the
    /// fully held stretches say about cycles before `now`. The occupancy
    /// tree keeps it: it counts cycles before the floor, which no request
    /// asks about any more, and its counts there stay within the MSHRs.
    #[inline(never)]
    fn untrack_mshr(&mut self, a: Cycle, r: Cycle, line: u64, now: Cycle) {
        if self.mshr_n < MSHR_INDEX_OFF.max(self.cfg.mshrs as usize / 2) {
            self.mshr_ix = None;
            self.drop_occ();
            self.mshr_many = false;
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

    /// Hold entry `e`.
    fn mshr_push(&mut self, e: MshrEntry) {
        #[cfg(test)]
        mshr_trace::record(&self.cfg.name, self.cfg.mshrs, e.alloc, e.ready);
        self.stats.mshr_busy_cycles += e.ready.saturating_sub(e.alloc);
        debug_assert!(e.ready >= e.alloc);
        if e.ready > e.alloc {
            self.mshr_allocs.push(Reverse(e.alloc));
        }
        if self.mshr_many || self.mshr_frontier.is_some() {
            self.track_push(e.alloc, e.ready, e.line);
        }
        self.mshr_by_ready.push(Reverse((e.ready, e.alloc, e.line)));
        if self.soon_kept && self.mshr_n + 1 < self.cfg.mshrs as usize / 2 {
            // Far from full: `slot_from_soon` is not asked until the MSHRs
            // fill, and rebuilds `soon` from the held entries then.
            self.soon_kept = false;
            self.soon.clear();
        }
        if self.soon_kept && e.ready > self.soon_mark {
            self.soon.push(Reverse(e.ready));
        }
        self.few_from = None;
        self.mshr_latest_alloc = self.mshr_latest_alloc.max(e.alloc);
        self.mshr_pf += e.prefetch as usize;
        match self.mshr.get_mut(&e.line) {
            Some(l) => l.rest.push(e),
            None => {
                self.mshr.insert(e.line, MshrLine { first: e, rest: Vec::new() });
            }
        }
        self.mshr_n += 1;
    }

    /// The index, the tree and the frontier of the waits, for an entry live
    /// over `[a, r)` about to be held.
    #[inline(never)]
    fn track_push(&mut self, a: Cycle, r: Cycle, line: u64) {
        if let Some(ix) = self.mshr_ix.as_mut() {
            ix.add(a, r, line);
        }
        if self.mshr_occ.is_some() {
            self.occ_pending.push((a, r));
        }
        if let Some((t, live)) = self.mshr_frontier.as_mut() {
            if a <= *t && r > *t {
                live.push(Reverse(r));
            }
        }
    }

    #[inline]
    fn sweep_step(&mut self, alloc: u8) {
        let n = self.cfg.mshrs.max(1);
        sweep_count(&mut self.sweep_live, &mut self.sweep_peak, &mut self.sweep_overruns, alloc, n);
    }

    /// The statistics with `mshr_peak_live` and `mshr_overruns` counting
    /// the entries booked so far, the cycles ahead of the floor included
    /// (they are counted again, and the same, when the floor passes them).
    pub fn stats_now(&self) -> CacheStats {
        let (mut live, mut peak, mut over) = (self.sweep_live, self.sweep_peak, self.sweep_overruns);
        let n = self.cfg.mshrs.max(1);
        let mut ev: Vec<(Cycle, u8)> = self.mshr_allocs.iter().map(|a| (a.0, 1)).collect();
        ev.extend(self.mshr_by_ready.iter().filter(|e| e.0 .1 < e.0 .0).map(|e| (e.0 .0, 0)));
        ev.sort_unstable();
        for &(_, alloc) in &ev {
            sweep_count(&mut live, &mut peak, &mut over, alloc, n);
        }
        CacheStats { mshr_peak_live: peak as u64, mshr_overruns: over, ..self.stats.clone() }
    }

    /// [`Cache::stats_now`] into the statistics.
    pub fn settle_mshr_stats(&mut self) {
        self.stats = self.stats_now();
    }

    fn mshr_clear(&mut self) {
        // Every entry booked so far is counted (none is held any more).
        self.settle_mshr_stats();
        self.set_stats(self.stats.clone());
        self.sweep_live = 0;
        self.mshr_allocs.clear();
        self.mshr_latest_alloc = 0;
        self.soon.clear();
        self.soon_kept = true;
        self.soon_mark = 0;
        self.few_from = None;
        self.drop_occ();
        self.mshr_many = false;
        self.mshr_floor = 0;
        self.mshr.clear();
        self.mshr_pf = 0;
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

    /// Prefetches (this level's and the upper levels') allocated for a
    /// future cycle: waiting in the prefetch queue.
    /// Whether at least `q` of them wait (the queue is full).
    #[inline]
    fn prefetch_queue_full(&self, now: Cycle, q: usize) -> bool {
        self.mshr_pf >= q
            && self.mshr.values().flat_map(MshrLine::iter).filter(|e| e.prefetch && e.alloc > now).count() >= q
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
        if let Some(l) = self.mshr.remove(&line) {
            self.mshr_pf -= l.iter().filter(|e| e.prefetch).count();
        }
        self.invalidate(line)
    }

    /// Mark the line holding `a` clean (its data was written back).
    pub fn clean(&mut self, a: Addr) {
        if let Some(i) = self.find(self.line_addr(a)) {
            self.lines[i].dirty = false;
        }
    }

    pub fn reset_stats(&mut self) {
        self.set_stats(CacheStats::default());
    }

    /// Replace the statistics (`mshr_peak_live` and `mshr_overruns` go on
    /// from the given values).
    pub(crate) fn set_stats(&mut self, s: CacheStats) {
        self.sweep_peak = s.mshr_peak_live.min(u32::MAX as u64) as u32;
        self.sweep_overruns = s.mshr_overruns;
        self.stats = s;
    }

    /// Start `mshr_peak_live` afresh from the cycles not yet counted (the
    /// entries live there count).
    pub(crate) fn restart_mshr_peak(&mut self) {
        self.sweep_peak = self.sweep_live;
        self.stats.mshr_peak_live = self.sweep_peak as u64;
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
    /// Set when a level drops a prefetch request sent down by an upper
    /// level (its prefetch queue is full): the levels on the way back up
    /// install nothing and hold no MSHR for it, and the level whose
    /// prefetcher issued it counts it as dropped and clears the flag.
    pub(super) pf_dropped: bool,
    /// The slices of a sliced L3 (interleaved by line address; see
    /// [`super::coherence`]): a slice's prefetches go to their home slice.
    pub(super) l3_slices: Vec<usize>,
    /// The on-chip interconnect between the cores, the L3 slices and
    /// (optionally) the memory controllers (see [`super::noc`]).
    pub(super) noc: Option<Box<super::noc::Noc>>,
    /// The bytes the store being simulated writes, `(first byte, mask)`
    /// (see [`MemSystem::store_from`]); `None`: a whole line.
    pub(super) store_bytes: Option<(Addr, u128)>,
    /// The bytes of the write-back in progress when it writes only part of
    /// its line, `(first byte, mask)` as `store_bytes` (see
    /// [`MemSystem::writeback`]); `None`: the whole line.
    pub(super) wb_bytes: Option<(Addr, u128)>,
    /// The latest cycle a write to DRAM posted since it was last taken is
    /// accepted (`Dram::write`): how long the write-back that caused it,
    /// and the miss that evicted its line, wait for room in the buffers.
    pub(super) wb_accept: Cycle,
    /// Writing every dirty line back at once (`write_back_dirty`): nothing
    /// waits for those writes, so their acceptance is not asked.
    pub(super) wb_flush: bool,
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
            pf_dropped: false,
            l3_slices: Vec::new(),
            uncore: None,
            xbar: None,
            demand_misses: 0,
            prefetch_misses: 0,
            noc: None,
            store_bytes: None,
            wb_bytes: None,
            wb_accept: 0,
            wb_flush: false,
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

    /// A store of `bytes` bytes at `addr` (0: a whole line) made at cache
    /// `node`, as [`MemSystem::access`] with a write: a level that does not
    /// fetch on a write miss knows which bytes of the line it holds.
    pub fn store(&mut self, node: usize, addr: Addr, bytes: u32, pc: Addr, now: Cycle) -> Cycle {
        // (A mask covers up to 128 bytes: a longer store writes whole lines.)
        if (1..=128).contains(&bytes) {
            self.store_bytes = Some((self.phys_addr(addr), u128::MAX >> (128 - bytes)));
        }
        let t = self.access(node, addr, AccessKind::Write, pc, now);
        self.store_bytes = None;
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
        // (No entry held: no map probe, the usual case of a hit.)
        let inflight = if c.mshr_n == 0 { None } else { c.mshr.get(&line) };
        if let Some((ready, below)) =
            inflight.and_then(|v| v.iter().find(|e| e.ready > start)).map(|e| (e.ready, e.depth as u64))
        {
            let mut trigger = false;
            // A store merging into a miss whose line is gone (see below).
            let mut lost = false;
            if demand {
                c.stats.misses += 1;
                c.stats.mshr_merges += 1;
                self.demand_misses += 1 + below;
                let found = c.find(line);
                lost = write && found.is_none();
                if let Some(i) = found {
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
            let done = ready.max(start + hit_lat);
            // A miss installs its line at once, so a later fill of the set
            // may already have replaced it while its data is in flight: a
            // store merging then finds no line to mark dirty. The line, as
            // the fill brings it and the stores that merge write it, is
            // written back to the next level when the data arrives: once
            // per miss, unless the next level no longer holds it dirty.
            if lost {
                self.moved_dirty = false;
                return self.write_back_merged(node, line, start, done);
            }
            // The line moves up; its dirty bit travels with the reply (kept
            // apart from this level's own prefetches, which use the same
            // channel).
            let handed = moves_up && self.caches[node].invalidate(line).unwrap_or(false);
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
            if write && !c.partial.is_empty() {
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
        // A prefetch, this level's or one sent down by an upper level, waits
        // for an MSHR in the prefetch queue, and is dropped when that queue
        // is full or it would wait more than `PREFETCH_HORIZON` for its MSHR.
        // An upper level's prefetch dropped here (or further down) installs
        // nothing on the way back (see `MemSystem::pf_dropped`).
        let mut pf_slot = None;
        if !demand {
            let slot = c.mshr_slot(start, floor);
            if slot > start && (slot - start > PREFETCH_HORIZON || c.prefetch_queue_full(start, PREFETCH_QUEUE)) {
                if is_prefetch {
                    c.stats.dropped_prefetches += 1;
                } else {
                    self.pf_dropped = true;
                }
                return start;
            }
            pf_slot = Some(slot);
        }
        if is_prefetch {
            // Counted as issued once the levels below took it.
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
            // The store completes once the write-back it causes is accepted.
            let done = start + hit_lat;
            let outer = std::mem::take(&mut self.wb_accept);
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
                // Forwarded with the bytes it writes.
                self.wb_bytes = cover;
                self.writeback_to(node, next, line_base, line_bytes, done);
                self.wb_bytes = None;
            }
            let accept = std::mem::replace(&mut self.wb_accept, outer);
            self.wb_accept = self.wb_accept.max(accept);
            self.maybe_prefetch(node, addr, pc, now, false);
            return done.max(accept);
        }
        let slot = match pf_slot {
            Some(s) => s,
            None => c.mshr_slot(start, floor),
        };
        let before = if demand { self.demand_misses } else { self.prefetch_misses };
        let ready =
            self.fetch_line(node, next, line_base, line_bytes, pc, slot + hit_lat, is_prefetch || upper_prefetch);
        if !demand && self.pf_dropped {
            // A level below dropped the prefetch: no MSHR, nothing installed.
            if is_prefetch {
                self.pf_dropped = false;
                self.caches[node].stats.dropped_prefetches += 1;
                return start;
            }
            return start + hit_lat;
        }
        let after = if demand { self.demand_misses } else { self.prefetch_misses };
        let depth = after.wrapping_sub(before).min(u8::MAX as u64) as u8;
        // A dirty line handed up by an exclusive level below.
        let dirty_below = std::mem::take(&mut self.moved_dirty);
        let c = &mut self.caches[node];
        // The entry is held over [slot, ready): move it later if that would
        // hold more than `mshrs` entries at some cycle.
        let (mut slot, mut ready) = c.mshr_fit(slot, ready);
        // A prefetch that would be held from further than the horizon ahead
        // is dropped as well (unless it brought a dirty line up).
        if !demand && !dirty_below && slot - start > PREFETCH_HORIZON {
            if is_prefetch {
                c.stats.dropped_prefetches += 1;
            } else {
                self.pf_dropped = true;
            }
            return start;
        }
        if is_prefetch {
            c.stats.prefetches += 1;
            c.throttle.issued();
        }
        let req_time = slot + hit_lat;
        if !moves_up {
            if refill {
                // The fill completes the line, which keeps its dirty bit.
                c.partial.remove(&line);
                if dirty_below {
                    if let Some(i) = c.find(line) {
                        c.lines[i].dirty = true;
                    }
                }
            } else if let Some(v) = c.install(&fill, write || dirty_below) {
                // The fill (and its MSHR) waits for the write-back of the
                // line it replaces to be accepted.
                let outer = std::mem::take(&mut self.wb_accept);
                self.evicted(node, v, req_time);
                let accept = std::mem::replace(&mut self.wb_accept, outer);
                self.wb_accept = self.wb_accept.max(accept);
                if accept > ready {
                    (slot, ready) = self.caches[node].mshr_fit(slot, accept);
                }
            }
        }
        let c = &mut self.caches[node];
        if demand {
            c.stats.mshr_stall_cycles += slot - start;
        }
        c.mshr_push(MshrEntry { line, alloc: slot, ready, prefetch: !demand, depth, written_back: false });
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
        if demand {
            self.maybe_prefetch(node, addr, pc, now, true);
        }
        ready
    }

    /// A store at `start` merged into the miss of `line` in cache `node`,
    /// whose line a later fill had replaced: write the line back to the
    /// next level when the data arrives at `done`, unless that was booked
    /// for the miss already and the next level still holds it dirty.
    /// Returns when the store completes.
    #[cold]
    #[inline(never)]
    fn write_back_merged(&mut self, node: usize, line: u64, start: Cycle, done: Cycle) -> Cycle {
        let c = &self.caches[node];
        let (next, lb, base) = (c.next, c.line_bytes(), line << c.line_shift);
        let held = next.is_some_and(|n| self.caches[n].is_dirty(base) == Some(true));
        let c = &mut self.caches[node];
        let e = c.mshr.get_mut(&line).and_then(|v| v.iter_mut().find(|e| e.ready > start)).expect("merged entry");
        if std::mem::replace(&mut e.written_back, true) && held {
            return done;
        }
        c.stats.writebacks += 1;
        let outer = std::mem::take(&mut self.wb_accept);
        self.writeback_to(node, next, base, lb, done);
        let accept = std::mem::replace(&mut self.wb_accept, outer);
        self.wb_accept = self.wb_accept.max(accept);
        done.max(accept)
    }

    /// Cache `node` replaced line `victim` (`dirty` if modified) at `now`:
    /// an inclusive cache invalidates its copies above, then the line goes
    /// down: to an exclusive next level always, else only when dirty.
    fn evicted(&mut self, node: usize, v: Victim, now: Cycle) {
        let dirty = v.dirty;
        let c = &self.caches[node];
        let (next, shift, lb) = (c.next, c.line_shift, c.line_bytes());
        let addr = v.line << shift;
        let upper_dirty = c.cfg.inclusion == Inclusion::Inclusive && self.back_invalidate(node, addr, lb);
        if dirty || upper_dirty {
            self.caches[node].stats.writebacks += 1;
            // A partly valid line carries its valid bytes down (an upper
            // level's dirty copy makes it whole).
            self.wb_bytes = v.valid.filter(|_| !upper_dirty && lb <= 128).map(|m| (addr, m));
            self.writeback_to(node, next, addr, lb, now);
            self.wb_bytes = None;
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
    /// critical path). A write of part of the line (`wb_bytes`: a store
    /// forwarded by a no-write-allocate level, or a partly valid line
    /// evicted by a write-validate level) that misses follows this level's
    /// `write_miss`: fetch the line, allocate it partly valid, or forward
    /// the write.
    pub(super) fn writeback(&mut self, node: usize, addr: Addr, now: Cycle) {
        let cover = self.wb_bytes.take();
        let c = &mut self.caches[node];
        let start = c.reserve_port(now, self.floor);
        c.stats.writes += 1;
        c.stats.accesses += 1;
        let line = c.line_addr(addr);
        let lm = match cover {
            Some((a, m)) => c.store_mask(line, a, m),
            None => c.full_mask(),
        };
        if let Some(i) = c.find(line) {
            // A write-back hit marks the line dirty without promoting it: the
            // line has just left the upper level, which says nothing about
            // its reuse (as in ChampSim's replacement policies).
            c.stats.hits += 1;
            c.lines[i].dirty = true;
            if !c.partial.is_empty() {
                c.note_store(line, lm, false);
            }
            return;
        }
        c.stats.misses += 1;
        c.stats.writeback_misses += 1;
        let wb = LineAccess { line, pc: 0, prefetch: false, writeback: true };
        if lm != c.full_mask() {
            match c.cfg.write_miss {
                WriteMiss::Fetch => return self.writeback_fill(node, line, start),
                WriteMiss::NoAllocate => {
                    let (next, lb, base) = (c.next, c.line_bytes(), line << c.line_shift);
                    self.wb_bytes = cover;
                    self.writeback_to(node, next, base, lb, start);
                    self.wb_bytes = None;
                    return;
                }
                WriteMiss::Validate => {
                    let v = c.install(&wb, true);
                    c.note_store(line, lm, true);
                    if let Some(v) = v {
                        self.evicted(node, v, start);
                    }
                    return;
                }
            }
        }
        // Write-backs of whole lines never need a fetch.
        if let Some(v) = c.install(&wb, true) {
            self.evicted(node, v, start);
        }
    }

    /// A write of part of a line that missed in write-allocate cache
    /// `node` at `start`: the line is fetched from the next level (with an
    /// MSHR, as any miss; nothing waits for it) and installed dirty.
    fn writeback_fill(&mut self, node: usize, line: u64, start: Cycle) {
        let floor = self.floor;
        let c = &mut self.caches[node];
        let (next, lb, hit) = (c.next, c.line_bytes(), c.cfg.hit_latency as Cycle);
        let base = line << c.line_shift;
        let slot = c.mshr_slot(start, floor);
        // Not a demand access of the requester: its miss counts stay.
        let (dm, pm) = (self.demand_misses, self.prefetch_misses);
        let ready = self.fetch_line(node, next, base, lb, 0, slot + hit, false);
        let depth = (self.demand_misses - dm).min(u8::MAX as u64) as u8;
        (self.demand_misses, self.prefetch_misses) = (dm, pm);
        self.moved_dirty = false;
        let c = &mut self.caches[node];
        let (slot, ready) = c.mshr_fit(slot, ready);
        let v = c.install(&LineAccess { line, pc: 0, prefetch: false, writeback: true }, true);
        if let Some(v) = v {
            self.evicted(node, v, slot + hit);
        }
        self.caches[node].mshr_push(MshrEntry {
            line,
            alloc: slot,
            ready,
            prefetch: false,
            depth,
            written_back: false,
        });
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
        let mut addrs: Vec<(Addr, Option<u128>)> = Vec::new();
        let partial = &c.partial;
        for l in c.lines.iter_mut().filter(|l| l.tag != INVALID && l.dirty) {
            l.dirty = false;
            let valid = if partial.is_empty() { None } else { partial.get(&l.tag).copied() };
            addrs.push((l.tag << shift, valid));
        }
        c.stats.writebacks += addrs.len() as u64;
        // Address order: the DRAM sees the lines of a row together.
        addrs.sort_unstable();
        self.wb_flush = true;
        for &(a, valid) in &addrs {
            self.wb_bytes = valid.filter(|_| lb <= 128).map(|m| (a, m));
            self.writeback_to(node, next, a, lb, now);
            self.wb_bytes = None;
        }
        self.wb_flush = false;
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

    /// Write `bytes` bytes at `addr` from cache `node` to its next level
    /// (or DRAM) at `now`, as a write-back of part of the line: the write
    /// half of a read-modify-write whose line [`MemSystem::mark_dirty`] no
    /// longer found (a later fill replaced it while its data was in flight).
    pub fn write_back_bytes(&mut self, node: usize, addr: Addr, bytes: u32, now: Cycle) {
        let addr = self.phys_addr(addr);
        let c = &mut self.caches[node];
        let (next, lb) = (c.next, c.line_bytes());
        let base = c.line_addr(addr) << c.line_shift;
        c.stats.writebacks += 1;
        let bytes = bytes.clamp(1, 128);
        if bytes < lb {
            let mask = if bytes == 128 { u128::MAX } else { (1u128 << bytes) - 1 };
            self.wb_bytes = Some((addr, mask));
        }
        self.writeback_to(node, next, base, lb, now);
        self.wb_bytes = None;
    }

    /// Invalidate every line of cache `node` (its contents only: misses in
    /// flight keep their MSHRs). Dirty lines are dropped, so this is meant
    /// for write-through caches.
    pub fn invalidate_all(&mut self, node: usize) {
        self.caches[node].drop_all_lines();
    }

    /// Bring every cache's `mshr_peak_live` and `mshr_overruns` up to date
    /// (see [`Cache::settle_mshr_stats`]); call before reading them.
    pub fn settle_mshr_stats(&mut self) {
        for c in &mut self.caches {
            c.settle_mshr_stats();
        }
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
        self.reset_timing_at(0);
    }

    /// [`MemSystem::reset_timing`] for a timeline that goes on at cycle `t`
    /// (no request comes earlier); the DRAM rows kept open are open there.
    pub fn reset_timing_at(&mut self, t: Cycle) {
        for c in &mut self.caches {
            c.mshr_clear();
            c.ports = Calendar::new(c.cfg.ports);
        }
        self.dram.reset_timing_at(t);
        if let Some(x) = &mut self.xbar {
            x.reset_timing();
        }
        self.floor = t;
        self.dram.floor = t;
        if let Some(u) = self.uncore.as_mut() {
            u.reset_timing();
        }
        if let Some(n) = self.noc.as_mut() {
            n.reset_timing();
        }
    }
}

/// One step of the sweep of MSHR allocations (`alloc` 1) and releases.
#[inline]
fn sweep_count(live: &mut u32, peak: &mut u32, over: &mut u64, alloc: u8, n: u32) {
    if alloc == 1 {
        *live += 1;
        *peak = (*peak).max(*live);
        *over += (*live > n) as u64;
    } else {
        *live = live.saturating_sub(1);
    }
}

/// Every MSHR entry the caches of this thread book while a trace is on,
/// for tests that sweep the true live count over a whole run.
#[cfg(test)]
pub(crate) mod mshr_trace {
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    use crate::types::Cycle;

    type Trace = BTreeMap<String, (u32, Vec<(Cycle, Cycle)>)>;

    thread_local! {
        static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
    }

    /// Start recording (forgetting any earlier trace).
    pub fn start() {
        TRACE.with(|t| *t.borrow_mut() = Some(BTreeMap::new()));
    }

    pub(super) fn record(name: &str, mshrs: u32, a: Cycle, r: Cycle) {
        TRACE.with(|t| {
            if let Some(m) = t.borrow_mut().as_mut() {
                m.entry(name.to_string()).or_insert_with(|| (mshrs, Vec::new())).1.push((a, r));
            }
        });
    }

    /// Stop recording. Per cache name: its MSHRs, the entries booked, the
    /// most live at one cycle and the cycles with more than the MSHRs live.
    pub fn stop() -> Vec<(String, u32, usize, usize, Cycle)> {
        let m = TRACE.with(|t| t.borrow_mut().take()).unwrap_or_default();
        m.into_iter()
            .map(|(name, (mshrs, entries))| {
                let mut ev: Vec<(Cycle, i64)> = entries.iter().flat_map(|&(a, r)| [(a, 1), (r, -1)]).collect();
                ev.sort_unstable(); // a release at a cycle sorts before an allocation there
                let (mut live, mut peak, mut over, mut last) = (0i64, 0i64, 0, 0);
                for &(t, d) in &ev {
                    if live > mshrs as i64 {
                        over += t - last;
                    }
                    live += d;
                    peak = peak.max(live);
                    last = t;
                }
                (name, mshrs, entries.len(), peak as usize, over)
            })
            .collect()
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

    /// The most of `entries` (`(alloc, ready)`) live at once over `[a, r)`,
    /// by a sweep.
    fn live_peak(entries: &[(Cycle, Cycle)], a: Cycle, r: Cycle) -> usize {
        let mut ev: Vec<(Cycle, i32)> = Vec::new();
        for &(ai, ri) in entries {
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

    /// The MSHR rule by definition over every entry ever booked: from
    /// `now`, step to the completion that leaves `n - 1` of the live
    /// entries, until fewer than `n` are live.
    fn slot_by_scan(entries: &[(Cycle, Cycle)], n: usize, now: Cycle) -> Cycle {
        let mut t = now;
        loop {
            let mut live: Vec<Cycle> = entries.iter().filter(|&&(a, r)| a <= t && r > t).map(|&(_, r)| r).collect();
            if live.len() < n {
                return t;
            }
            let k = live.len() - n;
            t = *live.select_nth_unstable(k).1;
        }
    }

    /// The exact cap by definition over every entry ever booked: the
    /// earliest `a' >= a` from which an entry of `len` cycles keeps every
    /// cycle below `n` live entries (it is `a`, or a cycle an entry
    /// completes).
    fn fit_by_scan(entries: &[(Cycle, Cycle)], n: usize, a: Cycle, len: Cycle) -> Cycle {
        let mut cands: Vec<Cycle> = entries.iter().map(|&(_, r)| r).filter(|&r| r > a).collect();
        cands.push(a);
        cands.sort_unstable();
        cands.into_iter().find(|&t| live_peak(entries, t, t + len) < n).expect("a fit after the last completion")
    }

    /// Random misses: bursts and quiet stretches, a share requested ahead
    /// of the others (`ahead`) or behind them, as the timing models make
    /// them, with the floor (no request before it) trailing the requests.
    /// Checks each slot and each fit against the definitions over every
    /// entry booked (not only those the cache still holds), the statistics
    /// against a sweep, and returns them (and how many misses were moved to
    /// fit).
    fn mshr_run(mshrs: u32, n_req: u64, ahead: bool, lat: u64) -> (Cache, u64, bool, u64) {
        let mut c = Cache::new(CacheConfig { mshrs, ..Default::default() }, None);
        let n = mshrs as usize;
        let mut seed = 12345u64 + mshrs as u64;
        let mut rnd = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let (mut now, mut waits, mut peak, mut indexed, mut moved, mut treed) = (1000, 0, 0, false, 0, 0u64);
        let mut all: Vec<(Cycle, Cycle)> = Vec::new();
        for i in 0..n_req {
            now += if (i / 500) % 2 == 0 { rnd(2) } else { rnd(80) };
            // Requests behind `now` come at most 29 cycles behind it.
            let floor = now - 29;
            let at = match rnd(8) {
                0 | 1 if ahead => now + rnd(400),
                2 if ahead => now - rnd(30),
                _ => now,
            };
            // The sweeps only need the entries still live at the floor.
            all.retain(|&(_, r)| r > floor);
            let want = slot_by_scan(&all, n, at);
            let slot = c.mshr_slot(at, floor);
            assert_eq!(slot, want, "{mshrs} MSHRs, request {i} at {at}");
            waits += (slot > at) as u64;
            let len = 20 + rnd(lat);
            let want = fit_by_scan(&all, n, slot, len);
            let (alloc, ready) = c.mshr_fit(slot, slot + len);
            assert_eq!((alloc, ready), (want, want + len), "{mshrs} MSHRs, request {i} at {at}: fit");
            moved += (alloc > slot) as u64;
            let before = live_peak(&all, alloc, ready);
            assert!(before < n, "{mshrs} MSHRs, request {i}: {before} live");
            peak = peak.max(before + 1);
            c.mshr_push(MshrEntry { line: rnd(64), alloc, ready, prefetch: false, depth: 1, written_back: false });
            c.settle_mshr_stats();
            all.push((alloc, ready));
            indexed |= c.mshr_many;
            // With many held, the moved misses were placed by the tree.
            if alloc > slot && c.mshr_many {
                treed += c.mshr_occ.as_deref().is_some_and(|o| slot >= o.base) as u64;
            }
            assert_eq!(c.stats.mshr_overruns, 0, "{mshrs} MSHRs, request {i}");
            assert_eq!(c.stats.mshr_peak_live, peak as u64, "{mshrs} MSHRs, request {i}");
        }
        assert!(mshrs < 256 || !ahead || treed > 100, "{mshrs} MSHRs: {treed} misses placed by the tree");
        (c, waits, indexed, moved)
    }

    /// A store that writes part of a line and goes down (forwarded by a
    /// no-write-allocate level, or a partly valid line a write-validate
    /// level writes back) follows the write-miss policy of the level it
    /// reaches: write-allocate fetches the rest of the line, write-validate
    /// keeps it partly valid, no-write-allocate forwards it.
    #[test]
    fn partial_writes_follow_the_lower_level_write_miss_policy() {
        use WriteMiss::*;
        let lines = 64u64;
        for (l1wm, l2wm) in [(NoAllocate, Fetch), (Validate, Fetch), (Validate, Validate), (NoAllocate, NoAllocate)] {
            let mut m = MemSystem::new(DramConfig::default());
            let l2 = m.add_cache(
                CacheConfig { name: "l2".into(), size_kb: 256, write_miss: l2wm, ..Default::default() },
                None,
            );
            let l1 = m.add_cache(
                CacheConfig { name: "l1".into(), size_kb: 32, write_miss: l1wm, ..Default::default() },
                Some(l2),
            );
            let mut t = 0;
            let mut step = || {
                t += 2000;
                t
            };
            for i in 0..lines {
                let t = step();
                m.advance(t);
                m.store(l1, 0x10_0000 + i * 64, 8, 0, t);
            }
            // Write the partly valid lines of a write-validate L1 back.
            let t = step();
            m.advance(t);
            m.write_back_dirty(l1, t);
            let label = format!("{l1wm:?} L1, {l2wm:?} L2");
            assert_eq!(m.caches[l2].stats.writeback_misses, lines, "{label}");
            // A write-allocate L2 fetched the lines; the others did not.
            let fetched = if l2wm == Fetch { lines } else { 0 };
            assert_eq!(m.dram.stats.reads, fetched, "{label}");
            for i in 0..lines {
                let t = step();
                m.advance(t);
                m.access(l1, 0x10_0000 + i * 64 + 8, AccessKind::Read, 0, t);
            }
            // Every line's unwritten bytes come from DRAM once.
            assert_eq!(m.dram.stats.reads, lines, "{label}");
            assert!(m.caches[l2].partial.is_empty(), "{label}: the reads completed the lines");
        }
        // Whole-line stores need no fetch anywhere.
        let mut m = MemSystem::new(DramConfig::default());
        let l2 = m.add_cache(CacheConfig { name: "l2".into(), size_kb: 256, ..Default::default() }, None);
        let l1 = m.add_cache(CacheConfig { name: "l1".into(), write_miss: NoAllocate, ..Default::default() }, Some(l2));
        for i in 0..lines {
            m.store(l1, i * 64, 0, 0, i * 1000);
        }
        assert_eq!(m.dram.stats.reads, 0);
    }

    #[test]
    fn mshr_bookkeeping_stays_bounded_when_the_mshrs_never_fill() {
        // A long stream of misses that never fills the MSHRs (the usual CPU
        // case): the completions kept for the waits must not pile up.
        let (mut m, l1) = sys();
        let mut t = 0;
        let mut most = 0;
        for i in 0..200_000u64 {
            m.advance(t);
            t = m.access(l1, 0x100_0000 + i * 64, AccessKind::Read, 0, t) + 1;
            for c in &m.caches {
                most = most.max(c.soon.len());
            }
        }
        assert_eq!(m.caches[l1].stats.misses, 200_000);
        assert!(most <= 2 * 16 + 64 + 1, "`soon` grew to {most} entries");
    }

    #[test]
    fn time_ordered_misses_never_hold_more_than_the_mshrs() {
        for mshrs in [1, 2, 8, 64, 300] {
            let (mut c, waits, indexed, moved) = mshr_run(mshrs, 3000, false, 400);
            assert!(indexed || mshrs < 256, "{mshrs} MSHRs: indexed while many are held");
            assert!(waits > 100, "{mshrs} MSHRs: the bursts filled them ({waits} waits)");
            assert_eq!(moved, 0, "{mshrs} MSHRs: in time order nothing is booked ahead");
            assert_eq!(c.stats.mshr_overruns, 0);
            assert_eq!(c.stats.mshr_peak_live, mshrs as u64);
            c.mshr_expire(u64::MAX);
            assert!(
                c.mshr_ix.is_none() && !c.mshr_many && c.mshr_full.is_empty() && c.mshr_n == 0,
                "{mshrs} MSHRs: tracking stops"
            );
        }
    }

    #[test]
    fn misses_out_of_time_order_never_hold_more_than_the_mshrs() {
        for (mshrs, lat) in [(1, 400), (2, 400), (8, 400), (64, 400), (260, 3000)] {
            let (c, waits, indexed, moved) = mshr_run(mshrs, 3000, true, lat);
            assert!(waits > 0 && moved > 0, "{mshrs} MSHRs: {waits} waits, {moved} moved");
            assert!(indexed || mshrs < 256, "{mshrs} MSHRs: indexed while many are held");
            assert_eq!(c.stats.mshr_overruns, 0);
            assert!(c.stats.mshr_peak_live <= mshrs as u64);
        }
    }

    /// Whole runs that book misses out of time order, the cases that once
    /// overran the cap: a wide out-of-order core streaming through memory
    /// (an older load issued after younger ones booked ahead, with and
    /// without a deep prefetcher) and a GPU whose CUs each take hundreds of
    /// misses at once. Every entry booked, swept over time, never has more
    /// than the MSHRs live at a cycle, and the statistics say what the
    /// sweep says.
    #[test]
    fn whole_runs_never_hold_more_than_the_mshrs() {
        use crate::sim::{Program, Simulation};
        let check =
            |what: &str, trace: &[(String, u32, usize, usize, Cycle)], stats: &dyn Fn(&str) -> Option<CacheStats>| {
                let mut booked = 0;
                for (name, mshrs, entries, peak, over) in trace {
                    assert!(
                        peak <= &(*mshrs as usize),
                        "{what}: {name} had {peak} of {mshrs} MSHRs live ({over} cycles over)"
                    );
                    if let Some(s) = stats(name) {
                        assert_eq!((s.mshr_peak_live, s.mshr_overruns), (*peak as u64, 0), "{what}: {name}");
                    }
                    booked += entries;
                }
                assert!(booked > 1000, "{what}: {booked} entries booked");
            };
        let stream = format!("{}/../../examples/bin/x86/mem-stream", env!("CARGO_MANIFEST_DIR"));
        for degree in [None, Some(8)] {
            let mut cfg = crate::config::preset("ooo-large").unwrap();
            if let Some(d) = degree {
                cfg.set("mem.l1d.prefetcher.degree", &d.to_string()).unwrap();
            }
            cfg.sim.max_insts = 150_000;
            let mut sim = Simulation::new(cfg, &Program::from_file(&stream).unwrap(), &[]).unwrap();
            mshr_trace::start();
            sim.run().unwrap();
            let trace = mshr_trace::stop();
            let caches = &sim.mem.caches;
            check(&format!("mem-stream, prefetch degree {degree:?}"), &trace, &|n| {
                caches.iter().find(|c| c.cfg.name == n).map(|c| c.stats.clone())
            });
            let l1d = trace.iter().find(|t| t.0 == "l1d").expect("the L1D booked misses");
            assert_eq!(l1d.3, l1d.1 as usize, "the stream fills the L1D's MSHRs");
        }
        let k = crate::gpu::Gpu::assemble(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/gpu/vector_add.simt"
        )))
        .unwrap();
        for preset in ["research-medium", "edu-small"] {
            let mut cfg = crate::gpu::config::preset(preset).unwrap();
            cfg.host_threads = 1;
            let mshrs = cfg.l1.mshrs as usize;
            let mut g = crate::gpu::Gpu::new(cfg).unwrap();
            let n = 1u32 << 17;
            let (a, b, c) = (g.alloc(4 * n as u64), g.alloc(4 * n as u64), g.alloc(4 * n as u64));
            mshr_trace::start();
            let s = g.launch(&k, [n / 256, 1, 1], [256, 1, 1], &[a as u32, b as u32, c as u32, n]).unwrap();
            let trace = mshr_trace::stop();
            check(&format!("vector_add on {preset}"), &trace, &|_| None);
            let l1_peak = trace.iter().filter(|t| t.0.starts_with("l1d.sm")).map(|t| t.3).max().expect("L1 misses");
            assert_eq!(l1_peak, mshrs, "{preset}: the CUs fill their L1 MSHRs");
            assert_eq!((s.l1.mshr_peak_live, s.l1.mshr_overruns), (l1_peak as u64, 0), "{preset}");
        }
        // A strided gather (a line per lane) on one or four LD/ST units per
        // CU: the units wait for the L1's own MSHRs, so the cap holds
        // however many send misses.
        let gather = crate::gpu::Gpu::assemble(
            ".kernel gather
            ld.arg r0, [0]
            ld.arg r1, [1]
            ld.arg r2, [2]
            mov r3, %lid.x
            mov r4, %wgid.x
            mov r5, %wgsize.x
            mad.u32 r6, r4, r5, r3
            mul.u32 r7, r6, r2
            shl r7, r7, 2
            add r7, r7, r0
            ld.global.u32 r8, [r7]
            shl r9, r6, 2
            add r9, r9, r1
            st.global.u32 [r9], r8
            exit",
        )
        .unwrap();
        for units in [1, 4] {
            let mut cfg = crate::gpu::config::preset("research-medium").unwrap();
            (cfg.host_threads, cfg.ldst.units) = (1, units);
            let mshrs = cfg.l1.mshrs as usize;
            let mut g = crate::gpu::Gpu::new(cfg).unwrap();
            let n = 1u32 << 15;
            let (a, b) = (g.alloc(4 * 8 * n as u64), g.alloc(4 * n as u64));
            mshr_trace::start();
            let s = g.launch(&gather, [n / 256, 1, 1], [256, 1, 1], &[a as u32, b as u32, 8]).unwrap();
            let trace = mshr_trace::stop();
            check(&format!("gather on {units} LD/ST units"), &trace, &|_| None);
            let l1_peak = trace.iter().filter(|t| t.0.starts_with("l1d.sm")).map(|t| t.3).max().expect("L1 misses");
            assert_eq!(l1_peak, mshrs, "{units} units fill the L1 MSHRs");
            assert_eq!((s.l1.mshr_peak_live, s.l1.mshr_overruns), (l1_peak as u64, 0), "{units} units");
        }
    }

    /// The cap over CPU runs that book misses out of time order in more
    /// ways: tiny MSHR counts under deep prefetchers, and multi-core runs
    /// with coherence and a sliced L3 on a mesh or a ring. The statistics
    /// agree with the trace.
    #[test]
    fn cpu_runs_with_few_mshrs_and_coherence_never_overrun() {
        use crate::sim::{Program, Simulation};
        let root = format!("{}/../../examples/bin/riscv", env!("CARGO_MANIFEST_DIR"));
        type Case<'a> = (&'a str, u32, bool, Vec<(&'a str, &'a str)>, &'a str, Vec<&'a str>);
        let cases: Vec<Case> = vec![
            (
                "ooo-large",
                1,
                false,
                vec![
                    ("mem.l1d.mshrs", "3"),
                    ("mem.l2.mshrs", "5"),
                    ("mem.l3.mshrs", "7"),
                    ("mem.l1d.prefetcher", r#"{"kind":"stream","degree":8,"distance":32,"streams":16}"#),
                ],
                "mem-stream",
                vec![],
            ),
            (
                "ooo-medium",
                1,
                false,
                vec![
                    ("mem.l1d.mshrs", "2"),
                    ("mem.l2.mshrs", "3"),
                    ("mem.l2.prefetcher", r#"{"kind":"next_line","degree":8}"#),
                ],
                "mem-spmv",
                vec![],
            ),
            ("inorder-dual", 1, false, vec![("mem.l1d.mshrs", "1"), ("mem.l2.mshrs", "2")], "mem-stream", vec![]),
            (
                "ooo-medium",
                4,
                true,
                vec![
                    ("mem.noc.topology", "mesh"),
                    ("mem.l3.mshrs", "6"),
                    ("mem.l2.mshrs", "4"),
                    ("mem.l1d.mshrs", "3"),
                ],
                "par-stream",
                vec![],
            ),
            (
                "ooo-medium",
                4,
                true,
                vec![
                    ("mem.noc.topology", "ring"),
                    ("mem.noc.mc_placement", "corners"),
                    ("mem.dram.channels", "2"),
                    ("mem.l3.mshrs", "5"),
                ],
                "mt-psum",
                vec!["4", "20000"],
            ),
        ];
        for (preset, cores, mt, sets, prog, args) in cases {
            let mut cfg = crate::config::preset(preset).unwrap();
            cfg.cores = cores;
            cfg.sim.multithreaded = mt;
            for (k, v) in &sets {
                cfg.set(k, v).unwrap_or_else(|e| panic!("{k}={v}: {e}"));
            }
            cfg.sim.max_insts = 200_000;
            let mut argv = vec!["prog".to_string()];
            argv.extend(args.iter().map(|s| s.to_string()));
            let mut sim = Simulation::new(cfg, &Program::from_file(&format!("{root}/{prog}")).unwrap(), &argv).unwrap();
            mshr_trace::start();
            sim.run().unwrap();
            let trace = mshr_trace::stop();
            for (name, mshrs, _, peak, over) in &trace {
                assert!(
                    *peak <= *mshrs as usize,
                    "{preset} {prog}: {name} had {peak} of {mshrs} live ({over} cycles over)"
                );
                if let Some(c) = sim.mem.caches.iter().find(|c| &c.cfg.name == name) {
                    assert_eq!(
                        (c.stats.mshr_peak_live, c.stats.mshr_overruns),
                        (*peak as u64, 0),
                        "{preset} {prog}: {name}"
                    );
                }
            }
        }
    }

    /// Write-backs to DRAM wait for room in its write queue: a stream of
    /// stores to new lines with write-validate or no-write-allocate caches
    /// (no reads to throttle it) runs at the bus's rate, one 64-byte
    /// write per line at 8 bytes a cycle, and never books the bus far
    /// ahead of the run.
    #[test]
    fn write_streams_wait_for_the_dram_write_queue() {
        use crate::sim::{Program, Simulation};
        let lines = 40_000;
        let src = format!(
            "_start:\n  li t0, 0x40000000\n  li t6, {lines}\nloop:\n  sd t3, 0(t0)\n  addi t0, t0, 64\n  addi t6, t6, -1\n\
             bnez t6, loop\n  li a0, 0\n  li a7, 93\n  ecall\n"
        );
        for wm in ["validate", "no_allocate"] {
            let mut cfg = crate::config::preset("inorder-scalar").unwrap();
            for (k, v) in [
                ("mem.l1d.prefetcher.kind", "none"),
                ("mem.l2.prefetcher.kind", "none"),
                ("mem.dram.t_refi", "0"),
                ("mem.l1d.write_miss", wm),
                ("mem.l2.write_miss", wm),
            ] {
                cfg.set(k, v).unwrap();
            }
            assert_eq!(cfg.mem.dram.bytes_per_cycle, 8.0, "the test assumes an 8 B/cycle bus");
            let st = Simulation::new(cfg, &Program::RiscvAsm(src.clone()), &[]).unwrap().run().unwrap();
            let d = &st.dram;
            assert!(d.writes > lines / 2, "{wm}: {} writes", d.writes);
            let per_write = st.cycles as f64 / d.writes as f64;
            assert!(per_write > 7.5, "{wm}: {per_write:.2} cycles per 64-byte write");
            assert!(
                d.bus_busy_cycles <= st.cycles + 1024,
                "{wm}: bus busy {} in {} cycles",
                d.bus_busy_cycles,
                st.cycles
            );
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
            let s = c.mshr_slot(at, 0);
            let (s, r) = c.mshr_fit(s, s + lat);
            c.mshr_push(MshrEntry { line, alloc: s, ready: r, prefetch: false, depth: 1, written_back: false });
            c.settle_mshr_stats();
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
        // A miss requested before a booking ahead finds the MSHR free at its
        // cycle, but would still be in flight when the booking allocates: it
        // waits for the booking to complete. A shorter one fits before it.
        let mut c = Cache::new(CacheConfig { mshrs: 1, ..Default::default() }, None);
        assert_eq!(push(&mut c, 1, 500, 100), 500);
        assert_eq!(push(&mut c, 2, 450, 70), 600, "[450, 520) overlaps [500, 600)");
        assert_eq!(push(&mut c, 3, 460, 10), 460, "[460, 470) fits before 500");
        assert_eq!(push(&mut c, 4, 470, 40), 670, "no gap of 40 before 670");
        assert_eq!((c.stats.mshr_peak_live, c.stats.mshr_overruns), (1, 0));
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

    /// The out-of-order case of streaming loads on a wide core: a miss
    /// simulated after misses booked ahead of its cycle (an older load that
    /// waited for its address, issued after younger ones) finds a free MSHR
    /// at its cycle, but its data would arrive after the bookings allocate.
    /// It waits for a stretch with a free MSHR as long as its latency, so
    /// the MSHRs are never oversubscribed, at any level.
    #[test]
    fn misses_resolved_out_of_order_never_oversubscribe_the_mshrs() {
        let mut m = MemSystem::new(DramConfig::default());
        let l2 = m.add_cache(CacheConfig { name: "l2".into(), size_kb: 256, mshrs: 8, ..Default::default() }, None);
        let l1 = m.add_cache(CacheConfig { name: "l1".into(), mshrs: 4, ports: 4, ..Default::default() }, Some(l2));
        // Four younger misses booked first, 300 cycles ahead.
        for i in 0..4u64 {
            m.access(l1, 0x10_0000 + i * 64, AccessKind::Read, 0, 300);
        }
        // An older miss, simulated now: its DRAM latency runs past 300.
        let lat = m.access(l1, 0x20_0000, AccessKind::Read, 0, 250);
        let first = {
            let mut m = MemSystem::new(DramConfig::default());
            let l2 = m.add_cache(CacheConfig { name: "l2".into(), size_kb: 256, mshrs: 8, ..Default::default() }, None);
            let l1 = m.add_cache(CacheConfig { name: "l1".into(), mshrs: 4, ports: 4, ..Default::default() }, Some(l2));
            m.access(l1, 0x20_0000, AccessKind::Read, 0, 250) - 250
        };
        assert!(first > 50, "a miss to DRAM takes longer than the 50 cycles to the bookings ({first})");
        assert!(lat > 300 + first, "waited for the bookings ahead: data at {lat}, alone {}", 250 + first);
        m.settle_mshr_stats();
        let s = &m.caches[l1].stats;
        assert_eq!((s.mshr_peak_live, s.mshr_overruns), (4, 0));
        assert!(s.mshr_stall_cycles > 0);

        // A random stream with a quarter of the misses booked ahead.
        let mut m = MemSystem::new(DramConfig::default());
        let l2 = m.add_cache(CacheConfig { name: "l2".into(), size_kb: 256, mshrs: 8, ..Default::default() }, None);
        let l1 = m.add_cache(CacheConfig { name: "l1".into(), mshrs: 4, ports: 4, ..Default::default() }, Some(l2));
        let mut seed = 7u64;
        let mut rnd = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let mut now = 0;
        for i in 0..4000u64 {
            now += rnd(6);
            let at = if rnd(4) == 0 { now + rnd(200) } else { now };
            m.access(l1, (i * 64) ^ (rnd(4) << 20), AccessKind::Read, 0, at);
        }
        m.settle_mshr_stats();
        for (c, n) in [(l1, 4), (l2, 8)] {
            let s = &m.caches[c].stats;
            assert_eq!(s.mshr_overruns, 0, "{}", m.caches[c].cfg.name);
            assert!(s.mshr_peak_live <= n, "{}: {} live", m.caches[c].cfg.name, s.mshr_peak_live);
            assert!(s.mshr_stall_cycles > 0);
        }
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

#[cfg(test)]
#[path = "cache_dirty_tests.rs"]
mod dirty_tests;
