//! Timing model of a memory hierarchy: set-associative caches with MSHRs,
//! replacement policies, prefetchers and a banked open-page DRAM model.
//!
//! The model is *latency-returning*: an access made at cycle `t` returns
//! the cycle at which its data is available. Contention is modelled through
//! MSHR occupancy (miss-under-miss limits, hit-on-miss merging), per-cache
//! port bandwidth, DRAM bank state and timing constraints (tRCD, tRP, tCAS,
//! tRAS, tRRD, tFAW, tCCD), a DRAM write queue and channel bus occupancy.
//!
//! Resources are tracked with per-cycle reservation calendars so requests
//! that arrive out of time order (common in a latency-returning model, e.g.
//! a miss that waited for an MSHR) are handled correctly.

use serde::{Deserialize, Serialize};

use super::calendar::Calendar;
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
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DramConfig {
    /// Column access (row hit) latency in core cycles.
    pub t_cas: u32,
    /// Row activate latency in core cycles.
    pub t_rcd: u32,
    /// Precharge latency in core cycles.
    pub t_rp: u32,
    /// Minimum time a row stays open after activation (activate -> precharge).
    pub t_ras: u32,
    /// Minimum spacing of activates to different banks of a channel.
    pub t_rrd: u32,
    /// Window in which at most four activates may be issued per channel.
    pub t_faw: u32,
    /// Minimum spacing of column commands to the same bank.
    pub t_ccd: u32,
    pub banks: u32,
    pub row_bytes: u32,
    /// Data bandwidth of *each channel* in bytes per core cycle.
    pub bytes_per_cycle: f64,
    pub channels: u32,
    /// Address interleaving granularity across channels (bytes).
    pub interleave_bytes: u32,
    /// Fixed controller + interconnect overhead in cycles (split request/response).
    pub overhead: u32,
    /// Write-queue high watermark *per channel*: posted writes are buffered
    /// and, once a channel holds this many, drained in a row-sorted burst down
    /// to half of it. Writes that hit an open row of an idle bank are issued
    /// right away (opportunistic drain).
    pub write_queue: u32,
}

impl Default for DramConfig {
    fn default() -> Self {
        // Roughly DDR4-3200 (single channel) behind a 3 GHz core.
        DramConfig {
            t_cas: 42,
            t_rcd: 42,
            t_rp: 42,
            t_ras: 96,
            t_rrd: 15,
            t_faw: 90,
            t_ccd: 8,
            banks: 16,
            row_bytes: 8192,
            bytes_per_cycle: 8.0,
            channels: 1,
            interleave_bytes: 256,
            overhead: 30,
            write_queue: 32,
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

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct DramStats {
    pub reads: u64,
    pub writes: u64,
    pub row_hits: u64,
    pub row_misses: u64,
    pub row_conflicts: u64,
    /// Total read latency (request to data) in cycles.
    pub total_latency: u64,
    pub bus_busy_cycles: u64,
    pub bytes: u64,
    pub write_drains: u64,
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
    /// The entries as sorted (ready, alloc, line) triples, and their sorted
    /// allocation times (kept in step with `mshr`, for `mshr_slot`).
    mshr_by_ready: Vec<(Cycle, Cycle, u64)>,
    mshr_allocs: Vec<Cycle>,
    /// Port reservations per cycle.
    ports: Calendar,
    stride_table: Vec<(u64, u64, i64, u8)>, // (pc tag, last addr, stride, confidence)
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
            mshr_by_ready: Vec::new(),
            mshr_allocs: Vec::new(),
            ports: Calendar::new(cfg.ports),
            stride_table: vec![(INVALID, 0, 0, 0); stride_entries],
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
            let first = by_ready.partition_point(|&(r, _, _)| r <= t);
            let live = allocs.partition_point(|&a| a <= t) - first;
            if live < n {
                break;
            }
            // Wait until (live - n + 1) of the live misses have completed:
            // the (live - n)-th smallest completion among the live misses.
            let k = live - n;
            t = by_ready[first..]
                .iter()
                .filter(|&&(_, a, _)| a <= t)
                .nth(k)
                .map(|&(r, _, _)| r)
                .expect("live misses are among the pending ones");
        }
        t
    }

    /// Free the entries whose data arrived by `now`.
    #[inline]
    fn mshr_expire(&mut self, now: Cycle) {
        if self.mshr_by_ready.first().is_some_and(|&(r, _, _)| r <= now) {
            let k = self.mshr_by_ready.partition_point(|&(r, _, _)| r <= now);
            let mut gone: Vec<Cycle> = Vec::with_capacity(k);
            for &(_, a, line) in &self.mshr_by_ready[..k] {
                gone.push(a);
                if let Some(v) = self.mshr.get_mut(&line) {
                    v.retain(|e| e.ready > now);
                    if v.is_empty() {
                        self.mshr.remove(&line);
                    }
                }
            }
            // Remove the expired allocation times in one merge pass (both
            // sequences are sorted; equal values are interchangeable).
            gone.sort_unstable();
            let mut j = 0;
            self.mshr_allocs.retain(|&a| {
                if j < gone.len() && gone[j] == a {
                    j += 1;
                    false
                } else {
                    true
                }
            });
            self.mshr_by_ready.drain(..k);
            self.mshr_n -= k;
        }
    }

    fn mshr_push(&mut self, e: MshrEntry) {
        debug_assert!(e.ready >= e.alloc);
        let key = (e.ready, e.alloc);
        let i = self.mshr_by_ready.partition_point(|&(r, a, _)| (r, a) <= key);
        self.mshr_by_ready.insert(i, (e.ready, e.alloc, e.line));
        let j = self.mshr_allocs.partition_point(|&x| x <= e.alloc);
        self.mshr_allocs.insert(j, e.alloc);
        self.mshr.entry(e.line).or_default().push(e);
        self.mshr_n += 1;
    }

    fn mshr_clear(&mut self) {
        self.mshr.clear();
        self.mshr_n = 0;
        self.mshr_by_ready.clear();
        self.mshr_allocs.clear();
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

/// Activates remembered per channel for tRRD / tFAW checks.
const ACT_HISTORY: usize = 16;
const NO_ACT: Cycle = Cycle::MAX;

#[derive(Clone, Copy, Default)]
struct BankState {
    open_row: Option<u64>,
    /// Cycle of the last activate (for tRAS).
    act: Cycle,
    /// Time of the latest state change applied (requests older than this
    /// are timed without modifying the row state).
    state_time: Cycle,
}

#[derive(Clone)]
pub struct Dram {
    pub cfg: DramConfig,
    banks: Vec<BankState>,
    /// Command/data occupancy per bank.
    bank_cal: Vec<Calendar>,
    /// Data-bus occupancy per channel, in bytes per cycle.
    bus: Vec<Calendar>,
    /// Recently booked activate times per channel (tRRD / tFAW), a ring of
    /// the last `ACT_HISTORY` bookings. Requests are not booked in time order,
    /// so constraints are checked against the activates near the candidate
    /// time, not against the most recently booked ones.
    acts: Vec<[Cycle; ACT_HISTORY]>,
    act_pos: Vec<usize>,
    /// Posted writes per channel.
    write_q: Vec<Vec<(Addr, u32)>>,
    /// No request arrives before this cycle (see [`MemSystem::advance`]).
    floor: Cycle,
    pub stats: DramStats,
}

impl Dram {
    pub fn new(cfg: DramConfig) -> Self {
        let ch = cfg.channels.max(1) as usize;
        let nb = cfg.banks.max(1) as usize * ch;
        let bw = cfg.bytes_per_cycle.max(1.0).round() as u32;
        Dram {
            banks: vec![BankState::default(); nb],
            bank_cal: (0..nb).map(|_| Calendar::new(1)).collect(),
            bus: (0..ch).map(|_| Calendar::new(bw)).collect(),
            acts: vec![[NO_ACT; ACT_HISTORY]; ch],
            act_pos: vec![0; ch],
            write_q: vec![Vec::new(); ch],
            floor: 0,
            stats: DramStats::default(),
            cfg,
        }
    }

    /// Decode an address into (channel, global bank index, row).
    #[inline]
    fn map(&self, addr: Addr) -> (usize, usize, u64) {
        let il = self.cfg.interleave_bytes.max(64) as u64;
        let channels = self.cfg.channels.max(1) as u64;
        let banks = self.cfg.banks.max(1) as u64;
        let chunk = addr / il;
        let ch = chunk % channels;
        let local = chunk / channels;
        let chunks_per_row = (self.cfg.row_bytes as u64 / il).max(1);
        let row_group = local / chunks_per_row;
        // Hashed bank rotation: consecutive row groups go to consecutive banks,
        // offset by a hash of the row, so strided streams spread across banks
        // and two streams a fixed distance apart do not persistently land in
        // the same bank (digit-XOR folding cancels for some distances).
        let row = row_group / banks;
        let mut h = row.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h = (h ^ (h >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 29;
        let bank = row_group.wrapping_add(h) % banks;
        (ch as usize, (ch * banks + bank) as usize, row)
    }

    /// Earliest activate time >= `t` on channel `ch` that keeps tRRD (no
    /// other activate closer than `t_rrd`) and tFAW (at most four activates in
    /// any `t_faw` window) against the activates booked around it.
    fn act_slot(&self, ch: usize, t: Cycle, t_rrd: Cycle, t_faw: Cycle) -> Cycle {
        let acts = &self.acts[ch];
        let valid = |c: Cycle| {
            let mut near = [0u64; ACT_HISTORY + 1];
            let mut n = 0;
            for &a in acts.iter() {
                if a == NO_ACT {
                    continue;
                }
                if a.abs_diff(c) < t_rrd {
                    return false;
                }
                if a.abs_diff(c) < t_faw {
                    near[n] = a;
                    n += 1;
                }
            }
            if n < 4 {
                return true;
            }
            near[n] = c;
            n += 1;
            let near = &mut near[..n];
            near.sort_unstable();
            // Any five consecutive activates spanning less than tFAW violate it.
            near.windows(5).all(|w| w[4] - w[0] >= t_faw)
        };
        if valid(t) {
            return t;
        }
        // The earliest valid time is `t` or just clears some booked activate.
        let mut cands: Vec<Cycle> =
            acts.iter().filter(|&&a| a != NO_ACT).flat_map(|&a| [a + t_rrd, a + t_faw]).filter(|&c| c > t).collect();
        cands.sort_unstable();
        cands
            .into_iter()
            .find(|&c| valid(c))
            .unwrap_or_else(|| acts.iter().filter(|&&a| a != NO_ACT).max().map_or(t, |&m| m.max(t) + t_rrd.max(t_faw)))
    }

    /// Issue one column access; returns (data-ready cycle at the pins).
    fn column(&mut self, addr: Addr, bytes: u32, write: bool, now: Cycle) -> Cycle {
        let (ch, b, row) = self.map(addr);
        let cfg = &self.cfg;
        let (t_cas, t_rcd, t_rp, t_ras, t_rrd, t_faw, t_ccd) = (
            cfg.t_cas as u64,
            cfg.t_rcd as u64,
            cfg.t_rp as u64,
            cfg.t_ras as u64,
            cfg.t_rrd as u64,
            cfg.t_faw as u64,
            cfg.t_ccd.max(1) as u64,
        );
        let xfer = (bytes as f64 / cfg.bytes_per_cycle.max(0.01)).ceil() as u32;
        let st = self.banks[b];
        let in_order = now >= st.state_time;
        let hit = st.open_row == Some(row);
        self.bank_cal[b].set_floor(self.floor);
        self.bus[ch].set_floor(self.floor);
        // Commands start once the bank is free.
        let s0 = self.bank_cal[b].first_free(now);
        let col = t_ccd.max(xfer as u64).max(1);
        let (start, act_time, lat_extra) = if hit {
            self.stats.row_hits += 1;
            (self.bank_cal[b].reserve_span(s0, col as u32), 0, 0)
        } else {
            // Precharge (on a conflict) cannot start before tRAS has elapsed;
            // the activate then respects tRRD / tFAW on this channel.
            let mut pre = s0;
            if st.open_row.is_some() {
                self.stats.row_conflicts += 1;
                pre = pre.max(st.act + t_ras);
            } else {
                self.stats.row_misses += 1;
            }
            let ready = pre + if st.open_row.is_some() { t_rp } else { 0 };
            let act = self.act_slot(ch, ready, t_rrd, t_faw);
            // The bank is busy from the precharge through the column slot.
            let occ = (act - pre) + t_rcd + col;
            let start = self.bank_cal[b].reserve_span(pre, occ as u32);
            let act_time = act + (start - pre);
            let a = &mut self.acts[ch];
            a[self.act_pos[ch]] = act_time;
            self.act_pos[ch] = (self.act_pos[ch] + 1) % ACT_HISTORY;
            (act_time, act_time, t_rcd)
        };
        let activated = !hit;
        if in_order {
            let s = &mut self.banks[b];
            if activated {
                s.act = act_time;
            }
            s.open_row = Some(row);
            s.state_time = now;
        }
        let data_ready = start + lat_extra + t_cas;
        let bus_done = self.bus[ch].reserve_amount(data_ready, bytes.max(1));
        self.stats.bus_busy_cycles += xfer as u64;
        self.stats.bytes += bytes as u64;
        let _ = write;
        bus_done
    }

    /// Read `bytes` at `addr` requested at `now`; returns completion cycle.
    pub fn access(&mut self, addr: Addr, bytes: u32, write: bool, now: Cycle) -> Cycle {
        if write {
            self.write(addr, bytes, now);
            return now + self.cfg.overhead as u64;
        }
        let half = self.cfg.overhead as u64 / 2;
        let done = self.column(addr, bytes, false, now + half) + half;
        self.stats.reads += 1;
        self.stats.total_latency += done - now;
        done
    }

    /// Post a write. Writes are buffered per channel and drained in
    /// row-sorted bursts between a high and a low watermark, so reads keep
    /// priority and the row switches between read and write streams are
    /// amortized over a batch (write batching, as in FR-FCFS controllers).
    /// A write to the open row of a bank that is idle at that moment costs
    /// one column slot and disturbs no read stream, so it is issued at once.
    pub fn write(&mut self, addr: Addr, bytes: u32, now: Cycle) {
        self.stats.writes += 1;
        let (ch, b, row) = self.map(addr);
        let at = now + self.cfg.overhead as u64 / 2;
        let st = self.banks[b];
        if st.open_row == Some(row) && at >= st.state_time && self.bank_cal[b].first_free(at) == at {
            self.column(addr, bytes, true, at);
            return;
        }
        self.write_q[ch].push((addr, bytes));
        let high = self.cfg.write_queue.max(1) as usize;
        if self.write_q[ch].len() >= high {
            self.drain_writes(ch, now, high / 2);
        }
    }

    fn drain_writes(&mut self, ch: usize, now: Cycle, keep: usize) {
        if self.write_q[ch].len() <= keep {
            return;
        }
        self.stats.write_drains += 1;
        let n = self.write_q[ch].len() - keep;
        let mut batch: Vec<(Addr, u32)> = self.write_q[ch].drain(..n).collect();
        // Schedule row-hit-friendly: group by bank/row.
        batch.sort_by_key(|&(a, _)| {
            let (_, b, r) = self.map(a);
            (b, r)
        });
        let half = self.cfg.overhead as u64 / 2;
        for (a, bytes) in batch {
            self.column(a, bytes, true, now + half);
        }
    }

    pub fn reset_timing(&mut self) {
        let bw = self.cfg.bytes_per_cycle.max(1.0).round() as u32;
        for c in self.bank_cal.iter_mut() {
            *c = Calendar::new(1);
        }
        for c in self.bus.iter_mut() {
            *c = Calendar::new(bw);
        }
        for b in self.banks.iter_mut() {
            b.act = 0;
            b.state_time = 0;
        }
        for a in self.acts.iter_mut() {
            *a = [NO_ACT; ACT_HISTORY];
        }
    }
}

/// A tree of caches terminating in DRAM.
#[derive(Clone)]
pub struct MemSystem {
    pub caches: Vec<Cache>,
    pub dram: Dram,
    /// No request will arrive before this cycle (see [`MemSystem::advance`]).
    floor: Cycle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccessKind {
    Read,
    Write,
    Fetch,
}

impl MemSystem {
    pub fn new(dram: DramConfig) -> Self {
        MemSystem { caches: Vec::new(), dram: Dram::new(dram), floor: 0 }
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
                        trigger = true;
                    }
                    if write {
                        c.lines[i].dirty = true;
                    }
                }
            }
            let done = ready.max(start + hit_lat);
            if trigger {
                self.maybe_prefetch(node, addr, pc, now, true);
            }
            return done;
        }
        if let Some(i) = c.find(line) {
            let mut trigger = false;
            if demand {
                c.stats.hits += 1;
                if c.lines[i].prefetched {
                    c.stats.useful_prefetches += 1;
                    c.lines[i].prefetched = false;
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
                if !miss_or_tag {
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
    fn dram_row_hits_have_higher_bandwidth_than_conflicts() {
        let cfg = DramConfig::default();
        let row = cfg.row_bytes as u64;
        // Same row: sequential lines.
        let mut d = Dram::new(cfg.clone());
        let mut last = 0;
        for i in 0..100u64 {
            last = last.max(d.access(i * 64 % row, 64, false, i));
        }
        let seq_bw = 100.0 * 64.0 / last as f64;
        // Same bank, different rows every access.
        let mut d = Dram::new(cfg.clone());
        let target = d.map(0).1;
        let conflicting: Vec<u64> = (0..).map(|k: u64| k * row).filter(|&a| d.map(a).1 == target).take(100).collect();
        let mut last2 = 0;
        for (i, &a) in conflicting.iter().enumerate() {
            last2 = last2.max(d.access(a, 64, false, i as u64));
        }
        let conf_bw = 100.0 * 64.0 / last2 as f64;
        assert!(seq_bw > 4.0 * conf_bw, "row hits {seq_bw:.2} B/cyc vs conflicts {conf_bw:.2} B/cyc");
        assert!(seq_bw <= cfg.bytes_per_cycle + 1e-9);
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
    fn dram_activate_limits_follow_time_not_booking_order() {
        // A request booked first but far in the future must not delay an
        // earlier request to another bank through tRRD / tFAW.
        let cfg = DramConfig::default();
        let mut d = Dram::new(cfg.clone());
        let far = d.access(0, 64, false, 100_000);
        assert!(far > 100_000);
        let other = (1..).map(|k: u64| k * cfg.row_bytes as u64).find(|&a| d.map(a).1 != d.map(0).1).unwrap();
        let t = d.access(other, 64, false, 0);
        // overhead + tRCD + tCAS + burst on a closed bank.
        let burst = (64.0 / cfg.bytes_per_cycle).ceil() as u64;
        let expect = cfg.overhead as u64 + cfg.t_rcd as u64 + cfg.t_cas as u64 + burst;
        assert_eq!(t, expect, "an idle bank must not wait for a later booking");
    }

    #[test]
    fn dram_tfaw_limits_activates_per_window() {
        let cfg = DramConfig { t_rrd: 1, t_faw: 100, ..DramConfig::default() };
        let mut d = Dram::new(cfg.clone());
        // Five row misses to five different banks at the same time: the
        // fifth activate waits for the tFAW window.
        let mut banks = std::collections::BTreeSet::new();
        let addrs: Vec<u64> =
            (0..).map(|k: u64| k * cfg.row_bytes as u64).filter(|&a| banks.insert(d.map(a).1)).take(5).collect();
        let t: Vec<u64> = addrs.iter().map(|&a| d.access(a, 64, false, 0)).collect();
        assert!(t[..4].iter().all(|&x| x < t[0] + 4 * 8 + 4), "first four overlap: {t:?}");
        assert!(t[4] >= t[0] + 100, "fifth activate must respect tFAW: {t:?}");
    }

    #[test]
    fn dram_reads_keep_pace_with_an_aliased_write_stream() {
        // Reads and writes to rows that share banks (buffers 4 GiB apart), at a
        // third of the peak bandwidth: the stream must keep up. Before the
        // fix, booking-order activates and bank spans reserved across tFAW
        // waits made it take twice the arrival time and grow without bound.
        let cfg = DramConfig {
            t_cas: 40,
            t_rcd: 40,
            t_rp: 40,
            t_ras: 60,
            t_rrd: 8,
            t_faw: 40,
            t_ccd: 4,
            banks: 16,
            row_bytes: 2048,
            bytes_per_cycle: 16.0,
            channels: 4,
            interleave_bytes: 256,
            overhead: 80,
            write_queue: 64,
        };
        let mut d = Dram::new(cfg);
        let n = 4000u64;
        let mut last = 0;
        for i in 0..n {
            last = last.max(d.access(i * 32, 32, false, 3 * i));
            d.access((1 << 32) + i * 32, 32, true, 3 * i);
        }
        assert!(last < 3 * n + 1500, "stream finished at {last}, arrivals end at {}", 3 * n);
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
}
