//! Out-of-order superscalar core model.
//!
//! Pipeline: fetch (two-level BTB with a bubble for main-BTB targets,
//! direction/RAS/indirect prediction, L1I, fetch blocks, taken-branch
//! limits) → decode pipe (fixed latency) → rename /
//! dispatch (ROB, unified issue queue, load/store queues, physical register
//! pressure, serialization) → issue/select (oldest-first, functional-unit
//! pools with latency/initiation interval) → execute (memory disambiguation
//! with conservative / store-set / oracle policies, store-to-load
//! forwarding, cache hierarchy) → commit (in order, store buffer drain).
//!
//! The model is functional-first: it consumes the correct-path micro-op
//! stream. By default a branch misprediction blocks fetch until the branch
//! resolves (wrong-path instructions occupy no resources but their cycles
//! are fully charged). With `wrong_path`, fetch instead follows the
//! predicted path: the frontend executes it speculatively (see
//! [`crate::isa::Frontend::spec_enter`]), its micro-ops flow through the
//! window and the caches like any other, and they are squashed, and the
//! frontend and predictor state restored, when the branch resolves.
//! Memory-order violations squash the offending load and every younger
//! micro-op, which are then re-fetched exactly.
//!
//! Simplifications (each makes the core somewhat optimistic): no wrong-path
//! execution unless `wrong_path` is set; consumers of a load wake exactly when its data arrives (no
//! load-hit speculation or replay); a store issues once both its address and
//! its data are ready (no split store-address / store-data micro-ops); the
//! branch predictor and the fetch unit are coupled (no fetch target queue
//! running ahead; the fetch buffer hides frontend bubbles); functional units
//! are pools without issue ports (the dividers are separate pools); a load
//! may issue in the same cycle as the older store it waits for.
//!
//! Engine notes: the ROB is a power-of-two ring indexed by `id & mask`
//! (commit and squash move nothing), operand wakeup is event-driven
//! (producer → consumer lists, a wake heap and an age-ordered ready bitmap)
//! and the load/store queues are indexed by address block, so the cost per
//! cycle is independent of the window size.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use crate::bpred::{BranchUnit, Outcome};
use crate::config::{MemDepPolicy, OooConfig};
use crate::cpu::{covers, mem_level, overlaps, CoreMemPorts, FuTable, MissProbe, PcAcc, ThreadCtx};
use crate::mem::guest::FastMap;
use crate::mem::MemSystem;
use crate::pipeview::PipeView;
use crate::stats::{CoreActivity, CoreStats, PcProfile, ThreadStats};
use crate::types::*;

const NONE: u64 = u64::MAX;
const NOT_DONE: Cycle = Cycle::MAX;
const NWAIT: usize = 6;

#[derive(Clone)]
struct FetchEntry {
    uop: MicroOp,
    fetch_cycle: Cycle,
    ready: Cycle,
    mispredicted: bool,
    /// On the wrong path of an unresolved misprediction.
    wp: bool,
}

#[derive(Clone)]
struct Entry {
    uop: MicroOp,
    id: u64,
    issued: bool,
    complete: Cycle,
    stages: [Cycle; 6],
    mispredicted: bool,
    int_dsts: u8,
    fp_dsts: u8,
    vec_dsts: u8,
    /// Store id that forwarded to this load (NONE otherwise).
    fwd_from: u64,
    mem_lat: u32,
    /// Unissued producers still to wake this entry.
    pending: u8,
    /// Max completion cycle of already-issued producers.
    ready_at: Cycle,
    waiters: [u64; NWAIT],
    nwait: u8,
    /// Conditional branch macro-fused with the flag-setting instruction
    /// before it: the pair uses one rename and one commit slot.
    fused: bool,
    /// On the wrong path (never commits).
    wp: bool,
    /// Cache levels the load (or atomic) missed: 0 = L1 hit or forwarded.
    mem_depth: u8,
}

impl Entry {
    fn empty() -> Self {
        Entry {
            uop: MicroOp::default(),
            id: NONE,
            issued: false,
            complete: NOT_DONE,
            stages: [0; 6],
            mispredicted: false,
            int_dsts: 0,
            fp_dsts: 0,
            vec_dsts: 0,
            fwd_from: NONE,
            mem_lat: 0,
            pending: 0,
            ready_at: 0,
            waiters: [0; NWAIT],
            nwait: 0,
            fused: false,
            wp: false,
            mem_depth: 0,
        }
    }
}

#[inline]
fn blocks(m: MemInfo) -> std::ops::RangeInclusive<u64> {
    (m.addr >> 3)..=((m.addr + m.size.max(1) as u64 - 1) >> 3)
}

/// Hashed buckets of uop ids keyed by 8-byte address block. Bucket vectors
/// keep their capacity, so steady state performs no allocation. Collisions
/// only add candidates (callers re-check real overlap).
struct AddrIndex {
    buckets: Vec<Vec<u64>>,
    mask: usize,
}

impl AddrIndex {
    fn new(buckets: usize) -> Self {
        let b = buckets.next_power_of_two();
        AddrIndex { buckets: (0..b).map(|_| Vec::new()).collect(), mask: b - 1 }
    }
    #[inline]
    fn bucket(&self, blk: u64) -> usize {
        ((blk ^ (blk >> 11)) as usize) & self.mask
    }
    #[inline]
    fn add(&mut self, m: MemInfo, id: u64) {
        for blk in blocks(m) {
            let b = self.bucket(blk);
            self.buckets[b].push(id);
        }
    }
    #[inline]
    fn remove(&mut self, m: MemInfo, id: u64) {
        for blk in blocks(m) {
            let b = self.bucket(blk);
            let v = &mut self.buckets[b];
            if let Some(p) = v.iter().position(|&x| x == id) {
                v.swap_remove(p);
            }
        }
    }
    #[inline]
    fn for_each(&self, m: MemInfo, mut f: impl FnMut(u64)) {
        for blk in blocks(m) {
            for &id in &self.buckets[self.bucket(blk)] {
                f(id);
            }
        }
    }
}

#[inline]
fn is_fp(r: ArchReg) -> bool {
    (32..64).contains(&r)
}

/// RISC-V vector registers v0..v31.
#[inline]
fn is_vec(r: ArchReg) -> bool {
    (64..96).contains(&r)
}

/// Memory instructions between cyclic clears of the store-set table, so
/// stale dependences do not persist (Chrysos & Emer; gem5's default).
const SSIT_CLEAR_PERIOD: u64 = 250_000;

/// Store-set memory dependence predictor (Chrysos & Emer).
///
/// There is no explicit LFST: a load waits for every older unissued store of
/// its set, which is what the LFST achieves when the stores of a set issue in
/// order, and is conservative otherwise.
struct StoreSets {
    ssit: Vec<u32>, // pc hash -> set id (0 = none)
    next_id: u32,
    mem_ops: u64,
}

impl StoreSets {
    fn new() -> Self {
        StoreSets { ssit: vec![0; 4096], next_id: 1, mem_ops: 0 }
    }
    /// Count a dispatched load or store; clears the table periodically.
    #[inline]
    fn note_mem_op(&mut self) {
        self.mem_ops += 1;
        if self.mem_ops.is_multiple_of(SSIT_CLEAR_PERIOD) {
            self.ssit.fill(0);
        }
    }
    #[inline]
    fn idx(pc: Addr) -> usize {
        ((pc >> 1) ^ (pc >> 13)) as usize & 4095
    }
    #[inline]
    fn set_of(&self, pc: Addr) -> u32 {
        self.ssit[Self::idx(pc)]
    }
    fn train(&mut self, load_pc: Addr, store_pc: Addr) {
        let (li, si) = (Self::idx(load_pc), Self::idx(store_pc));
        let id = match (self.ssit[li], self.ssit[si]) {
            (0, 0) => {
                let id = self.next_id;
                self.next_id = self.next_id % 1_000_000 + 1;
                id
            }
            (0, s) => s,
            (l, _) => l,
        };
        self.ssit[li] = id;
        self.ssit[si] = id;
    }
}

pub struct OooCore {
    pub cfg: OooConfig,
    pub core_id: u32,
    pub thread: ThreadCtx,
    pub ports: CoreMemPorts,
    pub bpred: BranchUnit,
    fus: FuTable,
    fetch_q: VecDeque<FetchEntry>,
    rob: Vec<Entry>,
    mask: u64,
    head_id: u64,
    next_id: u64,
    /// Age-ordered ready bitmap over ROB slots.
    ready_bits: Vec<u64>,
    ready_count: usize,
    /// Entries whose operands become ready at a known future cycle.
    wake_heap: BinaryHeap<Reverse<(Cycle, u64)>>,
    /// Waiter overflow (producer, consumer) when an entry has > NWAIT consumers.
    wait_overflow: Vec<(u64, u64)>,
    /// Completion times of issued uops (for idle skipping).
    completions: BinaryHeap<Reverse<Cycle>>,
    iq_len: usize,
    st_index: AddrIndex,
    ld_index: AddrIndex,
    unissued_stores: usize,
    lq: VecDeque<u64>,
    sq: VecDeque<u64>,
    /// Committed stores waiting to write the L1D: (write done, address).
    store_buf: VecDeque<(Cycle, MemInfo)>,
    sb_last: Cycle,
    /// Stores started in cycle `sb_last` (at most `store_drain_width`).
    sb_started: u32,
    rat: Vec<u64>,
    int_inflight: u32,
    fp_inflight: u32,
    int_free: u32,
    fp_free: u32,
    vec_inflight: u32,
    vec_free: u32,
    /// The frontend has vector registers (64..96 are x86 temporaries otherwise).
    has_vregs: bool,
    /// Flags register sharing the physical entry of an integer result (x86).
    flags_reg: ArchReg,
    fetch_stall_until: Cycle,
    fetch_waiting_mispredict: bool,
    fetch_block_on: u64,
    badspec_until: Cycle,
    /// Dispatch-stall counter bumped in the last simulated cycle (0 = none),
    /// replayed for skipped idle cycles.
    last_stall: u8,
    /// Original misprediction flags of replayed uops (front = next fetched).
    replay_flags: std::collections::VecDeque<bool>,
    last_backend_block: bool,
    last_sb_full: bool,
    last_line: u64,
    /// Line an I-cache stall was waiting for, and when it arrives.
    pending_line: (u64, Cycle),
    serialize_inflight: u32,
    store_sets: StoreSets,
    pub pipeview: PipeView,
    pub stats: CoreStats,
    op_mix: [u64; OpClass::COUNT],
    rob_occ_acc: u64,
    iq_occ_acc: u64,
    /// Structure activity counters (occupancies, lane histograms).
    act: CoreActivity,
    load_lat_acc: u64,
    profile: Option<FastMap<Addr, PcAcc>>,
    scratch: Vec<u64>,
    pub last_commit: Cycle,
    pub done: bool,
    /// Committed branches that were renamed fused with the instruction
    /// before them: they used no rename slot (top-down `retiring`).
    fused_retired: u64,
    /// Fetching the wrong path of a misprediction (`cfg.wrong_path`).
    wp_active: bool,
    /// ROB id of that mispredicted branch once renamed (NONE before).
    wp_branch: u64,
    /// The wrong path's stop was counted.
    wp_stop_counted: bool,
    /// Cache levels on the L1D's path (for top-down memory levels).
    mem_levels: u8,
    /// The L1D's path through the hierarchy, built at the first load.
    probe: Option<MissProbe>,
    /// PC of the last mispredicted branch or squashed load (profile:
    /// bad-speculation cycles).
    last_badspec_pc: Addr,
}

impl OooCore {
    pub fn new(
        core_id: u32,
        cfg: OooConfig,
        thread: ThreadCtx,
        ports: CoreMemPorts,
        bpred: BranchUnit,
        pipeview_cap: usize,
        profile: bool,
    ) -> Self {
        // Architectural registers reserved out of the physical files.
        let int_free = cfg.int_phys_regs.saturating_sub(thread.fe.arch_int_regs()).max(1);
        let fp_free = cfg.fp_phys_regs.saturating_sub(thread.fe.arch_fp_regs()).max(1);
        let vec_free = cfg.vec_phys_regs.saturating_sub(thread.fe.arch_vec_regs()).max(1);
        let flags_reg = thread.fe.flags_reg().unwrap_or(REG_NONE);
        let cap = (cfg.rob_size.max(2) as usize).next_power_of_two().max(64);
        let idx_buckets = ((cfg.lq_size.max(cfg.sq_size) as usize) * 8).clamp(256, 1 << 16);
        OooCore {
            fus: FuTable::new(&cfg.fus),
            fetch_q: VecDeque::with_capacity(cfg.fetch_buffer as usize + 16),
            rob: vec![Entry::empty(); cap],
            mask: cap as u64 - 1,
            head_id: 0,
            next_id: 0,
            ready_bits: vec![0; cap.div_ceil(64)],
            ready_count: 0,
            wake_heap: BinaryHeap::with_capacity(cfg.iq_size as usize),
            wait_overflow: Vec::new(),
            completions: BinaryHeap::with_capacity(cfg.rob_size as usize),
            iq_len: 0,
            st_index: AddrIndex::new(idx_buckets),
            ld_index: AddrIndex::new(idx_buckets),
            unissued_stores: 0,
            lq: VecDeque::with_capacity(cfg.lq_size as usize),
            sq: VecDeque::with_capacity(cfg.sq_size as usize),
            store_buf: VecDeque::with_capacity(cfg.store_buffer as usize),
            sb_last: 0,
            sb_started: 0,
            rat: vec![NONE; MAX_ARCH_REGS],
            int_inflight: 0,
            fp_inflight: 0,
            int_free,
            fp_free,
            vec_inflight: 0,
            vec_free,
            has_vregs: thread.fe.arch_vec_regs() > 0,
            flags_reg,
            fetch_stall_until: 0,
            fetch_waiting_mispredict: false,
            fetch_block_on: NONE,
            badspec_until: 0,
            last_stall: 0,
            replay_flags: Default::default(),
            last_backend_block: false,
            last_sb_full: false,
            last_line: u64::MAX,
            pending_line: (u64::MAX, 0),
            serialize_inflight: 0,
            store_sets: StoreSets::new(),
            pipeview: PipeView::new(pipeview_cap),
            stats: CoreStats { core: core_id, model: "ooo".into(), ..Default::default() },
            op_mix: [0; OpClass::COUNT],
            rob_occ_acc: 0,
            iq_occ_acc: 0,
            act: CoreActivity {
                fetch_hist: CoreActivity::hist(cfg.fetch_width),
                rename_hist: CoreActivity::hist(cfg.rename_width),
                issue_hist: CoreActivity::hist(cfg.issue_width),
                commit_hist: CoreActivity::hist(cfg.commit_width),
                ..Default::default()
            },
            load_lat_acc: 0,
            profile: if profile { Some(Default::default()) } else { None },
            scratch: Vec::with_capacity(256),
            last_commit: 0,
            done: false,
            fused_retired: 0,
            wp_active: false,
            wp_branch: NONE,
            wp_stop_counted: false,
            mem_levels: 1,
            probe: None,
            last_badspec_pc: 0,
            core_id,
            cfg,
            thread,
            ports,
            bpred,
        }
    }

    #[inline(always)]
    fn entry(&self, id: u64) -> &Entry {
        &self.rob[(id & self.mask) as usize]
    }
    #[inline(always)]
    fn entry_mut(&mut self, id: u64) -> &mut Entry {
        let m = self.mask;
        &mut self.rob[(id & m) as usize]
    }
    #[inline(always)]
    fn in_rob(&self, id: u64) -> bool {
        id >= self.head_id && id < self.next_id
    }
    #[inline]
    pub fn rob_len(&self) -> usize {
        (self.next_id - self.head_id) as usize
    }

    #[inline]
    fn set_ready(&mut self, id: u64) {
        let s = (id & self.mask) as usize;
        let w = &mut self.ready_bits[s >> 6];
        let bit = 1u64 << (s & 63);
        if *w & bit == 0 {
            *w |= bit;
            self.ready_count += 1;
        }
    }
    #[inline]
    fn clear_ready(&mut self, id: u64) {
        let s = (id & self.mask) as usize;
        let w = &mut self.ready_bits[s >> 6];
        let bit = 1u64 << (s & 63);
        if *w & bit != 0 {
            *w &= !bit;
            self.ready_count -= 1;
        }
    }

    /// Ready entries in age order (bounded by `max`).
    fn ready_in_age_order(&self, out: &mut Vec<u64>, max: usize) {
        out.clear();
        if self.ready_count == 0 {
            return;
        }
        let cap = self.rob.len();
        let head = (self.head_id & self.mask) as usize;
        let len = self.rob_len();
        let mut found = 0;
        let mut off = 0usize;
        while off < len && found < self.ready_count && out.len() < max {
            let slot = (head + off) & (cap - 1);
            let word = self.ready_bits[slot >> 6] >> (slot & 63);
            if word == 0 {
                // Skip to the next word boundary.
                off += 64 - (slot & 63);
                continue;
            }
            let tz = word.trailing_zeros() as usize;
            off += tz;
            if off >= len {
                break;
            }
            out.push(self.head_id + off as u64);
            found += 1;
            off += 1;
        }
    }

    // ------------------------------------------------------------- commit
    fn commit(&mut self, now: Cycle, mem: &mut MemSystem) -> (usize, bool) {
        let mut n = 0;
        let mut slots = 0;
        let mut sb_full = false;
        while let Some(&(t, _)) = self.store_buf.front() {
            if t <= now {
                self.store_buf.pop_front();
            } else {
                break;
            }
        }
        while self.head_id < self.next_id {
            let id = self.head_id;
            // A fused branch retires in the slot of the instruction before it.
            let fused = self.entry(id).fused && n > 0;
            if slots >= self.cfg.commit_width as usize && !fused {
                break;
            }
            let (issued, complete, is_store) = {
                let e = self.entry(id);
                // An atomic performed its write at the head (see `issue`).
                (e.issued, e.complete, e.uop.class == OpClass::Store)
            };
            if !issued || complete > now {
                break;
            }
            if is_store {
                if self.store_buf.len() >= self.cfg.store_buffer.max(1) as usize {
                    sb_full = true;
                    self.stats.stalls.store_buffer_full += 1;
                    break;
                }
                let e = self.entry(id);
                let m = e.uop.mem.unwrap_or(MemInfo { addr: 0, size: 8 });
                let pc = e.uop.pc;
                // The store buffer writes up to `store_drain_width` stores
                // to the L1D per cycle, in program order.
                let start = if self.sb_last >= now && self.sb_started < self.cfg.store_drain_width.max(1) {
                    self.sb_started += 1;
                    self.sb_last
                } else {
                    self.sb_started = 1;
                    self.sb_last = now.max(self.sb_last + 1);
                    self.sb_last
                };
                let done = match self.profile.as_mut() {
                    Some(p) => {
                        let (done, depth) = self.ports.store_depth(mem, m.addr, pc, start);
                        p.entry(pc).or_default().miss(depth);
                        done
                    }
                    None => self.ports.store(mem, m.addr, pc, start),
                };
                self.store_buf.push_back((done, m));
            }
            self.head_id += 1;
            let e = &self.rob[(id & self.mask) as usize];
            debug_assert!(!e.wp, "a wrong-path micro-op reached commit");
            let uop = e.uop;
            if uop.is_load() {
                self.lq.pop_front();
                if let Some(m) = uop.mem {
                    self.ld_index.remove(m, id);
                }
                // Counted at commit so squashed executions are excluded.
                self.stats.loads += 1;
                self.load_lat_acc += e.mem_lat as u64;
                if e.fwd_from != NONE {
                    self.stats.store_forwards += 1;
                }
            }
            if uop.branch.is_some() && uop.class.is_ctrl() {
                self.bpred.commit(0, uop.pc);
            }
            if uop.is_store() {
                self.stats.stores += 1;
                self.sq.pop_front();
                if let Some(m) = uop.mem {
                    self.st_index.remove(m, id);
                }
            }
            self.int_inflight -= e.int_dsts as u32;
            self.fp_inflight -= e.fp_dsts as u32;
            self.vec_inflight -= e.vec_dsts as u32;
            if uop.serialize {
                self.serialize_inflight -= 1;
            }
            self.stats.uops += 1;
            if e.fused {
                self.fused_retired += 1;
            }
            if uop.last_uop {
                self.stats.insts += 1;
            }
            self.op_mix[uop.class.idx()] += 1;
            if let Some(p) = self.profile.as_mut() {
                let a = p.entry(uop.pc).or_default();
                if uop.first_uop() {
                    a.count += 1;
                }
                if uop.is_load() {
                    a.loads += 1;
                    a.load_lat += e.mem_lat as u64;
                    a.miss(e.mem_depth);
                }
                if e.mispredicted {
                    a.mispredicts += 1;
                }
            }
            if self.pipeview.enabled() {
                let e = &self.rob[(id & self.mask) as usize];
                let mut st = e.stages;
                st[5] = now;
                // A mispredicted branch redirects fetch when it completes.
                let (mp, ml) = (e.mispredicted.then_some(st[4]), e.mem_lat);
                self.pipeview.push(id, self.thread.tid, uop.seq, uop.pc, uop.uop_idx, uop.class, st, false, mp, ml);
            }
            n += 1;
            if !fused {
                slots += 1;
            }
        }
        if n > 0 {
            self.last_commit = now;
        } else if self.head_id < self.next_id {
            self.profile_head_stall(sb_full, 1);
        }
        (n, sb_full)
    }

    /// Charge `k` cycles in which nothing committed to the PC at the head of
    /// the window, by cause (per-PC profile).
    fn profile_head_stall(&mut self, sb_full: bool, k: u64) {
        if self.profile.is_none() {
            return;
        }
        let e = &self.rob[(self.head_id & self.mask) as usize];
        let cause = if sb_full {
            4
        } else if e.uop.is_load() && e.issued && e.fwd_from == NONE {
            mem_level(e.mem_depth, self.mem_levels)
        } else {
            5
        };
        let pc = e.uop.pc;
        if let Some(p) = self.profile.as_mut() {
            let a = p.entry(pc).or_default();
            a.stall += k;
            a.stall_by[cause] += k;
        }
    }

    // -------------------------------------------------------------- issue
    /// Wake the consumers of `id`, which completes at `complete`.
    fn wake_consumers(&mut self, id: u64, complete: Cycle) {
        let (ws, n) = {
            let e = self.entry(id);
            (e.waiters, e.nwait as usize)
        };
        let wake = |me: &mut Self, w: u64| {
            if !me.in_rob(w) {
                return;
            }
            let c = me.entry_mut(w);
            c.pending -= 1;
            c.ready_at = c.ready_at.max(complete);
            if c.pending == 0 {
                let r = c.ready_at;
                me.wake_heap.push(Reverse((r, w)));
            }
        };
        for &w in &ws[..n] {
            wake(self, w);
        }
        if !self.wait_overflow.is_empty() {
            let mut i = 0;
            while i < self.wait_overflow.len() {
                if self.wait_overflow[i].0 == id {
                    let (_, w) = self.wait_overflow.swap_remove(i);
                    wake(self, w);
                } else {
                    i += 1;
                }
            }
        }
    }

    fn issue(&mut self, now: Cycle, mem: &mut MemSystem, scratch: &mut Vec<u64>) -> usize {
        while let Some(&Reverse((t, id))) = self.wake_heap.peek() {
            if t > now {
                break;
            }
            self.wake_heap.pop();
            if self.in_rob(id) && !self.entry(id).issued {
                self.set_ready(id);
            }
        }
        if self.ready_count == 0 {
            return 0;
        }
        let width = self.cfg.issue_width as usize;
        // Examine at most a bounded number of ready candidates per cycle
        // (select logic scans oldest-first).
        // Select examines every ready entry (oldest first) up to the IQ size.
        self.ready_in_age_order(scratch, self.cfg.iq_size as usize + width);
        let mut issued = 0;
        let mut violation: Option<(u64, Cycle)> = None;
        for &id in scratch.iter() {
            if issued >= width {
                break;
            }
            let (class, serialize, is_load) = {
                let e = self.entry(id);
                (e.uop.class, e.uop.serialize, e.uop.is_load())
            };
            if (serialize || class == OpClass::Atomic) && id != self.head_id {
                continue;
            }
            // An atomic performs at the head once every older store has left
            // the store buffer (a locked RMW / AMO is a full barrier for
            // stores on x86-TSO and in common RISC-V implementations).
            if class == OpClass::Atomic && self.store_buf.iter().any(|&(t, _)| t > now) {
                continue;
            }
            let mut fwd = NONE;
            let mut sb_fwd = false;
            if is_load && class != OpClass::Atomic {
                match self.disambiguate(id) {
                    Some(f) => fwd = f,
                    None => continue,
                }
                // No older store in the window: committed stores still in the
                // store buffer forward their data, or block a partially
                // overlapping load until they have written the L1D.
                if fwd == NONE && !self.store_buf.is_empty() {
                    match self.store_buffer_lookup(id, now) {
                        Some(true) => sb_fwd = true,
                        Some(false) => continue,
                        None => {}
                    }
                }
            }
            let Some(lat) = self.fus.try_issue(class, now) else { continue };
            let uop = self.entry(id).uop;
            let complete = match class {
                OpClass::Load => {
                    let m = uop.mem.unwrap();
                    if fwd != NONE {
                        // Forwarding from the store queue takes about as long as
                        // an L1 hit, and cannot finish before the store data
                        // exists.
                        let sc = self.entry(fwd).complete;
                        (now + lat as u64 + self.cfg.store_forward_latency as u64).max(sc + 1)
                    } else if sb_fwd {
                        now + lat as u64 + self.cfg.store_forward_latency as u64
                    } else {
                        let (t, depth) = self.load_depth(mem, m.addr, uop.pc, now + lat as u64);
                        let e = self.entry_mut(id);
                        e.mem_depth = depth;
                        if e.wp {
                            self.count_wrong_path_load(depth);
                        }
                        t
                    }
                }
                OpClass::Atomic => {
                    // An AMO also writes memory: younger loads that bypassed
                    // it are memory-order violations.
                    if let Some(v) = self.check_violation(id) {
                        if violation.map(|(vid, _)| v < vid).unwrap_or(true) {
                            violation = Some((v, now + lat as u64));
                        }
                    }
                    let m = uop.mem.unwrap();
                    let (data, depth) = self.load_depth_x(mem, m.addr, uop.pc, now + lat as u64, true);
                    self.entry_mut(id).mem_depth = depth;
                    // The write hits the line just obtained and completes the
                    // read-modify-write in the cache, not via the store buffer.
                    self.ports.store(mem, m.addr, uop.pc, data);
                    data + 1
                }
                OpClass::Prefetch => {
                    // A software prefetch starts the line fill; nothing waits for it.
                    if let Some(m) = uop.mem {
                        if self.entry(id).wp {
                            let (_, depth) = self.load_depth(mem, m.addr, uop.pc, now + lat as u64);
                            self.count_wrong_path_load(depth);
                        } else {
                            self.ports.load(mem, m.addr, uop.pc, now + lat as u64);
                        }
                    }
                    now + lat as u64
                }
                OpClass::Store => {
                    // Address now known: detect younger loads that already
                    // executed with stale data.
                    if let Some(v) = self.check_violation(id) {
                        if violation.map(|(vid, _)| v < vid).unwrap_or(true) {
                            violation = Some((v, now + lat as u64));
                        }
                    }
                    now + lat as u64
                }
                _ => now + lat as u64,
            };
            let head = self.head_id;
            if self.entry(id).wp {
                self.stats.wrong_path.executed += 1;
            }
            let e = self.entry_mut(id);
            e.issued = true;
            e.complete = complete;
            e.stages[3] = now;
            e.stages[4] = complete;
            if is_load {
                // A store-buffer forward is from a committed store, older
                // than every store in the window.
                e.fwd_from = if sb_fwd { head - 1 } else { fwd };
                e.mem_lat = (complete - now) as u32;
                if let Some(m) = uop.mem {
                    self.ld_index.add(m, id);
                }
            }
            if uop.is_store() {
                self.unissued_stores -= 1;
            }
            self.clear_ready(id);
            self.completions.push(Reverse(complete));
            self.wake_consumers(id, complete);
            issued += 1;
        }
        self.iq_len -= issued;
        if let Some((load_id, when)) = violation {
            self.squash_from(load_id, when + self.cfg.mispredict_penalty as u64);
            self.stats.stalls.memory_order_violations += 1;
        }
        issued
    }

    /// A load from the L1D, and the number of cache levels it missed.
    #[inline]
    fn load_depth(&mut self, mem: &mut MemSystem, addr: Addr, pc: Addr, at: Cycle) -> (Cycle, u8) {
        self.load_depth_x(mem, addr, pc, at, false)
    }

    /// [`OooCore::load_depth`]; `exclusive` also takes ownership of the line
    /// (the read of an atomic read-modify-write).
    #[inline]
    fn load_depth_x(&mut self, mem: &mut MemSystem, addr: Addr, pc: Addr, at: Cycle, exclusive: bool) -> (Cycle, u8) {
        let load = |ports: &CoreMemPorts, mem: &mut MemSystem| {
            if exclusive {
                ports.load_exclusive(mem, addr, pc, at)
            } else {
                ports.load(mem, addr, pc, at)
            }
        };
        if self.ports.perfect {
            return (load(&self.ports, mem), 0);
        }
        let probe = match self.probe {
            Some(p) => p,
            None => {
                let p = MissProbe::new(mem, self.ports.l1d);
                self.mem_levels = p.levels();
                self.probe = Some(p);
                p
            }
        };
        let before = probe.snapshot(mem);
        let t = load(&self.ports, mem);
        (t, probe.depth_since(mem, before))
    }

    /// Decide whether a load may issue. `Some(store)` forwards from that
    /// store, `Some(NONE)` reads the cache, `None` must wait.
    fn disambiguate(&self, load_id: u64) -> Option<u64> {
        let le = self.entry(load_id);
        let lm = le.uop.mem.unwrap();
        if self.unissued_stores > 0 {
            match self.cfg.mem_dep {
                MemDepPolicy::Conservative => {
                    if self.sq.iter().take_while(|&&s| s < load_id).any(|&s| !self.entry(s).issued) {
                        return None;
                    }
                }
                MemDepPolicy::StoreSets => {
                    let lset = self.store_sets.set_of(le.uop.pc);
                    if lset != 0
                        && self.sq.iter().take_while(|&&s| s < load_id).any(|&s| {
                            let e = self.entry(s);
                            !e.issued && self.store_sets.set_of(e.uop.pc) == lset
                        })
                    {
                        return None;
                    }
                }
                MemDepPolicy::Oracle => {}
            }
        }
        // Youngest older store whose bytes overlap the load.
        let mut youngest = NONE;
        self.st_index.for_each(lm, |sid| {
            if sid < load_id && self.in_rob(sid) && (youngest == NONE || sid > youngest) {
                let sm = self.entry(sid).uop.mem.unwrap();
                if overlaps(sm.addr, sm.size, lm.addr, lm.size) {
                    youngest = sid;
                }
            }
        });
        if youngest == NONE {
            return Some(NONE);
        }
        let s = self.entry(youngest);
        if !s.issued {
            return match self.cfg.mem_dep {
                MemDepPolicy::Oracle | MemDepPolicy::Conservative => None,
                // Speculate past it; a violation is detected when it resolves.
                MemDepPolicy::StoreSets => Some(NONE),
            };
        }
        let sm = s.uop.mem.unwrap();
        if covers(sm.addr, sm.size, lm.addr, lm.size) {
            Some(youngest)
        } else {
            // Partial overlap: wait for the store to drain.
            None
        }
    }

    /// Youngest committed store still in the store buffer that overlaps the
    /// load: `Some(true)` if it covers the load (forward), `Some(false)` if it
    /// overlaps only partially (wait until it has written the L1D), `None`
    /// if there is none.
    fn store_buffer_lookup(&self, load_id: u64, now: Cycle) -> Option<bool> {
        let lm = self.entry(load_id).uop.mem.unwrap();
        self.store_buf
            .iter()
            .rev()
            .find(|&&(t, sm)| t > now && overlaps(sm.addr, sm.size, lm.addr, lm.size))
            .map(|&(_, sm)| covers(sm.addr, sm.size, lm.addr, lm.size))
    }

    /// A store just resolved its address: find the oldest younger load that
    /// already executed without seeing it.
    fn check_violation(&mut self, store_id: u64) -> Option<u64> {
        if self.cfg.mem_dep != MemDepPolicy::StoreSets {
            return None;
        }
        let s = self.entry(store_id);
        // The wrong path is squashed anyway: its stores and loads neither
        // cause violations nor train the store sets.
        if s.wp {
            return None;
        }
        let sm = s.uop.mem.unwrap();
        let spc = s.uop.pc;
        let mut oldest = NONE;
        self.ld_index.for_each(sm, |lid| {
            if lid > store_id && lid < oldest && self.in_rob(lid) {
                let l = self.entry(lid);
                let lm = l.uop.mem.unwrap();
                if l.issued
                    && !l.wp
                    && overlaps(sm.addr, sm.size, lm.addr, lm.size)
                    && (l.fwd_from == NONE || l.fwd_from < store_id)
                {
                    oldest = lid;
                }
            }
        });
        if oldest == NONE {
            return None;
        }
        let lpc = self.entry(oldest).uop.pc;
        self.store_sets.train(lpc, spc);
        Some(oldest)
    }

    /// Squash `from_id` and everything younger; re-fetch them at `resume`.
    /// A wrong path in flight is dropped (not re-fetched) and the frontend
    /// and predictor state restored first.
    fn squash_from(&mut self, from_id: u64, resume: Cycle) {
        let had_wp = self.wp_active;
        if had_wp {
            self.leave_wrong_path();
        }
        if self.in_rob(from_id) {
            self.last_badspec_pc = self.entry(from_id).uop.pc;
        }
        self.flush(from_id, resume, true);
        if had_wp {
            // A wrong-path I-cache stall does not delay the correct path.
            self.fetch_stall_until = resume;
            self.pending_line = (u64::MAX, 0);
        }
    }

    /// The mispredicted branch whose wrong path is being fetched resolved
    /// at `at`: squash the wrong path, restore the frontend and predictor,
    /// and resume fetch on the correct path a redirect penalty later.
    #[cold]
    #[inline(never)]
    fn squash_wrong_path(&mut self, at: Cycle) {
        let from = self.wp_branch + 1;
        self.leave_wrong_path();
        let resume = at + self.cfg.mispredict_penalty as u64;
        self.flush(from, resume, false);
        self.fetch_stall_until = resume;
        self.pending_line = (u64::MAX, 0);
    }

    fn leave_wrong_path(&mut self) {
        self.thread.end_wrong_path();
        self.bpred.restore();
        self.wp_active = false;
        self.wp_branch = NONE;
    }

    /// Remove `from_id` and every younger micro-op from the window and the
    /// fetch queue; with `replay`, the correct-path ones are re-fetched at
    /// `resume` (wrong-path ones never are).
    fn flush(&mut self, from_id: u64, resume: Cycle, replay_uops: bool) {
        let mut replay: Vec<MicroOp> = Vec::with_capacity((self.next_id - from_id) as usize + self.fetch_q.len());
        let mut flags: Vec<bool> = Vec::with_capacity(replay.capacity());
        let n = self.next_id - from_id;
        // Rename slots of the squashed micro-ops (a fused branch used none).
        let mut slots = n;
        let mut correct = 0;
        for id in from_id..self.next_id {
            let e = self.rob[(id & self.mask) as usize].clone();
            if let Some(m) = e.uop.mem {
                if e.uop.is_store() {
                    self.st_index.remove(m, id);
                    if !e.issued {
                        self.unissued_stores -= 1;
                    }
                }
                if e.uop.is_load() && e.issued {
                    self.ld_index.remove(m, id);
                }
            }
            if !e.issued {
                self.iq_len -= 1;
            }
            self.clear_ready(id);
            self.int_inflight -= e.int_dsts as u32;
            self.fp_inflight -= e.fp_dsts as u32;
            self.vec_inflight -= e.vec_dsts as u32;
            if e.uop.serialize {
                self.serialize_inflight -= 1;
            }
            if self.pipeview.enabled() {
                // The flush happens when the violation is detected; fetch
                // resumes a mispredict penalty later. Stages the micro-op
                // would only have reached after the flush did not happen.
                let flush = resume.saturating_sub(self.cfg.mispredict_penalty as u64);
                let mut st = e.stages.map(|c| if c > flush { 0 } else { c });
                st[0] = e.stages[0];
                st[5] = flush;
                let mp = e.mispredicted.then_some(st[4]);
                self.pipeview.push(
                    id,
                    self.thread.tid,
                    e.uop.seq,
                    e.uop.pc,
                    e.uop.uop_idx,
                    e.uop.class,
                    st,
                    true,
                    mp,
                    e.mem_lat,
                );
            }
            if e.fused {
                slots -= 1;
            }
            if !e.wp {
                correct += 1;
                if replay_uops {
                    replay.push(e.uop);
                    flags.push(e.mispredicted);
                }
            }
        }
        for f in self.fetch_q.drain(..) {
            if replay_uops && !f.wp {
                replay.push(f.uop);
                flags.push(f.mispredicted);
            }
        }
        // Replayed uops keep their original prediction outcome: the predictor
        // already saw them and must not be trained (or the RAS updated) twice.
        if replay_uops {
            let mut rf: std::collections::VecDeque<bool> = flags.into();
            rf.append(&mut self.replay_flags);
            self.replay_flags = rf;
        }
        self.stats.squashed_uops += correct;
        self.stats.topdown.retiring = self.stats.topdown.retiring.saturating_sub(slots);
        self.stats.topdown.bad_speculation += slots;
        let heap = std::mem::take(&mut self.wake_heap);
        self.wake_heap = heap.into_iter().filter(|r| r.0 .1 < from_id).collect();
        self.wait_overflow.retain(|&(p, c)| p < from_id && c < from_id);
        self.lq.retain(|&id| id < from_id);
        self.sq.retain(|&id| id < from_id);
        self.next_id = from_id;
        self.rat.fill(NONE);
        for id in self.head_id..self.next_id {
            let e = &mut self.rob[(id & self.mask) as usize];
            let mut k = 0;
            for j in 0..e.nwait as usize {
                if e.waiters[j] < from_id {
                    e.waiters[k] = e.waiters[j];
                    k += 1;
                }
            }
            e.nwait = k as u8;
            for d in e.uop.dsts {
                if d != REG_NONE {
                    self.rat[d as usize] = id;
                }
            }
        }
        if self.fetch_block_on != NONE && self.fetch_block_on >= from_id {
            self.fetch_block_on = NONE;
        }
        self.fetch_waiting_mispredict = false;
        if replay_uops {
            self.thread.replay(replay.into_iter());
        }
        self.fetch_stall_until = self.fetch_stall_until.max(resume);
        self.badspec_until = self.badspec_until.max(resume + self.cfg.frontend_latency as u64);
        self.last_line = u64::MAX;
        self.pending_line = (u64::MAX, 0);
    }

    // ------------------------------------------------------------- rename
    /// Returns (rename slots used, blocked by a backend resource).
    fn rename(&mut self, now: Cycle) -> (usize, bool) {
        let mut n = 0;
        let mut backend_block = false;
        // The next micro-op is a branch fused with the one just renamed.
        let mut fuse_next = false;
        while n < self.cfg.rename_width as usize || fuse_next {
            let Some(f) = self.fetch_q.front() else { break };
            if f.ready > now {
                break;
            }
            let u = f.uop;
            let st = &mut self.stats.stalls;
            let rob_len = (self.next_id - self.head_id) as usize;
            // Serializing ops wait for an empty window; fences also wait for
            // the store buffer to drain.
            let fence_wait = u.class == OpClass::Fence && !self.store_buf.is_empty();
            if self.serialize_inflight > 0 || (u.serialize && rob_len > 0) || fence_wait {
                st.serialize += 1;
                self.last_stall = 1;
                backend_block = true;
                break;
            }
            if rob_len >= self.cfg.rob_size as usize {
                st.rob_full += 1;
                self.last_stall = 2;
                backend_block = true;
                break;
            }
            if self.iq_len >= self.cfg.iq_size as usize {
                st.iq_full += 1;
                self.last_stall = 3;
                backend_block = true;
                break;
            }
            if u.is_load() && self.lq.len() >= self.cfg.lq_size as usize {
                st.lq_full += 1;
                self.last_stall = 4;
                backend_block = true;
                break;
            }
            // Committed ("senior") stores keep their SQ entry until they drain
            // from the store buffer.
            if u.is_store() && self.sq.len() + self.store_buf.len() >= self.cfg.sq_size as usize {
                st.sq_full += 1;
                self.last_stall = 5;
                backend_block = true;
                break;
            }
            let (mut ni, mut nf, mut nv) = (0u8, 0u8, 0u8);
            let mut flags_only = false;
            for d in u.dst_iter() {
                if is_fp(d) {
                    nf += 1
                } else if is_vec(d) && self.has_vregs {
                    nv += 1
                } else if d == self.flags_reg {
                    flags_only = true;
                } else {
                    ni += 1
                }
            }
            // Flags live in the result's physical entry; a flags-only writer
            // (cmp/test) still needs one.
            if flags_only && ni == 0 {
                ni = 1;
            }
            if self.int_inflight + ni as u32 > self.int_free {
                st.int_regs_full += 1;
                self.last_stall = 6;
                backend_block = true;
                break;
            }
            if self.fp_inflight + nf as u32 > self.fp_free {
                st.fp_regs_full += 1;
                self.last_stall = 7;
                backend_block = true;
                break;
            }
            if self.vec_inflight + nv as u32 > self.vec_free {
                st.vec_regs_full += 1;
                self.last_stall = 8;
                backend_block = true;
                break;
            }
            let f = self.fetch_q.pop_front().unwrap();
            let id = self.next_id;
            self.next_id += 1;
            // Link to producers.
            let mut pending = 0u8;
            let mut ready_at: Cycle = 0;
            let mut seen = [NONE; 3];
            for (k, r) in u.srcs.iter().enumerate() {
                if *r == REG_NONE {
                    continue;
                }
                let p = self.rat[*r as usize];
                if p == NONE || p < self.head_id || seen[..k].contains(&p) {
                    continue;
                }
                seen[k] = p;
                let pe = self.entry_mut(p);
                if pe.issued {
                    ready_at = ready_at.max(pe.complete);
                } else {
                    pending += 1;
                    if (pe.nwait as usize) < NWAIT {
                        pe.waiters[pe.nwait as usize] = id;
                        pe.nwait += 1;
                    } else {
                        self.wait_overflow.push((p, id));
                    }
                }
            }
            for d in u.dst_iter() {
                self.rat[d as usize] = id;
            }
            self.int_inflight += ni as u32;
            self.fp_inflight += nf as u32;
            self.vec_inflight += nv as u32;
            if u.serialize {
                self.serialize_inflight += 1;
            }
            let decode = (f.fetch_cycle + 1).min(now);
            let is_nop = u.class == OpClass::Nop;
            {
                let e = self.entry_mut(id);
                e.uop = u;
                e.id = id;
                e.issued = is_nop;
                e.complete = if is_nop { now + 1 } else { NOT_DONE };
                e.stages =
                    [f.fetch_cycle, decode, now, if is_nop { now } else { 0 }, if is_nop { now + 1 } else { 0 }, 0];
                e.mispredicted = f.mispredicted;
                e.int_dsts = ni;
                e.fp_dsts = nf;
                e.vec_dsts = nv;
                e.fwd_from = NONE;
                e.mem_lat = 0;
                e.pending = pending;
                e.ready_at = ready_at;
                e.nwait = 0;
                e.fused = fuse_next;
                e.wp = f.wp;
                e.mem_depth = 0;
            }
            if f.wp {
                self.stats.wrong_path.renamed += 1;
            }
            if is_nop {
                self.completions.push(Reverse(now + 1));
            } else {
                self.iq_len += 1;
                if pending == 0 {
                    self.wake_heap.push(Reverse((ready_at.max(now), id)));
                }
            }
            if u.class.is_mem() && self.cfg.mem_dep == MemDepPolicy::StoreSets {
                self.store_sets.note_mem_op();
            }
            if u.is_load() {
                self.lq.push_back(id);
            }
            if u.is_store() {
                self.sq.push_back(id);
                if let Some(m) = u.mem {
                    self.st_index.add(m, id);
                }
                self.unissued_stores += 1;
            }
            if f.mispredicted {
                if self.wp_active {
                    // Its wrong path is being fetched: squash it when it resolves.
                    self.wp_branch = id;
                } else {
                    self.fetch_block_on = id;
                }
            }
            if fuse_next {
                fuse_next = false;
            } else {
                n += 1;
                fuse_next = self.cfg.macro_fusion && self.fuses_with_next(&u, now);
            }
        }
        (n, backend_block)
    }

    /// x86 macro-fusion: a single-micro-op ALU instruction that sets the
    /// flags (cmp, test, add, sub, and, inc, dec ...) followed by a
    /// conditional branch on them decodes, renames and retires as one
    /// micro-op, as on Intel and AMD cores. RISC-V needs no fusion here:
    /// compare-and-branch is already one instruction.
    fn fuses_with_next(&self, u: &MicroOp, now: Cycle) -> bool {
        let flags = self.flags_reg;
        if flags == REG_NONE
            || u.class != OpClass::IntAlu
            || !(u.first_uop() && u.last_uop)
            || u.mem.is_some()
            || !u.dsts.contains(&flags)
        {
            return false;
        }
        self.fetch_q.front().is_some_and(|f| {
            let b = &f.uop;
            f.ready <= now
                && b.class == OpClass::Branch
                && b.first_uop()
                && b.last_uop
                && b.branch.is_some_and(|i| i.kind == BranchKind::Cond)
                && b.srcs.contains(&flags)
        })
    }

    // -------------------------------------------------------------- fetch
    fn fetch(&mut self, now: Cycle, mem: &mut MemSystem) -> usize {
        // Resolve a pending misprediction once the branch has executed.
        if self.fetch_block_on != NONE {
            let id = self.fetch_block_on;
            if self.in_rob(id) {
                let e = self.entry(id);
                if e.issued {
                    let resume = e.complete + self.cfg.mispredict_penalty as u64;
                    self.fetch_stall_until = resume;
                    self.badspec_until = resume + self.cfg.frontend_latency as u64;
                    self.fetch_block_on = NONE;
                    self.fetch_waiting_mispredict = false;
                    self.last_line = u64::MAX;
                }
            } else {
                self.fetch_block_on = NONE;
                self.fetch_waiting_mispredict = false;
            }
        }
        if self.fetch_waiting_mispredict || self.fetch_block_on != NONE || now < self.fetch_stall_until {
            return 0;
        }
        let block_bytes = self.cfg.fetch_block_bytes.max(4) as u64;
        let line_shift = 6;
        let mut macros = 0;
        let mut uops = 0;
        let mut blocks = 0u32;
        let mut cur_block = u64::MAX;
        let ready = now + self.cfg.frontend_latency as u64;
        // The fetch buffer holds instructions that have left the frontend
        // pipeline and wait for rename; those still in flight through the
        // `frontend_latency` stages occupy pipeline latches instead (`ready`
        // never decreases along the queue).
        let buffered = self.fetch_q.partition_point(|f| f.ready <= now);
        while macros < self.cfg.fetch_width as usize {
            if buffered >= self.cfg.fetch_buffer as usize {
                break;
            }
            let Some(u) = self.thread.peek() else {
                if self.wp_active && !self.wp_stop_counted {
                    self.wp_stop_counted = true;
                    self.stats.wrong_path.stopped += 1;
                }
                break;
            };
            let pc = u.pc;
            if u.first_uop() {
                let blk = pc / block_bytes;
                if blk != cur_block {
                    blocks += 1;
                    if blocks > self.cfg.max_taken_per_cycle.max(1) {
                        break;
                    }
                    cur_block = blk;
                }
                let line = pc >> line_shift;
                if line != self.last_line {
                    if line == self.pending_line.0 && now >= self.pending_line.1 {
                        // The line we stalled on has arrived.
                        self.pending_line = (u64::MAX, 0);
                    } else {
                        let t = if self.wp_active {
                            self.wrong_path_fetch(mem, pc, now)
                        } else {
                            self.ports.fetch(mem, pc, now)
                        };
                        let hit_t = now + self.ports.l1i_latency as u64;
                        if t > hit_t {
                            let resume = t - self.ports.l1i_latency as u64;
                            self.fetch_stall_until = resume;
                            self.pending_line = (line, resume);
                            self.stats.stalls.icache_stall += t - hit_t;
                            break;
                        }
                    }
                    self.last_line = line;
                }
            }
            // Fetch the whole macro-instruction (all of its uops).
            let mut stop = false;
            loop {
                let u = self.thread.pop().unwrap();
                let mut mispredicted = false;
                let wp = self.wp_active;
                let replayed = if wp { None } else { self.replay_flags.pop_front() };
                if let (Some(b), true) = (u.branch, wp) {
                    if u.class.is_ctrl() && self.wrong_path_branch(&u, &b) {
                        cur_block = u64::MAX;
                    }
                } else if let Some(b) = u.branch {
                    if u.class.is_ctrl() {
                        // A replayed branch keeps its outcome; its BTB bubble
                        // is not charged again.
                        let (o, bubble, next_pc) = match replayed {
                            Some(true) => (Outcome::Mispredict, 0, None),
                            Some(false) => (Outcome::Correct, 0, None),
                            None => {
                                let ret = u.pc + u.inst_bytes as u64;
                                let p = self.bpred.predict(0, u.pc, ret, &b);
                                (p.outcome, p.bubble, Some(p.next_pc))
                            }
                        };
                        match o {
                            Outcome::Mispredict => {
                                mispredicted = true;
                                self.last_badspec_pc = u.pc;
                                match next_pc {
                                    // Follow the predicted path. A replayed
                                    // branch (its prediction is gone) and a
                                    // frontend without wrong-path support
                                    // stall fetch instead.
                                    Some(npc) if self.cfg.wrong_path && u.last_uop && self.enter_wrong_path(npc) => {
                                        if npc != u.pc + u.inst_bytes as u64 {
                                            cur_block = u64::MAX;
                                        }
                                    }
                                    _ => {
                                        self.fetch_waiting_mispredict = true;
                                        stop = true;
                                    }
                                }
                            }
                            Outcome::DecodeRedirect => {
                                self.fetch_stall_until = now + 1 + self.cfg.decode_redirect_penalty as u64;
                                stop = true;
                            }
                            Outcome::Correct => {
                                if bubble > 0 {
                                    // Target from the main BTB: fetch resumes
                                    // `bubble` cycles later.
                                    self.fetch_stall_until = now + 1 + bubble as u64;
                                    stop = true;
                                } else if b.taken {
                                    cur_block = u64::MAX;
                                }
                            }
                        }
                    }
                }
                let last = u.last_uop;
                self.fetch_q.push_back(FetchEntry { uop: u, fetch_cycle: now, ready, mispredicted, wp });
                if wp {
                    self.stats.wrong_path.fetched += 1;
                }
                uops += 1;
                if last {
                    break;
                }
                match self.thread.peek() {
                    Some(n) if !n.first_uop() => continue,
                    _ => break,
                }
            }
            macros += 1;
            if stop {
                break;
            }
        }
        uops
    }

    /// Start fetching the wrong path of the misprediction just fetched at
    /// `pc`; false if the thread cannot (fetch then stalls).
    #[cold]
    #[inline(never)]
    fn enter_wrong_path(&mut self, pc: Addr) -> bool {
        if !self.thread.begin_wrong_path(pc) {
            return false;
        }
        self.bpred.checkpoint(0);
        self.wp_active = true;
        self.wp_branch = NONE;
        self.wp_stop_counted = false;
        self.stats.wrong_path.episodes += 1;
        true
    }

    /// A control micro-op on the wrong path: follow the predictor, which
    /// only reads its tables here. True if fetch leaves the fall-through.
    #[cold]
    #[inline(never)]
    fn wrong_path_branch(&mut self, u: &MicroOp, b: &BranchInfo) -> bool {
        let fall = u.pc + u.inst_bytes as u64;
        let next = self.bpred.predict_wrong_path(0, u.pc, fall, b);
        if next != u.next_pc() {
            self.thread.redirect_wrong_path(next);
        }
        next != fall
    }

    /// A wrong-path load or software prefetch that missed `depth` levels.
    #[cold]
    #[inline(never)]
    fn count_wrong_path_load(&mut self, depth: u8) {
        let w = &mut self.stats.wrong_path;
        w.loads += 1;
        w.l1d_misses += (depth >= 1) as u64;
        w.l2_misses += (depth >= 2) as u64;
        w.l3_misses += (depth >= 3) as u64;
    }

    /// An I-cache line fetch on the wrong path.
    #[cold]
    #[inline(never)]
    fn wrong_path_fetch(&mut self, mem: &mut MemSystem, pc: Addr, now: Cycle) -> Cycle {
        let (t, depth) = self.ports.fetch_depth(mem, pc, now);
        self.stats.wrong_path.icache_accesses += 1;
        self.stats.wrong_path.icache_misses += (depth > 0) as u64;
        t
    }

    /// Re-activate a core that drained because its stream hit a limit.
    pub fn resume(&mut self) {
        self.done = false;
        self.last_line = u64::MAX;
    }

    /// Simulate one cycle. Returns true if any stage made progress.
    pub fn tick(&mut self, now: Cycle, mem: &mut MemSystem) -> bool {
        if self.done {
            return false;
        }
        self.last_stall = 0;
        if self.wp_active && self.wp_branch != NONE {
            let e = self.entry(self.wp_branch);
            if e.issued && e.complete <= now {
                let at = e.complete;
                self.squash_wrong_path(at);
            }
        }
        let (committed, sb_full) = self.commit(now, mem);
        let mut scratch = std::mem::take(&mut self.scratch);
        let issued = self.issue(now, mem, &mut scratch);
        self.scratch = scratch;
        let (renamed, backend_block) = self.rename(now);
        let fetched = self.fetch(now, mem);
        self.account(now, renamed, backend_block, sb_full, 1);
        let a = &mut self.act;
        a.fetched += fetched as u64;
        a.renamed += renamed as u64;
        a.issued += issued as u64;
        CoreActivity::bump(&mut a.fetch_hist, fetched, 1);
        CoreActivity::bump(&mut a.issue_hist, issued, 1);
        CoreActivity::bump(&mut a.commit_hist, committed, 1);
        self.last_backend_block = backend_block;
        self.last_sb_full = sb_full;
        if self.head_id == self.next_id
            && self.fetch_q.is_empty()
            && self.store_buf.is_empty()
            && self.thread.finished()
        {
            self.done = true;
            self.stats.cycles = now + 1;
        }
        committed + issued + renamed + fetched > 0
    }

    /// Top-down slot accounting for `k` identical cycles.
    fn account(&mut self, now: Cycle, renamed: usize, backend_block: bool, sb_full: bool, k: u64) {
        let w = self.cfg.rename_width as u64;
        let rob_len = self.rob_len() as u64;
        let head_mem = rob_len > 0 && {
            let e = self.entry(self.head_id);
            e.uop.class.is_mem() && e.complete > now
        };
        // Slots the wrong path occupies or starves are bad speculation.
        let wrong_path = self.wp_active && self.fetch_q.front().is_none_or(|f| f.wp);
        let td = &mut self.stats.topdown;
        td.slots += w * k;
        td.retiring += renamed as u64 * k;
        let lost = (w - renamed as u64) * k;
        let mut bad_spec = false;
        if lost > 0 {
            if wrong_path {
                td.bad_speculation += lost;
                self.stats.stalls.mispredict_recovery += k;
                bad_spec = true;
            } else if backend_block || sb_full {
                if head_mem || sb_full {
                    td.backend_memory += lost;
                    // Memory level the oldest micro-op waits for (level 2).
                    let e = &self.rob[(self.head_id & self.mask) as usize];
                    let lvl = if !head_mem || e.uop.is_store() {
                        4
                    } else if e.uop.is_load() && e.issued && e.fwd_from == NONE {
                        mem_level(e.mem_depth, self.mem_levels)
                    } else {
                        0
                    };
                    match lvl {
                        0 => td.memory_l1 += lost,
                        1 => td.memory_l2 += lost,
                        2 => td.memory_l3 += lost,
                        3 => td.memory_dram += lost,
                        _ => td.memory_store += lost,
                    }
                } else {
                    td.backend_core += lost;
                }
            } else if self.fetch_waiting_mispredict || self.fetch_block_on != NONE || now < self.badspec_until {
                td.bad_speculation += lost;
                self.stats.stalls.mispredict_recovery += k;
                bad_spec = true;
            } else {
                td.frontend_bound += lost;
                if renamed == 0 {
                    td.frontend_latency += lost;
                } else {
                    td.frontend_bandwidth += lost;
                }
                self.stats.stalls.fetch_empty += k;
            }
        }
        if bad_spec {
            let pc = self.last_badspec_pc;
            if let Some(p) = self.profile.as_mut() {
                p.entry(pc).or_default().bad_spec += k;
            }
        }
        self.rob_occ_acc += rob_len * k;
        self.iq_occ_acc += self.iq_len as u64 * k;
        let a = &mut self.act;
        CoreActivity::bump(&mut a.rename_hist, renamed, k);
        a.fetch_queue_occ += self.fetch_q.len() as u64 * k;
        a.lq_occ += self.lq.len() as u64 * k;
        a.sq_occ += self.sq.len() as u64 * k;
        a.store_buffer_occ += self.store_buf.len() as u64 * k;
        a.int_regs_occ += self.int_inflight as u64 * k;
        a.fp_regs_occ += self.fp_inflight as u64 * k;
        a.vec_regs_occ += self.vec_inflight as u64 * k;
    }

    /// Earliest future cycle at which something can change (for idle skipping).
    pub fn next_event(&mut self, now: Cycle) -> Cycle {
        let mut t = Cycle::MAX;
        if self.fetch_stall_until > now {
            t = t.min(self.fetch_stall_until);
        }
        // The top-down classification changes when the recovery window ends.
        if self.badspec_until > now {
            t = t.min(self.badspec_until);
        }
        if let Some(f) = self.fetch_q.front() {
            if f.ready > now {
                t = t.min(f.ready);
            }
        }
        while let Some(&Reverse(c)) = self.completions.peek() {
            if c <= now {
                self.completions.pop();
            } else {
                t = t.min(c);
                break;
            }
        }
        if let Some(&Reverse((c, _))) = self.wake_heap.peek() {
            t = t.min(c.max(now + 1));
        }
        if let Some(&(s, _)) = self.store_buf.front() {
            if s > now {
                t = t.min(s);
            }
        }
        // A load blocked by a partially overlapping store-buffer entry
        // retries when that entry (not necessarily the oldest) drains.
        if self.ready_count > 0 {
            for &(s, _) in &self.store_buf {
                if s > now {
                    t = t.min(s);
                }
            }
        }
        // A ready micro-op may wait for a busy functional unit: any pool
        // can have an issue interval (dividers, `interval`, non-pipelined
        // operations), so every pool's next free unit is an event.
        if self.ready_count > 0 {
            let f = self.fus.next_free_after(now);
            if f > now {
                t = t.min(f);
            }
        }
        if t == Cycle::MAX && !self.thread.waiting() {
            now + 1
        } else {
            // (Cycle::MAX with a waiting context: idle until the scheduler
            // gives it a thread, which ticks the core.)
            t
        }
    }

    /// Account for `k` skipped idle cycles starting after `now`.
    pub fn skip_idle(&mut self, now: Cycle, k: u64) {
        if k == 0 || self.done {
            return;
        }
        // Nothing changes during skipped cycles, so each one repeats exactly
        // what the last simulated cycle recorded.
        self.account(now, 0, self.last_backend_block, self.last_sb_full, k);
        let a = &mut self.act;
        CoreActivity::bump(&mut a.fetch_hist, 0, k);
        CoreActivity::bump(&mut a.issue_hist, 0, k);
        CoreActivity::bump(&mut a.commit_hist, 0, k);
        if self.last_sb_full {
            self.stats.stalls.store_buffer_full += k;
        }
        let st = &mut self.stats.stalls;
        match self.last_stall {
            1 => st.serialize += k,
            2 => st.rob_full += k,
            3 => st.iq_full += k,
            4 => st.lq_full += k,
            5 => st.sq_full += k,
            6 => st.int_regs_full += k,
            7 => st.fp_regs_full += k,
            8 => st.vec_regs_full += k,
            _ => {}
        }
        if self.head_id < self.next_id {
            self.profile_head_stall(self.last_sb_full, k);
        }
    }

    pub fn finalize(&mut self, cycles: Cycle) -> CoreStats {
        let mut s = self.stats.clone();
        if s.cycles == 0 {
            s.cycles = cycles;
        }
        s.bpred = self.bpred.stats.clone();
        // Top-down counts a slot as retiring when its micro-op is renamed;
        // at a snapshot (a stop on --max-cycles, or a live view) the
        // micro-ops still in flight have not retired yet. Count their slots
        // as back-end bound until they commit.
        let retired_slots = s.uops - self.fused_retired;
        let in_flight = s.topdown.retiring.saturating_sub(retired_slots);
        s.topdown.retiring -= in_flight;
        s.topdown.backend_core += in_flight;
        s.op_mix = OpClass::ALL
            .iter()
            .filter(|c| self.op_mix[c.idx()] > 0)
            .map(|c| (c.name().to_string(), self.op_mix[c.idx()]))
            .collect();
        s.avg_rob_occupancy = self.rob_occ_acc as f64 / s.cycles.max(1) as f64;
        s.avg_iq_occupancy = self.iq_occ_acc as f64 / s.cycles.max(1) as f64;
        s.avg_load_latency = self.load_lat_acc as f64 / s.loads.max(1) as f64;
        s.fu_busy = self.fus.pools.iter().map(|p| (p.name.clone(), p.busy)).collect();
        s.activity = CoreActivity {
            rob_occ: self.rob_occ_acc,
            iq_occ: self.iq_occ_acc,
            fu_unit_busy: self.fus.unit_busy(),
            ..self.act.clone()
        };
        s.threads = vec![ThreadStats {
            tid: self.thread.tid,
            insts: s.insts,
            uops: s.uops,
            exit_code: self.thread.fe.exit_code(),
        }];
        s.finalize();
        s
    }

    pub fn profile(&self) -> Vec<PcProfile> {
        match &self.profile {
            Some(p) => p.iter().map(|(&pc, &a)| a.to_profile(pc)).collect(),
            None => vec![],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpred::BpredConfig;
    use crate::isa::riscv::asm::assemble;
    use crate::isa::riscv::RiscvFrontend;
    use crate::isa::x86::X86Frontend;
    use crate::mem::GuestMemory;

    fn ports() -> CoreMemPorts {
        CoreMemPorts { l1i: 0, l1d: 0, perfect: true, l1i_latency: 1, l1d_latency: 4, addr_offset: 0 }
    }

    #[test]
    fn store_set_table_is_cleared_periodically() {
        let mut s = StoreSets::new();
        s.train(0x1000, 0x2000);
        assert_ne!(s.set_of(0x1000), 0);
        for _ in 0..SSIT_CLEAR_PERIOD - 1 {
            s.note_mem_op();
        }
        assert_ne!(s.set_of(0x1000), 0);
        s.note_mem_op();
        assert_eq!((s.set_of(0x1000), s.set_of(0x2000)), (0, 0));
    }

    #[test]
    fn architectural_registers_are_reserved_per_isa() {
        // Finding 3: RISC-V keeps 31 integer / 32 FP registers architectural,
        // x86-64 16 GPRs + RFLAGS / 16 XMM (internal temporaries are not).
        let cfg = OooConfig { int_phys_regs: 100, fp_phys_regs: 80, ..OooConfig::default() };
        let p = assemble("_start: ebreak").unwrap();
        let mut mem = GuestMemory::new();
        let img = p.load(&mut mem);
        let rv = RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
        let core = OooCore::new(
            0,
            cfg.clone(),
            ThreadCtx::new(0, Box::new(rv)),
            ports(),
            BranchUnit::new(BpredConfig::default()),
            0,
            false,
        );
        assert_eq!((core.int_free, core.fp_free), (69, 48));
        let x86 = X86Frontend::from_code(&[0xc3], 0x40_0000);
        let core = OooCore::new(
            0,
            cfg,
            ThreadCtx::new(0, Box::new(x86)),
            ports(),
            BranchUnit::new(BpredConfig::default()),
            0,
            false,
        );
        assert_eq!((core.int_free, core.fp_free), (83, 64));
        assert_eq!(core.flags_reg, crate::isa::x86::REG_RFLAGS);
    }
}
