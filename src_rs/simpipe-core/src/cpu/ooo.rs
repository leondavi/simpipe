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
//!
//! Simultaneous multithreading (`threads` > 1): every hardware thread has
//! its own micro-op stream, rename map, return stack, fetch buffer, reorder
//! buffer ring, load/store queues and store buffer; the issue queue,
//! functional units, caches, branch tables and physical registers serve all
//! of them. Fetch serves one thread per cycle (round robin or ICOUNT),
//! rename and commit fill their width from the threads in turn, and select
//! issues the oldest ready micro-ops of any thread. Each sized structure is
//! either one pool or split into equal per-thread shares (`smt`). A
//! misprediction or memory-order violation squashes only its own thread, and
//! memory disambiguation, forwarding and serialization are per thread.

use std::collections::VecDeque;

use crate::bpred::{BranchUnit, Outcome};
use crate::config::{MemDepPolicy, OooConfig, SmtBpredHistory, SmtFetchPolicy, SmtSharing};
use crate::cpu::events::{CompletionWheel, WakeWheel};
use crate::cpu::{
    covers, mem_level, overlaps, CoreMemPorts, FuTable, HwThreadRun, HwThreadState, MissProbe, PcAcc, ThreadCtx,
};
use crate::mem::guest::FastMap;
use crate::mem::MemSystem;
use crate::pipeview::PipeView;
use crate::stats::{CoreActivity, CoreStats, DispatchStalls, PcProfile, SmtThreadStats, ThreadStats, TopDown};
use crate::types::*;

pub(crate) mod inspect;

const NONE: u64 = u64::MAX;
const NOT_DONE: Cycle = Cycle::MAX;
const NWAIT: usize = 6;
/// A micro-op id carries its hardware thread in its top bits: thread `t`
/// numbers its micro-ops from `t << TID_SHIFT`, so ids of one thread are
/// consecutive and those of thread 0 are plain sequence numbers.
const TID_SHIFT: u32 = 56;
const ID_MASK: u64 = (1 << TID_SHIFT) - 1;

/// Hardware thread of a micro-op id.
#[inline(always)]
fn tid_of(id: u64) -> usize {
    (id >> TID_SHIFT) as usize
}

/// Both ids belong to the same hardware thread.
#[inline(always)]
fn same_thread(a: u64, b: u64) -> bool {
    (a ^ b) >> TID_SHIFT == 0
}

/// Hardware thread of a micro-op id in a core compiled for several
/// threads (`S`), or 0.
#[inline(always)]
fn tid<const S: bool>(id: u64) -> usize {
    if S {
        tid_of(id)
    } else {
        0
    }
}

/// [`same_thread`] in a core compiled for several threads (`S`).
#[inline(always)]
fn same<const S: bool>(a: u64, b: u64) -> bool {
    !S || same_thread(a, b)
}

/// Hardware thread `t` of a core, as a place (it borrows only the thread
/// fields); with `S` false (one thread) it is thread 0, reached directly.
macro_rules! hr {
    ($s:ident, $t:expr) => {
        (*if !S || $t == 0 { &$s.hart0 } else { &$s.more[$t - 1] })
    };
}

/// [`hr`] for writing.
macro_rules! hw {
    ($s:ident, $t:expr) => {
        (*if !S || $t == 0 { &mut $s.hart0 } else { &mut $s.more[$t - 1] })
    };
}

/// Every hardware thread of a core, in order.
macro_rules! harts {
    ($s:ident) => {
        std::iter::once(&$s.hart0).chain($s.more.iter())
    };
}

/// [`harts`] for writing.
macro_rules! harts_mut {
    ($s:ident) => {
        std::iter::once(&mut $s.hart0).chain($s.more.iter_mut())
    };
}

/// Address-space offset of hardware thread `t` (bits 56..63, above guest
/// addresses and the per-core offsets), so that independent programs on
/// the threads of one core do not alias in its caches. Thread 0 has none.
fn thread_space(t: usize) -> u64 {
    (t as u64) << 56
}

#[derive(Clone)]
struct FetchEntry {
    uop: MicroOp,
    fetch_cycle: Cycle,
    /// Leaves the front-end latches (can be renamed from this cycle).
    ready: Cycle,
    /// Holds a fetch-buffer slot from this cycle (`ready`, or later when
    /// the buffer was full: the oldest `fetch_buffer` ready entries are in
    /// the buffer, the younger ones wait in the latches); `Cycle::MAX`
    /// while further than `fetch_buffer` from the front.
    buf_from: Cycle,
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
    /// before it: the pair uses one rename and one commit slot (the branch
    /// still has its own ROB and issue-queue entry and issue slot).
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
/// only add candidates (callers re-check real overlap and the thread).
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
    /// Record that the load at `load_pc` violated against the store at
    /// `store_pc`. When both already belong to different sets, both join
    /// the smaller id (the Chrysos & Emer merge rule): moving the store to
    /// the load's set instead would let two loads that conflict with one
    /// store take it from each other's set on every violation, so training
    /// would never converge.
    fn train(&mut self, load_pc: Addr, store_pc: Addr) {
        let (li, si) = (Self::idx(load_pc), Self::idx(store_pc));
        let id = match (self.ssit[li], self.ssit[si]) {
            (0, 0) => {
                let id = self.next_id;
                self.next_id = self.next_id % 1_000_000 + 1;
                id
            }
            (0, s) => s,
            (l, 0) => l,
            (l, s) => l.min(s),
        };
        self.ssit[li] = id;
        self.ssit[si] = id;
    }
}

/// Per-thread counters of a simultaneously multithreaded core (kept only
/// with more than one thread; one thread reports the core's own).
#[derive(Clone, Default)]
struct HartAcc {
    insts: u64,
    uops: u64,
    fused_retired: u64,
    /// Cycle after the thread's last micro-op left the core (0 = running).
    cycles: u64,
    fetch_cycles: u64,
    fetched: u64,
    renamed: u64,
    squashed: u64,
    mispredicts: u64,
    rob_occ: u64,
    iq_occ: u64,
    topdown: TopDown,
    stalls: DispatchStalls,
}

/// One hardware thread of the core: its micro-op stream and every
/// structure that follows its program order.
struct Hart {
    ctx: ThreadCtx,
    fetch_q: VecDeque<FetchEntry>,
    /// Fetch-buffer entries x cycles of the entries that left `fetch_q`:
    /// an entry is in the buffer in every accounted cycle from its
    /// `buf_from` until it leaves, so it is booked once, when it leaves
    /// (rename or a flush), at no per-cycle cost.
    fq_booked: u64,
    /// Its reorder-buffer ring: ids `head_id..next_id` (see `TID_SHIFT`).
    head_id: u64,
    next_id: u64,
    /// Its ready micro-ops in the core's ready bitmap.
    ready_count: usize,
    /// Its renamed micro-ops not yet issued.
    iq_len: usize,
    unissued_stores: usize,
    /// Scratch of [`OooCore::issue`]: its unissued stores (id, store set or
    /// 0), oldest first, gathered from `sq` at the cycle's first load that
    /// the ordering policy has to check, and kept up to date as stores
    /// issue. A waiting load compares its id (and store set) with these few
    /// stores instead of walking the store queue.
    pending_stores: Vec<(u64, u32)>,
    lq: VecDeque<u64>,
    sq: VecDeque<u64>,
    /// Committed stores waiting to write the L1D: (write done, address).
    store_buf: VecDeque<(Cycle, MemInfo)>,
    rat: Vec<u64>,
    int_inflight: u32,
    fp_inflight: u32,
    vec_inflight: u32,
    fetch_stall_until: Cycle,
    fetch_waiting_mispredict: bool,
    fetch_block_on: u64,
    badspec_until: Cycle,
    /// Dispatch-stall counter bumped in the last simulated cycle (0 = none),
    /// replayed for skipped idle cycles.
    last_stall: u8,
    /// Original misprediction flags of replayed uops (front = next fetched).
    replay_flags: VecDeque<bool>,
    last_line: u64,
    /// Line an I-cache stall was waiting for, and when it arrives.
    pending_line: (u64, Cycle),
    serialize_inflight: u32,
    /// Fetching the wrong path of a misprediction (`cfg.wrong_path`).
    wp_active: bool,
    /// ROB id of that mispredicted branch once renamed (NONE before).
    wp_branch: u64,
    /// The wrong path's stop was counted.
    wp_stop_counted: bool,
    /// PC of the last mispredicted branch or squashed load (profile:
    /// bad-speculation cycles).
    last_badspec_pc: Addr,
    /// The last simulated cycle (repeated for skipped idle cycles):
    /// micro-ops renamed, rename blocked by a back-end resource, commit
    /// blocked by a full store buffer.
    renamed: usize,
    backend_block: bool,
    sb_full: bool,
    /// Every micro-op of the thread has left the core and its stream ended.
    done: bool,
    acc: HartAcc,
}

impl Hart {
    /// Fetch-buffer entries x cycles up to (not including) cycle `until`:
    /// the booked ones and those still queued.
    fn fetch_buffer_occ(&self, until: Cycle) -> u64 {
        self.fq_booked + self.fetch_q.iter().map(|f| until.saturating_sub(f.buf_from)).sum::<u64>()
    }

    /// Remove the oldest fetched micro-op at cycle `now` (before the
    /// cycle's accounting), booking its buffer time; the entry that moves
    /// up to the buffer's last slot holds it from `now` on.
    #[inline]
    fn pop_fetched(&mut self, now: Cycle, fetch_buffer: usize) -> FetchEntry {
        let f = self.fetch_q.pop_front().unwrap();
        self.fq_booked += now.saturating_sub(f.buf_from);
        if let Some(e) = self.fetch_q.get_mut(fetch_buffer - 1) {
            e.buf_from = e.ready.max(now);
        }
        f
    }

    fn new(t: usize, ctx: ThreadCtx, cfg: &OooConfig) -> Self {
        let base = (t as u64) << TID_SHIFT;
        Hart {
            ctx,
            fetch_q: VecDeque::with_capacity(cfg.fetch_buffer as usize + 16),
            fq_booked: 0,
            head_id: base,
            next_id: base,
            ready_count: 0,
            iq_len: 0,
            unissued_stores: 0,
            pending_stores: Vec::with_capacity(cfg.sq_size as usize),
            lq: VecDeque::with_capacity(cfg.lq_size as usize),
            sq: VecDeque::with_capacity(cfg.sq_size as usize),
            store_buf: VecDeque::with_capacity(cfg.store_buffer as usize),
            rat: vec![NONE; MAX_ARCH_REGS],
            int_inflight: 0,
            fp_inflight: 0,
            vec_inflight: 0,
            fetch_stall_until: 0,
            fetch_waiting_mispredict: false,
            fetch_block_on: NONE,
            badspec_until: 0,
            last_stall: 0,
            replay_flags: Default::default(),
            last_line: u64::MAX,
            pending_line: (u64::MAX, 0),
            serialize_inflight: 0,
            wp_active: false,
            wp_branch: NONE,
            wp_stop_counted: false,
            last_badspec_pc: 0,
            renamed: 0,
            backend_block: false,
            sb_full: false,
            done: false,
            acc: HartAcc::default(),
        }
    }

    #[inline(always)]
    fn rob_len(&self) -> usize {
        (self.next_id - self.head_id) as usize
    }
}

/// Per-thread entry limits of the partitioned structures (`usize::MAX`
/// where the structure is one pool).
#[derive(Clone, Copy)]
struct Shares {
    rob: usize,
    iq: usize,
    lq: usize,
    sq: usize,
    store_buffer: usize,
    int_regs: u32,
    fp_regs: u32,
    vec_regs: u32,
}

/// Stall code of a full store buffer at commit, in `OooCore::stall_mask`.
const SB_FULL: u8 = 9;

/// Bump the dispatch-stall counter `code` (see `Hart::last_stall`;
/// `SB_FULL` for the store buffer).
#[inline]
fn bump_stall(st: &mut DispatchStalls, code: u8, k: u64) {
    match code {
        1 => st.serialize += k,
        2 => st.rob_full += k,
        3 => st.iq_full += k,
        4 => st.lq_full += k,
        5 => st.sq_full += k,
        6 => st.int_regs_full += k,
        7 => st.fp_regs_full += k,
        8 => st.vec_regs_full += k,
        SB_FULL => st.store_buffer_full += k,
        _ => {}
    }
}

pub struct OooCore {
    pub cfg: OooConfig,
    pub core_id: u32,
    /// Hardware thread 0, threads 1.. and how many there are (thread 0 is
    /// a field of its own so the single-threaded core reaches it directly).
    hart0: Hart,
    more: Vec<Hart>,
    n: usize,
    pub ports: CoreMemPorts,
    pub bpred: BranchUnit,
    fus: FuTable,
    /// Scratch: the cache lines of a custom-unit operation.
    cx_lines: Vec<u64>,
    /// Reorder-buffer entries of every thread: thread `t`'s ring is the
    /// slots `t << cap_shift ..`, indexed by `id & mask`.
    rob: Vec<Entry>,
    mask: u64,
    cap_shift: u32,
    /// Rename order of the next micro-op over all threads, and of each
    /// reorder-buffer slot's micro-op (several threads: oldest-first select).
    age: u64,
    ages: Vec<u64>,
    /// Age-ordered ready bitmap over ROB slots.
    ready_bits: Vec<u64>,
    ready_count: usize,
    /// Entries whose operands become ready at a known future cycle.
    wake_wheel: WakeWheel,
    /// Waiter overflow (producer, consumer) when an entry has > NWAIT consumers.
    wait_overflow: Vec<(u64, u64)>,
    /// Completion times of issued uops (for idle skipping).
    completions: CompletionWheel,
    st_index: AddrIndex,
    ld_index: AddrIndex,
    sb_last: Cycle,
    /// Stores started in cycle `sb_last` (at most `store_drain_width`).
    sb_started: u32,
    int_free: u32,
    fp_free: u32,
    vec_free: u32,
    /// Per-thread limits of the partitioned structures.
    shares: Shares,
    /// More than one hardware thread.
    smt: bool,
    /// Thread served first by fetch (round robin), rename and commit.
    fetch_rr: usize,
    rename_rr: usize,
    commit_rr: usize,
    /// The frontend has vector registers (64..96 are x86 temporaries otherwise).
    has_vregs: bool,
    /// Flags register sharing the physical entry of an integer result (x86).
    flags_reg: ArchReg,
    store_sets: StoreSets,
    pub pipeview: PipeView,
    pub stats: CoreStats,
    op_mix: [u64; OpClass::COUNT],
    rob_occ_acc: u64,
    iq_occ_acc: u64,
    /// Structure activity counters (occupancies, lane histograms).
    act: CoreActivity,
    /// The cycle being simulated (for bookings made outside `rename`).
    now: Cycle,
    /// Simultaneous threads: the stall codes (bit `code`, see `bump_stall`)
    /// some thread hit in the last simulated cycle. The core's stall
    /// counters are cycles, so each cause counts once per cycle however
    /// many threads it holds; the threads' own counters count each.
    stall_mask: u16,
    /// Simultaneous threads: the end of the I-cache stall cycles counted
    /// so far (overlapping stalls of several threads count once).
    icache_stall_until: Cycle,
    /// Cycles accounted so far: every cycle before this one.
    accounted: Cycle,
    load_lat_acc: u64,
    profile: Option<FastMap<Addr, PcAcc>>,
    scratch: Vec<u64>,
    pub last_commit: Cycle,
    pub done: bool,
    /// Committed branches that were renamed fused with the instruction
    /// before them: they used no rename slot (top-down `retiring`).
    fused_retired: u64,
    /// Cache levels on the L1D's path (for top-down memory levels).
    mem_levels: u8,
    /// The L1D's path through the hierarchy, built at the first load.
    probe: Option<MissProbe>,
    /// Functional-unit pools found exhausted in this cycle's select: their
    /// other micro-ops skip the load-ordering checks and `try_issue` (see
    /// `FuTable::pool_bit`). A field, not a local of [`OooCore::issue`], so
    /// that it takes no register in the select loop.
    full_pools: u64,
    /// Scratch: the threads' ready lists before they are merged.
    merge_scratch: Vec<u64>,
}

impl OooCore {
    /// A core running `threads`, one stream per hardware thread (1 to 8;
    /// the simulation builds `cfg.threads` of them).
    pub fn new(
        core_id: u32,
        cfg: OooConfig,
        threads: Vec<ThreadCtx>,
        ports: CoreMemPorts,
        mut bpred: BranchUnit,
        pipeview_cap: usize,
        profile: bool,
    ) -> Self {
        assert!((1..=8).contains(&threads.len()), "an out-of-order core runs 1 to 8 hardware threads");
        let n = threads.len();
        let fe0 = &threads[0].fe;
        // Architectural registers of every thread reserved out of the
        // physical files.
        let reserve = |phys: u32, arch: u32| phys.saturating_sub(arch * n as u32).max(1);
        let int_free = reserve(cfg.int_phys_regs, fe0.arch_int_regs());
        let fp_free = reserve(cfg.fp_phys_regs, fe0.arch_fp_regs());
        let vec_free = reserve(cfg.vec_regs(), fe0.arch_vec_regs());
        let has_vregs = fe0.arch_vec_regs() > 0;
        let flags_reg = fe0.flags_reg().unwrap_or(REG_NONE);
        let cap = (cfg.rob_size.max(2) as usize).next_power_of_two().max(64);
        let idx_buckets = ((cfg.lq_size.max(cfg.sq_size) as usize) * 8).clamp(256, 1 << 16);
        let smt = n > 1;
        let part = |s: SmtSharing| smt && s == SmtSharing::Partitioned;
        let share = |s: SmtSharing, size: u32| if part(s) { (size as usize / n).max(1) } else { usize::MAX };
        let reg_share = |free: u32| if part(cfg.smt.regs) { (free / n as u32).max(1) } else { u32::MAX };
        let shares = Shares {
            rob: share(cfg.smt.rob, cfg.rob_size),
            iq: share(cfg.smt.iq, cfg.iq_size),
            lq: share(cfg.smt.lq, cfg.lq_size),
            sq: share(cfg.smt.sq, cfg.sq_size),
            store_buffer: share(cfg.smt.store_buffer, cfg.store_buffer),
            int_regs: reg_share(int_free),
            fp_regs: reg_share(fp_free),
            vec_regs: reg_share(vec_free),
        };
        if smt {
            bpred.set_threads(n, cfg.smt.bpred_history == SmtBpredHistory::PerThread);
        }
        let mut harts = threads.into_iter().enumerate().map(|(t, mut ctx)| {
            ctx.addr_space = thread_space(t);
            Hart::new(t, ctx, &cfg)
        });
        let hart0 = harts.next().expect("one thread");
        let more = harts.collect();
        OooCore {
            hart0,
            more,
            n,
            fus: FuTable::new(&cfg.fus),
            cx_lines: Vec::new(),
            rob: vec![Entry::empty(); cap * n],
            mask: cap as u64 - 1,
            cap_shift: cap.trailing_zeros(),
            age: 0,
            ages: if smt { vec![0; cap * n] } else { Vec::new() },
            ready_bits: vec![0; (cap * n).div_ceil(64)],
            ready_count: 0,
            wake_wheel: WakeWheel::with_capacity(cfg.iq_size as usize),
            wait_overflow: Vec::new(),
            completions: CompletionWheel::with_capacity(cfg.rob_size as usize),
            st_index: AddrIndex::new(idx_buckets),
            ld_index: AddrIndex::new(idx_buckets),
            sb_last: 0,
            sb_started: 0,
            int_free,
            fp_free,
            vec_free,
            shares,
            smt,
            fetch_rr: n - 1,
            rename_rr: 0,
            commit_rr: 0,
            has_vregs,
            flags_reg,
            store_sets: StoreSets::new(),
            pipeview: PipeView::new(pipeview_cap),
            stats: CoreStats { core: core_id, model: "ooo".into(), ..Default::default() },
            op_mix: [0; OpClass::COUNT],
            rob_occ_acc: 0,
            iq_occ_acc: 0,
            now: 0,
            stall_mask: 0,
            icache_stall_until: 0,
            accounted: 0,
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
            mem_levels: 1,
            probe: None,
            full_pools: 0,
            merge_scratch: Vec::new(),
            core_id,
            cfg,
            ports,
            bpred,
        }
    }

    /// Completion of custom-unit op `uop` of thread `t` issued at `now` on
    /// functional unit `unit`: its dynamic timing from the frontend, or the
    /// static latency `lat` (wrong path, or the timing was lost).
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn custom_issue<const S: bool>(
        &mut self,
        t: usize,
        class: OpClass,
        unit: usize,
        uop: &MicroOp,
        wp: bool,
        space: u64,
        now: Cycle,
        lat: u32,
        mem: &mut MemSystem,
    ) -> Cycle {
        if wp {
            return now + lat as u64;
        }
        let mut lines = std::mem::take(&mut self.cx_lines);
        let slot = class as u8 - OpClass::Custom0 as u8;
        let complete = match hr!(self, t).ctx.fe.custom_timing(uop.seq, slot, &mut lines) {
            Some(ti) => crate::cpu::custom_complete(
                &self.ports,
                &mut self.fus,
                mem,
                class,
                unit,
                &lines,
                ti,
                uop.pc,
                space,
                now,
            ),
            None => now + lat as u64,
        };
        self.cx_lines = lines;
        complete
    }

    pub fn threads_mut(&mut self) -> impl Iterator<Item = &mut ThreadCtx> {
        std::iter::once(&mut self.hart0.ctx).chain(self.more.iter_mut().map(|h| &mut h.ctx))
    }

    /// Completion times kept for idle skipping: only micro-ops in flight,
    /// so never more than the window holds (a bound the tests check).
    #[doc(hidden)]
    pub fn pending_completions(&self) -> usize {
        self.completions.len()
    }

    /// Hardware thread `t` (inspection; the simulation uses `hr!`).
    fn hart(&self, t: usize) -> &Hart {
        if t == 0 {
            &self.hart0
        } else {
            &self.more[t - 1]
        }
    }

    /// [`OooCore::hart`] for writing.
    fn hart_mut(&mut self, t: usize) -> &mut Hart {
        if t == 0 {
            &mut self.hart0
        } else {
            &mut self.more[t - 1]
        }
    }

    /// The capacity thread `t` may fill of a structure of `size` entries
    /// that is partitioned (`share`, `usize::MAX` when shared).
    fn cap_of(share: usize, size: usize) -> usize {
        if share == usize::MAX {
            size
        } else {
            share
        }
    }

    /// Hardware threads of this core.
    pub fn num_threads(&self) -> usize {
        self.n
    }

    /// The parts functional warming needs: the branch unit, every thread's
    /// stream (index = the thread's number in the core) and the memory ports.
    pub fn warm_parts(&mut self) -> (&mut BranchUnit, Vec<&mut ThreadCtx>, CoreMemPorts) {
        (&mut self.bpred, harts_mut!(self).map(|h| &mut h.ctx).collect(), self.ports)
    }

    /// What each hardware thread is doing now (see [`HwThreadState`]).
    pub fn hw_threads(&self) -> Vec<HwThreadState> {
        harts!(self)
            .enumerate()
            .map(|(t, h)| {
                let state = if h.done {
                    HwThreadRun::Done
                } else if h.ctx.waiting() && h.rob_len() == 0 {
                    HwThreadRun::Waiting
                } else if h.wp_active {
                    HwThreadRun::WrongPath
                } else if h.fetch_waiting_mispredict || h.fetch_block_on != NONE {
                    HwThreadRun::Recovering
                } else {
                    HwThreadRun::Active
                };
                HwThreadState {
                    core: self.core_id,
                    thread: t as u32,
                    tid: h.ctx.tid,
                    pc: h.ctx.fe.pc(),
                    state,
                    insts: if self.smt { h.acc.insts } else { self.stats.insts },
                    rob: h.rob_len() as u32,
                    iq: h.iq_len as u32,
                    lq: h.lq.len() as u32,
                    sq: h.sq.len() as u32,
                    store_buffer: h.store_buf.len() as u32,
                    fetch_queue: h.fetch_q.len() as u32,
                }
            })
            .collect()
    }

    #[inline(always)]
    fn slot<const S: bool>(&self, id: u64) -> usize {
        (tid::<S>(id) << self.cap_shift) | (id & self.mask) as usize
    }
    #[inline(always)]
    fn entry<const S: bool>(&self, id: u64) -> &Entry {
        &self.rob[self.slot::<S>(id)]
    }
    #[inline(always)]
    fn entry_mut<const S: bool>(&mut self, id: u64) -> &mut Entry {
        let s = self.slot::<S>(id);
        &mut self.rob[s]
    }
    #[inline(always)]
    fn in_rob<const S: bool>(&self, id: u64) -> bool {
        let h = &hr!(self, tid::<S>(id));
        id >= h.head_id && id < h.next_id
    }
    /// Hardware threads, known to be 1 in the single-threaded build.
    #[inline(always)]
    fn nt<const S: bool>(&self) -> usize {
        if S {
            self.n
        } else {
            1
        }
    }

    /// Reorder-buffer entries in use (all threads).
    #[inline]
    pub fn rob_len(&self) -> usize {
        const S: bool = true;
        self.total::<S, _>(|h| h.rob_len())
    }

    /// `f` summed over the hardware threads.
    #[inline(always)]
    fn total<const S: bool, F: Fn(&Hart) -> usize>(&self, f: F) -> usize {
        if !S {
            f(&self.hart0)
        } else {
            f(&self.hart0) + self.more.iter().map(f).sum::<usize>()
        }
    }

    /// Record id of a micro-op in the pipeline view, unique over threads
    /// (the plain sequence number with one thread).
    #[inline]
    fn pv_id(&self, id: u64) -> u64 {
        const S: bool = true;
        (id & ID_MASK) * self.n as u64 + tid::<S>(id) as u64
    }

    #[inline]
    fn set_ready<const S: bool>(&mut self, id: u64) {
        let s = self.slot::<S>(id);
        let w = &mut self.ready_bits[s >> 6];
        let bit = 1u64 << (s & 63);
        if *w & bit == 0 {
            *w |= bit;
            self.ready_count += 1;
            if S {
                hw!(self, tid::<S>(id)).ready_count += 1;
            }
        }
    }
    #[inline]
    fn clear_ready<const S: bool>(&mut self, id: u64) {
        let s = self.slot::<S>(id);
        let w = &mut self.ready_bits[s >> 6];
        let bit = 1u64 << (s & 63);
        if *w & bit != 0 {
            *w &= !bit;
            self.ready_count -= 1;
            if S {
                hw!(self, tid::<S>(id)).ready_count -= 1;
            }
        }
    }

    /// Append thread `t`'s ready entries in age order (at most `max`).
    fn ready_in_age_order<const S: bool>(&self, t: usize, out: &mut Vec<u64>, max: usize) {
        let h = &hr!(self, t);
        // (One thread: the core's count is the thread's.)
        let ready = if S { h.ready_count } else { self.ready_count };
        let want = ready.min(max);
        if want == 0 {
            return;
        }
        let cap = 1usize << self.cap_shift;
        let base = t << self.cap_shift;
        let head = (h.head_id & self.mask) as usize;
        let len = h.rob_len();
        out.reserve(want);
        let end = out.len() + want;
        // The ring from the head to its end, then from its start.
        let first = len.min(cap - head);
        if self.ready_slots(base + head, first, h.head_id, out, end) && len > first {
            self.ready_slots(base, len - first, h.head_id + first as u64, out, end);
        }
    }

    /// Append the ids of the ready slots among `from..from + n` (slot
    /// `from` holds `id`, the next ones `id + 1`, ...) until `out` holds
    /// `end` entries. Returns whether `out` can take more.
    #[inline]
    fn ready_slots(&self, from: usize, n: usize, id: u64, out: &mut Vec<u64>, end: usize) -> bool {
        let stop = from + n;
        let mut s = from;
        while s < stop {
            let span = (64 - (s & 63)).min(stop - s);
            let mut w = self.ready_bits[s >> 6] >> (s & 63);
            if span < 64 {
                w &= (1u64 << span) - 1;
            }
            let at = id + (s - from) as u64;
            while w != 0 {
                out.push(at + w.trailing_zeros() as u64);
                if out.len() == end {
                    return false;
                }
                w &= w - 1;
            }
            s += span;
        }
        true
    }

    /// Every thread's ready entries (at most `max` each), oldest first over
    /// the threads: each thread's list is already in age order and ages are
    /// unique, so merging the lists gives exactly the sorted order.
    fn ready_merged(&mut self, out: &mut Vec<u64>, max: usize) {
        const S: bool = true;
        let mut runs = std::mem::take(&mut self.merge_scratch);
        runs.clear();
        // (start, end) of each thread's run in `runs`.
        let mut seg = [(0usize, 0usize); 8];
        let mut k = 0;
        for t in 0..self.nt::<S>() {
            let start = runs.len();
            self.ready_in_age_order::<S>(t, &mut runs, max);
            if runs.len() > start {
                seg[k] = (start, runs.len());
                k += 1;
            }
        }
        match k {
            0 => {}
            1 => out.extend_from_slice(&runs),
            _ => {
                let age = |id: u64| self.ages[self.slot::<S>(id)];
                out.reserve(runs.len());
                loop {
                    // The run whose next entry is oldest.
                    let mut best = usize::MAX;
                    let mut best_age = u64::MAX;
                    for (r, &(s, e)) in seg[..k].iter().enumerate() {
                        if s < e {
                            let a = age(runs[s]);
                            if a < best_age {
                                best_age = a;
                                best = r;
                            }
                        }
                    }
                    if best == usize::MAX {
                        break;
                    }
                    out.push(runs[seg[best].0]);
                    seg[best].0 += 1;
                }
            }
        }
        self.merge_scratch = runs;
    }

    /// The store buffer cannot take another store of thread `t`.
    #[inline]
    fn store_buffer_full<const S: bool>(&self, t: usize) -> bool {
        if S && self.shares.store_buffer != usize::MAX {
            hr!(self, t).store_buf.len() >= self.shares.store_buffer
        } else {
            self.total::<S, _>(|h| h.store_buf.len()) >= self.cfg.store_buffer.max(1) as usize
        }
    }

    // ------------------------------------------------------------- commit
    fn commit<const S: bool>(&mut self, now: Cycle, mem: &mut MemSystem) -> usize {
        for t in 0..self.nt::<S>() {
            let h = &mut hw!(self, t);
            h.sb_full = false;
            while let Some(&(t, _)) = h.store_buf.front() {
                if t <= now {
                    h.store_buf.pop_front();
                } else {
                    break;
                }
            }
        }
        let mut slots = 0;
        let n = self.nt::<S>();
        let committed = if n == 1 {
            self.commit_thread::<S>(0, now, mem, &mut slots)
        } else {
            // The commit width goes to the threads in turn, starting with a
            // different one every cycle something commits.
            let start = self.commit_rr;
            let mut c = 0;
            for k in 0..n {
                c += self.commit_thread::<S>((start + k) % n, now, mem, &mut slots);
            }
            if c > 0 {
                self.commit_rr = (start + 1) % n;
            }
            c
        };
        if committed > 0 {
            self.last_commit = now;
        }
        committed
    }

    /// Commit thread `t`'s oldest micro-ops in program order while commit
    /// slots remain; returns how many committed.
    fn commit_thread<const S: bool>(&mut self, t: usize, now: Cycle, mem: &mut MemSystem, slots: &mut usize) -> usize {
        let width = self.cfg.commit_width as usize;
        if *slots >= width {
            return 0;
        }
        let mut n = 0;
        let space = if S { hr!(self, t).ctx.addr_space } else { 0 };
        while hr!(self, t).head_id < hr!(self, t).next_id {
            let id = hr!(self, t).head_id;
            // A fused branch retires in the slot of the instruction before it.
            let fused = self.entry::<S>(id).fused && n > 0;
            if *slots >= width && !fused {
                break;
            }
            let (issued, complete, is_store) = {
                let e = self.entry::<S>(id);
                // An atomic performed its write at the head (see `issue`).
                (e.issued, e.complete, e.uop.class == OpClass::Store)
            };
            if !issued || complete > now {
                break;
            }
            if is_store {
                if self.store_buffer_full::<S>(t) {
                    hw!(self, t).sb_full = true;
                    if S {
                        self.stall_mask |= 1 << SB_FULL;
                        hw!(self, t).acc.stalls.store_buffer_full += 1;
                    } else {
                        self.stats.stalls.store_buffer_full += 1;
                    }
                    break;
                }
                let e = self.entry::<S>(id);
                let (mem_info, pc) = (e.uop.mem, e.uop.pc);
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
                // A store without an address (trace input) takes its drain
                // slot but writes nothing the model can place.
                if let Some(m) = mem_info {
                    let addr = m.addr.wrapping_add(space);
                    let done = match self.profile.as_mut() {
                        Some(p) => {
                            let (done, depth) = self.ports.store_depth(mem, addr, m.size as u32, pc, start);
                            p.entry(pc).or_default().miss(depth);
                            done
                        }
                        None => self.ports.store(mem, addr, m.size as u32, pc, start),
                    };
                    hw!(self, t).store_buf.push_back((done, m));
                }
            }
            hw!(self, t).head_id += 1;
            let s = self.slot::<S>(id);
            let e = &self.rob[s];
            debug_assert!(!e.wp, "a wrong-path micro-op reached commit");
            let uop = e.uop;
            let h = &mut hw!(self, t);
            if uop.is_load() {
                h.lq.pop_front();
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
                self.bpred.commit(t, uop.pc);
            }
            if uop.is_store() {
                self.stats.stores += 1;
                h.sq.pop_front();
                if let Some(m) = uop.mem {
                    self.st_index.remove(m, id);
                }
            }
            h.int_inflight -= e.int_dsts as u32;
            h.fp_inflight -= e.fp_dsts as u32;
            h.vec_inflight -= e.vec_dsts as u32;
            if uop.serialize {
                h.serialize_inflight -= 1;
            }
            self.stats.uops += 1;
            if e.fused {
                self.fused_retired += 1;
            }
            if uop.last_uop {
                self.stats.insts += 1;
            }
            if S {
                h.acc.uops += 1;
                h.acc.fused_retired += e.fused as u64;
                h.acc.insts += uop.last_uop as u64;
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
                let e = &self.rob[s];
                let mut st = e.stages;
                st[5] = now;
                // A mispredicted branch redirects fetch when it completes.
                let (mp, ml) = (e.mispredicted.then_some(st[4]), e.mem_lat);
                let (pid, tid) = (self.pv_id(id), hr!(self, t).ctx.tid);
                self.pipeview.push(pid, tid, uop.seq, uop.pc, uop.uop_idx, uop.class, st, false, mp, ml);
            }
            n += 1;
            if !fused {
                *slots += 1;
            }
        }
        if n == 0 && hr!(self, t).head_id < hr!(self, t).next_id {
            let sb_full = hr!(self, t).sb_full;
            self.profile_head_stall::<S>(t, sb_full, 1);
        }
        n
    }

    /// Charge `k` cycles in which thread `t` committed nothing to the PC at
    /// the head of its window, by cause (per-PC profile).
    fn profile_head_stall<const S: bool>(&mut self, t: usize, sb_full: bool, k: u64) {
        if self.profile.is_none() {
            return;
        }
        let e = self.entry::<S>(hr!(self, t).head_id);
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
    fn wake_consumers<const S: bool>(&mut self, id: u64, complete: Cycle) {
        let (ws, n) = {
            let e = self.entry::<S>(id);
            (e.waiters, e.nwait as usize)
        };
        let wake = |me: &mut Self, w: u64| {
            if !me.in_rob::<S>(w) {
                return;
            }
            let c = me.entry_mut::<S>(w);
            c.pending -= 1;
            c.ready_at = c.ready_at.max(complete);
            if c.pending == 0 {
                let r = c.ready_at;
                me.wake_wheel.push(r, w);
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

    fn issue<const S: bool>(&mut self, now: Cycle, mem: &mut MemSystem, scratch: &mut Vec<u64>) -> usize {
        let mut wheel = std::mem::take(&mut self.wake_wheel);
        wheel.drain(now, |id| {
            if self.in_rob::<S>(id) && !self.entry::<S>(id).issued {
                self.set_ready::<S>(id);
            }
        });
        self.wake_wheel = wheel;
        if self.ready_count == 0 {
            return 0;
        }
        let width = self.cfg.issue_width as usize;
        // Select examines every ready entry (oldest first) up to the IQ
        // size, over all threads.
        let max = self.cfg.iq_size as usize + width;
        scratch.clear();
        if S {
            self.ready_merged(scratch, max);
        } else {
            self.ready_in_age_order::<S>(0, scratch, max);
        }
        let mut issued = 0;
        // The oldest memory-order violation of each thread.
        let mut violation: [Option<(u64, Cycle)>; 8] = [None; 8];
        // Threads whose `Hart::pending_stores` is current in this cycle
        // (store-set training makes it stale).
        let mut pending_valid = 0u8;
        self.full_pools = 0;
        for &id in scratch.iter() {
            if issued >= width {
                break;
            }
            let t = tid::<S>(id);
            let (class, serialize, is_load, has_addr, pc) = {
                let e = self.entry::<S>(id);
                (e.uop.class, e.uop.serialize, e.uop.is_load(), e.uop.mem.is_some(), e.uop.pc)
            };
            if (serialize || class == OpClass::Atomic) && id != hr!(self, t).head_id {
                continue;
            }
            // An atomic performs at the head once every older store of its
            // thread has left the store buffer (a locked RMW / AMO is a full
            // barrier for stores on x86-TSO and in common RISC-V
            // implementations).
            if class == OpClass::Atomic && self.store_buffer_busy::<S>(t, now) {
                continue;
            }
            let ordered_load = is_load && class != OpClass::Atomic;
            if ordered_load {
                // The ordering policy first (a load without an address has
                // none): an older unissued store holds the load back.
                if has_addr && hr!(self, t).unissued_stores > 0 && self.cfg.mem_dep != MemDepPolicy::Oracle {
                    if pending_valid & (1 << t) == 0 {
                        self.gather_pending_stores::<S>(t);
                        pending_valid |= 1 << t;
                    }
                    let p = &hr!(self, t).pending_stores;
                    let waits = match self.cfg.mem_dep {
                        MemDepPolicy::Conservative => p.first().is_some_and(|&(s, _)| s < id),
                        _ => {
                            let lset = self.store_sets.set_of(pc);
                            lset != 0 && p.iter().take_while(|&&(s, _)| s < id).any(|&(_, set)| set == lset)
                        }
                    };
                    if waits {
                        continue;
                    }
                }
            }
            if self.full_pools != 0 && self.full_pools & self.fus.pool_bit(class) != 0 {
                continue;
            }
            let (mut fwd, mut sb_fwd) = (NONE, false);
            if ordered_load {
                match self.load_order::<S>(id, now) {
                    Some(f) => (fwd, sb_fwd) = f,
                    None => continue,
                }
            }
            let Some((lat, unit)) = self.fus.try_issue(class, now) else {
                self.full_pools |= self.fus.pool_bit(class);
                continue;
            };
            let uop = self.entry::<S>(id).uop;
            let space = if S { hr!(self, t).ctx.addr_space } else { 0 };
            let mut note_violation = |v: Option<u64>| {
                if let Some(v) = v {
                    let slot = &mut violation[tid::<S>(v)];
                    if slot.map(|(vid, _)| v < vid).unwrap_or(true) {
                        *slot = Some((v, now + lat as u64));
                    }
                }
            };
            let complete = match class {
                // Trace input without addresses: an L1 hit, as in the
                // in-order core.
                OpClass::Load | OpClass::Atomic if uop.mem.is_none() => {
                    now + lat as u64 + self.ports.l1d_latency as u64
                }
                OpClass::Load => {
                    let m = uop.mem.expect("address checked above");
                    if fwd != NONE {
                        // Forwarding from the store queue takes about as long as
                        // an L1 hit, and cannot finish before the store data
                        // exists.
                        let sc = self.entry::<S>(fwd).complete;
                        (now + lat as u64 + self.cfg.store_forward_latency as u64).max(sc + 1)
                    } else if sb_fwd {
                        now + lat as u64 + self.cfg.store_forward_latency as u64
                    } else {
                        let (t, depth) = self.load_depth(mem, m.addr.wrapping_add(space), uop.pc, now + lat as u64);
                        let e = self.entry_mut::<S>(id);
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
                    let v = self.check_violation::<S>(id);
                    if v.is_some() {
                        // The store sets were trained.
                        pending_valid = 0;
                    }
                    note_violation(v);
                    let m = uop.mem.expect("address checked above");
                    let addr = m.addr.wrapping_add(space);
                    let (data, depth) = self.load_depth_x(mem, addr, uop.pc, now + lat as u64, true);
                    self.entry_mut::<S>(id).mem_depth = depth;
                    // The write hits the line just obtained and completes the
                    // read-modify-write in the cache, not via the store buffer.
                    self.ports.store(mem, addr, m.size as u32, uop.pc, data);
                    data + 1
                }
                OpClass::Prefetch => {
                    // A software prefetch starts the line fill; nothing waits for it.
                    if let Some(m) = uop.mem {
                        let addr = m.addr.wrapping_add(space);
                        if self.entry::<S>(id).wp {
                            let (_, depth) = self.load_depth(mem, addr, uop.pc, now + lat as u64);
                            self.count_wrong_path_load(depth);
                        } else {
                            self.ports.load(mem, addr, uop.pc, now + lat as u64);
                        }
                    }
                    now + lat as u64
                }
                OpClass::Store => {
                    // Address now known: detect younger loads that already
                    // executed with stale data.
                    let v = self.check_violation::<S>(id);
                    if v.is_some() {
                        // The store sets were trained.
                        pending_valid = 0;
                    }
                    note_violation(v);
                    now + lat as u64
                }
                OpClass::Custom0 | OpClass::Custom1 | OpClass::Custom2 | OpClass::Custom3 => {
                    let wp = self.entry::<S>(id).wp;
                    self.custom_issue::<S>(t, class, unit, &uop, wp, space, now, lat, mem)
                }
                _ => now + lat as u64,
            };
            let head = hr!(self, t).head_id;
            if self.entry::<S>(id).wp {
                self.stats.wrong_path.executed += 1;
            }
            let e = self.entry_mut::<S>(id);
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
            let h = &mut hw!(self, t);
            if uop.is_store() {
                h.unissued_stores -= 1;
                if pending_valid & (1 << t) != 0 {
                    if let Some(i) = h.pending_stores.iter().position(|&(s, _)| s == id) {
                        h.pending_stores.remove(i);
                        // Conservative keeps only the oldest unissued store:
                        // once it issues, the next load gathers again.
                        if h.pending_stores.is_empty() && h.unissued_stores > 0 {
                            pending_valid &= !(1 << t);
                        }
                    }
                }
            }
            h.iq_len -= 1;
            self.clear_ready::<S>(id);
            self.completions.push(complete);
            self.wake_consumers::<S>(id, complete);
            issued += 1;
        }
        for v in violation.iter().take(self.nt::<S>()) {
            if let Some((load_id, when)) = *v {
                self.squash_from::<S>(load_id, when + self.cfg.mispredict_penalty as u64);
                self.stats.stalls.memory_order_violations += 1;
                if S {
                    hw!(self, tid::<S>(load_id)).acc.stalls.memory_order_violations += 1;
                }
            }
        }
        issued
    }

    /// Gather thread `t`'s unissued stores into `Hart::pending_stores`: all
    /// of them under store sets, only the oldest under the conservative
    /// policy (a load waits for any older unissued store, so the oldest
    /// decides).
    #[inline(never)]
    fn gather_pending_stores<const S: bool>(&mut self, t: usize) {
        let sets = self.cfg.mem_dep == MemDepPolicy::StoreSets;
        let mut out = std::mem::take(&mut hw!(self, t).pending_stores);
        out.clear();
        for &s in &hr!(self, t).sq {
            let e = self.entry::<S>(s);
            if !e.issued {
                if !sets {
                    out.push((s, 0));
                    break;
                }
                out.push((s, self.store_sets.set_of(e.uop.pc)));
            }
        }
        hw!(self, t).pending_stores = out;
    }

    /// Thread `t`'s store buffer still holds a store at `now` (out of line:
    /// only atomics ask, and the select loop of [`OooCore::issue`] stays
    /// small).
    #[inline(never)]
    fn store_buffer_busy<const S: bool>(&self, t: usize, now: Cycle) -> bool {
        hr!(self, t).store_buf.iter().any(|&(w, _)| w > now)
    }

    /// The memory-ordering checks of the load `id` at `now`, after its
    /// ordering policy (see [`OooCore::issue`]): `None` if it must wait,
    /// else the store it forwards from (`NONE` for none) and whether a
    /// committed store in the store buffer forwards instead.
    #[inline]
    fn load_order<const S: bool>(&self, id: u64, now: Cycle) -> Option<(u64, bool)> {
        let fwd = self.disambiguate::<S>(id)?;
        // No older store in the window: committed stores still in the
        // store buffer forward their data, or block a partially
        // overlapping load until they have written the L1D.
        let mut sb_fwd = false;
        if fwd == NONE && !hr!(self, tid::<S>(id)).store_buf.is_empty() {
            match self.store_buffer_lookup::<S>(id, now) {
                Some(true) => sb_fwd = true,
                Some(false) => return None,
                None => {}
            }
        }
        Some((fwd, sb_fwd))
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

    /// Decide whether a load may issue, once its ordering policy lets it
    /// (see [`OooCore::issue`]). `Some(store)` forwards from that store,
    /// `Some(NONE)` reads the cache, `None` must wait. Only the load's own
    /// thread's stores are considered.
    fn disambiguate<const S: bool>(&self, load_id: u64) -> Option<u64> {
        let le = self.entry::<S>(load_id);
        // Without an address (trace input) nothing orders the load.
        let Some(lm) = le.uop.mem else { return Some(NONE) };
        // Youngest older store whose bytes overlap the load.
        let mut youngest = NONE;
        self.st_index.for_each(lm, |sid| {
            if same::<S>(sid, load_id) && sid < load_id && self.in_rob::<S>(sid) && (youngest == NONE || sid > youngest)
            {
                let sm = self.entry::<S>(sid).uop.mem.unwrap();
                if overlaps(sm.addr, sm.size, lm.addr, lm.size) {
                    youngest = sid;
                }
            }
        });
        if youngest == NONE {
            return Some(NONE);
        }
        let s = self.entry::<S>(youngest);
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

    /// Youngest committed store of the load's thread still in the store
    /// buffer that overlaps the load: `Some(true)` if it covers the load
    /// (forward), `Some(false)` if it overlaps only partially (wait until it
    /// has written the L1D), `None` if there is none.
    fn store_buffer_lookup<const S: bool>(&self, load_id: u64, now: Cycle) -> Option<bool> {
        let lm = self.entry::<S>(load_id).uop.mem?;
        hr!(self, tid::<S>(load_id))
            .store_buf
            .iter()
            .rev()
            .find(|&&(t, sm)| t > now && overlaps(sm.addr, sm.size, lm.addr, lm.size))
            .map(|&(_, sm)| covers(sm.addr, sm.size, lm.addr, lm.size))
    }

    /// A store just resolved its address: find the oldest younger load of
    /// its thread that already executed without seeing it.
    fn check_violation<const S: bool>(&mut self, store_id: u64) -> Option<u64> {
        if self.cfg.mem_dep != MemDepPolicy::StoreSets {
            return None;
        }
        let s = self.entry::<S>(store_id);
        // The wrong path is squashed anyway: its stores and loads neither
        // cause violations nor train the store sets.
        if s.wp {
            return None;
        }
        let sm = s.uop.mem?;
        let spc = s.uop.pc;
        let mut oldest = NONE;
        self.ld_index.for_each(sm, |lid| {
            if lid > store_id && lid < oldest && same::<S>(lid, store_id) && self.in_rob::<S>(lid) {
                let l = self.entry::<S>(lid);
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
        let lpc = self.entry::<S>(oldest).uop.pc;
        self.store_sets.train(lpc, spc);
        Some(oldest)
    }

    /// Squash `from_id` and everything younger of its thread; re-fetch them
    /// at `resume`. A wrong path in flight is dropped (not re-fetched) and
    /// the frontend and predictor state restored first.
    fn squash_from<const S: bool>(&mut self, from_id: u64, resume: Cycle) {
        let t = tid::<S>(from_id);
        let had_wp = hr!(self, t).wp_active;
        if had_wp {
            self.leave_wrong_path::<S>(t);
        }
        if self.in_rob::<S>(from_id) {
            hw!(self, t).last_badspec_pc = self.entry::<S>(from_id).uop.pc;
        }
        self.flush::<S>(t, from_id, resume, true);
        if had_wp {
            // A wrong-path I-cache stall does not delay the correct path.
            let h = &mut hw!(self, t);
            h.fetch_stall_until = resume;
            h.pending_line = (u64::MAX, 0);
        }
    }

    /// The mispredicted branch whose wrong path thread `t` is fetching
    /// resolved at `at`: squash the wrong path, restore the frontend and
    /// predictor, and resume fetch on the correct path a redirect penalty
    /// later.
    #[cold]
    #[inline(never)]
    fn squash_wrong_path<const S: bool>(&mut self, t: usize, at: Cycle) {
        let from = hr!(self, t).wp_branch + 1;
        self.leave_wrong_path::<S>(t);
        let resume = at + self.cfg.mispredict_penalty as u64;
        self.flush::<S>(t, from, resume, false);
        let h = &mut hw!(self, t);
        h.fetch_stall_until = resume;
        h.pending_line = (u64::MAX, 0);
    }

    fn leave_wrong_path<const S: bool>(&mut self, t: usize) {
        let h = &mut hw!(self, t);
        h.ctx.end_wrong_path();
        h.wp_active = false;
        h.wp_branch = NONE;
        self.bpred.restore(t);
    }

    /// Remove `from_id` and every younger micro-op of thread `t` from the
    /// window and its fetch queue; with `replay`, the correct-path ones are
    /// re-fetched at `resume` (wrong-path ones never are). The other
    /// threads keep every micro-op.
    fn flush<const S: bool>(&mut self, t: usize, from_id: u64, resume: Cycle, replay_uops: bool) {
        let next_id = hr!(self, t).next_id;
        let mut replay: Vec<MicroOp> = Vec::with_capacity((next_id - from_id) as usize + hr!(self, t).fetch_q.len());
        let mut flags: Vec<bool> = Vec::with_capacity(replay.capacity());
        let n = next_id - from_id;
        // Rename slots of the squashed micro-ops (a fused branch used none).
        let mut slots = n;
        let mut correct = 0;
        let tid = hr!(self, t).ctx.tid;
        for id in from_id..next_id {
            let e = self.entry::<S>(id).clone();
            let h = &mut hw!(self, t);
            if let Some(m) = e.uop.mem {
                if e.uop.is_store() {
                    self.st_index.remove(m, id);
                    if !e.issued {
                        h.unissued_stores -= 1;
                    }
                }
                if e.uop.is_load() && e.issued {
                    self.ld_index.remove(m, id);
                }
            }
            if !e.issued {
                h.iq_len -= 1;
            }
            h.int_inflight -= e.int_dsts as u32;
            h.fp_inflight -= e.fp_dsts as u32;
            h.vec_inflight -= e.vec_dsts as u32;
            if e.uop.serialize {
                h.serialize_inflight -= 1;
            }
            self.clear_ready::<S>(id);
            if self.pipeview.enabled() {
                // The flush happens when the violation is detected; fetch
                // resumes a mispredict penalty later. Stages the micro-op
                // would only have reached after the flush did not happen.
                let flush = resume.saturating_sub(self.cfg.mispredict_penalty as u64);
                let mut st = e.stages.map(|c| if c > flush { 0 } else { c });
                st[0] = e.stages[0];
                st[5] = flush;
                let mp = e.mispredicted.then_some(st[4]);
                let pid = self.pv_id(id);
                self.pipeview.push(pid, tid, e.uop.seq, e.uop.pc, e.uop.uop_idx, e.uop.class, st, true, mp, e.mem_lat);
            }
            if e.fused {
                slots -= 1;
            }
            // A no-op is marked issued at rename without using a unit.
            if e.issued && e.uop.class != OpClass::Nop {
                self.act.squashed_issued += 1;
            }
            if !e.wp {
                correct += 1;
                if replay_uops {
                    replay.push(e.uop);
                    flags.push(e.mispredicted);
                }
            }
        }
        // (A flush runs before the cycle's accounting: the entries were in
        // the buffer up to the cycle before.)
        let now = self.now;
        let h = &mut hw!(self, t);
        for f in h.fetch_q.drain(..) {
            h.fq_booked += now.saturating_sub(f.buf_from);
            if replay_uops && !f.wp {
                replay.push(f.uop);
                flags.push(f.mispredicted);
            }
        }
        // Replayed uops keep their original prediction outcome: the predictor
        // already saw them and must not be trained (or the RAS updated) twice.
        if replay_uops {
            let mut rf: VecDeque<bool> = flags.into();
            rf.append(&mut h.replay_flags);
            h.replay_flags = rf;
        }
        self.stats.squashed_uops += correct;
        self.stats.topdown.retiring = self.stats.topdown.retiring.saturating_sub(slots);
        self.stats.topdown.bad_speculation += slots;
        if S {
            let a = &mut h.acc;
            a.squashed += correct;
            a.topdown.retiring = a.topdown.retiring.saturating_sub(slots);
            a.topdown.bad_speculation += slots;
        }
        self.wake_wheel.retain(|id| !same::<S>(id, from_id) || id < from_id);
        self.wait_overflow.retain(|&(p, c)| !same::<S>(p, from_id) || (p < from_id && c < from_id));
        h.lq.retain(|&id| id < from_id);
        h.sq.retain(|&id| id < from_id);
        h.next_id = from_id;
        h.rat.fill(NONE);
        let (head, cap_shift, mask) = (h.head_id, self.cap_shift, self.mask);
        for id in head..from_id {
            let e = &mut self.rob[(t << cap_shift) | (id & mask) as usize];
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
                    hw!(self, t).rat[d as usize] = id;
                }
            }
        }
        let h = &mut hw!(self, t);
        if h.fetch_block_on != NONE && h.fetch_block_on >= from_id {
            h.fetch_block_on = NONE;
        }
        h.fetch_waiting_mispredict = false;
        if replay_uops {
            h.ctx.replay(replay.into_iter());
        }
        h.fetch_stall_until = h.fetch_stall_until.max(resume);
        h.badspec_until = h.badspec_until.max(resume + self.cfg.frontend_latency as u64);
        h.last_line = u64::MAX;
        h.pending_line = (u64::MAX, 0);
    }

    // ------------------------------------------------------------- rename
    /// Rename and dispatch up to the rename width over all threads;
    /// returns the rename slots used.
    fn rename<const S: bool>(&mut self, now: Cycle) -> usize {
        let n = self.nt::<S>();
        let mut used = 0;
        if n == 1 {
            hw!(self, 0).renamed = 0;
            hw!(self, 0).backend_block = false;
            self.rename_thread::<S>(0, now, &mut used);
            return used;
        }
        for h in harts_mut!(self) {
            h.renamed = 0;
            h.backend_block = false;
        }
        // Each thread renames in program order until it blocks; the width
        // left goes to the next, starting with a different thread every
        // cycle something is renamed.
        let start = self.rename_rr;
        for k in 0..n {
            if used >= self.cfg.rename_width as usize {
                break;
            }
            self.rename_thread::<S>((start + k) % n, now, &mut used);
        }
        if used > 0 {
            self.rename_rr = (start + 1) % n;
        }
        used
    }

    /// Thread `t` is blocked at rename by structure `code` (see `last_stall`).
    #[inline]
    fn rename_stall<const S: bool>(&mut self, t: usize, code: u8) {
        if S {
            self.stall_mask |= 1 << code;
        } else {
            bump_stall(&mut self.stats.stalls, code, 1);
        }
        let h = &mut hw!(self, t);
        if S {
            bump_stall(&mut h.acc.stalls, code, 1);
        }
        h.last_stall = code;
        h.backend_block = true;
    }

    /// Rename thread `t`'s micro-ops while `used` is below the rename width.
    fn rename_thread<const S: bool>(&mut self, t: usize, now: Cycle, used: &mut usize) {
        // The next micro-op is a branch fused with the one just renamed.
        let mut fuse_next = false;
        let width = self.cfg.rename_width as usize;
        let sh = self.shares;
        while *used < width || fuse_next {
            let h = &hr!(self, t);
            let Some(f) = h.fetch_q.front() else { break };
            if f.ready > now {
                break;
            }
            let u = f.uop;
            let rob_len = h.rob_len();
            // Serializing ops wait for their thread's window to empty;
            // fences also wait for its store buffer to drain.
            let fence_wait = u.class == OpClass::Fence && !h.store_buf.is_empty();
            if h.serialize_inflight > 0 || (u.serialize && rob_len > 0) || fence_wait {
                self.rename_stall::<S>(t, 1);
                break;
            }
            let rob_full = if S && sh.rob != usize::MAX {
                rob_len >= sh.rob
            } else {
                self.total::<S, _>(|h| h.rob_len()) >= self.cfg.rob_size as usize
            };
            if rob_full {
                self.rename_stall::<S>(t, 2);
                break;
            }
            let iq_full = if S && sh.iq != usize::MAX {
                h.iq_len >= sh.iq
            } else {
                self.total::<S, _>(|h| h.iq_len) >= self.cfg.iq_size as usize
            };
            if iq_full {
                self.rename_stall::<S>(t, 3);
                break;
            }
            if u.is_load() {
                let lq_full = if S && sh.lq != usize::MAX {
                    h.lq.len() >= sh.lq
                } else {
                    self.total::<S, _>(|h| h.lq.len()) >= self.cfg.lq_size as usize
                };
                if lq_full {
                    self.rename_stall::<S>(t, 4);
                    break;
                }
            }
            // Committed ("senior") stores keep their SQ entry until they drain
            // from the store buffer.
            if u.is_store() {
                let sq_full = if S && sh.sq != usize::MAX {
                    h.sq.len() + h.store_buf.len() >= sh.sq
                } else {
                    self.total::<S, _>(|h| h.sq.len() + h.store_buf.len()) >= self.cfg.sq_size as usize
                };
                if sq_full {
                    self.rename_stall::<S>(t, 5);
                    break;
                }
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
            let ((int_used, fp_used, vec_used), (int_cap, fp_cap, vec_cap)) = if S && sh.int_regs != u32::MAX {
                ((h.int_inflight, h.fp_inflight, h.vec_inflight), (sh.int_regs, sh.fp_regs, sh.vec_regs))
            } else if S {
                let used = harts!(self)
                    .fold((0, 0, 0), |a, h| (a.0 + h.int_inflight, a.1 + h.fp_inflight, a.2 + h.vec_inflight));
                (used, (self.int_free, self.fp_free, self.vec_free))
            } else {
                ((h.int_inflight, h.fp_inflight, h.vec_inflight), (self.int_free, self.fp_free, self.vec_free))
            };
            if int_used + ni as u32 > int_cap {
                self.rename_stall::<S>(t, 6);
                break;
            }
            if fp_used + nf as u32 > fp_cap {
                self.rename_stall::<S>(t, 7);
                break;
            }
            if vec_used + nv as u32 > vec_cap {
                self.rename_stall::<S>(t, 8);
                break;
            }
            let fb = self.cfg.fetch_buffer as usize;
            let h = &mut hw!(self, t);
            let f = h.pop_fetched(now, fb);
            let id = h.next_id;
            h.next_id += 1;
            let head = h.head_id;
            // Link to producers.
            let mut pending = 0u8;
            let mut ready_at: Cycle = 0;
            let mut seen = [NONE; 3];
            for (k, r) in u.srcs.iter().enumerate() {
                if *r == REG_NONE {
                    continue;
                }
                let p = hr!(self, t).rat[*r as usize];
                if p == NONE || p < head || seen[..k].contains(&p) {
                    continue;
                }
                seen[k] = p;
                let pe = self.entry_mut::<S>(p);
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
            let h = &mut hw!(self, t);
            for d in u.dst_iter() {
                h.rat[d as usize] = id;
            }
            h.int_inflight += ni as u32;
            h.fp_inflight += nf as u32;
            h.vec_inflight += nv as u32;
            if u.serialize {
                h.serialize_inflight += 1;
            }
            let decode = (f.fetch_cycle + 1).min(now);
            let is_nop = u.class == OpClass::Nop;
            // Age orders the threads' micro-ops for select (one thread: ids do).
            if S {
                let slot = self.slot::<S>(id);
                self.ages[slot] = self.age;
                self.age += 1;
            }
            {
                let e = self.entry_mut::<S>(id);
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
                self.completions.push(now + 1);
            } else {
                hw!(self, t).iq_len += 1;
                if pending == 0 {
                    if ready_at <= now {
                        // Operands already available: ready for the next
                        // select, exactly as a wake-heap entry due at `now`
                        // (issue runs before rename, so it cannot issue
                        // this cycle either way).
                        self.set_ready::<S>(id);
                    } else {
                        self.wake_wheel.push(ready_at, id);
                    }
                }
            }
            if u.class.is_mem() && self.cfg.mem_dep == MemDepPolicy::StoreSets {
                self.store_sets.note_mem_op();
            }
            let h = &mut hw!(self, t);
            if u.is_load() {
                h.lq.push_back(id);
            }
            if u.is_store() {
                h.sq.push_back(id);
                if let Some(m) = u.mem {
                    self.st_index.add(m, id);
                }
                h.unissued_stores += 1;
            }
            if f.mispredicted {
                if h.wp_active {
                    // Its wrong path is being fetched: squash it when it resolves.
                    h.wp_branch = id;
                } else {
                    h.fetch_block_on = id;
                }
            }
            if fuse_next {
                // The fused branch shares the slot of the instruction just
                // renamed but takes its own ROB and issue-queue entry.
                fuse_next = false;
                self.act.fused += 1;
            } else {
                *used += 1;
                h.renamed += 1;
                fuse_next = self.cfg.macro_fusion && self.fuses_with_next::<S>(t, &u, now);
            }
        }
    }

    /// x86 macro-fusion: a single-micro-op ALU instruction that sets the
    /// flags (cmp, test, add, sub, and, inc, dec ...) followed by a
    /// conditional branch on them renames and retires in one slot, as on
    /// many x86-64 cores. (A simplification: the branch keeps its own ROB
    /// entry, issue-queue entry and issue slot, and issues once the flags
    /// are ready, where a fused micro-op would use one of each.) RISC-V
    /// needs no fusion here: compare-and-branch is already one instruction.
    fn fuses_with_next<const S: bool>(&self, t: usize, u: &MicroOp, now: Cycle) -> bool {
        let flags = self.flags_reg;
        if flags == REG_NONE
            || u.class != OpClass::IntAlu
            || !(u.first_uop() && u.last_uop)
            || u.mem.is_some()
            || !u.dsts.contains(&flags)
        {
            return false;
        }
        hr!(self, t).fetch_q.front().is_some_and(|f| {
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
    /// Resolve thread `t`'s pending misprediction once the branch has executed.
    #[inline]
    fn resolve_fetch_block<const S: bool>(&mut self, t: usize) {
        let id = hr!(self, t).fetch_block_on;
        if id == NONE {
            return;
        }
        if self.in_rob::<S>(id) {
            let e = self.entry::<S>(id);
            if e.issued {
                let resume = e.complete + self.cfg.mispredict_penalty as u64;
                let h = &mut hw!(self, t);
                h.fetch_stall_until = resume;
                h.badspec_until = resume + self.cfg.frontend_latency as u64;
                h.fetch_block_on = NONE;
                h.fetch_waiting_mispredict = false;
                h.last_line = u64::MAX;
            }
        } else {
            let h = &mut hw!(self, t);
            h.fetch_block_on = NONE;
            h.fetch_waiting_mispredict = false;
        }
    }

    /// Fetch for one thread; returns the micro-ops fetched and whether the
    /// fetch port served a thread with more than one thread (see below).
    fn fetch<const S: bool>(&mut self, now: Cycle, mem: &mut MemSystem) -> (usize, bool) {
        let n = self.nt::<S>();
        if n == 1 {
            self.resolve_fetch_block::<S>(0);
            return (self.fetch_thread::<S>(0, now, mem), false);
        }
        for t in 0..n {
            self.resolve_fetch_block::<S>(t);
        }
        let Some(t) = self.pick_fetch_thread::<S>(now) else { return (0, false) };
        self.fetch_rr = t;
        let uops = self.fetch_thread::<S>(t, now, mem);
        let a = &mut hw!(self, t).acc;
        a.fetch_cycles += 1;
        a.fetched += uops as u64;
        // The port served a thread, even if an I-cache miss stopped it: the
        // others may fetch next cycle, so this cycle is not idle.
        (uops, true)
    }

    /// The thread the fetch port serves this cycle (several threads): the
    /// next one in round-robin order that can fetch, or with ICOUNT the one
    /// with the fewest micro-ops in its fetch buffer and the issue queue
    /// (ties in round-robin order).
    fn pick_fetch_thread<const S: bool>(&mut self, now: Cycle) -> Option<usize> {
        let n = self.nt::<S>();
        let mut best: Option<(usize, usize)> = None;
        for k in 1..=n {
            let t = (self.fetch_rr + k) % n;
            if !self.can_fetch::<S>(t, now) {
                continue;
            }
            match self.cfg.smt.fetch_policy {
                SmtFetchPolicy::Rr => return Some(t),
                SmtFetchPolicy::Icount => {
                    let h = &hr!(self, t);
                    let count = h.fetch_q.len() + h.iq_len;
                    if best.is_none_or(|(c, _)| count < c) {
                        best = Some((count, t));
                    }
                }
            }
        }
        best.map(|(_, t)| t)
    }

    /// Thread `t` could fetch this cycle (the checks `fetch_thread` makes
    /// before its first instruction).
    fn can_fetch<const S: bool>(&mut self, t: usize, now: Cycle) -> bool {
        let cap = self.fetch_q_cap();
        let h = &mut hw!(self, t);
        if h.done || h.fetch_waiting_mispredict || h.fetch_block_on != NONE || now < h.fetch_stall_until {
            return false;
        }
        if h.fetch_q.len() >= cap {
            return false;
        }
        if h.ctx.peek().is_none() {
            if h.wp_active && !h.wp_stop_counted {
                h.wp_stop_counted = true;
                self.stats.wrong_path.stopped += 1;
            }
            return false;
        }
        true
    }

    /// Micro-ops a thread's front end holds at most: the fetch buffer and
    /// `fetch_width` per front-end latch stage.
    #[inline]
    fn fetch_q_cap(&self) -> usize {
        (self.cfg.fetch_buffer + self.cfg.fetch_width * self.cfg.frontend_latency) as usize
    }

    fn fetch_thread<const S: bool>(&mut self, t: usize, now: Cycle, mem: &mut MemSystem) -> usize {
        {
            let h = &hr!(self, t);
            if h.fetch_waiting_mispredict || h.fetch_block_on != NONE || now < h.fetch_stall_until {
                return 0;
            }
        }
        let block_bytes = self.cfg.fetch_block_bytes.max(4) as u64;
        let line_shift = 6;
        let mut macros = 0;
        let mut uops = 0;
        let mut blocks = 0u32;
        let mut cur_block = u64::MAX;
        let ready = now + self.cfg.frontend_latency as u64;
        let space = if S { hr!(self, t).ctx.addr_space } else { 0 };
        // The fetch buffer holds instructions that have left the frontend
        // pipeline and wait for rename; those still in flight through the
        // `frontend_latency` stages, or held there by a full buffer, occupy
        // pipeline latches (`fetch_width` per stage) instead.
        let cap = self.fetch_q_cap();
        let fb = self.cfg.fetch_buffer as usize;
        while macros < self.cfg.fetch_width as usize {
            if hr!(self, t).fetch_q.len() >= cap {
                break;
            }
            let h = &mut hw!(self, t);
            let Some(u) = h.ctx.peek() else {
                if h.wp_active && !h.wp_stop_counted {
                    h.wp_stop_counted = true;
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
                if line != h.last_line {
                    if line == h.pending_line.0 && now >= h.pending_line.1 {
                        // The line we stalled on has arrived.
                        h.pending_line = (u64::MAX, 0);
                    } else {
                        let t_line = if h.wp_active {
                            self.wrong_path_fetch(mem, pc.wrapping_add(space), now)
                        } else {
                            self.ports.fetch(mem, pc.wrapping_add(space), now)
                        };
                        let hit_t = now + self.ports.l1i_latency as u64;
                        if t_line > hit_t {
                            let resume = t_line - self.ports.l1i_latency as u64;
                            let h = &mut hw!(self, t);
                            h.fetch_stall_until = resume;
                            h.pending_line = (line, resume);
                            if S {
                                h.acc.stalls.icache_stall += t_line - hit_t;
                                let from = hit_t.max(self.icache_stall_until);
                                self.stats.stalls.icache_stall += t_line.saturating_sub(from);
                                self.icache_stall_until = self.icache_stall_until.max(t_line);
                            } else {
                                self.stats.stalls.icache_stall += t_line - hit_t;
                            }
                            break;
                        }
                    }
                    hw!(self, t).last_line = line;
                }
            }
            // Fetch the whole macro-instruction (all of its uops).
            let mut stop = false;
            loop {
                let h = &mut hw!(self, t);
                let u = h.ctx.pop().unwrap();
                let mut mispredicted = false;
                let wp = h.wp_active;
                let replayed = if wp { None } else { h.replay_flags.pop_front() };
                if let (Some(b), true) = (u.branch, wp) {
                    if u.class.is_ctrl() && self.wrong_path_branch::<S>(t, &u, &b) {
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
                                let p = self.bpred.predict(t, u.pc, ret, &b);
                                (p.outcome, p.bubble, Some(p.next_pc))
                            }
                        };
                        match o {
                            Outcome::Mispredict => {
                                mispredicted = true;
                                let h = &mut hw!(self, t);
                                h.last_badspec_pc = u.pc;
                                if S && replayed.is_none() {
                                    h.acc.mispredicts += 1;
                                }
                                match next_pc {
                                    // Follow the predicted path. A replayed
                                    // branch (its prediction is gone) and a
                                    // frontend without wrong-path support
                                    // stall fetch instead.
                                    Some(npc)
                                        if self.cfg.wrong_path && u.last_uop && self.enter_wrong_path::<S>(t, npc) =>
                                    {
                                        if npc != u.pc + u.inst_bytes as u64 {
                                            cur_block = u64::MAX;
                                        }
                                    }
                                    _ => {
                                        hw!(self, t).fetch_waiting_mispredict = true;
                                        stop = true;
                                    }
                                }
                            }
                            Outcome::DecodeRedirect => {
                                hw!(self, t).fetch_stall_until = now + 1 + self.cfg.decode_redirect_penalty as u64;
                                stop = true;
                            }
                            Outcome::Correct => {
                                if bubble > 0 {
                                    // Target from the main BTB: fetch resumes
                                    // `bubble` cycles later.
                                    hw!(self, t).fetch_stall_until = now + 1 + bubble as u64;
                                    stop = true;
                                } else if b.taken {
                                    cur_block = u64::MAX;
                                }
                            }
                        }
                    }
                }
                let last = u.last_uop;
                let q = &mut hw!(self, t).fetch_q;
                let buf_from = if q.len() < fb { ready } else { Cycle::MAX };
                q.push_back(FetchEntry { uop: u, fetch_cycle: now, ready, buf_from, mispredicted, wp });
                if wp {
                    self.stats.wrong_path.fetched += 1;
                }
                uops += 1;
                if last {
                    break;
                }
                match hw!(self, t).ctx.peek() {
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

    /// Start fetching thread `t`'s wrong path of the misprediction just
    /// fetched at `pc`; false if the thread cannot (fetch then stalls).
    #[cold]
    #[inline(never)]
    fn enter_wrong_path<const S: bool>(&mut self, t: usize, pc: Addr) -> bool {
        let h = &mut hw!(self, t);
        if !h.ctx.begin_wrong_path(pc) {
            return false;
        }
        h.wp_active = true;
        h.wp_branch = NONE;
        h.wp_stop_counted = false;
        self.bpred.checkpoint(t);
        self.stats.wrong_path.episodes += 1;
        true
    }

    /// A control micro-op on thread `t`'s wrong path: follow the predictor,
    /// which only reads its tables here. True if fetch leaves the
    /// fall-through.
    #[cold]
    #[inline(never)]
    fn wrong_path_branch<const S: bool>(&mut self, t: usize, u: &MicroOp, b: &BranchInfo) -> bool {
        let fall = u.pc + u.inst_bytes as u64;
        let next = self.bpred.predict_wrong_path(t, u.pc, fall, b);
        if next != u.next_pc() {
            hw!(self, t).ctx.redirect_wrong_path(next);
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

    /// Re-activate a core that drained because its streams hit a limit.
    pub fn resume(&mut self) {
        self.done = false;
        for h in harts_mut!(self) {
            h.last_line = u64::MAX;
            h.done = false;
            h.acc.cycles = 0;
        }
    }

    /// Simulate one cycle. Returns true if any stage made progress.
    pub fn tick(&mut self, now: Cycle, mem: &mut MemSystem) -> bool {
        if self.smt {
            self.tick_g::<true>(now, mem)
        } else {
            self.tick_g::<false>(now, mem)
        }
    }

    /// [`OooCore::tick`]; `S`: more than one thread (the single-threaded
    /// core is compiled without the thread bookkeeping).
    fn tick_g<const S: bool>(&mut self, now: Cycle, mem: &mut MemSystem) -> bool {
        if self.done {
            return false;
        }
        self.now = now;
        self.stall_mask = 0;
        for t in 0..self.nt::<S>() {
            let h = &mut hw!(self, t);
            h.last_stall = 0;
            if h.wp_active && h.wp_branch != NONE {
                let e = self.entry::<S>(hr!(self, t).wp_branch);
                if e.issued && e.complete <= now {
                    let at = e.complete;
                    self.squash_wrong_path::<S>(t, at);
                }
            }
        }
        let committed = self.commit::<S>(now, mem);
        let mut scratch = std::mem::take(&mut self.scratch);
        let issued = self.issue::<S>(now, mem, &mut scratch);
        self.scratch = scratch;
        let renamed = self.rename::<S>(now);
        let (fetched, fetch_busy) = self.fetch::<S>(now, mem);
        self.account::<S>(now, false, 1);
        if S {
            self.book_stall_mask(1);
        }
        let a = &mut self.act;
        a.fetched += fetched as u64;
        a.renamed += renamed as u64;
        a.issued += issued as u64;
        CoreActivity::bump(&mut a.fetch_hist, fetched, 1);
        CoreActivity::bump(&mut a.issue_hist, issued, 1);
        CoreActivity::bump(&mut a.commit_hist, committed, 1);
        // Completions at or before `now` can never be a future event: drop
        // them so the heap holds only in-flight micro-ops (otherwise it grows
        // by one entry per micro-op while the core never idles).
        self.completions.drop_until(now);
        let mut all_done = true;
        for t in 0..self.nt::<S>() {
            let h = &mut hw!(self, t);
            if !h.done {
                if h.head_id == h.next_id && h.fetch_q.is_empty() && h.store_buf.is_empty() && h.ctx.finished() {
                    h.done = true;
                    h.acc.cycles = now + 1;
                } else {
                    all_done = false;
                }
            }
        }
        if all_done {
            self.done = true;
            self.stats.cycles = now + 1;
        }
        committed + issued + renamed + fetched > 0 || fetch_busy
    }

    /// Top-down slot accounting for `k` identical cycles (`idle`: skipped
    /// cycles, which rename nothing).
    fn account<const S: bool>(&mut self, now: Cycle, idle: bool, k: u64) {
        if S {
            self.account_smt(now, idle, k);
            return;
        }
        let h = &self.hart0;
        let w = self.cfg.rename_width as u64;
        let renamed = if idle { 0 } else { h.renamed as u64 };
        let td = &mut self.stats.topdown;
        td.slots += w * k;
        td.retiring += renamed * k;
        // Slots lost per cycle.
        let lost = w - renamed;
        if lost > 0 {
            self.classify::<S>(0, now, lost * k, renamed == 0, k);
        }
        let h = &self.hart0;
        self.rob_occ_acc += h.rob_len() as u64 * k;
        self.iq_occ_acc += h.iq_len as u64 * k;
        // Cycles accounted so far (the fetch buffer's occupancy is booked
        // per entry, see `Hart::fq_booked`).
        self.accounted = if idle { now + 1 + k } else { now + 1 };
        let h = &self.hart0;
        let a = &mut self.act;
        CoreActivity::bump(&mut a.rename_hist, renamed as usize, k);
        a.lq_occ += h.lq.len() as u64 * k;
        a.sq_occ += h.sq.len() as u64 * k;
        a.store_buffer_occ += h.store_buf.len() as u64 * k;
        a.int_regs_occ += h.int_inflight as u64 * k;
        a.fp_regs_occ += h.fp_inflight as u64 * k;
        a.vec_regs_occ += h.vec_inflight as u64 * k;
    }

    /// [`OooCore::account`] for simultaneous threads. Every per-thread sum
    /// is taken in one pass over the threads (classifying slots changes none
    /// of the summed occupancies). A thread's top-down slots are its own
    /// renamed micro-ops plus its share of the lost ones.
    fn account_smt(&mut self, now: Cycle, idle: bool, k: u64) {
        const S: bool = true;
        let w = self.cfg.rename_width as u64;
        let (mut renamed, mut live) = (0u64, 0u64);
        let (mut rob, mut iq, mut lq, mut sq, mut sb) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let (mut int, mut fp, mut vec) = (0u64, 0u64, 0u64);
        for h in harts_mut!(self) {
            let r = if idle { 0 } else { h.renamed as u64 };
            renamed += r;
            h.acc.renamed += r * k;
            h.acc.topdown.slots += r * k;
            h.acc.topdown.retiring += r * k;
            live += !h.done as u64;
            let (hr, hi) = (h.rob_len() as u64, h.iq_len as u64);
            rob += hr;
            iq += hi;
            h.acc.rob_occ += hr * k;
            h.acc.iq_occ += hi * k;
            lq += h.lq.len() as u64;
            sq += h.sq.len() as u64;
            sb += h.store_buf.len() as u64;
            int += h.int_inflight as u64;
            fp += h.fp_inflight as u64;
            vec += h.vec_inflight as u64;
        }
        let td = &mut self.stats.topdown;
        td.slots += w * k;
        td.retiring += renamed * k;
        let lost = w - renamed;
        // The lost slots are shared equally by the running threads
        // (remainder to the lowest-numbered), each share classified by what
        // holds that thread back.
        if lost > 0 && live > 0 {
            let (base, rem) = (lost / live, lost % live);
            let mut i = 0;
            // Categories some thread lost slots to (the core's stall
            // counters are cycles: once per cycle per cause).
            let mut cats = 0u8;
            for t in 0..self.nt::<S>() {
                if hr!(self, t).done {
                    continue;
                }
                let share = base + (i < rem) as u64;
                i += 1;
                if share > 0 {
                    let starved = idle || hr!(self, t).renamed == 0;
                    hw!(self, t).acc.topdown.slots += share * k;
                    cats |= 1 << self.classify::<S>(t, now, share * k, starved, k);
                }
            }
            let st = &mut self.stats.stalls;
            if cats & 1 != 0 {
                st.mispredict_recovery += k;
            }
            if cats & 8 != 0 {
                st.fetch_empty += k;
            }
        }
        self.rob_occ_acc += rob * k;
        self.iq_occ_acc += iq * k;
        self.accounted = if idle { now + 1 + k } else { now + 1 };
        let a = &mut self.act;
        CoreActivity::bump(&mut a.rename_hist, renamed as usize, k);
        a.lq_occ += lq * k;
        a.sq_occ += sq * k;
        a.store_buffer_occ += sb * k;
        a.int_regs_occ += int * k;
        a.fp_regs_occ += fp * k;
        a.vec_regs_occ += vec * k;
    }

    /// Classify `lost` rename slots of thread `t` (over `k` cycles; its
    /// front end delivered nothing if `starved`) by what holds it back;
    /// returns the level-1 category (0 bad speculation, 1 back-end memory,
    /// 2 back-end core, 3 front end). With simultaneous threads the caller
    /// books the core's stall cycles.
    #[inline]
    fn classify<const S: bool>(&mut self, t: usize, now: Cycle, lost: u64, starved: bool, k: u64) -> u8 {
        let h = &hr!(self, t);
        let head_mem = h.rob_len() > 0 && {
            let e = self.entry::<S>(h.head_id);
            e.uop.class.is_mem() && e.complete > now
        };
        // Slots the wrong path occupies or starves are bad speculation.
        let wrong_path = h.wp_active && h.fetch_q.front().is_none_or(|f| f.wp);
        // A fetched, unresolved misprediction: fetch beyond it is wasted
        // whether it stalls (`fetch_waiting_mispredict`) or follows the
        // wrong path (`wp_active`), so both modes count the same slots as
        // bad speculation.
        let recovering = h.fetch_waiting_mispredict || h.fetch_block_on != NONE || h.wp_active || now < h.badspec_until;
        // Level 1 category (0 bad speculation, 1 back-end memory, 2 back-end
        // core, 3 front end) and level 2 (memory: 0 L1, 1 L2, 2 L3, 3
        // memory, 4 store buffer; front end: 0 latency, 1 bandwidth).
        let (cat, sub) = if wrong_path {
            (0, 0)
        } else if h.backend_block || h.sb_full {
            if head_mem || h.sb_full {
                // Memory level the oldest micro-op waits for.
                let e = self.entry::<S>(h.head_id);
                let lvl = if !head_mem || e.uop.is_store() {
                    4
                } else if e.uop.is_load() && e.issued && e.fwd_from == NONE {
                    mem_level(e.mem_depth, self.mem_levels)
                } else {
                    0
                };
                (1, lvl)
            } else {
                (2, 0)
            }
        } else if recovering {
            (0, 0)
        } else {
            (3, if starved { 0 } else { 1 })
        };
        let apply = |td: &mut TopDown, st: Option<&mut DispatchStalls>| match cat {
            0 => {
                td.bad_speculation += lost;
                if let Some(st) = st {
                    st.mispredict_recovery += k;
                }
            }
            1 => {
                td.backend_memory += lost;
                match sub {
                    0 => td.memory_l1 += lost,
                    1 => td.memory_l2 += lost,
                    2 => td.memory_l3 += lost,
                    3 => td.memory_dram += lost,
                    _ => td.memory_store += lost,
                }
            }
            2 => td.backend_core += lost,
            _ => {
                td.frontend_bound += lost;
                if sub == 0 {
                    td.frontend_latency += lost;
                } else {
                    td.frontend_bandwidth += lost;
                }
                if let Some(st) = st {
                    st.fetch_empty += k;
                }
            }
        };
        apply(&mut self.stats.topdown, if S { None } else { Some(&mut self.stats.stalls) });
        if S {
            let a = &mut hw!(self, t).acc;
            apply(&mut a.topdown, Some(&mut a.stalls));
        }
        if cat == 0 {
            let pc = hr!(self, t).last_badspec_pc;
            if let Some(p) = self.profile.as_mut() {
                p.entry(pc).or_default().bad_spec += k;
            }
        }
        cat
    }

    /// Earliest future cycle at which something can change (for idle skipping).
    pub fn next_event(&mut self, now: Cycle) -> Cycle {
        if self.smt {
            self.next_event_g::<true>(now)
        } else {
            self.next_event_g::<false>(now)
        }
    }

    fn next_event_g<const S: bool>(&mut self, now: Cycle) -> Cycle {
        let mut t = Cycle::MAX;
        for k in 0..self.nt::<S>() {
            let h = &hr!(self, k);
            if h.fetch_stall_until > now {
                t = t.min(h.fetch_stall_until);
            }
            // The top-down classification changes when the recovery window ends.
            if h.badspec_until > now {
                t = t.min(h.badspec_until);
            }
            if let Some(f) = h.fetch_q.front() {
                if f.ready > now {
                    t = t.min(f.ready);
                }
            }
            if let Some(&(s, _)) = h.store_buf.front() {
                if s > now {
                    t = t.min(s);
                }
            }
        }
        self.completions.drop_until(now);
        if let Some(c) = self.completions.first() {
            t = t.min(c);
        }
        if let Some(c) = self.wake_wheel.first() {
            t = t.min(c.max(now + 1));
        }
        if self.ready_count > 0 {
            // A load blocked by a partially overlapping store-buffer entry
            // retries when that entry (not necessarily the oldest) drains.
            for k in 0..self.nt::<S>() {
                let h = &hr!(self, k);
                for &(s, _) in &h.store_buf {
                    if s > now {
                        t = t.min(s);
                    }
                }
            }
            // A ready micro-op may wait for a busy functional unit: any pool
            // can have an issue interval (dividers, `interval`, non-pipelined
            // operations), so every pool's next free unit is an event.
            let f = self.fus.next_free_after(now);
            if f > now {
                t = t.min(f);
            }
        }
        // (Cycle::MAX with only waiting contexts: idle until the scheduler
        // gives one a thread, which ticks the core.)
        if t == Cycle::MAX && (0..self.nt::<S>()).any(|k| !hr!(self, k).done && !hr!(self, k).ctx.waiting()) {
            now + 1
        } else {
            t
        }
    }

    /// Account for `k` skipped idle cycles starting after `now`.
    pub fn skip_idle(&mut self, now: Cycle, k: u64) {
        if self.smt {
            self.skip_idle_g::<true>(now, k)
        } else {
            self.skip_idle_g::<false>(now, k)
        }
    }

    fn skip_idle_g<const S: bool>(&mut self, now: Cycle, k: u64) {
        if k == 0 || self.done {
            return;
        }
        // Nothing changes during skipped cycles, so each one repeats exactly
        // what the last simulated cycle recorded.
        self.account::<S>(now, true, k);
        let a = &mut self.act;
        CoreActivity::bump(&mut a.fetch_hist, 0, k);
        CoreActivity::bump(&mut a.issue_hist, 0, k);
        CoreActivity::bump(&mut a.commit_hist, 0, k);
        for t in 0..self.nt::<S>() {
            let h = &mut hw!(self, t);
            let (sb_full, code) = (h.sb_full, h.last_stall);
            let st = if S { &mut h.acc.stalls } else { &mut self.stats.stalls };
            if sb_full {
                st.store_buffer_full += k;
            }
            bump_stall(st, code, k);
            if h.head_id < h.next_id {
                self.profile_head_stall::<S>(t, sb_full, k);
            }
        }
        if S {
            self.book_stall_mask(k);
        }
    }

    /// Simultaneous threads: count the last simulated cycle's stall causes
    /// (`stall_mask`) for `k` cycles in the core's counters.
    fn book_stall_mask(&mut self, k: u64) {
        let mut m = self.stall_mask;
        while m != 0 {
            let code = m.trailing_zeros() as u8;
            bump_stall(&mut self.stats.stalls, code, k);
            m &= m - 1;
        }
    }

    pub fn finalize(&mut self, cycles: Cycle) -> CoreStats {
        const S: bool = true;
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
            fu_unit_ahead: self.fus.unit_ahead(s.cycles),
            // The micro-ops in the fetch buffer (the oldest ones past the
            // front-end latches, at most `fetch_buffer` per thread) in every
            // accounted cycle.
            fetch_queue_occ: self.hart0.fetch_buffer_occ(self.accounted)
                + self.more.iter().map(|h| h.fetch_buffer_occ(self.accounted)).sum::<u64>(),
            ..self.act.clone()
        };
        if !self.smt {
            s.threads = vec![ThreadStats {
                tid: hr!(self, 0).ctx.tid,
                insts: s.insts,
                uops: s.uops,
                exit_code: hr!(self, 0).ctx.fe.exit_code(),
            }];
        } else {
            s.threads = harts!(self)
                .map(|h| ThreadStats {
                    tid: h.ctx.tid,
                    insts: h.acc.insts,
                    uops: h.acc.uops,
                    exit_code: h.ctx.fe.exit_code(),
                })
                .collect();
            s.smt_threads = self.smt_stats(s.cycles);
        }
        s.finalize();
        s
    }

    /// Per-thread statistics of a simultaneously multithreaded core.
    fn smt_stats(&self, cycles: u64) -> Vec<SmtThreadStats> {
        let fetch_total: u64 = harts!(self).map(|h| h.acc.fetch_cycles).sum();
        let rob_total = self.rob_occ_acc.max(1) as f64;
        let iq_total = self.iq_occ_acc.max(1) as f64;
        let cycles = cycles.max(1);
        harts!(self)
            .enumerate()
            .map(|(t, h)| {
                let a = &h.acc;
                let mut td = a.topdown.clone();
                // As for the core: slots of micro-ops still in flight are
                // back-end bound until they commit.
                let in_flight = td.retiring.saturating_sub(a.uops - a.fused_retired);
                td.retiring -= in_flight;
                td.backend_core += in_flight;
                let own = if a.cycles > 0 { a.cycles } else { cycles };
                SmtThreadStats {
                    thread: t as u32,
                    tid: h.ctx.tid,
                    cycles: own,
                    insts: a.insts,
                    uops: a.uops,
                    ipc: a.insts as f64 / own as f64,
                    fetch_cycles: a.fetch_cycles,
                    fetch_share: if fetch_total > 0 { a.fetch_cycles as f64 / fetch_total as f64 } else { 0.0 },
                    fetched_uops: a.fetched,
                    renamed_uops: a.renamed,
                    squashed_uops: a.squashed,
                    mispredicts: a.mispredicts,
                    avg_rob_occupancy: a.rob_occ as f64 / cycles as f64,
                    avg_iq_occupancy: a.iq_occ as f64 / cycles as f64,
                    rob_share: a.rob_occ as f64 / rob_total,
                    iq_share: a.iq_occ as f64 / iq_total,
                    topdown: td,
                    stalls: a.stalls.clone(),
                    exit_code: h.ctx.fe.exit_code(),
                }
            })
            .collect()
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
            vec![ThreadCtx::new(0, Box::new(rv))],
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
            vec![ThreadCtx::new(0, Box::new(x86))],
            ports(),
            BranchUnit::new(BpredConfig::default()),
            0,
            false,
        );
        assert_eq!((core.int_free, core.fp_free), (83, 64));
        assert_eq!(core.flags_reg, crate::isa::x86::REG_RFLAGS);
    }
}
