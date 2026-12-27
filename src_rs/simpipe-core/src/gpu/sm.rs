//! Cycle-level streaming-multiprocessor model.
//!
//! Warps issue in order, so instructions are executed functionally at issue
//! time; timing is tracked with a per-warp register scoreboard, per-partition
//! execution pipelines, banked shared memory, coalesced global accesses
//! through the cache hierarchy, block barriers and the SIMT reconvergence
//! stack. Cycles in which no SM can make progress are skipped in one step
//! (with their stall statistics replicated), which keeps memory-bound
//! kernels fast to simulate.

use super::asm::Kernel;
use super::config::{AtomicUnit, ExecModel, GpuConfig, MemoryModel, SchedPolicy};
use super::isa::*;
use super::stats::*;
use crate::mem::{AccessKind, GuestMemory, MemSystem};
use crate::par;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::{Arc, Mutex};

/// Memory-coalescing segment size (bytes).
const COALESCE_BYTES: u64 = 128;
use crate::types::{SimError, SimResult};

// Execution-model front ends (ITS, MIMD) and their statistics.
mod barrier;
mod custom;
mod ext;
mod its;
mod memory;
mod mimd;
mod models;
mod prof;
mod snapshot;
mod sync;

pub(crate) use custom::DeviceUnits;

#[derive(Clone, Copy, Debug)]
struct Entry {
    pc: u32,
    rpc: u32,
    mask: u64,
}

/// The fields the schedulers read every cycle come first, in one cache
/// line (`repr(C)` keeps the order): an SG that waits is skipped after
/// reading `live`, `wake` and `wreason`.
#[derive(Clone, Default)]
#[repr(C)]
struct Warp {
    /// Lower bound on the next cycle this warp can issue (from its last check).
    wake: u64,
    next_issue: u64,
    live: bool,
    at_barrier: bool,
    wreason: Option<Reason>,
    /// Warp index within its block.
    wib: u32,
    /// PC of the last barrier instruction this SG executed (the profile
    /// charges barrier stalls to it).
    bar_pc: u32,
    stack: Vec<Entry>,
    /// SIMT: when the operands of its next instruction are ready (all of
    /// them, and the memory results among them), for the instruction at
    /// this PC. Its registers only change when it issues, so this holds
    /// until then (see `Engine::check_simt`).
    rdy: Option<(u32, u64, u64)>,
    block: usize,
    age: u64,
    regs: Vec<u32>,
    preds: [u64; 8],
    reg_ready: Vec<u64>,
    reg_mem: Vec<bool>,
    pred_ready: [u64; 8],
    /// Completion of the latest outstanding memory operation (for exit/membar).
    drain_ready: u64,
    /// Execution-model state (unused under SIMT).
    x: models::WarpExt,
    /// Barrier id and thread count (0 = every live SG) of the last barrier
    /// instruction this SG executed.
    bar_id: u8,
    bar_need: u32,
    /// Barrier timing: arrival cycle, resume cycle, fence.
    bt: barrier::SgBar,
    /// What it issued, for snapshots (see `gpu::snapshot`).
    track: snapshot::Track,
}

impl Warp {
    /// The instruction this SG waits at, for the per-instruction profile:
    /// its barrier while it waits at one, else its next instruction.
    fn stall_pc(&self) -> u32 {
        if self.at_barrier {
            self.bar_pc
        } else {
            self.stack.last().map_or(0, |e| e.pc)
        }
    }
}

impl Warp {
    /// Known (from its last check) to wait on memory or at a barrier at `t`.
    fn long_stalled(&self, t: u64) -> bool {
        self.wake > t && matches!(self.wreason, Some(Reason::Memory | Reason::Barrier))
    }
}

#[derive(Clone, Default)]
struct Block {
    live: bool,
    ctaid: [u32; 3],
    live_warps: u32,
    /// The WG's barriers by id.
    bars: [barrier::BarState; barrier::NUM_BARRIERS],
    /// Barrier bookkeeping, the WG collective and the grid barrier.
    sync: sync::WgSync,
    shared: Vec<u8>,
    warps: Vec<usize>,
    /// Cycle it was dispatched at.
    born: u64,
}

#[derive(Clone, Default)]
struct Sched {
    /// Resident warp slots, oldest first (two-level: active set first).
    warps: Vec<usize>,
    /// Last issued warp slot.
    last: Option<usize>,
    order: Vec<usize>,
    /// SIMT: the outcome of its last evaluated cycle, when it issued
    /// nothing (see `SchedMemo`).
    memo: Option<SchedMemo>,
}

/// The outcome of a scheduler's cycle in which it issued nothing. Every SG
/// it holds then waits until `until` or later, so each cycle before
/// `until` looks the same: the same SGs in the same order with the same
/// cached stall reasons. That holds while nothing outside the scheduler
/// wakes one of its SGs or adds one, which bumps `Sm::sched_epoch`.
#[derive(Clone, Copy)]
struct SchedMemo {
    until: u64,
    epoch: u64,
    /// The SG its issue slots were charged to (None: idle), as
    /// `SmProfile::set` takes it: (PC, reason, slots, index in its WG).
    stall: Option<(u32, Reason, u64, u32)>,
}

#[derive(Clone, Default)]
struct TimelineAcc {
    warp_cycles: u64,
    cycles: u64,
    issued: u64,
    stalls: StallBreakdown,
    next_boundary: u64,
    /// Cumulative activity (pipelines alu/sfu/ldst, shared memory, memory
    /// requests) at the start of the window.
    mark: [u64; 5],
    /// SG-cycles at barriers in the window.
    bar_warp_cycles: u64,
}

#[derive(Clone)]
struct Sm {
    id: u32,
    warps: Vec<Warp>,
    blocks: Vec<Block>,
    nblocks: u32,
    nwarps: u32,
    l1: usize,
    /// Busy-until cycle of each pipeline: [alu, sfu, ldst, matrix], then
    /// the custom units' pipes (see `Pipes`).
    units: Pipes,
    /// Per LD/ST unit: its busy time was extended because a request had to
    /// wait for an L1 MSHR or a cache port (reported as `mem_throttle`).
    ldst_held: Vec<bool>,
    /// Completion cycles of this SM's L1 misses in flight, one per MSHR.
    /// A load whose sector misses waits in the LD/ST unit while all
    /// `l1.mshrs` are taken.
    miss_q: BinaryHeap<Reverse<u64>>,
    /// The shared-memory banks are free from this cycle on. They are one
    /// per-SM resource: each access occupies them for one cycle per
    /// conflict-serialized round of bank accesses, whichever LD/ST unit
    /// issued it.
    smem_free: u64,
    /// MIMD: the core (scheduler) visited first in a cycle, the one after
    /// the last core granted a unit that the cores share, so shared units
    /// go round robin.
    rr_first: usize,
    sched: Vec<Sched>,
    active_cycles: u64,
    warp_cycles: u64,
    warp_insts: u64,
    tl: TimelineAcc,
    /// Nothing on this SM can change before this cycle (event skipping).
    wake: u64,
    /// Slot reasons computed at the last evaluated cycle (valid until `wake`).
    cached: StallBreakdown,
    /// Instruction counters of this SM (summed into the launch statistics).
    cnt: Counters,
    /// Global memory instructions issued this cycle, applied after the cycle.
    ops: Vec<MemOp>,
    op_lanes: Vec<MemLane>,
    /// Coalesced segments (segment, sector mask) of `ops`.
    op_lines: Vec<(u64, u64)>,
    /// Result of this cycle when it was simulated by a worker thread.
    outcome: Option<SimResult<(u32, u64, StallBreakdown)>>,
    /// Execution-model statistics and state.
    mx: models::ModelState,
    /// One bit per warp slot, set when the warp caches a `pipeline` stall:
    /// a superset of the warps whose `wreason` is `pipeline` (see
    /// `apply_mem_ops`).
    pipe_wait: Vec<u64>,
    /// Per local-memory bank: the word an access in progress touches in it
    /// (word + 1; 0: none). Zero between accesses.
    bank_word: Vec<u64>,
    /// Busy unit-cycles of each pipeline unit ([alu, sfu, ldst, matrix])
    /// and their per-kind totals.
    pipe_busy: [Vec<u64>; 4],
    pipe_total: [u64; 4],
    /// Global memory sector requests sent.
    mem_req: u64,
    /// The part of them sent on to the L2 (L1 misses, stores, atomics).
    l2_req: u64,
    /// Per-instruction profile and the stall attribution of the last
    /// evaluated cycle.
    prof: prof::SmProfile,
    /// relaxed memory model: an L1 invalidation (fence or acquire) issued
    /// this cycle, applied with the memory instructions.
    fence: bool,
    /// WG barrier statistics and resume bookkeeping.
    bar: barrier::BarrierAcc,
    /// Grid-barrier state of this CU (cooperative launches).
    gs: sync::SmSync,
    /// Bumped when an SG may become eligible earlier than its scheduler
    /// last saw (a WG dispatched, a barrier released, a pipeline stall
    /// turned into a throttle): invalidates every `SchedMemo`.
    sched_epoch: u64,
    /// Custom-unit (`xop`) pipes and instances (empty without custom units).
    cx: custom::SmCustom,
}

impl Sm {
    /// Add the instruction counts of this SM to `st`: from its
    /// per-instruction profile, which counts the executions and the active
    /// lanes of each instruction of kernel `k`.
    fn add_instruction_counts(&self, k: &Kernel, st: &mut LaunchStats) {
        for (ins, c) in k.instrs.iter().zip(&self.prof.pcs) {
            if c.execs == 0 {
                continue;
            }
            st.warp_insts += c.execs;
            st.thread_insts += c.threads;
            let mix = &mut st.unit_mix;
            *match ins.unit() {
                Unit::Alu => &mut mix.alu,
                Unit::Sfu => &mut mix.sfu,
                Unit::Ldst => &mut mix.ldst,
                Unit::Ctrl => &mut mix.ctrl,
                Unit::Matrix => &mut mix.matrix,
                Unit::Custom => &mut mix.custom,
            } += c.execs;
            st.flops.count(ins.op, ins.ty, ins.src_ty, c.execs, c.threads);
        }
    }

    /// Cumulative activity in the order of `TimelineAcc::mark`.
    fn activity_mark(&self) -> [u64; 5] {
        let p = self.pipe_total;
        [p[0], p[1], p[2], self.cnt.smem_busy, self.mem_req]
    }

    /// Close the current timeline window at `cycle`.
    fn close_window(&mut self, cycle: u64) -> TimelineSample {
        let now = self.activity_mark();
        let acc = std::mem::take(&mut self.tl);
        let d = |i: usize| now[i] - acc.mark[i];
        self.tl.mark = now;
        TimelineSample {
            cycle,
            sm: self.id,
            active_warps: acc.warp_cycles as f64 / acc.cycles.max(1) as f64,
            issued: acc.issued,
            stalls: acc.stalls,
            pipe_busy: [d(0), d(1), d(2)],
            smem_busy: d(3),
            mem_requests: d(4),
            barrier_warps: acc.bar_warp_cycles as f64 / acc.cycles.max(1) as f64,
        }
    }

    /// A copy of the state that the launch statistics are computed from,
    /// without the warps, blocks and in-flight work (cheap to take between
    /// steps of a running launch).
    fn snapshot(&self) -> Sm {
        Sm {
            id: self.id,
            warps: Vec::new(),
            blocks: Vec::new(),
            nblocks: self.nblocks,
            nwarps: self.nwarps,
            l1: self.l1,
            units: Default::default(),
            ldst_held: Vec::new(),
            miss_q: BinaryHeap::new(),
            smem_free: self.smem_free,
            rr_first: self.rr_first,
            sched: Vec::new(),
            active_cycles: self.active_cycles,
            warp_cycles: self.warp_cycles,
            warp_insts: self.warp_insts,
            tl: self.tl.clone(),
            wake: self.wake,
            cached: self.cached,
            cnt: self.cnt.clone(),
            ops: Vec::new(),
            op_lanes: Vec::new(),
            op_lines: Vec::new(),
            outcome: None,
            mx: self.mx.clone(),
            pipe_wait: Vec::new(),
            bank_word: Vec::new(),
            pipe_busy: self.pipe_busy.clone(),
            pipe_total: self.pipe_total,
            mem_req: self.mem_req,
            l2_req: self.l2_req,
            prof: self.prof.clone(),
            fence: false,
            bar: self.bar.clone(),
            gs: Default::default(),
            sched_epoch: 0,
            cx: self.cx.counters(),
        }
    }

    /// Bring the per-scheduler statistics up to date with the `(idle,
    /// drained)` cycles this SM spent empty without being visited (see
    /// `Engine::run_cycles`).
    fn settle_empty(&mut self, (idle_n, drained_n): (u64, u64), slots: u64, nsched: u64) {
        for (n, r) in [
            (idle_n, StallBreakdown { idle: slots, ..Default::default() }),
            (drained_n, StallBreakdown { drained: slots, ..Default::default() }),
        ] {
            if n > 0 {
                self.mx.set_idle(&r, nsched);
                self.mx.account(n);
            }
        }
    }
}

/// Per-SM instruction counters; field names match [`LaunchStats`].
#[derive(Clone, Default)]
///
/// The instruction counts (SG and thread instructions, the unit mix and
/// the arithmetic operations) are derived from the per-instruction profile
/// when the statistics are taken (see `Sm::add_instruction_counts`), so
/// that an executed instruction is counted once.
struct Counters {
    lane_sum: u64,
    branches: u64,
    divergent_branches: u64,
    global_load_insts: u64,
    global_store_insts: u64,
    global_load_transactions: u64,
    global_store_transactions: u64,
    global_atomic_transactions: u64,
    global_requested_bytes: u64,
    global_transferred_bytes: u64,
    shared_insts: u64,
    shared_bank_conflicts: u64,
    local_bank_rounds: u64,
    atomic_insts: u64,
    barriers: u64,
    wg_collectives: u64,
    /// Cycles the shared-memory banks were occupied (per-SM activity only).
    smem_busy: u64,
    /// Local-memory bytes accessed by active lanes.
    local_bytes: u64,
    /// WGs dispatched to this SM (per-SM only, for snapshots).
    wgs: u64,
}

impl Counters {
    fn add_to(&self, st: &mut LaunchStats) {
        st.mem_bytes.local += self.local_bytes;
        st.branches += self.branches;
        st.divergent_branches += self.divergent_branches;
        st.global_load_insts += self.global_load_insts;
        st.global_store_insts += self.global_store_insts;
        st.global_load_transactions += self.global_load_transactions;
        st.global_store_transactions += self.global_store_transactions;
        st.global_atomic_transactions += self.global_atomic_transactions;
        st.global_requested_bytes += self.global_requested_bytes;
        st.global_transferred_bytes += self.global_transferred_bytes;
        st.shared_insts += self.shared_insts;
        st.shared_bank_conflicts += self.shared_bank_conflicts;
        st.local_bank_rounds += self.local_bank_rounds;
        st.atomic_insts += self.atomic_insts;
        st.barriers += self.barriers;
        st.wg_collectives += self.wg_collectives;
    }
}

/// One active lane of a deferred global memory instruction.
#[derive(Clone, Copy)]
struct MemLane {
    lane: u8,
    addr: u64,
    /// Store values (one per vector element), or atomic operands b and c.
    v: [u32; 4],
}

/// A global memory instruction issued by an SM. Its functional effect and
/// timing are applied after the cycle, SM by SM in order, which is exactly
/// the order a sequential simulation of the SMs would use.
#[derive(Clone)]
struct MemOp {
    wi: usize,
    /// LD/ST unit that issued it.
    unit: usize,
    pc: u32,
    t: u64,
    d: Option<u8>,
    /// Elements per lane (vector width; 1 for scalar accesses).
    vn: u8,
    /// Most lanes hitting one address (atomic serialization).
    maxsame: u64,
    lanes: std::ops::Range<usize>,
    lines: std::ops::Range<usize>,
}

/// `Engine::atom_free` is first pruned at this many entries.
const ATOM_PRUNE_MIN: usize = 4096;

/// Drop the atomic serialization points that are free by cycle `floor`.
/// Every later atomic completes its memory access at `floor` or after, so
/// it waits for such a point exactly as for a point never used.
fn prune_atomic_points(points: &mut crate::mem::guest::FastMap<u64, u64>, floor: u64) {
    points.retain(|_, free| *free > floor);
}

/// With `host_threads = 0`, launches on GPUs with at least this many SMs
/// simulate the SMs in parallel.
const AUTO_PARALLEL_MIN_SMS: usize = 16;

/// Evaluated cycles per measurement window of `AutoPar`.
const AUTO_WINDOW: u32 = 1024;
/// Parallel cycles must be this much faster (wall time) to be used: they
/// cost a core per host thread.
const AUTO_MIN_SPEEDUP: f64 = 1.2;
/// Windows `AutoPar` keeps a decision for before measuring again (doubled,
/// up to the maximum, while the decision does not change).
const AUTO_HOLD: (u32, u32) = (64, 2048);

/// With `host_threads = 0`, whether the SMs of a cycle are simulated on the
/// host threads or on the calling thread: parallel cycles help kernels with
/// much work per SM and cycle, but on memory-bound ones the sequential
/// memory system dominates and the extra threads only cost CPU time. Every
/// so often the launch alternates windows of parallel and serial cycles
/// (two of each) and compares their wall time per SM evaluated, then keeps
/// serial cycles unless parallel ones are `AUTO_MIN_SPEEDUP` times faster.
/// Results never depend on it: a cycle gives the same outcome either way.
struct AutoPar {
    /// Simulate the current window's cycles in parallel.
    parallel: bool,
    /// Measurement windows done in the current probe (0..4), or 4 when
    /// holding a decision.
    probe: u8,
    /// Wall seconds per SM evaluated, summed over the probe's parallel and
    /// serial windows.
    rate: [f64; 2],
    /// Windows left to hold the decision, and the length of the next hold.
    hold: u32,
    hold_len: u32,
    /// The previous decision.
    last: Option<bool>,
    /// Evaluated cycles and SMs evaluated in the current window.
    cycles: u32,
    work: u64,
    start: Option<std::time::Instant>,
}

impl AutoPar {
    fn new() -> Self {
        AutoPar {
            parallel: true,
            probe: 0,
            rate: [0.0; 2],
            hold: 0,
            hold_len: AUTO_HOLD.0,
            last: None,
            cycles: 0,
            work: 0,
            start: None,
        }
    }

    /// Account an evaluated cycle with `due` SMs to simulate.
    fn tick(&mut self, due: usize) {
        let start = *self.start.get_or_insert_with(std::time::Instant::now);
        self.cycles += 1;
        self.work += due as u64;
        if self.cycles < AUTO_WINDOW {
            return;
        }
        let now = std::time::Instant::now();
        let rate = now.duration_since(start).as_secs_f64() / self.work.max(1) as f64;
        (self.cycles, self.work, self.start) = (0, 0, Some(now));
        if self.probe < 4 {
            // Windows parallel, serial, parallel, serial.
            self.rate[self.parallel as usize] += rate;
            self.probe += 1;
            if self.probe < 4 {
                self.parallel = !self.parallel;
                return;
            }
            let parallel = self.rate[0] >= AUTO_MIN_SPEEDUP * self.rate[1];
            self.hold_len =
                if self.last == Some(parallel) { (2 * self.hold_len).min(AUTO_HOLD.1) } else { AUTO_HOLD.0 };
            self.last = Some(parallel);
            self.parallel = parallel;
            self.hold = self.hold_len;
            return;
        }
        self.hold -= 1;
        if self.hold == 0 {
            self.probe = 0;
            self.rate = [0.0; 2];
            self.parallel = true;
        }
    }
}

/// A cycle is simulated in parallel only when at least this many SMs per
/// host thread have work in it; otherwise synchronizing the threads costs
/// more than it saves and the SMs are simulated sequentially (with the same
/// results).
const PAR_MIN_SMS_PER_THREAD: usize = 2;

/// Read-only launch state shared by all SMs during a cycle.
struct Ctx<'c> {
    cfg: &'c GpuConfig,
    k: &'c Kernel,
    deps: &'c [Deps],
    params: &'c [u32],
    allocs: &'c [(u64, u64)],
    grid: [u32; 3],
    block: [u32; 3],
    ws: usize,
    /// Warp size seen by `%laneid`, `%warpsize` and warp collectives (the
    /// configured warp size; differs from `ws` only under MIMD).
    lws: u32,
    /// Blocks remain to be dispatched.
    more_blocks: bool,
    /// Evaluate every warp every cycle (no event skipping); for validation.
    no_skip: bool,
    /// A cooperative launch (`grid.sync` is allowed).
    coop: bool,
    /// ITS: the registers each spinning back edge's no-progress test
    /// watches, by PC (empty under SIMT and MIMD; see `its::spin_loops`).
    watch: &'c [Option<its::Watch>],
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Reason {
    Scoreboard,
    Memory,
    Pipeline,
    MemThrottle,
    Barrier,
}

enum Check {
    Ready(Option<usize>),
    Stall(Reason, u64),
}

fn unit_kind(u: Unit) -> Option<usize> {
    match u {
        Unit::Alu => Some(0),
        Unit::Sfu => Some(1),
        Unit::Ldst => Some(2),
        Unit::Matrix => Some(3),
        // Custom pipes are resolved per kernel at launch (`custom::CUSTOM_BASE`).
        Unit::Ctrl | Unit::Custom => None,
    }
}

/// The busy-until cycles of an SM's pipelines, indexed by `Deps::unit`: the
/// four fixed kinds (alu, sfu, ldst, matrix), then the custom units
/// (`custom::CUSTOM_BASE + i`). One reference reaches both, so the
/// scheduler's hot path is the same with and without custom units.
#[derive(Clone, Default)]
struct Pipes {
    fixed: [Vec<u64>; 4],
    custom: Vec<Vec<u64>>,
    /// Shared fixed pipes (fewer units than schedulers): per kind, the
    /// cycle of the last scan, the unit to start the next scan of that
    /// cycle from (every earlier unit is busy then), and, when every unit
    /// was busy, the earliest free cycle and whether that unit is held.
    scan: [std::cell::Cell<(u64, u32, u64, bool)>; 4],
}

impl Pipes {
    /// Drop the scans cached for the current cycle (after issue checks that
    /// did not issue, such as a snapshot's).
    fn forget_scans(&self) {
        for c in &self.scan {
            c.set((u64::MAX, 0, 0, false));
        }
    }
}

impl std::ops::Index<usize> for Pipes {
    type Output = Vec<u64>;
    #[inline(always)]
    fn index(&self, k: usize) -> &Vec<u64> {
        match self.fixed.get(k) {
            Some(v) => v,
            None => &self.custom[k - custom::CUSTOM_BASE as usize],
        }
    }
}

impl std::ops::IndexMut<usize> for Pipes {
    #[inline(always)]
    fn index_mut(&mut self, k: usize) -> &mut Vec<u64> {
        match self.fixed.get_mut(k) {
            Some(v) => v,
            None => &mut self.custom[k - custom::CUSTOM_BASE as usize],
        }
    }
}

/// Pre-decoded scheduling information for one instruction.
#[derive(Clone, Copy)]
struct Deps {
    regs: [u8; 6],
    nregs: u8,
    /// Register ranges (start, count) of vector operands.
    ranges: [(u8, u8); 4],
    nranges: u8,
    preds: [u8; 4],
    npreds: u8,
    /// Pipeline kind (index into `Sm::units`), or `NO_UNIT` for control.
    unit: u8,
    /// 0 = none, 1 = membar (outstanding memory), 2 = exit (all registers too).
    drain: u8,
    /// ITS: a backward branch whose loop's exits depend on a value it reads
    /// from memory, so its lanes may be spinning on a value other lanes
    /// write (see `its::spin_loops`).
    spin: bool,
}

const NO_UNIT: u8 = u8::MAX;

impl Deps {
    fn of(ins: &Instr, cfg: &GpuConfig) -> Deps {
        let mut d = Deps {
            regs: [0; 6],
            nregs: 0,
            ranges: [(0, 0); 4],
            nranges: 0,
            preds: [0; 4],
            npreds: 0,
            unit: NO_UNIT,
            drain: 0,
            spin: false,
        };
        for o in ins.srcs.iter().chain(std::iter::once(&ins.dst)) {
            if let Operand::Vec { base, n } = *o {
                if !d.ranges[..d.nranges as usize].contains(&(base, n)) {
                    d.ranges[d.nranges as usize] = (base, n);
                    d.nranges += 1;
                }
                continue;
            }
            for r in o.regs() {
                if !d.regs[..d.nregs as usize].contains(&r) {
                    d.regs[d.nregs as usize] = r;
                    d.nregs += 1;
                }
            }
        }
        for p in ins.src_preds().chain(ins.dst_pred()) {
            if !d.preds[..d.npreds as usize].contains(&p) {
                d.preds[d.npreds as usize] = p;
                d.npreds += 1;
            }
        }
        d.unit = unit_kind(ins.unit()).map(|u| u as u8).unwrap_or(NO_UNIT);
        d.drain = match ins.op {
            Opcode::Exit => 2,
            // Fences, barriers with a fence, releases (see `sync::drain`).
            _ => sync::drain(cfg, ins).unwrap_or(0),
        };
        d
    }
}

/// Per-launch simulation state.
pub(crate) struct Engine<'a> {
    /// Shared, so that a runtime that owns its kernels and configuration
    /// can lend them to the launches it runs (see `gpu::stream`).
    cfg: Arc<GpuConfig>,
    k: Arc<Kernel>,
    deps: Vec<Deps>,
    params: Vec<u32>,
    grid: [u32; 3],
    block: [u32; 3],
    gmem: &'a mut GuestMemory,
    /// Live allocations (address, bytes), sorted by address.
    allocs: Vec<(u64, u64)>,
    ms: MemSystem,
    /// The first L2 slice (the only one unless `l2_slices > 1`).
    l2: usize,
    /// Every L2 slice (see `gpu::noc`).
    l2s: Vec<usize>,
    /// Serialization points of global atomics at the L2 (keyed by sector
    /// index or by address, see `AtomicUnit`): free from this cycle on.
    atom_free: crate::mem::guest::FastMap<u64, u64>,
    /// `atom_free` is pruned when it grows past this many entries.
    atom_prune_at: usize,
    sms: Vec<Sm>,
    next_block: u32,
    total_blocks: u32,
    ws: usize,
    nregs: usize,
    threads_per_block: u32,
    warps_per_block: u32,
    blocks_per_sm: u32,
    age: u64,
    stats: LaunchStats,
    lws: u32,
    /// Disable event skipping (every SM and warp is evaluated every cycle).
    /// Results must be identical either way; used to validate the fast path.
    pub(crate) no_skip: bool,
    /// `host_threads = 0`: whether parallel cycles currently pay off (see
    /// `AutoPar`).
    auto_par: AutoPar,
    /// Next timeline boundary at which the L2 and DRAM counters are sampled.
    mem_next: u64,
    /// Cycle the launch starts at (0, or its start on a shared clock: see
    /// `gpu::stream`). Statistics count cycles from here.
    t0: u64,
    /// CUs that may receive new WGs (empty: all), and whether a WG could
    /// not be dispatched only because of it in the last dispatch.
    cu_mask: Vec<bool>,
    masked_out: bool,
    /// The launch shares the GPU with older kernels: a CU takes at most a
    /// fair share of the WGs still to start (see `Engine::dispatch`).
    cu_fair: bool,
    /// Added to the global addresses the memory system sees (not to the
    /// functional addresses): places device memory in a region of a DRAM
    /// shared with a CPU (see `hetero`).
    mem_base: u64,
    /// At its end the launch writes the dirty L2 lines back to DRAM
    /// (`flush_at_end`) and waits for the DRAM to serve every posted write
    /// (`drain_at_end`). A runtime of concurrent kernels flushes only after
    /// the last of them; a DRAM shared with a CPU is not drained.
    flush_at_end: bool,
    drain_at_end: bool,
    /// State of the relaxed memory model (unused under `coherent`).
    mm: memory::Relaxed,
    /// A cooperative launch (see `set_cooperative`) and its grid barrier.
    coop: bool,
    gsync: sync::GridSync,
    /// The `custom_units` index of each of the kernel's `xop` names.
    xop_units: Vec<u8>,
    /// The device's custom-unit instances (see `set_units`).
    units: Option<Arc<DeviceUnits>>,
    /// ITS: the registers watched by the no-progress test of each spinning
    /// back edge, by PC (empty under SIMT and MIMD).
    watch: Arc<[Option<its::Watch>]>,
    /// A Python custom unit is configured: one host thread.
    serial: bool,
    /// The timeline's bound (see [`Timeline`]).
    tl: Timeline,
}

/// Most timeline samples a launch keeps (as `sim.max_samples` for the CPU
/// time series): when the timeline reaches it, adjacent samples of each SM
/// merge in pairs and every later sample covers twice as many intervals, so
/// a long launch keeps a regular timeline in bounded memory.
pub const MAX_TIMELINE_SAMPLES: usize = crate::config::DEFAULT_MAX_SAMPLES as usize;

/// A timeline sample still being merged: its window's cycles (the weight of
/// its averages) and the intervals it covers.
#[derive(Clone, Debug)]
struct Pending {
    s: TimelineSample,
    cycles: u64,
    windows: u64,
}

impl Pending {
    /// `b` (the later window) merged into `self`.
    fn absorb(&mut self, b: Pending) {
        let (wa, wb) = (self.cycles as f64, b.cycles as f64);
        let avg = |x: f64, y: f64| if wa + wb > 0.0 { (x * wa + y * wb) / (wa + wb) } else { 0.0 };
        let (a, s) = (&mut self.s, b.s);
        a.cycle = s.cycle;
        a.active_warps = avg(a.active_warps, s.active_warps);
        a.barrier_warps = avg(a.barrier_warps, s.barrier_warps);
        a.issued += s.issued;
        a.stalls.add_scaled(&s.stalls, 1);
        for (x, y) in a.pipe_busy.iter_mut().zip(s.pipe_busy) {
            *x += y;
        }
        a.smem_busy += s.smem_busy;
        a.mem_requests += s.mem_requests;
        self.cycles += b.cycles;
        self.windows += b.windows;
    }
}

/// The bound on a launch's timeline: samples cover `merge` timeline
/// intervals each (a power of two); each SM's newest ones wait in
/// `pending` until they cover that many.
#[derive(Clone, Debug)]
struct Timeline {
    cap: usize,
    merge: u64,
    /// Cycles of each stored sample (parallel to `LaunchStats::timeline`).
    cycles: Vec<u64>,
    pending: Vec<Option<Pending>>,
}

impl Timeline {
    fn new(cap: usize) -> Self {
        Timeline { cap: cap & !1, merge: 1, cycles: Vec::new(), pending: Vec::new() }
    }

    /// Take in the sample of one interval of an SM (`cycles`: the cycles it
    /// accounted).
    fn push(&mut self, st: &mut LaunchStats, s: TimelineSample, cycles: u64, grid: (u64, u64)) {
        let i = s.sm as usize;
        if self.pending.len() <= i {
            self.pending.resize(i + 1, None);
        }
        let p = Pending { s, cycles, windows: 1 };
        let p = match self.pending[i].take() {
            Some(mut a) => {
                a.absorb(p);
                a
            }
            None => p,
        };
        if p.windows >= self.merge {
            st.timeline.push(p.s);
            self.cycles.push(p.cycles);
            if self.cap >= 2 && st.timeline.len() >= self.cap {
                self.coarsen(st, grid);
            }
        } else {
            self.pending[i] = Some(p);
        }
    }

    /// Merge each SM's stored samples in pairs (an odd one out waits for
    /// the next) and double the intervals a sample covers. The memory
    /// samples keep the boundaries of the coarser grid.
    fn coarsen(&mut self, st: &mut LaunchStats, (t0, interval): (u64, u64)) {
        let old: Vec<(TimelineSample, u64)> = st.timeline.drain(..).zip(self.cycles.drain(..)).collect();
        let n = self.pending.len().max(old.iter().map(|(s, _)| s.sm as usize + 1).max().unwrap_or(0));
        self.pending.resize(n, None);
        let mut held: Vec<Option<Pending>> = vec![None; n];
        let mut out: Vec<Pending> = Vec::with_capacity(old.len() / 2 + n);
        for (s, cycles) in old {
            let i = s.sm as usize;
            let p = Pending { s, cycles, windows: self.merge };
            match held[i].take() {
                Some(mut a) => {
                    a.absorb(p);
                    out.push(a);
                }
                None => held[i] = Some(p),
            }
        }
        for (i, h) in held.into_iter().enumerate() {
            if let Some(mut a) = h {
                if let Some(b) = self.pending[i].take() {
                    a.absorb(b);
                }
                self.pending[i] = Some(a);
            }
        }
        out.sort_by_key(|p| (p.s.cycle, p.s.sm));
        for p in out {
            st.timeline.push(p.s);
            self.cycles.push(p.cycles);
        }
        self.merge *= 2;
        let span = interval.max(1) * self.merge;
        st.mem_timeline.retain(|m| (m.cycle - t0).is_multiple_of(span));
    }

    /// Whether a memory sample at timeline boundary `j` (counted from the
    /// launch's start) is kept.
    fn keeps_mem(&self, j: u64) -> bool {
        j.is_multiple_of(self.merge)
    }
}

/// Occupancy calculation: (blocks per SM, limiter, regs per thread allocated).
/// Check that the device of configuration `cfg` (the simulated one) can run
/// kernel `k` with `nparams` parameters on `grid` x `block`, as a launch
/// that is not cooperative (no `grid.sync`). Returns the occupancy (see
/// [`occupancy`]).
pub(crate) fn check_launch(
    cfg: &GpuConfig,
    k: &Kernel,
    nparams: usize,
    grid: [u32; 3],
    block: [u32; 3],
) -> SimResult<(u32, &'static str, u32)> {
    if grid.contains(&0) || block.contains(&0) {
        return Err(SimError::Config("grid and work-group (WG) dimensions must be >= 1".into()));
    }
    if (nparams as u32) < k.params_used || nparams > u32::MAX as usize {
        return Err(SimError::Config(format!(
            "kernel `{}` reads {} parameter(s) but {} were passed",
            k.name, k.params_used, nparams
        )));
    }
    // Three u32 factors can overflow a u64: saturate (anything that big is
    // rejected below).
    let prod = |d: [u32; 3]| (d[0] as u64).saturating_mul(d[1] as u64).saturating_mul(d[2] as u64);
    let (tpb64, total64) = (prod(block), prod(grid));
    if tpb64 > 4096 || total64 > u32::MAX as u64 {
        return Err(SimError::Config("work-group (WG) too large (max 4096 threads) or grid too large".into()));
    }
    ext::check_kernel(cfg, k)?;
    occupancy(cfg, k, tpb64 as u32)
}

/// The error of a launch of `k` that is not cooperative, if `k` uses
/// `grid.sync`.
pub(crate) fn needs_cooperative(k: &Kernel, how: &str) -> SimResult<()> {
    match k.instrs.iter().find(|i| i.op == Opcode::GridSync) {
        Some(ins) => Err(SimError::Config(format!(
            "kernel `{}` uses grid.sync (line {}): launch it cooperatively ({how})",
            k.name, ins.line
        ))),
        None => Ok(()),
    }
}

pub(crate) fn occupancy(cfg: &GpuConfig, k: &Kernel, threads_per_block: u32) -> SimResult<(u32, &'static str, u32)> {
    let ws = cfg.warp_size;
    let wpb = threads_per_block.div_ceil(ws);
    let g = cfg.reg_alloc_granularity.max(1) as u64;
    let regs = (k.regs_used as u64).div_ceil(g) * g;
    if k.regs_used > cfg.max_regs_per_thread {
        return Err(SimError::Config(format!(
            "kernel uses {} registers per thread (r0..r{}), the GPU allows {} (max_regs_per_thread; registers r0..r{})",
            k.regs_used,
            k.regs_used.saturating_sub(1),
            cfg.max_regs_per_thread,
            cfg.max_regs_per_thread.saturating_sub(1)
        )));
    }
    // Under MIMD (an effective configuration, see `GpuConfig::effective`)
    // every "SG" is one thread on a core's thread context.
    let slots = if cfg.exec_model == ExecModel::Mimd { "thread contexts" } else { "SGs" };
    let mut limits: Vec<(u32, &'static str)> = vec![
        (cfg.max_warps_per_sm / wpb.max(1), slots),
        (cfg.max_blocks_per_sm, "WGs"),
        ((cfg.regs_per_sm as u64 / (regs * wpb as u64 * ws as u64).max(1)) as u32, "registers"),
    ];
    if let Some(n) = cfg.shared_mem_per_sm.checked_div(k.shared_bytes) {
        limits.push((n, "local memory"));
    }
    let (n, lim) = limits.iter().copied().min_by_key(|(n, _)| *n).unwrap();
    if n == 0 {
        return Err(SimError::Config(format!(
            "a work-group (WG) of {threads_per_block} threads does not fit on a CU (limited by {lim})"
        )));
    }
    Ok((n, lim, regs as u32))
}

#[inline]
fn opv(w: &Warp, o: &Operand, lane: usize, ws: usize, sp: &Specials) -> u32 {
    match *o {
        Operand::Reg(r) => w.regs[r as usize * ws + lane],
        Operand::Imm(v) => v,
        Operand::Pred { idx, neg } => (((w.preds[idx as usize] >> lane) & 1 == 1) != neg) as u32,
        Operand::Sreg(s) => sp.get(s, lane),
        Operand::Mem { .. } | Operand::Vec { .. } | Operand::None => 0,
    }
}

#[inline]
fn lane_mask(ws: usize) -> u64 {
    if ws >= 64 {
        u64::MAX
    } else {
        (1u64 << ws) - 1
    }
}

/// Read operand `o` for all lanes in `mask` into `out`.
#[inline]
fn gather(w: &Warp, o: &Operand, mask: u64, ws: usize, sp: &Specials, out: &mut [u32; 64]) {
    match *o {
        Operand::None => {}
        Operand::Reg(r) => {
            let base = r as usize * ws;
            out[..ws].copy_from_slice(&w.regs[base..base + ws]);
        }
        Operand::Imm(v) => out[..ws].fill(v),
        _ => {
            let mut m = mask;
            while m != 0 {
                let lane = m.trailing_zeros() as usize;
                m &= m - 1;
                out[lane] = opv(w, o, lane, ws, sp);
            }
        }
    }
}

struct Specials {
    wib: u32,
    ws: u32,
    lws: u32,
    block: [u32; 3],
    grid: [u32; 3],
    ctaid: [u32; 3],
    warp_slot: u32,
    sm: u32,
    clock: u32,
}

impl Specials {
    #[inline]
    fn get(&self, s: Sreg, lane: usize) -> u32 {
        let lin = self.wib * self.ws + lane as u32;
        match s {
            Sreg::Tid(0) => lin % self.block[0],
            Sreg::Tid(1) => (lin / self.block[0]) % self.block[1],
            Sreg::Tid(_) => lin / (self.block[0] * self.block[1]),
            Sreg::Ntid(d) => self.block[d as usize],
            Sreg::Ctaid(d) => self.ctaid[d as usize],
            Sreg::Nctaid(d) => self.grid[d as usize],
            Sreg::LaneId => lin % self.lws,
            Sreg::WarpId => self.warp_slot,
            Sreg::SmId => self.sm,
            Sreg::Clock => self.clock,
            Sreg::WarpSize => self.lws,
            Sreg::Gid(d) => {
                self.ctaid[d as usize].wrapping_mul(self.block[d as usize]).wrapping_add(self.get(Sreg::Tid(d), lane))
            }
        }
    }
}

#[inline]
fn f(v: u32) -> f32 {
    f32::from_bits(v)
}
/// Canonical NaN returned by every f32 operation that produces a NaN (the
/// pattern many GPUs use). Hosts differ in the NaN they generate (x86
/// sets the sign bit, others do not), so this keeps results bit-identical on
/// every platform.
pub const CANONICAL_NAN: u32 = 0x7fff_ffff;

#[inline]
fn b(v: f32) -> u32 {
    if v.is_nan() {
        CANONICAL_NAN
    } else {
        v.to_bits()
    }
}

/// IEEE minNum/maxNum: a NaN operand yields the other one, and -0 is below
/// +0 (host `f32::min` leaves the sign of a zero result unspecified).
fn fminmax(a: u32, bb: u32, min: bool) -> u32 {
    let (x, y) = (f(a), f(bb));
    match (x.is_nan(), y.is_nan()) {
        (true, true) => CANONICAL_NAN,
        (true, false) => bb,
        (false, true) => a,
        _ if x < y => {
            if min {
                a
            } else {
                bb
            }
        }
        _ if y < x => {
            if min {
                bb
            } else {
                a
            }
        }
        // Equal, or +0 and -0.
        _ if min => a | bb,
        _ => a & bb,
    }
}

fn alu(op: Opcode, ty: Ty, a: u32, bb: u32, c: u32) -> u32 {
    use Opcode::*;
    let fl = ty.is_float();
    let sg = ty.is_signed();
    match op {
        Mov => a,
        Add if fl => b(f(a) + f(bb)),
        Add => a.wrapping_add(bb),
        Sub if fl => b(f(a) - f(bb)),
        Sub => a.wrapping_sub(bb),
        Mul if fl => b(f(a) * f(bb)),
        Mul => a.wrapping_mul(bb),
        MulHi if sg => ((a as i32 as i64 * bb as i32 as i64) >> 32) as u32,
        MulHi => ((a as u64 * bb as u64) >> 32) as u32,
        // PTX mad.rn.f32 (sm_20 and later) is a fused multiply-add.
        Mad if fl => b(libm::fmaf(f(a), f(bb), f(c))),
        Mad => a.wrapping_mul(bb).wrapping_add(c),
        Fma => b(libm::fmaf(f(a), f(bb), f(c))),
        Div if fl => b(f(a) / f(bb)),
        Div if sg => {
            let (x, y) = (a as i32, bb as i32);
            if y == 0 {
                u32::MAX
            } else {
                x.wrapping_div(y) as u32
            }
        }
        Div => a.checked_div(bb).unwrap_or(u32::MAX),
        Rem if sg => {
            let (x, y) = (a as i32, bb as i32);
            if y == 0 {
                a
            } else {
                x.wrapping_rem(y) as u32
            }
        }
        Rem => a.checked_rem(bb).unwrap_or(a),
        // Sign-bit operations, also on NaN (as Rust's `-x` and `abs`).
        Neg if fl => a ^ 0x8000_0000,
        Neg => a.wrapping_neg(),
        Abs if fl => a & 0x7fff_ffff,
        Abs if sg => (a as i32).wrapping_abs() as u32,
        Abs => a,
        Min if fl => fminmax(a, bb, true),
        Min if sg => (a as i32).min(bb as i32) as u32,
        Min => a.min(bb),
        Max if fl => fminmax(a, bb, false),
        Max if sg => (a as i32).max(bb as i32) as u32,
        Max => a.max(bb),
        And => a & bb,
        Or => a | bb,
        Xor => a ^ bb,
        Not => !a,
        Shl => {
            if bb >= 32 {
                0
            } else {
                a << bb
            }
        }
        Shr if sg => ((a as i32) >> bb.min(31)) as u32,
        Shr => {
            if bb >= 32 {
                0
            } else {
                a >> bb
            }
        }
        Rcp => b(1.0 / f(a)),
        Sqrt => b(f(a).sqrt()),
        Rsqrt => b(1.0 / f(a).sqrt()),
        // Transcendentals use portable implementations (the `libm` crate,
        // a port of musl) instead of the host's libm, so results are
        // bit-identical on every platform. sqrt, rcp and rsqrt above are
        // IEEE operations and portable as they are.
        Sin => b(libm::sinf(f(a))),
        Cos => b(libm::cosf(f(a))),
        Ex2 => b(libm::exp2f(f(a))),
        Lg2 => b(libm::log2f(f(a))),
        _ => 0,
    }
}

fn cmp(c: Cmp, ty: Ty, a: u32, bb: u32) -> bool {
    use std::cmp::Ordering;
    let ord = if ty.is_float() {
        match f(a).partial_cmp(&f(bb)) {
            Some(o) => o,
            // Unordered (NaN): `ne` is true, as for C's `!=` (PTX's ordered
            // `setp.ne` would be false; it spells this one `neu`), and so are
            // the unordered `u` forms and `nan`.
            None => {
                return matches!(
                    c,
                    Cmp::Ne | Cmp::Equ | Cmp::Neu | Cmp::Ltu | Cmp::Leu | Cmp::Gtu | Cmp::Geu | Cmp::Nan
                )
            }
        }
    } else if ty.is_signed() {
        (a as i32).cmp(&(bb as i32))
    } else {
        a.cmp(&bb)
    };
    match c {
        Cmp::Eq | Cmp::Equ => ord == Ordering::Equal,
        Cmp::Ne | Cmp::Neu => ord != Ordering::Equal,
        Cmp::Lt | Cmp::Ltu => ord == Ordering::Less,
        Cmp::Le | Cmp::Leu => ord != Ordering::Greater,
        Cmp::Gt | Cmp::Gtu => ord == Ordering::Greater,
        Cmp::Ge | Cmp::Geu => ord != Ordering::Less,
        Cmp::Num => true,
        Cmp::Nan => false,
    }
}

/// A value of type `ty` loaded from memory as `raw` (its bytes in the low
/// bits): sign- or zero-extended to 32 bits.
#[inline]
fn load_value(raw: u32, ty: Ty) -> u32 {
    fit(
        match ty {
            Ty::S8 => raw as u8 as i8 as i64,
            Ty::S16 => raw as u16 as i16 as i64,
            _ => raw as i64,
        },
        ty,
    )
}

/// Narrow/extend a 32-bit value to `ty`.
fn fit(v: i64, ty: Ty) -> u32 {
    match ty {
        Ty::U8 => v as u8 as u32,
        Ty::S8 => v as i8 as i32 as u32,
        Ty::U16 => v as u16 as u32,
        Ty::S16 => v as i16 as i32 as u32,
        _ => v as u32,
    }
}

fn cvt(a: u32, to: Ty, from: Ty, rnd: Rnd) -> u32 {
    if to.half().is_some() || from.half().is_some() {
        return ext::cvt(a, 0, to, from, rnd);
    }
    if from.is_float() {
        let x = f(a);
        let r = match rnd {
            Rnd::None | Rnd::Zero => x.trunc(),
            Rnd::Nearest => x.round_ties_even(),
            Rnd::Down => x.floor(),
            Rnd::Up => x.ceil(),
        };
        return match to {
            Ty::F32 if rnd == Rnd::None => a,
            Ty::F32 => b(r),
            Ty::S32 | Ty::B32 => r as i32 as u32,
            Ty::U32 => r as u32,
            Ty::U8 => r as u8 as u32,
            Ty::S8 => r as i8 as i32 as u32,
            Ty::U16 => r as u16 as u32,
            Ty::S16 => r as i16 as i32 as u32,
            Ty::F16 | Ty::Bf16 | Ty::F16x2 | Ty::Bf16x2 => unreachable!("16-bit floats convert above"),
        };
    }
    let v: i64 = match from {
        Ty::S32 => a as i32 as i64,
        Ty::S8 => a as i8 as i64,
        Ty::S16 => a as i16 as i64,
        Ty::U8 => (a & 0xff) as i64,
        Ty::U16 => (a & 0xffff) as i64,
        _ => a as i64,
    };
    match to {
        Ty::F32 => b(v as f32),
        t => fit(v, t),
    }
}

fn atom_apply(op: AtomOp, ty: Ty, old: u32, bv: u32, cv: u32) -> u32 {
    match op {
        AtomOp::Add if ty.is_float() => b(f(old) + f(bv)),
        AtomOp::Add => old.wrapping_add(bv),
        AtomOp::Min if ty.is_signed() => (old as i32).min(bv as i32) as u32,
        AtomOp::Min => old.min(bv),
        AtomOp::Max if ty.is_signed() => (old as i32).max(bv as i32) as u32,
        AtomOp::Max => old.max(bv),
        AtomOp::Exch => bv,
        AtomOp::Cas => {
            if old == bv {
                cv
            } else {
                old
            }
        }
        AtomOp::And => old & bv,
        AtomOp::Or => old | bv,
        AtomOp::Xor => old ^ bv,
    }
}

/// Source lane of a shuffle for `lane` with operand `bv` (out of range or
/// inactive sources return the lane's own value). With a segment width
/// `seg` (a power of two below the SG size), lanes are split into segments
/// of `seg` lanes and a source outside the lane's segment is out of range;
/// `idx` selects lane `bv mod seg` of the segment.
#[inline]
fn shfl_source(mode: ShflMode, lane: i64, bv: i64, ws: i64, seg: i64) -> i64 {
    if seg < ws {
        let base = lane & !(seg - 1);
        let src = match mode {
            ShflMode::Idx => return base + bv.rem_euclid(seg),
            ShflMode::Up => lane - bv,
            ShflMode::Down => lane + bv,
            ShflMode::Xor => lane ^ bv,
        };
        return if src >= base && src < base + seg { src } else { -1 };
    }
    match mode {
        ShflMode::Idx => bv.rem_euclid(ws),
        ShflMode::Up => lane - bv,
        ShflMode::Down => lane + bv,
        ShflMode::Xor => lane ^ bv,
    }
}

/// Segment width of a shuffle for `lane` of an SG of `width` lanes: its
/// optional third source, or the whole SG. A width that is not a power of two (from a register) is
/// rounded down to one; 0 means the whole SG.
#[inline]
fn segment(o: &Operand, w: &Warp, lane: usize, ws: usize, sp: &Specials, width: i64) -> i64 {
    match o {
        Operand::None => width,
        _ => match opv(w, o, lane, ws, sp) {
            0 => width,
            v => (1i64 << (31 - v.leading_zeros())).min(width),
        },
    }
}

/// Result of `vote.any` / `vote.all` given the lanes whose predicate is true
/// (`pv`) among the active lanes (`gmask`).
#[inline]
fn vote_any_all(mode: VoteMode, pv: u64, gmask: u64) -> bool {
    if mode == VoteMode::Any {
        pv != 0
    } else {
        pv == gmask
    }
}

#[inline]
fn advance(stack: &mut Vec<Entry>) {
    if let Some(top) = stack.last_mut() {
        top.pc += 1;
    }
    while let Some(top) = stack.last() {
        if top.pc == top.rpc {
            stack.pop();
        } else {
            break;
        }
    }
}

/// Outcome of executing one warp instruction.
struct Exec {
    /// Cycles the execution pipeline is occupied.
    busy: u64,
    /// Pipeline kind used (index into `Sm::units`), None for control.
    kind: Option<usize>,
    done: bool,
    /// The SG waits at a WG barrier (`Warp::bar_id`).
    barrier: bool,
    /// The SG arrived at a WG barrier without waiting (`bar.arrive`).
    arrive: bool,
}

impl<'a> Engine<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        cfg: &GpuConfig,
        k: &Kernel,
        params: &[u32],
        grid: [u32; 3],
        block: [u32; 3],
        gmem: &'a mut GuestMemory,
        allocs: &[(u64, u64)],
    ) -> SimResult<Self> {
        Self::new_shared(Arc::new(cfg.clone()), Arc::new(k.clone()), params, grid, block, gmem, allocs)
    }

    /// `new` with a configuration and kernel shared with the caller.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_shared(
        cfg_arc: Arc<GpuConfig>,
        k_arc: Arc<Kernel>,
        params: &[u32],
        grid: [u32; 3],
        block: [u32; 3],
        gmem: &'a mut GuestMemory,
        allocs: &[(u64, u64)],
    ) -> SimResult<Self> {
        let (cfg, k) = (&*cfg_arc, &*k_arc);
        cfg.validate()?;
        debug_assert!(
            cfg.exec_model != ExecModel::Mimd || cfg.warp_size == 1,
            "a MIMD launch simulates `GpuConfig::effective()`"
        );
        let (bps, limiter, regs_alloc) = check_launch(cfg, k, params.len(), grid, block)?;
        let tpb = block.iter().product::<u32>();
        let ws = cfg.warp_size as usize;
        let wpb = tpb.div_ceil(cfg.warp_size);

        let super::noc::GpuMemory { ms, l2s, l1s } = super::noc::build(cfg);
        let l2 = l2s[0];
        let nsched = cfg.schedulers_per_sm as usize;
        let sms = (0..cfg.num_sms)
            .map(|id| {
                let l1 = l1s[id as usize];
                Sm {
                    id,
                    warps: vec![Warp::default(); cfg.max_warps_per_sm as usize],
                    blocks: vec![Block::default(); bps as usize],
                    nblocks: 0,
                    nwarps: 0,
                    l1,
                    units: Pipes {
                        fixed: [
                            vec![0; cfg.alu.units as usize],
                            vec![0; cfg.sfu.units as usize],
                            vec![0; cfg.ldst.units as usize],
                            vec![0; cfg.matrix.units as usize],
                        ],
                        custom: cfg.custom_units.iter().map(|u| vec![0; u.units as usize]).collect(),
                        scan: Default::default(),
                    },
                    ldst_held: vec![false; cfg.ldst.units as usize],
                    miss_q: BinaryHeap::new(),
                    smem_free: 0,
                    rr_first: 0,
                    sched: vec![Sched::default(); nsched],
                    active_cycles: 0,
                    warp_cycles: 0,
                    warp_insts: 0,
                    tl: TimelineAcc { next_boundary: cfg.timeline_interval, ..Default::default() },
                    wake: 0,
                    cached: StallBreakdown::default(),
                    cnt: Counters::default(),
                    ops: Vec::new(),
                    op_lanes: Vec::new(),
                    op_lines: Vec::new(),
                    outcome: None,
                    mx: models::ModelState::new(nsched, ws),
                    pipe_wait: vec![0; (cfg.max_warps_per_sm as usize).div_ceil(64)],
                    bank_word: vec![0; cfg.shared_banks as usize],
                    pipe_busy: [
                        vec![0; cfg.alu.units as usize],
                        vec![0; cfg.sfu.units as usize],
                        vec![0; cfg.ldst.units as usize],
                        vec![0; cfg.matrix.units as usize],
                    ],
                    pipe_total: [0; 4],
                    mem_req: 0,
                    l2_req: 0,
                    prof: prof::SmProfile::new(k.instrs.len(), nsched, wpb as usize),
                    fence: false,
                    bar: barrier::BarrierAcc::new(cfg, wpb),
                    gs: Default::default(),
                    sched_epoch: 0,
                    cx: custom::SmCustom::new(cfg),
                }
            })
            .collect();
        let stats = LaunchStats {
            kernel: k.name.clone(),
            grid,
            block,
            blocks_per_sm: bps,
            warps_per_block: wpb,
            regs_per_thread: regs_alloc,
            occupancy_limiter: limiter.to_string(),
            theoretical_occupancy: (bps * wpb) as f64 / cfg.max_warps_per_sm as f64,
            memory_model: match cfg.memory_model {
                MemoryModel::Coherent => "coherent",
                MemoryModel::Relaxed => "relaxed",
            }
            .to_string(),
            ..Default::default()
        };
        let mut deps: Vec<Deps> = k.instrs.iter().map(|i| Deps::of(i, cfg)).collect();
        // `xop`: the custom pipe of the unit it names.
        let xop_units = custom::resolve(cfg, k)?;
        for (d, ins) in deps.iter_mut().zip(&k.instrs) {
            if let Opcode::Xop { name, .. } = ins.op {
                d.unit = custom::CUSTOM_BASE + xop_units[name as usize];
            }
        }
        let mut watch: Vec<Option<its::Watch>> = Vec::new();
        if cfg.exec_model == ExecModel::Its {
            watch = its::spin_loops(&k.instrs);
            for (d, s) in deps.iter_mut().zip(&watch) {
                d.spin = s.is_some();
            }
        }
        let (nregs, lws, mem_next, mm) =
            (k.regs_used.max(1) as usize, cfg.warp_size, cfg.timeline_interval, memory::Relaxed::new(cfg));
        Ok(Engine {
            cfg: cfg_arc,
            k: k_arc,
            deps,
            params: params.to_vec(),
            grid,
            block,
            gmem,
            allocs: allocs.to_vec(),
            ms,
            atom_free: Default::default(),
            atom_prune_at: ATOM_PRUNE_MIN,
            l2,
            l2s,
            sms,
            next_block: 0,
            total_blocks: grid.iter().product::<u32>(),
            ws,
            nregs,
            threads_per_block: tpb,
            warps_per_block: wpb,
            blocks_per_sm: bps,
            age: 0,
            stats,
            lws,
            no_skip: false,
            auto_par: AutoPar::new(),
            mem_next,
            t0: 0,
            cu_mask: Vec::new(),
            masked_out: false,
            cu_fair: false,
            mem_base: 0,
            flush_at_end: true,
            drain_at_end: true,
            mm,
            coop: false,
            gsync: Default::default(),
            xop_units,
            units: None,
            watch: watch.into(),
            serial: false,
            tl: Timeline::new(MAX_TIMELINE_SAMPLES),
        })
    }

    /// Start the launch at cycle `t0` of a clock shared with other work
    /// (the kernel launch overhead counts from there; statistics count
    /// cycles from `t0`, the timeline is labelled with shared-clock cycles).
    pub(crate) fn set_start(&mut self, t0: u64) {
        self.t0 = t0;
        let iv = self.cfg.timeline_interval;
        self.mem_next = t0 + iv;
        for sm in &mut self.sms {
            sm.tl.next_boundary = t0 + iv;
        }
    }

    /// See `mem_base`.
    pub(crate) fn set_mem_base(&mut self, base: u64) {
        self.mem_base = base;
    }

    /// See `flush_at_end` and `drain_at_end`.
    pub(crate) fn set_end_write_back(&mut self, flush: bool, drain: bool) {
        self.flush_at_end = flush;
        self.drain_at_end = drain;
    }

    /// Warp size of `%laneid`, `%warpsize` and warp collectives, when it
    /// differs from the simulated one (MIMD simulates one-thread warps).
    pub(crate) fn set_logical_warp(&mut self, lws: u32) {
        self.lws = lws;
    }

    /// Dispatch pending blocks round-robin over the SMs, one block per SM per
    /// round and at most `cta_dispatch_per_cycle` rounds (0 = until full).
    fn dispatch(&mut self, sms: &mut Cells, t: u64) -> bool {
        let rounds = match self.cfg.cta_dispatch_per_cycle {
            0 => u32::MAX,
            n => n,
        };
        let mut any = false;
        self.masked_out = false;
        // Fair share (sharing the GPU with older kernels): a CU takes at
        // most an even share of the grid over the CUs, and, while some CUs
        // hold none of this launch's WGs yet, at most an even share of the
        // WGs still to start over them. The WGs then spread over the CUs as
        // they free up, as they would on an idle GPU, instead of filling the
        // first ones. The CUs older kernels hold count as CUs that will free
        // up until one of this launch's WGs has finished: kernels that hold
        // CUs for longer than that are taken to hold them for good, and the
        // shares go over the CUs left. Never more than `blocks_per_sm`.
        let bps = self.blocks_per_sm.max(1);
        let mut even = 1;
        let mut spread = 0;
        if self.cu_fair {
            let usable = |i: usize| self.cu_mask.get(i) != Some(&false);
            let held = (0..sms.len()).any(|i| !usable(i));
            let for_good = held
                && sms.all().iter().any(|c| {
                    let c = c.lock().unwrap();
                    c.cnt.wgs > c.nblocks as u64
                });
            let counts = |i: usize| !for_good || usable(i);
            let n = (0..sms.len()).filter(|&i| counts(i)).count();
            even = self.total_blocks.div_ceil(n.max(1) as u32).clamp(1, bps);
            let all = sms.all().iter().enumerate();
            spread = all.filter(|(i, c)| counts(*i) && c.lock().unwrap().nblocks == 0).count() as u32;
        }
        for _ in 0..rounds {
            let mut this_round = false;
            for i in 0..sms.len() {
                let mut sm = sms.get(i);
                let cap = match self.cu_fair {
                    true if spread == 0 => even,
                    true => (self.total_blocks - self.next_block).div_ceil(spread).clamp(1, even),
                    false => self.blocks_per_sm,
                };
                if self.next_block < self.total_blocks && sm.nblocks < cap {
                    if self.cu_mask.get(i) == Some(&false) {
                        self.masked_out = true;
                        continue;
                    }
                    if sm.nblocks == 0 {
                        spread = spread.saturating_sub(1);
                    }
                    self.dispatch_one(&mut sm, t);
                    this_round = true;
                }
            }
            any |= this_round;
            if !this_round {
                break;
            }
        }
        any
    }

    fn dispatch_one(&mut self, sm: &mut Sm, t: u64) {
        let id = self.next_block;
        self.next_block += 1;
        let (gx, gy) = (self.grid[0], self.grid[1]);
        let ctaid = [id % gx, (id / gx) % gy, id / (gx * gy)];
        let ws = self.ws;
        let nregs = self.nregs;
        let tpb = self.threads_per_block;
        let wpb = self.warps_per_block;
        let shared = self.k.shared_bytes as usize;
        let start = t + self.cfg.block_launch_latency as u64;
        let nsched = self.cfg.schedulers_per_sm as usize;
        let bslot = sm.blocks.iter().position(|b| !b.live).expect("block slot");
        let mut warps = Vec::with_capacity(wpb as usize);
        let mut search = 0;
        for wib in 0..wpb {
            while sm.warps[search].live {
                search += 1;
            }
            let slot = search;
            search += 1;
            let mut mask = 0u64;
            for lane in 0..ws as u32 {
                if wib * ws as u32 + lane < tpb {
                    mask |= 1 << lane;
                }
            }
            self.age += 1;
            let w = &mut sm.warps[slot];
            w.live = true;
            w.block = bslot;
            w.wib = wib;
            w.age = self.age;
            w.stack.clear();
            w.stack.push(Entry { pc: 0, rpc: NO_PC, mask });
            w.regs.clear();
            w.regs.resize(nregs * ws, 0);
            w.preds = [0; 8];
            w.reg_ready.clear();
            w.reg_ready.resize(nregs, 0);
            w.reg_mem.clear();
            w.reg_mem.resize(nregs, false);
            w.pred_ready = [0; 8];
            w.drain_ready = 0;
            w.next_issue = start;
            w.at_barrier = false;
            w.wake = 0;
            w.wreason = None;
            w.x.reset(self.cfg.exec_model, mask);
            w.bar_id = 0;
            w.bar_need = 0;
            w.bar_pc = 0;
            w.bt = Default::default();
            w.track = Default::default();
            w.rdy = None;
            sm.sched[slot % nsched].warps.push(slot);
            warps.push(slot);
        }
        let blk = &mut sm.blocks[bslot];
        blk.live = true;
        blk.ctaid = ctaid;
        blk.live_warps = wpb;
        blk.bars = Default::default();
        blk.sync.reset();
        blk.shared.clear();
        blk.shared.resize(shared, 0);
        blk.warps = warps;
        blk.born = t;
        sm.cnt.wgs += 1;
        sm.nblocks += 1;
        sm.nwarps += wpb;
        sm.wake = sm.wake.min(t);
        sm.sched_epoch += 1;
    }

    fn check(cfg: &GpuConfig, deps: &[Deps], w: &Warp, units: &Pipes, held: &[bool], s: usize, t: u64) -> Check {
        if w.at_barrier {
            return Check::Stall(Reason::Barrier, w.bt.until);
        }
        if w.next_issue > t {
            return Check::Stall(Reason::Pipeline, w.next_issue);
        }
        let d = &deps[w.stack.last().expect("live warp has a stack").pc as usize];
        let (ready, mem_until) = Self::operands_ready(d, w);
        Self::check_ready(cfg, d, ready, mem_until, units, held, s, t)
    }

    /// `check` for the SIMT model, with the operand readiness of the SG's
    /// next instruction cached in `Warp::rdy` (an SG that waits for a
    /// pipeline is examined again every few cycles).
    fn check_simt(
        cfg: &GpuConfig,
        deps: &[Deps],
        w: &mut Warp,
        units: &Pipes,
        held: &[bool],
        s: usize,
        t: u64,
    ) -> Check {
        if w.at_barrier {
            return Check::Stall(Reason::Barrier, w.bt.until);
        }
        if w.next_issue > t {
            return Check::Stall(Reason::Pipeline, w.next_issue);
        }
        let pc = w.stack.last().expect("live warp has a stack").pc;
        let d = &deps[pc as usize];
        let (ready, mem_until) = match w.rdy {
            Some((p, r, m)) if p == pc => (r, m),
            _ => {
                let (r, m) = Self::operands_ready(d, w);
                w.rdy = Some((pc, r, m));
                (r, m)
            }
        };
        Self::check_ready(cfg, d, ready, mem_until, units, held, s, t)
    }

    /// When the operands of an instruction with dependences `d` are ready in
    /// SG `w`: (all of them, the memory results among them).
    #[inline]
    fn operands_ready(d: &Deps, w: &Warp) -> (u64, u64) {
        let mut ready = 0u64;
        // Last pending memory result: the stall counts as `memory` until then.
        let mut mem_until = 0u64;
        for &r in &d.regs[..d.nregs as usize] {
            let rr = w.reg_ready[r as usize];
            ready = ready.max(rr);
            if w.reg_mem[r as usize] {
                mem_until = mem_until.max(rr);
            }
        }
        for &(base, n) in &d.ranges[..d.nranges as usize] {
            for r in base as usize..base as usize + n as usize {
                let rr = w.reg_ready[r];
                ready = ready.max(rr);
                if w.reg_mem[r] {
                    mem_until = mem_until.max(rr);
                }
            }
        }
        for &p in &d.preds[..d.npreds as usize] {
            ready = ready.max(w.pred_ready[p as usize]);
        }
        if d.drain > 0 {
            ready = ready.max(w.drain_ready);
            mem_until = mem_until.max(w.drain_ready);
            if d.drain == 2 {
                for (r, &rr) in w.reg_ready.iter().enumerate() {
                    ready = ready.max(rr);
                    if w.reg_mem[r] {
                        mem_until = mem_until.max(rr);
                    }
                }
            }
        }
        (ready, mem_until)
    }

    /// The rest of `check` once the operands are known to be ready at
    /// `ready` (memory results at `mem_until`): the stall or the unit.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn check_ready(
        cfg: &GpuConfig,
        d: &Deps,
        ready: u64,
        mem_until: u64,
        units: &Pipes,
        held: &[bool],
        s: usize,
        t: u64,
    ) -> Check {
        if ready > t {
            // A memory stall becomes a scoreboard stall once the memory
            // results are in, so the warp is re-examined then (the reason
            // cached for event skipping is exact for every skipped cycle).
            return if mem_until > t {
                Check::Stall(Reason::Memory, mem_until)
            } else {
                Check::Stall(Reason::Scoreboard, ready)
            };
        }
        if d.unit == NO_UNIT {
            return Check::Ready(None);
        }
        let us = &units[d.unit as usize];
        let nsched = cfg.schedulers_per_sm as usize;
        // With at least one unit per scheduler, scheduler `s` owns units
        // `s`, `s + nsched`, ...; otherwise they are shared.
        let (first, step) = if us.len() >= nsched { (s, nsched) } else { (0, 1) };
        let mut earliest = u64::MAX;
        let mut throttled = false;
        let mut u = first;
        let k = d.unit as usize;
        if step == 1 && k < 4 {
            // Units only get busier within a cycle: resume the scan of
            // this cycle, or repeat its outcome when none was free.
            let (ct, from, until, held_u) = units.scan[k].get();
            if ct == t {
                if until != 0 {
                    return Check::Stall(if held_u { Reason::MemThrottle } else { Reason::Pipeline }, until);
                }
                u = from as usize;
            }
            while u < us.len() {
                if us[u] <= t {
                    units.scan[k].set((t, u as u32 + 1, 0, false));
                    return Check::Ready(Some(u));
                }
                u += 1;
            }
            // None is free: the earliest, in unit order (once per cycle).
            for (v, &busy) in us.iter().enumerate() {
                if busy < earliest {
                    earliest = busy;
                    throttled = d.unit == 2 && held[v];
                }
            }
            units.scan[k].set((t, us.len() as u32, earliest, throttled));
            return Check::Stall(if throttled { Reason::MemThrottle } else { Reason::Pipeline }, earliest);
        }
        while u < us.len() {
            let busy = us[u];
            if busy <= t {
                return Check::Ready(Some(u));
            }
            if busy < earliest {
                earliest = busy;
                throttled = d.unit == 2 && held[u];
            }
            u += step;
        }
        Check::Stall(if throttled { Reason::MemThrottle } else { Reason::Pipeline }, earliest)
    }

    /// Apply the deferred global memory instructions of an SM in issue
    /// order: cache/DRAM timing, then the functional effect on global
    /// memory (under the relaxed model the effect depends on the L1
    /// outcome of each sector).
    fn apply_mem_ops(&mut self, sm: &mut Sm) {
        let (ws, l2, base) = (self.ws, self.l2, self.mem_base);
        let relaxed = self.mm.on;
        let cu = sm.id as usize;
        if relaxed {
            if let Some(op) = sm.ops.first() {
                self.mm.advance(self.gmem, op.t);
            }
            if std::mem::take(&mut sm.fence) {
                self.mm.invalidate(cu);
                self.ms.invalidate_all(sm.l1);
            }
            if !sm.ops.is_empty() {
                let l1 = &self.ms.caches[sm.l1];
                self.mm.trim(cu, |line| l1.contains(line + base));
            }
        }
        if sm.ops.is_empty() {
            return;
        }
        let (cfg_arc, k_arc) = (Arc::clone(&self.cfg), Arc::clone(&self.k));
        let (cfg, k) = (&*cfg_arc, &*k_arc);
        let l1 = sm.l1;
        let line_bytes = COALESCE_BYTES;
        let sector = (cfg.sector_bytes as u64).clamp(4, COALESCE_BYTES);
        let serialize = cfg.atomic_serialize_cycles as u64;
        let mut held = false;
        // relaxed: sectors of the current load that hit / missed in the L1.
        let mut hits: Vec<u64> = Vec::new();
        let mut misses: Vec<u64> = Vec::new();
        for op in &sm.ops {
            let ins = &k.instrs[op.pc as usize];
            let size = ins.ty.bytes() as u64;
            let is_store = matches!(ins.op, Opcode::St(_));
            let is_atom = matches!(ins.op, Opcode::Atom(..) | Opcode::Red(..));
            // relaxed: `.cg` and acquire loads read at the L2.
            let at_l2 = relaxed && (ins.flags & MEM_L2_ONLY != 0 || (ins.acquires() && ins.scope().beyond_cu()));
            let lanes = &sm.op_lanes[op.lanes.clone()];
            hits.clear();
            misses.clear();
            // Timing: the LD/ST unit sends one 128-byte segment per cycle.
            // A request waits in the unit (holding it, so later memory
            // instructions cannot issue) until the first cache level has a
            // free port and, for a load that misses the L1, a free MSHR (the
            // L1's own: the misses in flight per SM never exceed `l1.mshrs`,
            // however many LD/ST units send them).
            // Under MIMD, a request may merge into a recent one (coalescing
            // window) and then sends nothing.
            let key = mimd::window_key(cfg, is_atom, &sm.op_lines[op.lines.clone()], line_bytes, sector);
            let merged = key.and_then(|a| mimd::window_hit(cfg, &mut sm.mx, &mut sm.cnt, a, is_store, op.t, sector));
            let lines = if merged.is_some() { 0..0 } else { op.lines.clone() };
            let to_l2 = is_atom || is_store || at_l2;
            let mut done = merged.unwrap_or(op.t + 1);
            let mut send = op.t;
            for (i, &(line, bits)) in sm.op_lines[lines].iter().enumerate() {
                send = send.max(op.t + i as u64);
                let mut b = bits;
                while b != 0 {
                    let kk = b.trailing_zeros() as u64;
                    b &= b - 1;
                    let a = line * line_bytes + kk * sector;
                    sm.mem_req += 1;
                    let load = !is_atom && !is_store && !at_l2;
                    if load {
                        // (Kept for the snapshot's count of misses in flight.)
                        while sm.miss_q.peek().is_some_and(|&Reverse(r)| r <= send) {
                            sm.miss_q.pop();
                        }
                    }
                    // The first cache the request uses: the L1, or the L2
                    // slice that owns the sector.
                    let first = if to_l2 { self.ms.route(l1, l2, a + base) } else { l1 };
                    let before = &self.ms.caches[first].stats;
                    let (port0, miss0, merge0, hit0, wait0) = (
                        before.port_stall_cycles,
                        before.misses,
                        before.mshr_merges,
                        before.hits,
                        before.mshr_stall_cycles,
                    );
                    let c = if is_atom {
                        // Read-modify-write at the L2. Atomics to one sector
                        // from all warps/SMs are processed one after another;
                        // within a warp, lanes that hit the same address
                        // serialize (one pass per lane on that address), while
                        // distinct addresses of the sector share a pass.
                        // The request carries the operands of the lanes on
                        // this sector; the response, their old values.
                        let n = lanes.iter().filter(|l| l.addr / sector == a / sector).count() as u32;
                        let size = size as u32;
                        let nops = if matches!(ins.op, Opcode::Atom(_, AtomOp::Cas)) { 2 } else { 1 };
                        let ret = if matches!(ins.op, Opcode::Red(..)) { 0 } else { n * size };
                        let c = self.ms.atomic_from(l1, l2, a + base, n * size * nops, ret, op.pc as u64, send);
                        debug_assert!(c >= op.t, "an atomic completes before it was issued");
                        if self.atom_free.len() >= self.atom_prune_at {
                            prune_atomic_points(&mut self.atom_free, op.t);
                            self.atom_prune_at = (2 * self.atom_free.len()).max(ATOM_PRUNE_MIN);
                        }
                        // The write half of the read-modify-write: the sector
                        // now holds data DRAM does not have, so it is written
                        // back on eviction or at the end of the launch. A
                        // line a later fill replaced while the atomic's data
                        // was in flight is gone: the sector is written to
                        // the next level once the atomic is done.
                        if !self.ms.mark_dirty(first, a + base) {
                            self.ms.write_back_bytes(first, a + base, sector as u32, c);
                        }
                        let in_sector = lanes.iter().filter(|l| l.addr / sector == a / sector).map(|l| l.addr);
                        match cfg.atomic_unit {
                            AtomicUnit::Sector => {
                                let free = self.atom_free.entry(a / sector).or_insert(0);
                                let fin = c.max(*free) + max_same(in_sector) * serialize;
                                *free = fin;
                                fin
                            }
                            AtomicUnit::Address => {
                                // Each address of the sector has its own queue.
                                let mut addrs: Vec<u64> = in_sector.collect();
                                addrs.sort_unstable();
                                let mut fin = c;
                                for run in addrs.chunk_by(|x, y| x == y) {
                                    let free = self.atom_free.entry(run[0]).or_insert(0);
                                    *free = c.max(*free) + run.len() as u64 * serialize;
                                    fin = fin.max(*free);
                                }
                                fin
                            }
                        }
                    } else if is_store {
                        // L1 is write-through / no-write-allocate: stores go to
                        // L2, with the bytes of the sector they write.
                        let mask = sector_bytes_written(lanes, a, sector, size * access_elems(ins));
                        self.ms.store_from(l1, l2, a + base, mask, op.pc as u64, send)
                    } else if at_l2 {
                        self.ms.access_from(l1, l2, a + base, AccessKind::Read, op.pc as u64, send)
                    } else {
                        self.ms.access(l1, a + base, AccessKind::Read, op.pc as u64, send)
                    };
                    let after = &self.ms.caches[first].stats;
                    // The request leaves the unit once it has its port and, a
                    // load that missed, its L1 MSHR.
                    send += after.port_stall_cycles - port0;
                    if load {
                        send += after.mshr_stall_cycles - wait0;
                    }
                    let l1_miss = load && after.misses > miss0 && after.mshr_merges == merge0;
                    if l1_miss {
                        sm.miss_q.push(Reverse(c));
                    }
                    if l1_miss || !load {
                        sm.l2_req += 1;
                    }
                    if relaxed && load {
                        if after.hits > hit0 {
                            hits.push(a);
                        } else {
                            misses.push(a);
                        }
                    }
                    done = done.max(c);
                }
            }
            // The unit is free the cycle after its last request was sent.
            let u = &mut sm.units[2][op.unit];
            if send + 1 > *u {
                let ext = send + 1 - *u;
                sm.pipe_busy[2][op.unit] += ext;
                sm.pipe_total[2] += ext;
                *u = send + 1;
                sm.ldst_held[op.unit] = true;
                held = true;
            }
            let done_at = if is_atom { done } else { done + (op.maxsame - 1) * serialize };
            if let (Some(a), None) = (key, merged) {
                mimd::window_insert(&mut sm.mx, a, is_store, op.t, done_at);
            }
            // Functional effect, lane order.
            let w = &mut sm.warps[op.wi];
            let vn = op.vn as u64;
            if let Opcode::Atom(_, aop) | Opcode::Red(_, aop) = ins.op {
                for l in lanes {
                    if relaxed {
                        self.mm.before_atomic(self.gmem, cu, l.addr);
                    }
                    let old = self.gmem.read_u32(l.addr);
                    let new = atom_apply(aop, ins.ty, old, l.v[0], l.v[1]);
                    self.gmem.write_u32(l.addr, new);
                    if let Some(d) = op.d {
                        w.regs[d as usize * ws + l.lane as usize] = old;
                    }
                }
            } else if is_store {
                for l in lanes {
                    for e in 0..vn {
                        let a = l.addr + e * size;
                        if relaxed {
                            self.mm.store(cu, a, size, l.v[e as usize], done_at);
                        } else {
                            self.gmem.write_sized(a, size as u8, l.v[e as usize] as u64);
                        }
                    }
                }
            } else {
                let d = op.d.expect("load has a destination") as usize;
                for &a in &misses {
                    self.mm.fill(self.gmem, cu, a);
                }
                for l in lanes {
                    for e in 0..vn {
                        let a = l.addr + e * size;
                        let raw = if relaxed {
                            let hit = hits.contains(&(a / sector * sector));
                            self.mm.load(self.gmem, cu, a, size, hit, at_l2)
                        } else {
                            self.gmem.read_sized(a, size as u8) as u32
                        };
                        w.regs[(d + e as usize) * ws + l.lane as usize] = load_value(raw, ins.ty);
                    }
                }
            }
            if let Some(d) = op.d {
                for r in d as usize..d as usize + vn as usize {
                    w.reg_ready[r] = done_at;
                    w.reg_mem[r] = true;
                }
            }
            w.drain_ready = w.drain_ready.max(done_at);
        }
        if held {
            // Warps that cached a `pipeline` stall on a unit that is now held
            // would see `mem_throttle`: have them re-examined.
            for (i, word) in sm.pipe_wait.iter_mut().enumerate() {
                let mut m = *word;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let w = &mut sm.warps[i * 64 + b];
                    if w.wreason == Some(Reason::Pipeline) {
                        w.wake = 0;
                    } else {
                        *word &= !(1 << b);
                    }
                }
            }
            sm.sched_epoch += 1;
        }
        sm.ops.clear();
        sm.op_lanes.clear();
        sm.op_lines.clear();
    }

    /// Account statistics for `n` cycles starting at `t` with per-cycle reasons.
    fn account(&mut self, sm: &mut Sm, t: u64, n: u64, r: &StallBreakdown, issued: u64) {
        let interval = self.cfg.timeline_interval;
        let nw = sm.nwarps as u64;
        if nw > 0 {
            sm.active_cycles += n;
            sm.warp_cycles += nw * n;
        }
        self.stats.stalls.add_scaled(r, n);
        sm.mx.account(n);
        sm.prof.account(n);
        if interval == 0 {
            return;
        }
        let mut t0 = t;
        let mut left = n;
        let mut first = true;
        while left > 0 {
            let until = (t0 + left).min(sm.tl.next_boundary);
            let kk = until - t0;
            sm.tl.warp_cycles += nw * kk;
            sm.tl.bar_warp_cycles += sm.bar.blocked as u64 * kk;
            sm.tl.cycles += kk;
            sm.tl.stalls.add_scaled(r, kk);
            if first {
                sm.tl.issued += issued;
                first = false;
            }
            if until == sm.tl.next_boundary {
                let cycles = sm.tl.cycles;
                let sample = sm.close_window(until);
                self.tl.push(&mut self.stats, sample, cycles, (self.t0, interval));
                sm.tl.next_boundary = until + interval;
            }
            t0 = until;
            left -= kk;
        }
    }

    /// Account the `lazy = (first cycle, count)` cycles an SM slept through
    /// without being visited (see `run_cycles`): each one looks like its
    /// last evaluated cycle, which issued nothing.
    fn account_lazy(&mut self, sm: &mut Sm, lazy: &mut (u64, u64)) {
        let (t0, n) = std::mem::take(lazy);
        if n > 0 {
            let r = sm.cached;
            debug_assert_eq!(r.issued, 0, "a sleeping SM issued in its last evaluated cycle");
            self.account(sm, t0, n, &r, 0);
        }
    }

    /// Cumulative L2 and DRAM counters, labelled with `cycle`.
    fn mem_sample(&self, cycle: u64) -> MemSample {
        let (l2_accesses, l2_misses) = super::noc::l2_counts(&self.ms, &self.l2s);
        let d = &self.ms.dram.stats;
        MemSample { cycle, l2_accesses, l2_misses, dram_bus_busy: d.bus_busy_cycles, dram_bytes: d.bytes }
    }

    /// Host threads to use for `nsm` SMs.
    fn host_threads(&self, nsm: usize) -> usize {
        if self.serial {
            // Python units are called on the thread that entered from Python.
            return 1;
        }
        let n = match self.cfg.host_threads {
            // Threads synchronize every simulated cycle, which only pays off
            // with several SMs per thread; beyond ~4 threads the sequential
            // part (memory system, block dispatch) dominates.
            0 if nsm >= AUTO_PARALLEL_MIN_SMS => (nsm / 8).clamp(2, 4).min(par::available_threads() / 2),
            0 => 1,
            n => n as usize,
        };
        n.clamp(1, nsm.max(1))
    }

    /// Use `ms` (the memory system of an earlier launch with the same
    /// memory configuration) instead of a cold one: its cache contents are
    /// kept, its timing state and statistics are reset.
    pub(crate) fn with_memory(mut self, mut ms: MemSystem) -> Self {
        debug_assert_eq!(ms.caches.len(), self.ms.caches.len());
        ms.reset_timing();
        ms.reset_stats();
        self.ms = ms;
        self
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn run(self) -> SimResult<LaunchStats> {
        self.run_keep().map(|(s, _)| s)
    }

    /// Run the launch; also return its memory system (see `with_memory`).
    pub(crate) fn run_keep(self) -> SimResult<(LaunchStats, MemSystem)> {
        self.start().finish()
    }

    /// Start the launch without simulating any cycle; advance it with
    /// [`Stepper::advance`].
    pub(crate) fn start(mut self) -> Stepper<'a> {
        let cells: Vec<Mutex<Sm>> = std::mem::take(&mut self.sms).into_iter().map(Mutex::new).collect();
        let deps = std::mem::take(&mut self.deps);
        let nsm = cells.len();
        let t0 = self.t0;
        Stepper {
            eng: self,
            cells,
            deps,
            prog: Progress {
                t: t0,
                live: vec![false; nsm],
                wake: vec![0; nsm],
                empty_cycles: vec![(0, 0); nsm],
                done: false,
            },
        }
    }

    /// The cycle loop: simulate from cycle `p.t` until the launch ends
    /// (returns true) or cycle `limit` is reached (returns false; the next
    /// call resumes there).
    ///
    /// Stopping at `limit` inside a stretch of cycles that would be skipped
    /// in one step is exact. Nothing changes during a skipped stretch, so the
    /// resumed cycle finds every SM in the state it was left in: it returns
    /// the same cached slot reasons and next event, block dispatch fails as
    /// it did, and accounting `a` and then `b` cycles adds up to accounting
    /// `a + b` (timeline windows are split at their boundaries either way;
    /// memory samples are taken at the boundaries from counters that only
    /// change when a request is made).
    fn run_cycles(
        &mut self,
        mut cells: Cells,
        deps: &[Deps],
        par: Option<&par::Rounds>,
        p: &mut Progress,
        limit: u64,
    ) -> SimResult<bool> {
        let nsm = cells.len();
        // Blocks are dispatched round-robin over the SMs, at most
        // `cta_dispatch_per_cycle` per SM per cycle, starting after the
        // kernel launch overhead.
        let launch = self.t0 + self.cfg.kernel_launch_latency as u64;
        // The loop state lives in locals while the loop runs.
        let mut t = p.t;
        let mut live = std::mem::take(&mut p.live);
        let mut wake = std::mem::take(&mut p.wake);
        let mut empty_cycles = std::mem::take(&mut p.empty_cycles);
        let mut per_sm: Vec<(StallBreakdown, u32)> = vec![(StallBreakdown::default(), 0); nsm];
        // `live` and `wake` mirror each SM's `nwarps > 0` and `wake`, so
        // that SMs without warps are neither locked nor visited (their slots
        // are all idle or drained), and the parallel round only runs when
        // enough SMs have work this cycle. With a timeline every SM is
        // visited (each one records samples).
        let visit_all = self.cfg.timeline_interval > 0;
        let slots = self.cfg.schedulers_per_sm as u64 * self.cfg.issue_width as u64;
        let par_min = par.map_or(usize::MAX, |_| self.host_threads(nsm) * PAR_MIN_SMS_PER_THREAD);
        // Automatic host threads: use them only while they pay off.
        let auto = self.cfg.host_threads == 0;
        let nsched = self.cfg.schedulers_per_sm as u64;
        // `empty_cycles` counts the cycles each unvisited empty SM spent
        // idle / drained (its per scheduler statistics are brought up to
        // date at the end).
        let mut visited = vec![false; nsm];
        // A live SM that is asleep (`t < wake`) and cannot receive a WG
        // (full, or no WG left to dispatch) is not visited: every cycle it
        // sleeps looks like its last evaluated one, so its cycles are
        // counted in `lazy[i] = (first cycle, count)` and accounted in bulk
        // with its cached slot reasons before anything can change it (it
        // becomes due, the step ends, or the launch ends). `account` adds up
        // (see the note on `run_cycles`), and with a timeline, without event
        // skipping or in a cooperative launch (the grid barrier changes
        // sleeping CUs) every live SM is visited as before.
        let mut lazy: Vec<(u64, u64)> = vec![(0, 0); nsm];
        let mut asleep = vec![false; nsm];
        let mut full = vec![false; nsm];
        let can_lazy = !visit_all && !self.no_skip && !self.coop;
        let res = 'run: {
            loop {
                if self.next_block >= self.total_blocks && !live.contains(&true) {
                    break;
                }
                if self.cfg.max_cycles > 0 && t - self.t0 >= self.cfg.max_cycles {
                    let waits = self.sync_report(cells.all());
                    break 'run Err(SimError::Other(format!(
                        "kernel `{}` exceeded max_cycles = {}{}",
                        self.k.name,
                        self.cfg.max_cycles,
                        if waits.is_empty() { String::new() } else { format!("; SGs waiting:\n{waits}") }
                    )));
                }
                if t >= limit {
                    break 'run Ok(false);
                }
                // Every memory request of this cycle is made at `t` or later.
                self.ms.advance(t);
                // L2 and DRAM counters at the timeline boundaries up to `t` (the
                // requests of cycle `t` belong to the next window).
                while self.cfg.timeline_interval > 0 && t >= self.mem_next {
                    if self.tl.keeps_mem((self.mem_next - self.t0) / self.cfg.timeline_interval) {
                        let m = self.mem_sample(self.mem_next);
                        self.stats.mem_timeline.push(m);
                    }
                    self.mem_next += self.cfg.timeline_interval;
                }
                let more_blocks = self.next_block < self.total_blocks;
                // SMs due this cycle account their sleeping cycles before
                // it is evaluated (by a host thread too), which replaces their
                // cached slot reasons.
                for i in 0..nsm {
                    if lazy[i].1 > 0 && t >= wake[i] {
                        self.account_lazy(&mut cells.get(i), &mut lazy[i]);
                    }
                }
                if let Some(rounds) = par {
                    let due = (0..nsm).filter(|&i| live[i] && (t >= wake[i] || self.no_skip)).count();
                    if due >= par_min && (!auto || self.auto_par.parallel) {
                        rounds.run((t << 1) | more_blocks as u64);
                    }
                    if auto && due >= par_min {
                        self.auto_par.tick(due);
                    }
                }
                let mut idle = StallBreakdown::default();
                if more_blocks {
                    idle.idle = slots;
                } else {
                    idle.drained = slots;
                }
                let mut progress = false;
                let mut next_event = u64::MAX;
                // The CUs' memory requests of a cycle are made in CU order,
                // and the first to ask gets a contended port or MSHR:
                // the order starts at a CU that rotates every cycle, so no
                // CU is always first (deterministic, whatever the threads).
                let first = (t % nsm as u64) as usize;
                for i in (first..nsm).chain(0..first) {
                    let slot = &mut per_sm[i];
                    visited[i] = live[i] || visit_all;
                    asleep[i] = can_lazy && live[i] && t < wake[i] && (!more_blocks || full[i]);
                    if asleep[i] {
                        // What `Sm::cycle` returns for it: its cached state.
                        visited[i] = false;
                        next_event = next_event.min(wake[i]);
                        continue;
                    }
                    if !visited[i] {
                        // No warps: the same as `Sm::cycle` for an empty SM.
                        *slot = (idle, 0);
                        continue;
                    }
                    let mut sm = cells.get(i);
                    let r = match sm.outcome.take() {
                        Some(r) => r,
                        None => {
                            let c = Ctx {
                                cfg: &self.cfg,
                                k: &self.k,
                                deps,
                                params: &self.params,
                                allocs: &self.allocs,
                                grid: self.grid,
                                block: self.block,
                                ws: self.ws,
                                lws: self.lws,
                                more_blocks,
                                no_skip: self.no_skip,
                                coop: self.coop,
                                watch: &self.watch,
                            };
                            sm.cycle(&c, t)
                        }
                    };
                    self.apply_mem_ops(&mut sm);
                    if self.coop {
                        self.collect_grid_arrivals(&mut sm);
                    }
                    live[i] = sm.nwarps > 0;
                    wake[i] = sm.wake;
                    full[i] = sm.nblocks >= self.blocks_per_sm;
                    let (issued, ne, reasons) = match r {
                        Ok(r) => r,
                        Err(e) => {
                            break 'run Err(e);
                        }
                    };
                    progress |= issued > 0;
                    next_event = next_event.min(ne);
                    *slot = (reasons, issued);
                }
                if self.coop {
                    if let Some(rel) = self.complete_grid(cells.all()) {
                        // The waiting WGs continue at `rel` (see `sync`).
                        next_event = next_event.min(rel);
                        for (i, w) in wake.iter_mut().enumerate() {
                            *w = cells.get(i).wake;
                        }
                    }
                }
                if self.next_block < self.total_blocks {
                    if t < launch {
                        next_event = next_event.min(launch);
                    } else if self.dispatch(&mut cells, t) {
                        progress = true;
                        for i in 0..nsm {
                            let sm = cells.get(i);
                            live[i] = sm.nwarps > 0;
                            wake[i] = sm.wake;
                            full[i] = sm.nblocks >= self.blocks_per_sm;
                        }
                    } else if self.masked_out {
                        // Waiting for CUs that other kernels hold.
                        next_event = next_event.min(t + 1);
                    }
                }
                let skip = if progress || (self.no_skip && next_event != u64::MAX) {
                    0
                } else if next_event == u64::MAX {
                    break 'run Err(self.deadlock_error(cells.all(), t));
                } else {
                    // A skip ends at `limit` at the latest (see above).
                    next_event.saturating_sub(t + 1).min(limit - t - 1)
                };
                let mut empty = 0u64;
                for (i, (r, issued)) in per_sm.iter().enumerate() {
                    if asleep[i] {
                        if lazy[i].1 == 0 {
                            lazy[i].0 = t;
                        }
                        lazy[i].1 += 1 + skip;
                        continue;
                    }
                    if !visited[i] && !live[i] {
                        // Still empty: only its issue slots count (in bulk).
                        empty += 1;
                        let e = &mut empty_cycles[i];
                        if more_blocks {
                            e.0 += 1 + skip;
                        } else {
                            e.1 += 1 + skip;
                        }
                        continue;
                    }
                    let mut sm = cells.get(i);
                    if !visited[i] {
                        // Received a block this cycle: what `Sm::cycle` would
                        // have recorded for it while it was empty.
                        sm.mx.set_idle(r, nsched);
                        sm.prof.clear();
                    }
                    self.account(&mut sm, t, 1, r, *issued as u64);
                    if skip > 0 {
                        let mut rr = *r;
                        rr.issued = 0;
                        self.account(&mut sm, t + 1, skip, &rr, 0);
                    }
                }
                self.stats.stalls.add_scaled(&idle, empty * (1 + skip));
                t += 1 + skip;
            }
            for (i, &e) in empty_cycles.iter().enumerate() {
                cells.get(i).settle_empty(e, slots, nsched);
            }
            self.write_back_at_end(t);
            p.done = true;
            Ok(true)
        };
        // However the loop ended (the launch ended, the step reached
        // `limit`, an error), the statistics see every sleeping cycle.
        for (i, l) in lazy.iter_mut().enumerate() {
            if l.1 > 0 {
                self.account_lazy(&mut cells.get(i), l);
            }
        }
        p.t = t;
        p.live = live;
        p.wake = wake;
        p.empty_cycles = empty_cycles;
        res
    }

    /// Statistics of the launch up to cycle `t` from `st` (the statistics
    /// accumulated by the cycle loop) and the SMs. With `flush`, the
    /// partial timeline windows and a last memory sample at `t` are added
    /// (the end of the launch).
    fn summarize(&self, mut st: LaunchStats, sms: &mut [Sm], t: u64, flush: bool) -> LaunchStats {
        if flush && self.cfg.timeline_interval > 0 {
            for sm in sms.iter_mut() {
                if sm.tl.cycles > 0 {
                    let cycles = sm.tl.cycles;
                    let s = sm.close_window(t);
                    let p = Pending { s, cycles, windows: 1 };
                    let i = p.s.sm as usize;
                    // The partial window joins the SM's samples still merging.
                    let p = match self.tl.pending.get(i).cloned().flatten() {
                        Some(mut a) => {
                            a.absorb(p);
                            a
                        }
                        None => p,
                    };
                    st.timeline.push(p.s);
                } else if let Some(Some(a)) = self.tl.pending.get(sm.id as usize) {
                    st.timeline.push(a.s.clone());
                }
            }
            if st.mem_timeline.last().is_none_or(|m| m.cycle < t) {
                st.mem_timeline.push(self.mem_sample(t));
            }
        } else {
            // A snapshot shows the samples still merging as they stand.
            st.timeline.extend(self.tl.pending.iter().flatten().map(|p| p.s.clone()));
        }
        // Samples are pushed as windows close, SM by SM; a skipped stretch
        // closes several windows of one SM at once. Order them canonically.
        st.timeline.sort_by_key(|s| (s.cycle, s.sm));
        for sm in sms.iter() {
            sm.cnt.add_to(&mut st);
            sm.add_instruction_counts(&self.k, &mut st);
        }
        let lane_sum: u64 = sms.iter().map(|s| s.cnt.lane_sum).sum();
        let t = t - self.t0;
        st.cycles = t;
        st.ipc = st.warp_insts as f64 / t.max(1) as f64;
        st.ipc_per_sm = sms.iter().map(|s| s.warp_insts as f64 / t.max(1) as f64).collect();
        st.sm_active_cycles = sms.iter().map(|s| s.active_cycles).collect();
        st.sm_warp_insts = sms.iter().map(|s| s.warp_insts).collect();
        let wc: u64 = sms.iter().map(|s| s.warp_cycles).sum();
        let ac: u64 = sms.iter().map(|s| s.active_cycles).sum();
        st.achieved_occupancy = wc as f64 / (ac.max(1) as f64 * self.cfg.max_warps_per_sm as f64);
        st.simd_efficiency = lane_sum as f64 / (st.warp_insts.max(1) as f64 * self.ws as f64);
        st.coalescing_efficiency = if st.global_transferred_bytes == 0 {
            1.0
        } else {
            st.global_requested_bytes as f64 / st.global_transferred_bytes as f64
        };
        let mut l1 = crate::mem::CacheStats::default();
        for sm in sms.iter() {
            let c = &self.ms.caches[sm.l1].stats_now();
            l1.accesses += c.accesses;
            l1.reads += c.reads;
            l1.writes += c.writes;
            l1.hits += c.hits;
            l1.misses += c.misses;
            l1.mshr_merges += c.mshr_merges;
            l1.mshr_stall_cycles += c.mshr_stall_cycles;
            l1.port_stall_cycles += c.port_stall_cycles;
            l1.writebacks += c.writebacks;
            l1.prefetches += c.prefetches;
            l1.useful_prefetches += c.useful_prefetches;
            l1.mshr_busy_cycles += c.mshr_busy_cycles;
            l1.mshr_peak_live = l1.mshr_peak_live.max(c.mshr_peak_live);
            l1.mshr_overruns += c.mshr_overruns;
        }
        st.sm_activity = sms
            .iter()
            .map(|sm| {
                let c = &self.ms.caches[sm.l1].stats;
                SmActivity {
                    alu_busy: sm.pipe_busy[0].clone(),
                    sfu_busy: sm.pipe_busy[1].clone(),
                    ldst_busy: sm.pipe_busy[2].clone(),
                    matrix_busy: sm.pipe_busy[3].clone(),
                    custom_busy: sm.cx.pipes.iter().map(|p| p.pipe_busy.clone()).collect(),
                    smem_busy: sm.cnt.smem_busy,
                    mem_requests: sm.mem_req,
                    l1_accesses: c.accesses,
                    l1_misses: c.misses,
                    l1_mshr_busy: c.mshr_busy_cycles,
                    l2_requests: sm.l2_req,
                }
            })
            .collect();
        st.l1_hit_rate = if l1.accesses == 0 { 0.0 } else { l1.hits as f64 / l1.accesses as f64 };
        st.l1 = l1;
        (st.l2, st.l2_slices, st.xbar) = super::noc::l2_stats(&self.ms, &self.l2s);
        st.l2_hit_rate = if st.l2.accesses == 0 { 0.0 } else { st.l2.hits as f64 / st.l2.accesses as f64 };
        st.dram = self.ms.dram.snapshot(t);
        models::finish(&self.cfg, self.lws, sms, &mut st);
        barrier::finish(sms, &mut st);
        self.profile(&mut st, sms, t);
        st.energy = crate::energy::gpu_report(&self.cfg, &st);
        self.custom_stats(sms, &mut st);
        st
    }

    /// The per-instruction profile, memory bytes per level and roofline.
    fn profile(&self, st: &mut LaunchStats, sms: &[Sm], t: u64) {
        let k = &*self.k;
        st.mem_bytes.l1 = st.l1.accesses * self.cfg.l1.line_bytes as u64;
        st.mem_bytes.l2 = st.l2.accesses * self.cfg.l2.line_bytes as u64;
        st.mem_bytes.dram = st.dram.bytes;
        // The DRAM bytes include the write-back after the end of the launch,
        // so the rates are taken over the launch and the write-back.
        st.roofline = super::profile::roofline(&self.cfg, t + st.l2_flush_cycles, &st.flops, &st.mem_bytes);
        st.stale_loads = self.mm.stale_loads;
        st.grid_syncs = self.gsync.completed;
        let label = |pc: u32| k.label_at(pc).map(str::to_string).unwrap_or_else(|| format!("@{pc}"));
        st.pc_profile = k
            .instrs
            .iter()
            .enumerate()
            .map(|(pc, ins)| {
                let mut p = super::profile::PcProfile {
                    pc: pc as u32,
                    line: ins.line,
                    text: ins.format(&label),
                    ..Default::default()
                };
                for sm in sms {
                    let c = &sm.prof.pcs[pc];
                    p.execs += c.execs;
                    p.thread_execs += c.threads;
                    for (r, &n) in c.stalls.iter().enumerate() {
                        p.stalls.add(r, n);
                    }
                    p.sectors += c.sectors;
                    p.transactions += c.transactions;
                    p.bank_conflicts += c.bank_conflicts;
                    p.barrier_wait += c.barrier_wait;
                }
                p
            })
            .collect();
    }
}

/// The SMs as the cycle loop sees them: owned while it runs alone (no
/// locking), shared with the host threads of a parallel step (each SM is
/// locked while it is used; the threads only run between the loop's
/// accesses, so the locks are never contended).
enum Cells<'x> {
    Own(&'x mut [Mutex<Sm>]),
    Shared(&'x [Mutex<Sm>]),
}

/// One SM of `Cells`, borrowed or locked.
enum SmRef<'g> {
    Own(&'g mut Sm),
    Locked(std::sync::MutexGuard<'g, Sm>),
}

impl std::ops::Deref for SmRef<'_> {
    type Target = Sm;
    #[inline]
    fn deref(&self) -> &Sm {
        match self {
            SmRef::Own(s) => s,
            SmRef::Locked(g) => g,
        }
    }
}

impl std::ops::DerefMut for SmRef<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Sm {
        match self {
            SmRef::Own(s) => s,
            SmRef::Locked(g) => g,
        }
    }
}

impl Cells<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.all().len()
    }

    /// SM `i`.
    #[inline]
    fn get(&mut self, i: usize) -> SmRef<'_> {
        match self {
            Cells::Own(c) => SmRef::Own(c[i].get_mut().unwrap_or_else(std::sync::PoisonError::into_inner)),
            Cells::Shared(c) => SmRef::Locked(c[i].lock().unwrap_or_else(std::sync::PoisonError::into_inner)),
        }
    }

    /// Every SM, to lock one by one.
    fn all(&self) -> &[Mutex<Sm>] {
        match self {
            Cells::Own(c) => c,
            Cells::Shared(c) => c,
        }
    }
}

/// State of the cycle loop between calls of `Engine::run_cycles`.
struct Progress {
    /// Next cycle to simulate (the cycles simulated so far).
    t: u64,
    /// Per SM: it has warps, and its next event (see `run_cycles`).
    live: Vec<bool>,
    wake: Vec<u64>,
    /// Per SM: (idle, drained) cycles it spent empty without being visited.
    empty_cycles: Vec<(u64, u64)>,
    /// The launch ended.
    done: bool,
}

/// A started launch that is simulated in steps (see `Engine::start`). The
/// SMs are kept in mutexes so that host threads can simulate them in
/// parallel.
pub(crate) struct Stepper<'a> {
    eng: Engine<'a>,
    cells: Vec<Mutex<Sm>>,
    deps: Vec<Deps>,
    prog: Progress,
}

impl<'a> Stepper<'a> {
    #[cfg(test)]
    pub(crate) fn atomic_points(&self) -> usize {
        self.eng.atom_free.len()
    }

    /// Cycles simulated so far.
    pub(crate) fn cycle(&self) -> u64 {
        self.prog.t
    }

    /// The launch ended (all blocks ran to completion).
    pub(crate) fn is_done(&self) -> bool {
        self.prog.done
    }

    /// Global memory as the launch has written it so far.
    pub(crate) fn memory(&self) -> &GuestMemory {
        &*self.eng.gmem
    }

    /// Simulate up to cycle `limit` (or to the end of the launch); returns
    /// whether the launch ended. `parallel` allows the host threads of
    /// `host_threads` (they are started and stopped within this call).
    pub(crate) fn advance(&mut self, limit: u64, parallel: bool) -> SimResult<bool> {
        if self.prog.done {
            return Ok(true);
        }
        let Stepper { eng, cells, deps, prog } = self;
        let threads = if parallel { eng.host_threads(cells.len()) } else { 1 };
        if threads <= 1 {
            return eng.run_cycles(Cells::Own(cells), deps, None, prog, limit);
        }
        // SMs only touch their own state during a cycle (global memory is
        // deferred, see `MemOp`), so the SMs that have work in a cycle are
        // simulated in parallel; their memory instructions are then applied
        // sequentially in SM order.
        let (params, allocs) = (eng.params.clone(), eng.allocs.clone());
        let (params, allocs) = (&params[..], &allocs[..]);
        let (cfg_arc, k_arc, watch_arc) = (Arc::clone(&eng.cfg), Arc::clone(&eng.k), Arc::clone(&eng.watch));
        let (cfg, k, grid, block, ws, lws, no_skip, coop, watch) =
            (&*cfg_arc, &*k_arc, eng.grid, eng.block, eng.ws, eng.lws, eng.no_skip, eng.coop, &*watch_arc);
        let (cells, deps) = (&*cells, &*deps);
        // A round per cycle; its tag carries the cycle and `more_blocks`.
        let task = |smi: usize, tag: u64| {
            let t = tag >> 1;
            let more_blocks = tag & 1 == 1;
            let c = Ctx { cfg, k, deps, params, allocs, grid, block, ws, lws, more_blocks, no_skip, coop, watch };
            let mut sm = cells[smi].lock().unwrap();
            if sm.nwarps > 0 && (t >= sm.wake || no_skip) {
                let r = sm.cycle(&c, t);
                sm.outcome = Some(r);
            }
        };
        par::with_rounds(threads - 1, cells.len(), &task, |rounds| {
            eng.run_cycles(Cells::Shared(cells), deps, Some(rounds), prog, limit)
        })
    }

    /// Statistics of the cycles simulated so far, without changing the
    /// launch. Once the launch ended they equal the final statistics.
    pub(crate) fn stats(&self) -> LaunchStats {
        let mut sms: Vec<Sm> =
            self.cells.iter().map(|c| c.lock().unwrap_or_else(std::sync::PoisonError::into_inner).snapshot()).collect();
        let (p, eng) = (&self.prog, &self.eng);
        let mut st = eng.stats.clone();
        if !p.done {
            let cfg = &*eng.cfg;
            let slots = cfg.schedulers_per_sm as u64 * cfg.issue_width as u64;
            for (sm, &e) in sms.iter_mut().zip(&p.empty_cycles) {
                sm.settle_empty(e, slots, cfg.schedulers_per_sm as u64);
            }
            // The memory samples at the boundaries up to `t` are taken when
            // cycle `t` starts, from the counters as they are now.
            let mut b = eng.mem_next;
            while cfg.timeline_interval > 0 && p.t >= b {
                if eng.tl.keeps_mem((b - eng.t0) / cfg.timeline_interval) {
                    st.mem_timeline.push(eng.mem_sample(b));
                }
                b += cfg.timeline_interval;
            }
        }
        eng.summarize(st, &mut sms, p.t, p.done)
    }

    /// Global memory of the launch, to swap the device memory in and out
    /// around the steps of a launch that shares it (see `gpu::stream`).
    pub(crate) fn memory_mut(&mut self) -> &mut GuestMemory {
        self.eng.gmem
    }

    /// The memory system, to swap a shared one in and out (see `memory_mut`).
    pub(crate) fn mem_system_mut(&mut self) -> &mut MemSystem {
        &mut self.eng.ms
    }

    /// Per CU: it holds WGs of this launch.
    pub(crate) fn cu_busy(&self) -> Vec<bool> {
        self.cells.iter().map(|c| c.lock().unwrap_or_else(std::sync::PoisonError::into_inner).nblocks > 0).collect()
    }

    /// Restrict the CUs that may receive new WGs (`mask[i]` false: CU `i`
    /// takes none; empty: every CU). With `fair` (a kernel sharing the GPU
    /// with older ones) a CU also takes at most a fair share of the WGs
    /// still to start (see `Engine::dispatch`), from then on: a kernel left
    /// alone keeps spreading its WGs evenly over the CUs.
    pub(crate) fn set_cu_share(&mut self, mask: Vec<bool>, fair: bool) {
        self.eng.cu_mask = mask;
        self.eng.cu_fair |= fair;
    }

    /// Write the dirty L2 lines back now (a launch made with
    /// `set_end_write_back(false, _)` that ended last among concurrent
    /// launches); its statistics report the write-back.
    pub(crate) fn write_back_l2_now(&mut self) {
        let t = self.prog.t;
        self.eng.write_back_l2(t);
    }

    /// Run the launch to its end; return its statistics, its memory system
    /// and its global memory reference.
    pub(crate) fn finish_parts(mut self) -> SimResult<(LaunchStats, MemSystem, &'a mut GuestMemory)> {
        while !self.advance(u64::MAX, true)? {}
        let Stepper { mut eng, cells, prog, .. } = self;
        let mut sms: Vec<Sm> = cells.into_iter().map(|m| m.into_inner().unwrap()).collect();
        let st = std::mem::take(&mut eng.stats);
        let stats = eng.summarize(st, &mut sms, prog.t, true);
        Ok((stats, eng.ms, eng.gmem))
    }

    /// Drop the launch where it is; return its global memory reference.
    pub(crate) fn into_memory(self) -> &'a mut GuestMemory {
        self.eng.gmem
    }

    /// Run the launch to its end; return its statistics and memory system.
    pub(crate) fn finish(mut self) -> SimResult<(LaunchStats, MemSystem)> {
        while !self.advance(u64::MAX, true)? {}
        let Stepper { mut eng, cells, prog, .. } = self;
        let mut sms: Vec<Sm> = cells.into_iter().map(|m| m.into_inner().unwrap()).collect();
        let st = std::mem::take(&mut eng.stats);
        let stats = eng.summarize(st, &mut sms, prog.t, true);
        Ok((stats, eng.ms))
    }
}

impl Sm {
    /// Simulate one cycle of this SM. Returns (issued, next event, slot reasons).
    fn cycle(&mut self, c: &Ctx, t: u64) -> SimResult<(u32, u64, StallBreakdown)> {
        let nsched = c.cfg.schedulers_per_sm as usize;
        let width = c.cfg.issue_width;
        {
            // Event skipping: if no warp on this SM can become eligible before
            // `wake`, this cycle looks exactly like the last evaluated one.
            let sm = &*self;
            if t < sm.wake && sm.nwarps > 0 && !c.no_skip {
                return Ok((0, sm.wake, sm.cached));
            }
        }
        if self.gs.grid_release <= t {
            self.release_grid(t);
        }
        let mut reasons = StallBreakdown::default();
        if self.nwarps == 0 {
            let slots = (nsched as u64) * width as u64;
            if !c.more_blocks {
                reasons.drained = slots;
            } else {
                reasons.idle = slots;
            }
            self.mx.set_idle(&reasons, nsched as u64);
            self.prof.clear();
            return Ok((0, u64::MAX, reasons));
        }
        let mut issued_total = 0;
        let mut next_event = u64::MAX;
        // Schedulers that issued nothing repeat their last outcome until
        // one of their SGs can change (SIMT; ITS and MIMD examine lane
        // groups and threads of other SGs).
        let memo_ok = c.cfg.exec_model == ExecModel::Simt && !c.no_skip && !c.coop;
        // MIMD cores share the units they have fewer of than cores: start
        // after the core granted one last (round robin; 0 otherwise).
        let first_sched = self.rr_first;
        for i in 0..nsched {
            let s = if first_sched == 0 { i } else { (i + first_sched) % nsched };
            let before = reasons;
            if memo_ok {
                if let Some(m) = self.sched[s].memo {
                    if t < m.until && m.epoch == self.sched_epoch {
                        let w = width as u64;
                        match m.stall.map(|x| x.1) {
                            Some(Reason::Scoreboard) => reasons.scoreboard += w,
                            Some(Reason::Memory) => reasons.memory += w,
                            Some(Reason::Pipeline) => reasons.pipeline += w,
                            Some(Reason::MemThrottle) => reasons.mem_throttle += w,
                            Some(Reason::Barrier) => reasons.barrier += w,
                            None => reasons.idle += w,
                        }
                        self.prof.set(s, m.stall);
                        self.mx.set_sched(s, &reasons, &before);
                        next_event = next_event.min(m.until);
                        continue;
                    }
                }
            }
            // This scheduler's next event, merged into the SM's at the end.
            let sm_next = std::mem::replace(&mut next_event, u64::MAX);
            let mut order = std::mem::take(&mut self.sched[s].order);
            order.clear();
            {
                let sc = &self.sched[s];
                let n = sc.warps.len();
                match c.cfg.scheduler {
                    SchedPolicy::Gto => {
                        let warps = &self.warps;
                        order.extend_from_slice(&sc.warps);
                        if let Some(l) = sc.last.filter(|&l| warps[l].live && l % nsched == s) {
                            match order.iter().position(|&w| w == l) {
                                Some(p) => order[..=p].rotate_right(1),
                                None => order.insert(0, l),
                            }
                        }
                    }
                    SchedPolicy::Lrr => {
                        let start =
                            sc.last.and_then(|l| sc.warps.iter().position(|&w| w == l)).map(|p| p + 1).unwrap_or(0);
                        let start = start.min(n);
                        order.extend_from_slice(&sc.warps[start..]);
                        order.extend_from_slice(&sc.warps[..start]);
                    }
                    SchedPolicy::TwoLevel => {
                        // The active set is the first `two_level_active` *live*
                        // warps; exited warps never occupy active slots.
                        let warps = &self.warps;
                        let lim = c.cfg.two_level_active.max(1) as usize;
                        let active: Vec<usize> =
                            sc.warps.iter().copied().filter(|&w| warps[w].live).take(lim).collect();
                        let m = active.len();
                        let start =
                            sc.last.and_then(|l| active.iter().position(|&w| w == l)).map(|p| p + 1).unwrap_or(0);
                        for i in 0..m {
                            order.push(active[(start + i) % m]);
                        }
                    }
                }
            }
            let mut issued = 0u32;
            // The first stalled candidate: its reason, the instruction it
            // waits at and its index in its WG. SGs at a barrier have left
            // the ready pool: the slots are charged to the first one only
            // when no other candidate stalled (see `barrier`).
            let mut first: Option<(Reason, u32, u32)> = None;
            let mut first_bar: Option<(u32, u32)> = None;
            let mut demote: Vec<usize> = Vec::new();
            for &wi in &order {
                if issued >= width {
                    next_event = next_event.min(t + 1);
                    break;
                }
                let sm = &*self;
                let w = &sm.warps[wi];
                if !w.live {
                    continue;
                }
                if w.wake > t && !c.no_skip {
                    // Cached: nothing this warp depends on can change before `wake`.
                    if let Some(r) = w.wreason {
                        note_stall(&mut first, &mut first_bar, r, w);
                    }
                    if c.cfg.scheduler == SchedPolicy::TwoLevel && w.long_stalled(t) {
                        demote.push(wi);
                    }
                    next_event = next_event.min(w.wake);
                    continue;
                }
                let chk = match c.cfg.exec_model {
                    ExecModel::Simt => {
                        let sm = &mut *self;
                        Engine::check_simt(c.cfg, c.deps, &mut sm.warps[wi], &sm.units, &sm.ldst_held, s, t)
                    }
                    _ => models::check(self, c, wi, s, t),
                };
                match chk {
                    Check::Ready(unit) => {
                        self.issue(c, wi, unit, t)?;
                        issued += 1;
                        self.sched[s].last = Some(wi);
                    }
                    Check::Stall(r, e) => {
                        note_stall(&mut first, &mut first_bar, r, &self.warps[wi]);
                        next_event = next_event.min(e);
                        let w = &mut self.warps[wi];
                        w.wake = e;
                        // A warp whose reason is `pipeline` has its bit set
                        // already.
                        if r == Reason::Pipeline && w.wreason != Some(r) {
                            self.pipe_wait[wi / 64] |= 1 << (wi % 64);
                        }
                        let w = &mut self.warps[wi];
                        w.wreason = Some(r);
                        // Two-level: warps waiting on long-latency events (memory,
                        // barriers) leave the active set so pending warps can run.
                        if matches!(r, Reason::Memory | Reason::Barrier) && c.cfg.scheduler == SchedPolicy::TwoLevel {
                            demote.push(wi);
                        }
                    }
                }
            }
            // Demote only when a pending warp could use the slot: one that is
            // not itself known to wait on memory or at a barrier. (Rotating
            // stalled warps through the active set would change nothing.)
            let mut useful = false;
            if !demote.is_empty() {
                let (sc, warps) = (&self.sched[s], &self.warps);
                for &w in sc.warps.iter().filter(|&&w| warps[w].live && !order.contains(&w)) {
                    if warps[w].long_stalled(t) {
                        // Demotion becomes useful when this warp's wait ends.
                        next_event = next_event.min(warps[w].wake);
                    } else {
                        useful = true;
                        break;
                    }
                }
            }
            if useful {
                let sc = &mut self.sched[s];
                {
                    for d in demote {
                        if let Some(p) = sc.warps.iter().position(|&w| w == d) {
                            sc.warps.remove(p);
                            sc.warps.push(d);
                        }
                    }
                    // Pending warps just entered the active set: they were not
                    // part of `next_event`, so look at them next cycle.
                    next_event = next_event.min(t + 1);
                }
            }
            self.sched[s].order = order;
            let rest = (width - issued) as u64;
            reasons.issued += issued as u64;
            let first = first.or(first_bar.map(|(pc, sg)| (Reason::Barrier, pc, sg)));
            if rest > 0 {
                match first.map(|f| f.0) {
                    Some(Reason::Scoreboard) => reasons.scoreboard += rest,
                    Some(Reason::Memory) => reasons.memory += rest,
                    Some(Reason::Pipeline) => reasons.pipeline += rest,
                    Some(Reason::MemThrottle) => reasons.mem_throttle += rest,
                    Some(Reason::Barrier) => reasons.barrier += rest,
                    None => reasons.idle += rest,
                }
            }
            let stall = first.map(|(r, pc, sg)| (pc, r, rest, sg));
            self.prof.set(s, stall);
            self.mx.set_sched(s, &reasons, &before);
            issued_total += issued;
            if memo_ok {
                self.sched[s].memo = if issued == 0 && !useful {
                    Some(SchedMemo { until: next_event, epoch: self.sched_epoch, stall })
                } else {
                    None
                };
            }
            next_event = next_event.min(sm_next);
        }
        if issued_total > 0 {
            next_event = next_event.min(t + 1);
        }
        // SGs whose barrier completed with a delay leave it at the end of
        // the cycle before they resume, which must therefore be simulated.
        if self.bar.wake <= t + 1 {
            self.resume_barriers(t + 1);
        }
        if self.bar.wake != u64::MAX {
            next_event = next_event.min(self.bar.wake - 1);
        }
        // A scheduled release of the grid barrier (see `sync`).
        next_event = next_event.min(self.gs.grid_release);
        let sm = &mut *self;
        sm.wake = next_event;
        sm.cached = reasons;
        Ok((issued_total, next_event, reasons))
    }

    fn issue(&mut self, c: &Ctx, wi: usize, unit: Option<usize>, t: u64) -> SimResult<()> {
        let group = models::issuing_group(&self.warps[wi]);
        self.warps[wi].track.record(group.0, t);
        let nops = self.ops.len();
        let mut ex = self.exec(c, wi, t)?;
        if self.ops.len() > nops {
            self.ops[nops].unit = unit.unwrap_or(0);
        }
        models::after_exec(self, c, wi, group, &mut ex, t);
        let ws = c.ws as u64;
        let cfg = c.cfg;
        let sm = &mut *self;
        sm.warp_insts += 1;
        if let (Some(u), Some(kind)) = (unit, ex.kind.filter(|&k| k >= custom::CUSTOM_BASE as usize)) {
            let occ = ex.busy.max(1);
            sm.units[kind][u] = t + occ;
            sm.cx.occupy(kind, u, occ);
        } else if let (Some(u), Some(kind)) = (unit, ex.kind) {
            let lanes = match kind {
                0 => cfg.alu.lanes,
                1 => cfg.sfu.lanes,
                2 => cfg.ldst.lanes,
                // The matrix unit's occupancy is the tile's (`ex.busy`).
                _ => c.ws as u32,
            } as u64;
            let occ = ws.div_ceil(lanes).max(ex.busy).max(1);
            sm.units[kind][u] = t + occ;
            let nsched = cfg.schedulers_per_sm as usize;
            if cfg.exec_model == ExecModel::Mimd && sm.units[kind].len() < nsched {
                sm.rr_first = (wi % nsched + 1) % nsched;
            }
            sm.pipe_busy[kind][u] += occ;
            sm.pipe_total[kind] += occ;
            if kind == 2 {
                sm.ldst_held[u] = false;
            }
        }
        let w = &mut sm.warps[wi];
        w.next_issue = w.next_issue.max(t + 1);
        w.wake = t + 1;
        w.wreason = None;
        // Its registers change when it issues (and when its memory
        // instructions are applied at the end of this cycle).
        w.rdy = None;
        if ex.barrier || ex.arrive || ex.done {
            // May complete a barrier or a collective: SGs of other
            // schedulers leave it.
            sm.sched_epoch += 1;
        }
        if ex.barrier || ex.arrive {
            let (id, need) = (w.bar_id, w.bar_need);
            self.arrive_at_barrier(wi, id, need, !ex.barrier, t);
        }
        if ex.done {
            self.retire_warp(c, wi, t);
        }
        if let Some(msg) = self.gs.err.take() {
            return Err(SimError::Other(format!("kernel `{}` {msg}", c.k.name)));
        }
        Ok(())
    }

    fn retire_warp(&mut self, c: &Ctx, wi: usize, t: u64) {
        let nsched = c.cfg.schedulers_per_sm as usize;
        let sm = &mut *self;
        sm.warps[wi].live = false;
        sm.nwarps -= 1;
        let sc = &mut sm.sched[wi % nsched];
        if let Some(p) = sc.warps.iter().position(|&w| w == wi) {
            sc.warps.remove(p);
        }
        let bslot = sm.warps[wi].block;
        let blk = &mut sm.blocks[bslot];
        blk.live_warps -= 1;
        if blk.live_warps == 0 {
            blk.live = false;
            sm.nblocks -= 1;
        } else {
            self.recheck_barriers(bslot, t);
        }
    }

    /// Execute the next instruction of warp `wi` functionally and compute
    /// its timing effects.
    fn exec(&mut self, c: &Ctx, wi: usize, t: u64) -> SimResult<Exec> {
        let cfg = c.cfg;
        let k = c.k;
        let ws = c.ws;
        let sm = &mut *self;
        let sm_id = sm.id;
        let bslot = sm.warps[wi].block;
        let ctaid = sm.blocks[bslot].ctaid;
        let (warps, blocks) = (&mut sm.warps, &mut sm.blocks);
        let w = &mut warps[wi];
        let shared = &mut blocks[bslot].shared;
        let (ops, op_lanes, op_lines) = (&mut sm.ops, &mut sm.op_lanes, &mut sm.op_lines);
        let smem_free = &mut sm.smem_free;
        let bank_word = &mut sm.bank_word;
        let top = *w.stack.last().unwrap();
        let pc = top.pc as usize;
        let ins = &k.instrs[pc];
        let mask = top.mask;
        let gmask = match ins.guard {
            Some((p, neg)) => mask & if neg { !w.preds[p as usize] } else { w.preds[p as usize] },
            None => mask,
        };
        let st = &mut sm.cnt;
        // The SG and thread instruction counts, the unit mix and the
        // arithmetic operations derive from these two (see
        // `Sm::add_instruction_counts`).
        st.lane_sum += mask.count_ones() as u64;
        let pcp = &mut sm.prof.pcs[pc];
        pcp.execs += 1;
        pcp.threads += gmask.count_ones() as u64;
        let fence = &mut sm.fence;
        let sp = Specials {
            wib: w.wib,
            ws: ws as u32,
            lws: c.lws,
            block: c.block,
            grid: c.grid,
            ctaid,
            warp_slot: wi as u32,
            sm: sm_id,
            clock: t as u32,
        };
        let unit = ins.unit();
        let mut lat: u64 = match unit {
            Unit::Alu => cfg.alu.latency as u64,
            Unit::Sfu => cfg.sfu.latency as u64,
            Unit::Ldst => cfg.ldst.latency as u64,
            Unit::Ctrl => 1,
            Unit::Matrix => cfg.matrix.latency as u64,
            Unit::Custom => 1,
        };
        // A unit narrower than the SG takes ceil(SG size / lanes) passes
        // over it; its results are complete after the last one, so the
        // result latency (which includes the passes) is at least that.
        let passes = match unit {
            Unit::Alu => ws.div_ceil(cfg.alu.lanes as usize) as u64,
            Unit::Sfu => ws.div_ceil(cfg.sfu.lanes as usize) as u64,
            _ => 1,
        };
        let mut busy = 0u64;
        let mut res = Exec { busy: 0, kind: unit_kind(unit), done: false, barrier: false, arrive: false };
        let thread_err = |lane: usize, msg: String| -> SimError {
            let lin = sp.wib * ws as u32 + lane as u32;
            SimError::Other(format!(
                "kernel `{}` line {} (pc {pc}): {msg} [WG ({},{},{}) thread {lin}]",
                k.name, ins.line, ctaid[0], ctaid[1], ctaid[2]
            ))
        };
        use Opcode as O;
        match ins.op {
            O::Mov
            | O::Add
            | O::Sub
            | O::Mul
            | O::MulHi
            | O::Mad
            | O::Fma
            | O::Div
            | O::Rem
            | O::Neg
            | O::Abs
            | O::Min
            | O::Max
            | O::And
            | O::Or
            | O::Xor
            | O::Not
            | O::Shl
            | O::Shr
            | O::Rcp
            | O::Sqrt
            | O::Rsqrt
            | O::Sin
            | O::Cos
            | O::Ex2
            | O::Lg2
            | O::Cvt
            | O::Selp
            | O::Popc
            | O::Clz
            | O::Brev
            | O::Bfe
            | O::Bfi
            | O::Perm
            | O::Dot4 => {
                if matches!(ins.op, O::Div | O::Rem) && !ins.ty.is_float() {
                    lat = cfg.int_div_latency as u64;
                }
                let d = ins.dst_reg().unwrap() as usize;
                let mut va = [0u32; 64];
                let mut vb = [0u32; 64];
                let mut vc = [0u32; 64];
                gather(w, &ins.srcs[0], gmask, ws, &sp, &mut va);
                gather(w, &ins.srcs[1], gmask, ws, &sp, &mut vb);
                gather(w, &ins.srcs[2], gmask, ws, &sp, &mut vc);
                // Only `bfi` has a fourth source.
                let vd = (ins.op == O::Bfi).then(|| {
                    let mut vd = [0u32; 64];
                    gather(w, &ins.srcs[3], gmask, ws, &sp, &mut vd);
                    vd
                });
                let dst = &mut w.regs[d * ws..d * ws + ws];
                let full = gmask == lane_mask(ws);
                let (op, ty) = (ins.op, ins.ty);
                let (va, vb, vc) = (&va, &vb, &vc);
                // Generic, so that each operation's lane loop is compiled
                // with the operation inlined.
                #[inline(always)]
                fn lanes<F: Fn(u32, u32, u32) -> u32>(
                    dst: &mut [u32],
                    (va, vb, vc): (&[u32; 64], &[u32; 64], &[u32; 64]),
                    full: bool,
                    gmask: u64,
                    fun: F,
                ) {
                    if full {
                        for (lane, d) in dst.iter_mut().enumerate() {
                            *d = fun(va[lane], vb[lane], vc[lane]);
                        }
                    } else {
                        let mut m = gmask;
                        while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            m &= m - 1;
                            dst[lane] = fun(va[lane], vb[lane], vc[lane]);
                        }
                    }
                }
                let srcs = (va, vb, vc);
                macro_rules! apply {
                    ($f:expr) => {
                        lanes(dst, srcs, full, gmask, $f)
                    };
                }
                match op {
                    O::Bfi => {
                        // Four sources: the field length comes from `vd`.
                        let vd = vd.expect("bfi gathers its fourth source");
                        let mut m = gmask;
                        while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            m &= m - 1;
                            dst[lane] = ext::alu(op, ty, ins.src_ty, va[lane], vb[lane], vc[lane], vd[lane]);
                        }
                    }
                    _ if ext::is_ext_alu(op, ty) => apply!(|a, bv, c| ext::alu(op, ty, ins.src_ty, a, bv, c, 0)),
                    O::Cvt => apply!(|a, bv, _| ext::cvt(a, bv, ty, ins.src_ty, ins.rnd)),
                    O::Selp => apply!(|a, bv, c| if c != 0 { a } else { bv }),
                    O::Mov => apply!(|a, _, _| a),
                    O::Add if !ty.is_float() => apply!(|a, bv, _| a.wrapping_add(bv)),
                    O::Add => apply!(|a, bv, _| b(f(a) + f(bv))),
                    O::Fma => apply!(|a, bv, c| b(libm::fmaf(f(a), f(bv), f(c)))),
                    O::Shl => apply!(|a, bv, _| if bv >= 32 { 0 } else { a << bv }),
                    // The common operations of `alu`, with the operation and
                    // type resolved once per instruction instead of per lane.
                    O::Sub if ty.is_float() => apply!(|a, bv, _| b(f(a) - f(bv))),
                    O::Sub => apply!(|a, bv, _| a.wrapping_sub(bv)),
                    O::Mul if ty.is_float() => apply!(|a, bv, _| b(f(a) * f(bv))),
                    O::Mul => apply!(|a, bv, _| a.wrapping_mul(bv)),
                    O::Mad if ty.is_float() => apply!(|a, bv, c| b(libm::fmaf(f(a), f(bv), f(c)))),
                    O::Mad => apply!(|a, bv, c| a.wrapping_mul(bv).wrapping_add(c)),
                    O::And => apply!(|a, bv, _| a & bv),
                    O::Or => apply!(|a, bv, _| a | bv),
                    O::Xor => apply!(|a, bv, _| a ^ bv),
                    O::Shr if ty.is_signed() => apply!(|a, bv, _| ((a as i32) >> bv.min(31)) as u32),
                    O::Shr => apply!(|a, bv, _| if bv >= 32 { 0 } else { a >> bv }),
                    O::Min if !ty.is_float() && ty.is_signed() => apply!(|a, bv, _| (a as i32).min(bv as i32) as u32),
                    O::Min if !ty.is_float() => apply!(|a, bv, _| a.min(bv)),
                    O::Max if !ty.is_float() && ty.is_signed() => apply!(|a, bv, _| (a as i32).max(bv as i32) as u32),
                    O::Max if !ty.is_float() => apply!(|a, bv, _| a.max(bv)),
                    _ => apply!(|a, bv, c| alu(op, ty, a, bv, c)),
                }
                w.reg_ready[d] = t + lat.max(passes);
                w.reg_mem[d] = false;
            }
            O::Setp(c) => {
                let d = ins.dst_pred().unwrap() as usize;
                let mut va = [0u32; 64];
                let mut vb = [0u32; 64];
                gather(w, &ins.srcs[0], gmask, ws, &sp, &mut va);
                gather(w, &ins.srcs[1], gmask, ws, &sp, &mut vb);
                // Integer comparisons with the condition and signedness
                // resolved once per instruction; the rest through `cmp`.
                #[inline(always)]
                fn setp_lanes<F: Fn(u32, u32) -> bool>(va: &[u32; 64], vb: &[u32; 64], gmask: u64, fun: F) -> u64 {
                    let mut bits = 0u64;
                    let mut m = gmask;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if fun(va[lane], vb[lane]) {
                            bits |= 1 << lane;
                        }
                    }
                    bits
                }
                let (va, vb) = (&va, &vb);
                let ty = ins.ty;
                let bits = match c {
                    _ if ty.is_float() => setp_lanes(va, vb, gmask, |a, bv| cmp(c, ty, a, bv)),
                    Cmp::Eq | Cmp::Equ => setp_lanes(va, vb, gmask, |a, bv| a == bv),
                    Cmp::Ne | Cmp::Neu => setp_lanes(va, vb, gmask, |a, bv| a != bv),
                    Cmp::Lt | Cmp::Ltu if ty.is_signed() => setp_lanes(va, vb, gmask, |a, bv| (a as i32) < (bv as i32)),
                    Cmp::Lt | Cmp::Ltu => setp_lanes(va, vb, gmask, |a, bv| a < bv),
                    Cmp::Ge | Cmp::Geu if ty.is_signed() => {
                        setp_lanes(va, vb, gmask, |a, bv| (a as i32) >= (bv as i32))
                    }
                    Cmp::Ge | Cmp::Geu => setp_lanes(va, vb, gmask, |a, bv| a >= bv),
                    _ => setp_lanes(va, vb, gmask, |a, bv| cmp(c, ty, a, bv)),
                };
                w.preds[d] = (w.preds[d] & !gmask) | bits;
                w.pred_ready[d] = t + lat.max(passes);
            }
            O::Vote(mode) => {
                lat = cfg.shfl_latency as u64;
                let (pi, neg) = match ins.srcs[0] {
                    Operand::Pred { idx, neg } => (idx as usize, neg),
                    _ => unreachable!(),
                };
                let pv = if neg { !w.preds[pi] } else { w.preds[pi] } & gmask;
                match mode {
                    VoteMode::Ballot => {
                        let d = ins.dst_reg().unwrap() as usize;
                        let mut m = gmask;
                        while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            m &= m - 1;
                            w.regs[d * ws + lane] = pv as u32;
                        }
                        w.reg_ready[d] = t + lat.max(passes);
                        w.reg_mem[d] = false;
                    }
                    VoteMode::Any | VoteMode::All => {
                        let d = ins.dst_pred().unwrap() as usize;
                        let r = vote_any_all(mode, pv, gmask);
                        w.preds[d] = (w.preds[d] & !gmask) | if r { gmask } else { 0 };
                        w.pred_ready[d] = t + lat.max(passes);
                    }
                }
            }
            O::Shfl(mode) => {
                lat = cfg.shfl_latency as u64;
                let d = ins.dst_reg().unwrap() as usize;
                let src = ins.srcs[0].reg().unwrap() as usize;
                let mut col = [0u32; 64];
                col[..ws].copy_from_slice(&w.regs[src * ws..src * ws + ws]);
                let mut m = gmask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let bv = opv(w, &ins.srcs[1], lane, ws, &sp) as i64;
                    let seg = segment(&ins.srcs[2], w, lane, ws, &sp, ws as i64);
                    let sl = shfl_source(mode, lane as i64, bv, ws as i64, seg);
                    let v = if sl >= 0 && (sl as usize) < ws && (gmask >> sl) & 1 == 1 {
                        col[sl as usize]
                    } else {
                        col[lane]
                    };
                    w.regs[d * ws + lane] = v;
                }
                w.reg_ready[d] = t + lat.max(passes);
                w.reg_mem[d] = false;
            }
            O::SgReduce(_) | O::SgScan(..) => {
                lat = ext::sg_latency(cfg, c.lws as usize);
                let d = ins.dst_reg().unwrap() as usize;
                let mut va = [0u32; 64];
                gather(w, &ins.srcs[0], gmask, ws, &sp, &mut va);
                let mut out = [0u32; 64];
                ext::sg_collective(ins.op, ins.ty, &va, gmask, &mut out);
                let mut m = gmask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    w.regs[d * ws + lane] = out[lane];
                }
                w.reg_ready[d] = t + lat.max(passes);
                w.reg_mem[d] = false;
            }
            O::Ld(Space::Param) => {
                let d = ins.dst_reg().unwrap() as usize;
                let idx = match ins.srcs[0] {
                    Operand::Mem { off, .. } => off as usize,
                    _ => 0,
                };
                let v = c.params[idx];
                let mut m = gmask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    w.regs[d * ws + lane] = v;
                }
                w.reg_ready[d] = t + lat.max(passes);
                w.reg_mem[d] = false;
            }
            O::Ld(space) | O::St(space) | O::Atom(space, _) | O::Red(space, _) => {
                let size = ins.ty.bytes() as u64;
                // Vector accesses move `vn` consecutive elements per lane.
                let (vn, vreg) = match (ins.dst, ins.srcs[1]) {
                    (Operand::Vec { base, n }, _) | (_, Operand::Vec { base, n }) => (n as u64, base as usize),
                    _ => (1, 0),
                };
                let bytes = size * vn;
                let (base, off) = match ins.srcs[0] {
                    Operand::Mem { base, off } => (base, off),
                    _ => unreachable!(),
                };
                // Addresses are read once, before the functional effect: a load
                // or atomic may overwrite its own address register (`ld r2, [r2]`).
                let mut lane_addr = [0u64; 64];
                let mut m = gmask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let bv = base.map(|r| w.regs[r as usize * ws + lane]).unwrap_or(0);
                    lane_addr[lane] = bv.wrapping_add(off as u32) as u64;
                }
                let is_store = matches!(ins.op, O::St(_));
                let is_atom = matches!(ins.op, O::Atom(..) | O::Red(..));
                let aop = match ins.op {
                    O::Atom(_, a) | O::Red(_, a) => Some(a),
                    _ => None,
                };
                let nact = gmask.count_ones() as u64;
                // Validate addresses first.
                let mut m = gmask;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let a = lane_addr[lane];
                    if a % bytes != 0 {
                        return Err(thread_err(lane, format!("misaligned {bytes}-byte access at 0x{a:x}")));
                    }
                    let ok = match space {
                        Space::Global => in_alloc(c.allocs, a, bytes),
                        _ => a + bytes <= shared.len() as u64,
                    };
                    if !ok {
                        let sp_name = if space == Space::Global { "global" } else { "local-memory" };
                        return Err(thread_err(lane, format!("out-of-bounds {sp_name} access at 0x{a:x}")));
                    }
                }
                let d = match ins.dst {
                    Operand::Vec { base, .. } => Some(base),
                    _ => ins.dst_reg(),
                };
                // Value of element `e` of a store for `lane`.
                let store_val = |w: &Warp, lane: usize, e: usize| -> u32 {
                    if vn > 1 {
                        w.regs[(vreg + e) * ws + lane]
                    } else {
                        opv(w, &ins.srcs[1], lane, ws, &sp)
                    }
                };
                if space == Space::Global && nact > 0 {
                    // Global memory is shared by all SMs: the functional effect
                    // and the memory timing are applied by the engine after this
                    // cycle, in SM order (`Engine::apply_mem_ops`). Nothing on
                    // this SM reads their results before the next cycle.
                    let first_lane = op_lanes.len();
                    let mut m = gmask;
                    while m != 0 {
                        let lane = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let mut v = [0u32; 4];
                        if is_atom {
                            v[0] = opv(w, &ins.srcs[1], lane, ws, &sp);
                            v[1] = opv(w, &ins.srcs[2], lane, ws, &sp);
                        } else if is_store {
                            for (e, x) in v.iter_mut().enumerate().take(vn as usize) {
                                *x = store_val(w, lane, e);
                            }
                        }
                        op_lanes.push(MemLane { lane: lane as u8, addr: lane_addr[lane], v });
                    }
                    let mut maxsame = 1u64;
                    if is_atom {
                        st.atomic_insts += 1;
                        maxsame = max_same(op_lanes[first_lane..].iter().map(|l| l.addr));
                    }
                    // Coalescing groups lanes by 128-byte segment; caches and
                    // DRAM then move only the touched 32-byte sectors. An
                    // aligned access of at most 16 bytes lies in one sector.
                    let line_bytes = COALESCE_BYTES;
                    let sector = (cfg.sector_bytes as u64).clamp(4, COALESCE_BYTES);
                    let first_line = op_lines.len();
                    for l in &op_lanes[first_lane..] {
                        let mut a = l.addr;
                        while a < l.addr + bytes {
                            let line = a / line_bytes;
                            let bit = 1u64 << (((a % line_bytes) / sector) & 63);
                            match op_lines[first_line..].iter_mut().find(|(x, _)| *x == line) {
                                Some(e) => e.1 |= bit,
                                None => op_lines.push((line, bit)),
                            }
                            a = (a / sector + 1) * sector;
                        }
                    }
                    let sectors: u64 = op_lines[first_line..].iter().map(|(_, b)| b.count_ones() as u64).sum();
                    pcp.sectors += sectors;
                    pcp.transactions += (op_lines.len() - first_line) as u64;
                    // Coalescing efficiency covers loads and stores; atomics
                    // are reported by `global_atomic_transactions`.
                    if !is_atom {
                        st.global_requested_bytes += nact * bytes;
                        st.global_transferred_bytes += sectors * sector;
                    }
                    if is_store {
                        st.global_store_insts += 1;
                        st.global_store_transactions += sectors;
                    } else if !is_atom {
                        st.global_load_insts += 1;
                        st.global_load_transactions += sectors;
                    } else {
                        st.global_atomic_transactions += sectors;
                    }
                    busy = (op_lines.len() - first_line) as u64;
                    ops.push(MemOp {
                        wi,
                        unit: 0,
                        pc: pc as u32,
                        t,
                        d,
                        vn: vn as u8,
                        maxsame,
                        lanes: first_lane..op_lanes.len(),
                        lines: first_line..op_lines.len(),
                    });
                    if sync::acquire_invalidates(cfg, ins) {
                        *fence = true;
                    }
                } else {
                    // Shared memory (block-local), or a global access with no
                    // active lane.
                    let mut maxsame = 1u64;
                    if let Some(aop) = aop {
                        // Counted when a lane executes it, as global atomics
                        // and the other memory instructions are.
                        if nact > 0 {
                            st.atomic_insts += 1;
                        }
                        // One address per active lane (at most 64).
                        let mut abuf = [0u64; 64];
                        let mut na = 0usize;
                        let mut m = gmask;
                        while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let a = lane_addr[lane];
                            abuf[na] = a;
                            na += 1;
                            let bv = opv(w, &ins.srcs[1], lane, ws, &sp);
                            let cv = opv(w, &ins.srcs[2], lane, ws, &sp);
                            let old = u32::from_le_bytes(shared[a as usize..a as usize + 4].try_into().unwrap());
                            let new = atom_apply(aop, ins.ty, old, bv, cv);
                            shared[a as usize..a as usize + 4].copy_from_slice(&new.to_le_bytes());
                            if let Some(d) = d {
                                w.regs[d as usize * ws + lane] = old;
                            }
                        }
                        let addrs = &mut abuf[..na];
                        addrs.sort_unstable();
                        let mut run = 1u64;
                        for i in 1..addrs.len() {
                            if addrs[i] == addrs[i - 1] {
                                run += 1;
                                maxsame = maxsame.max(run);
                            } else {
                                run = 1;
                            }
                        }
                        // An acquire beyond the CU orders global memory too.
                        if nact > 0 && sync::acquire_invalidates(cfg, ins) {
                            *fence = true;
                        }
                    } else {
                        let mut m = gmask;
                        while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            m &= m - 1;
                            for e in 0..vn as usize {
                                let a = (lane_addr[lane] + e as u64 * size) as usize;
                                // Fixed-size copies for the common sizes (no
                                // copy loop per lane).
                                if is_store {
                                    let bytes = store_val(w, lane, e).to_le_bytes();
                                    match size {
                                        4 => shared[a..a + 4].copy_from_slice(&bytes),
                                        2 => shared[a..a + 2].copy_from_slice(&bytes[..2]),
                                        1 => shared[a] = bytes[0],
                                        _ => shared[a..a + size as usize].copy_from_slice(&bytes[..size as usize]),
                                    }
                                } else {
                                    let mut bytes = [0u8; 4];
                                    match size {
                                        4 => bytes.copy_from_slice(&shared[a..a + 4]),
                                        2 => bytes[..2].copy_from_slice(&shared[a..a + 2]),
                                        1 => bytes[0] = shared[a],
                                        _ => bytes[..size as usize].copy_from_slice(&shared[a..a + size as usize]),
                                    }
                                    let raw = u32::from_le_bytes(bytes);
                                    w.regs[(d.unwrap() as usize + e) * ws + lane] = load_value(raw, ins.ty);
                                }
                            }
                        }
                    }
                    // Timing.
                    let done_at: u64;
                    if nact == 0 {
                        done_at = t + 1;
                    } else {
                        st.shared_insts += 1;
                        st.local_bytes += nact * bytes;
                        let bank_bytes = cfg.shared_bank_bytes as u64;
                        let banks = cfg.shared_banks as u64;
                        // Common case first: no bank holds two distinct
                        // words (conflict-free, or broadcasts), so one round.
                        let mut conflict = false;
                        let mut m = gmask;
                        'lanes: while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let (lo, hi) = (lane_addr[lane], lane_addr[lane] + bytes);
                            for wd in lo / bank_bytes..hi.div_ceil(bank_bytes) {
                                let slot = &mut bank_word[(wd % banks) as usize];
                                if *slot == 0 {
                                    *slot = wd + 1;
                                } else if *slot != wd + 1 {
                                    conflict = true;
                                    break 'lanes;
                                }
                            }
                        }
                        let mut m = gmask;
                        while m != 0 {
                            let lane = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let (lo, hi) = (lane_addr[lane], lane_addr[lane] + bytes);
                            for wd in lo / bank_bytes..hi.div_ceil(bank_bytes) {
                                bank_word[(wd % banks) as usize] = 0;
                            }
                        }
                        let degree = if !conflict {
                            1
                        } else {
                            // The distinct bank words the lanes touch, and how
                            // many fall in each bank: in stack buffers when they
                            // fit (no allocation per access).
                            let mut wbuf = [0u64; 256];
                            let mut wvec: Vec<u64> = Vec::new();
                            let small = nact * (bytes / bank_bytes + 2) <= wbuf.len() as u64;
                            let mut nw = 0usize;
                            let mut m = gmask;
                            while m != 0 {
                                let lane = m.trailing_zeros() as usize;
                                m &= m - 1;
                                // Every bank word the lane's bytes touch.
                                let (lo, hi) = (lane_addr[lane], lane_addr[lane] + bytes);
                                for wd in lo / bank_bytes..hi.div_ceil(bank_bytes) {
                                    if small {
                                        wbuf[nw] = wd;
                                        nw += 1;
                                    } else {
                                        wvec.push(wd);
                                    }
                                }
                            }
                            let words: &mut [u64] = if small { &mut wbuf[..nw] } else { &mut wvec[..] };
                            words.sort_unstable();
                            let mut nd = 0usize;
                            for i in 0..words.len() {
                                if nd == 0 || words[i] != words[nd - 1] {
                                    words[nd] = words[i];
                                    nd += 1;
                                }
                            }
                            let mut pbuf = [0u32; 128];
                            let mut pvec: Vec<u32>;
                            let per_bank: &mut [u32] = if banks as usize <= pbuf.len() {
                                &mut pbuf[..banks as usize]
                            } else {
                                pvec = vec![0u32; banks as usize];
                                &mut pvec[..]
                            };
                            for &wd in &words[..nd] {
                                per_bank[(wd % banks) as usize] += 1;
                            }
                            per_bank.iter().copied().max().unwrap_or(1).max(1) as u64
                        };
                        // A vector access needs `bytes / bank_bytes` bank
                        // rounds even without conflicts; only the rest count
                        // as conflicts.
                        let min_waves = if vn > 1 { (nact * bytes).div_ceil(banks * bank_bytes).max(1) } else { 1 };
                        let conflicts = degree - degree.min(min_waves);
                        st.shared_bank_conflicts += conflicts;
                        st.local_bank_rounds += degree;
                        pcp.bank_conflicts += conflicts;
                        // The banks serve one round per cycle for the whole
                        // SM; same-address atomic lanes serialize in them too.
                        let occupy = degree + (maxsame - 1) * cfg.atomic_serialize_cycles as u64;
                        let start = t.max(*smem_free);
                        *smem_free = start + occupy;
                        st.smem_busy += occupy;
                        done_at = start + cfg.shared_latency as u64 + occupy - 1;
                        // The LD/ST unit holds the access until the banks take it.
                        busy = start - t + occupy;
                    }
                    if let Some(d) = d {
                        for r in d as usize..d as usize + vn as usize {
                            w.reg_ready[r] = done_at;
                            w.reg_mem[r] = true;
                        }
                    }
                    w.drain_ready = w.drain_ready.max(done_at);
                }
            }
            O::Tmac(tile) => {
                if gmask != lane_mask(ws) {
                    // A partial SG (the last SG of a WG whose size is not a
                    // multiple of the SG size) or a diverged one: name the
                    // SG, not a lane that may not exist.
                    // The WG's last SG has fewer lanes when the WG size is not
                    // a multiple of the SG size.
                    let tpb = c.block[0] * c.block[1] * c.block[2];
                    let partial = tpb.saturating_sub(sp.wib * ws as u32) < ws as u32;
                    return Err(SimError::Other(format!(
                        "kernel `{}` line {} (pc {pc}): tmac needs a full, converged SG, but only {} of {ws} lanes are active ({}) [WG ({},{},{}) SG {}]",
                        k.name,
                        ins.line,
                        gmask.count_ones(),
                        if partial {
                            "the SG is partial: make the WG size a multiple of the SG size"
                        } else {
                            "the SG has diverged, some of its lanes exited, or the guard is false for some lanes"
                        },
                        ctaid[0],
                        ctaid[1],
                        ctaid[2],
                        sp.wib
                    )));
                }
                busy = ext::tmac(cfg, ins, tile, w, ws);
                if let Operand::Vec { base, n } = ins.dst {
                    for r in base as usize..base as usize + n as usize {
                        w.reg_ready[r] = t + busy + lat;
                        w.reg_mem[r] = false;
                    }
                }
            }
            O::Bra => {
                st.branches += 1;
                let taken = gmask;
                let not_taken = mask & !taken;
                let top = w.stack.last_mut().unwrap();
                if taken == 0 {
                    top.pc += 1;
                } else if not_taken == 0 {
                    top.pc = ins.target;
                } else {
                    st.divergent_branches += 1;
                    top.pc = ins.reconv;
                    let r = ins.reconv;
                    w.stack.push(Entry { pc: pc as u32 + 1, rpc: r, mask: not_taken });
                    w.stack.push(Entry { pc: ins.target, rpc: r, mask: taken });
                }
                while let Some(top) = w.stack.last() {
                    if top.pc == top.rpc {
                        w.stack.pop();
                    } else {
                        break;
                    }
                }
                res.done = w.stack.is_empty();
                res.busy = busy;
                return Ok(res);
            }
            O::Exit => {
                for e in w.stack.iter_mut() {
                    e.mask &= !gmask;
                }
                if let Some(top) = w.stack.last_mut() {
                    if top.mask != 0 {
                        top.pc += 1;
                    }
                }
                while let Some(top) = w.stack.last() {
                    if top.mask == 0 || top.pc == top.rpc {
                        w.stack.pop();
                    } else {
                        break;
                    }
                }
                res.done = w.stack.is_empty();
                return Ok(res);
            }
            O::Bar | O::BarArrive => {
                let (id, count) = ext::barrier_operands(ins);
                let tpb = c.block[0] * c.block[1] * c.block[2];
                // The logical SG size: under MIMD every thread arrives on its
                // own, but the count obeys the same rule as under SIMT and ITS.
                let lws = c.lws;
                if count > 0 && (count % lws != 0 || count > tpb) {
                    return Err(thread_err(
                        gmask.trailing_zeros() as usize,
                        format!("barrier thread count {count} must be a multiple of the SG size ({lws}) and at most the WG size ({tpb})"),
                    ));
                }
                let need = count / ws as u32;
                let blk = &mut blocks[bslot];
                if let Err(msg) = sync::check_sync(c, blk, w, pc, id, need, ins.op == O::BarArrive) {
                    return Err(SimError::Other(format!("kernel `{}` line {} (pc {pc}): {msg}", k.name, ins.line)));
                }
                if ins.flags & MEM_FENCE != 0 && ins.scope().beyond_cu() {
                    blk.sync.mark_dev_fence(id);
                }
                w.bar_id = id;
                w.bar_need = need;
                w.bar_pc = pc as u32;
                // A fenced barrier completes once the arriving SGs' memory
                // operations have (see `barrier`).
                w.bt.fence = barrier::carries_fence(ins);
                if ins.op == O::Bar {
                    res.barrier = true;
                } else {
                    res.arrive = true;
                }
            }
            O::WgReduce(_) | O::WgScan(..) | O::WgBcast | O::GridSync => {
                let blk = &mut blocks[bslot];
                let at =
                    |msg: String| SimError::Other(format!("kernel `{}` line {} (pc {pc}): {msg}", k.name, ins.line));
                let id = if ins.op == O::GridSync {
                    if !c.coop {
                        return Err(at("grid.sync needs a cooperative launch (Gpu::launch_cooperative, \
                             `simpipe gpu --cooperative`, Device.launch(..., cooperative=True))"
                            .into()));
                    }
                    sync::GRID_ID
                } else {
                    sync::COLL_ID
                };
                sync::check_sync(c, blk, w, pc, id, 0, false).map_err(at)?;
                if ins.op != O::GridSync {
                    sync::exec_collective(c, blk, w, ins, pc, gmask, &sp).map_err(at)?;
                }
                w.bar_id = id;
                w.bar_need = 0;
                w.bar_pc = pc as u32;
                res.barrier = true;
            }
            O::Membar => {
                // relaxed: an acquire fence beyond the CU also invalidates
                // the CU's L1, so later loads see what other CUs stored
                // before it (see `sync`).
                if sync::acquire_invalidates(cfg, ins) && gmask != 0 {
                    *fence = true;
                }
            }
            O::Nop => {}
            O::Xop { .. } => {
                let kind = c.deps[pc].unit;
                let (b, l) = custom::exec(
                    cfg,
                    k,
                    ins,
                    pc,
                    (kind - custom::CUSTOM_BASE) as usize,
                    &mut sm.cx,
                    w,
                    gmask,
                    ws,
                    sm_id,
                    ctaid,
                    sp.wib,
                )?;
                busy = b;
                res.kind = Some(kind as usize);
                if let Operand::Vec { base, n } = ins.dst {
                    for r in base as usize..base as usize + n as usize {
                        w.reg_ready[r] = t + l;
                        w.reg_mem[r] = false;
                    }
                }
            }
        }
        advance(&mut w.stack);
        res.done = w.stack.is_empty();
        res.busy = busy;
        Ok(res)
    }
}

/// A barrier instruction carries a memory fence (for tests outside `sm`).
#[cfg(test)]
pub(crate) fn barrier_carries_fence(ins: &Instr) -> bool {
    barrier::carries_fence(ins)
}

/// Record a stalled candidate for the issue-slot attribution of a scheduler:
/// the first one that stalled for a reason other than a barrier, and the
/// first one at a barrier.
#[inline]
fn note_stall(first: &mut Option<(Reason, u32, u32)>, first_bar: &mut Option<(u32, u32)>, r: Reason, w: &Warp) {
    if r == Reason::Barrier {
        if first_bar.is_none() && first.is_none() {
            *first_bar = Some((w.stall_pc(), w.wib));
        }
    } else if first.is_none() {
        *first = Some((r, w.stall_pc(), w.wib));
    }
}

/// Largest number of equal values (lanes on one address).
fn max_same(addrs: impl Iterator<Item = u64>) -> u64 {
    // At most one address per lane (64): no allocation.
    let mut buf = [0u64; 64];
    let mut n = 0;
    for a in addrs {
        buf[n] = a;
        n += 1;
    }
    let v = &mut buf[..n];
    v.sort_unstable();
    let (mut best, mut run) = (0u64, 0u64);
    for i in 0..v.len() {
        run = if i > 0 && v[i] == v[i - 1] { run + 1 } else { 1 };
        best = best.max(run);
    }
    best.max(1)
}

/// Elements a lane moves with a memory instruction (`n` for a vector access).
fn access_elems(ins: &Instr) -> u64 {
    match (ins.dst, ins.srcs[1]) {
        (Operand::Vec { n, .. }, _) | (_, Operand::Vec { n, .. }) => n as u64,
        _ => 1,
    }
}

/// The bytes of the sector at `a` (`sector` bytes, at most 128) that the
/// lanes write with accesses of `span` bytes: bit `i` is byte `a + i`.
fn sector_bytes_written(lanes: &[MemLane], a: u64, sector: u64, span: u64) -> u128 {
    let mut m = 0u128;
    for l in lanes {
        let (lo, hi) = (l.addr.max(a), (l.addr + span).min(a + sector));
        if lo < hi {
            m |= (u128::MAX >> (128 - (hi - lo))) << (lo - a);
        }
    }
    m
}

/// True if `[a, a+size)` lies inside one allocation (sorted by address).
#[inline]
fn in_alloc(allocs: &[(u64, u64)], a: u64, size: u64) -> bool {
    let i = allocs.partition_point(|&(base, _)| base <= a);
    i > 0 && {
        let (base, len) = allocs[i - 1];
        a + size <= base + len
    }
}
