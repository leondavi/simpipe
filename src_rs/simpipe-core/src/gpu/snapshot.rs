//! A live picture of a launch's compute units: [`GpuCoresSnapshot`].
//!
//! [`LaunchRun::cores_snapshot`] reads, between two steps of a launch, what
//! every compute unit (CU) holds at that moment: its resident work-groups
//! (WGs) and their barriers, the sub-groups (SGs) of every scheduler with
//! their PC, active lanes, state and recent PCs, the busy pipelines, the
//! local memory and registers in use, and the L1. After the launch ended
//! (`step` returned `false`) it gives the final state: no resident WGs, and
//! the per-CU totals of the whole launch.
//!
//! Taking a snapshot reads the engine without changing it, and the engine
//! does no extra work for snapshots between them: a launch that is never
//! inspected runs exactly as fast as before. The PCs an SG issued last are
//! kept in a short ring (a few stores per issued instruction), so the trail
//! is complete whenever a snapshot is taken.
//!
//! ```
//! use simpipe_core::gpu::{Gpu, preset, SgState};
//! let mut gpu = Gpu::new(preset("edu-tiny").unwrap()).unwrap();
//! let k = Gpu::assemble("
//!     .kernel spin
//!     mov r0, 0
//! L:  add r0, r0, 1
//!     cmp.lt.u32 p0, r0, 100
//!     @p0 bra L
//! ").unwrap();
//! let mut run = gpu.begin_launch(&k, [1, 1, 1], [16, 1, 1], &[]).unwrap();
//! run.step(300).unwrap();
//! let snap = run.cores_snapshot();
//! let cu = &snap.cus[0];
//! assert_eq!(cu.resident_wgs, 1);
//! let sg = &cu.schedulers[0].sgs[0];
//! assert_ne!(sg.state, SgState::Done);
//! assert_eq!(sg.active_lanes, 8); // edu-tiny SGs have 8 lanes
//! assert!(snap.instr(sg.pc.unwrap()).is_some());
//! ```

use super::stats::StallBreakdown;
use super::LaunchRun;
use serde::{Deserialize, Serialize};

/// PCs kept per SG for [`SgSnapshot::recent_pcs`].
pub const PC_TRAIL: usize = 8;

/// What an SG is doing at the snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SgState {
    /// It can issue in the next cycle (its operands are ready and a
    /// pipeline is free); the scheduler picks among the ready SGs.
    #[default]
    Ready,
    /// It issued an instruction in the last simulated cycle.
    Issued,
    /// It cannot issue in the next cycle; [`SgSnapshot::stall`] says why.
    Stalled,
    /// It waits at a synchronization point of its WG: a named barrier
    /// (`barrier.wait`), a WG collective or the grid barrier
    /// ([`SgSnapshot::wait`] says which).
    Barrier,
    /// It exited; its WG still has running SGs.
    Done,
}

impl SgState {
    /// Every state, in display order.
    pub const ALL: [SgState; 5] = [SgState::Ready, SgState::Issued, SgState::Stalled, SgState::Barrier, SgState::Done];

    pub fn name(self) -> &'static str {
        match self {
            SgState::Ready => "ready",
            SgState::Issued => "issued",
            SgState::Stalled => "stalled",
            SgState::Barrier => "barrier",
            SgState::Done => "done",
        }
    }
}

/// Why an SG cannot issue in the next cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SgStall {
    /// A source or destination register waits for an ALU or SFU result.
    Scoreboard,
    /// A register waits for a memory result (or, before `fence` or exit,
    /// outstanding memory accesses).
    Memory,
    /// Its pipeline is busy, or it issued in the last cycle.
    Pipeline,
    /// Its memory instruction waits for the load/store unit, which is held
    /// by an earlier request waiting for an L1 MSHR or a cache port.
    Throttle,
    /// It waits at a named WG barrier (`barrier.wait`).
    Barrier,
    /// It waits for the rest of its WG at a WG collective (`wgreduce`,
    /// `wgscan`, `wgbcast`).
    WgCollective,
    /// It waits at the grid barrier (`grid.sync`, cooperative launches).
    Grid,
    /// MIMD: it waits for the other threads of its logical SG to reach the
    /// SG collective (`sgshuffle`, `sgvote`, `sgreduce`, `sgscan`).
    Collective,
}

impl SgStall {
    /// Every reason, in display order.
    pub const ALL: [SgStall; 8] = [
        SgStall::Scoreboard,
        SgStall::Memory,
        SgStall::Pipeline,
        SgStall::Throttle,
        SgStall::Barrier,
        SgStall::WgCollective,
        SgStall::Grid,
        SgStall::Collective,
    ];

    pub fn name(self) -> &'static str {
        match self {
            SgStall::Scoreboard => "scoreboard",
            SgStall::Memory => "memory",
            SgStall::Pipeline => "pipeline",
            SgStall::Throttle => "throttle",
            SgStall::Barrier => "barrier",
            SgStall::WgCollective => "wg_collective",
            SgStall::Grid => "grid",
            SgStall::Collective => "collective",
        }
    }
}

/// One execution path of a diverged SG.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SgPath {
    /// Next instruction of the path.
    pub pc: u32,
    /// Lanes on the path.
    pub mask: u64,
    /// SIMT: where the path rejoins the path below it on the reconvergence
    /// stack (`None`: at exit, or the bottom entry). ITS: `None`.
    pub reconverge_pc: Option<u32>,
}

/// ITS: a convergence barrier registered by a divergent branch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConvergenceBarrier {
    /// The reconvergence point (the branch's immediate post-dominator).
    pub pc: u32,
    /// Live lanes that take part.
    pub lanes: u64,
    /// Those of them that have reached `pc` and wait there.
    pub arrived: u64,
}

/// One resident SG (under MIMD: one thread context of a core).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SgSnapshot {
    /// SG slot in the CU.
    pub slot: u32,
    /// Scheduler (MIMD: core) that issues it.
    pub scheduler: u32,
    /// Linear id of its WG (in the grid) and the WG's slot in the CU.
    pub wg: u32,
    pub wg_slot: u32,
    /// Index of the SG in its WG (MIMD: the thread's index in its WG).
    pub index_in_wg: u32,
    pub state: SgState,
    /// Why it cannot issue in the next cycle (`None`: it can, or it is
    /// done). Set for `stalled` and `barrier`, and for `issued` when the SG
    /// cannot issue again right away.
    pub stall: Option<SgStall>,
    /// Cycles until the reason clears, when the engine knows it (memory and
    /// scoreboard waits; not barriers).
    pub ready_in: Option<u64>,
    /// Next instruction (`None` once done). ITS: that of the lane group the
    /// scheduler would pick first.
    pub pc: Option<u32>,
    /// Lanes that execute `pc`, and how many.
    pub active_mask: u64,
    pub active_lanes: u32,
    /// Lanes that have not exited.
    pub live_mask: u64,
    /// The named WG barrier it waits at.
    pub barrier: Option<u8>,
    /// The synchronization point it waits at (named barrier, WG collective
    /// or grid barrier) with its arrivals.
    pub wait: Option<SgWait>,
    /// SG instructions it issued.
    pub issued: u64,
    /// Cycle (from the launch start) of its last issue.
    pub last_issue: Option<u64>,
    /// The PCs of its last issued instructions, oldest first (at most
    /// [`PC_TRAIL`]).
    pub recent_pcs: Vec<u32>,
    /// Divergence. SIMT: the reconvergence stack, top (executing) first,
    /// when it holds more than one entry. ITS: the lane groups by PC, the
    /// next to issue first, when the live lanes are at more than one PC.
    pub paths: Vec<SgPath>,
    /// ITS: the convergence barriers waiting for lanes.
    pub convergence: Vec<ConvergenceBarrier>,
}

/// The kind of synchronization point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncKind {
    /// A named WG barrier (`barrier.wait id`, `barrier.arrive id`).
    #[default]
    Barrier,
    /// A WG collective (`wgreduce`, `wgscan`, `wgbcast`).
    Collective,
    /// The grid barrier (`grid.sync`): `arrived` and `expected` count the
    /// SGs of this WG.
    Grid,
}

/// What a waiting SG waits at.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SgWait {
    pub kind: SyncKind,
    /// The barrier id (named barriers only).
    pub id: Option<u8>,
    /// SGs that arrived there, and the SGs it releases at.
    pub arrived: u32,
    pub expected: u32,
}

/// A synchronization point of a WG that SGs have arrived at.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BarrierSnapshot {
    pub kind: SyncKind,
    /// Barrier id (`barrier.wait id`; 0 for a collective or the grid barrier).
    pub id: u8,
    /// SGs that arrived (waiting at `barrier.wait`, or passed by `barrier.arrive`).
    pub arrived: u32,
    /// SGs the barrier releases at.
    pub expected: u32,
    /// The arrived SGs that wait there.
    pub waiting: u32,
}

/// One resident WG.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WgSnapshot {
    /// WG slot in the CU.
    pub slot: u32,
    /// Linear id in the grid and position `(x, y, z)`.
    pub id: u32,
    pub pos: [u32; 3],
    /// Its SGs, and those still running.
    pub sgs: u32,
    pub live_sgs: u32,
    /// Cycles since it was dispatched to the CU.
    pub resident_cycles: u64,
    /// SG instructions its SGs issued.
    pub issued: u64,
    /// Synchronization points with arrived SGs: named barriers, then the
    /// WG collective and the grid barrier when SGs wait there.
    pub barriers: Vec<BarrierSnapshot>,
}

/// One execution pipeline kind of a CU.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PipeSnapshot {
    /// `alu`, `sfu`, `ldst`, `matrix`, or the name of a custom unit (`xop`).
    pub name: String,
    pub units: u32,
    /// Units busy in the last simulated cycle.
    pub busy_now: u32,
    /// Busy unit-cycles since the launch started (a unit holding an
    /// instruction for 4 cycles adds 4).
    pub busy_cycles: u64,
}

/// The L1 of a CU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CuL1 {
    pub accesses: u64,
    pub hits: u64,
    pub misses: u64,
    /// Misses in flight and the MSHRs there are.
    pub mshrs_busy: u32,
    pub mshrs: u32,
}

/// Resident SGs of a CU by state, and the stalled ones by reason.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct StateCounts {
    pub ready: u32,
    pub issued: u32,
    pub stalled: u32,
    pub barrier: u32,
    pub done: u32,
    /// `stalled` by reason.
    pub scoreboard: u32,
    pub memory: u32,
    pub pipeline: u32,
    pub throttle: u32,
    pub collective: u32,
}

impl StateCounts {
    /// SGs counted (resident, including the done SGs of running WGs).
    pub fn total(&self) -> u32 {
        self.ready + self.issued + self.stalled + self.barrier + self.done
    }

    /// The count of one state.
    pub fn of(&self, s: SgState) -> u32 {
        match s {
            SgState::Ready => self.ready,
            SgState::Issued => self.issued,
            SgState::Stalled => self.stalled,
            SgState::Barrier => self.barrier,
            SgState::Done => self.done,
        }
    }

    pub(crate) fn add(&mut self, s: SgState, stall: Option<SgStall>) {
        match s {
            SgState::Ready => self.ready += 1,
            SgState::Issued => self.issued += 1,
            SgState::Barrier => self.barrier += 1,
            SgState::Done => self.done += 1,
            SgState::Stalled => {
                self.stalled += 1;
                match stall {
                    Some(SgStall::Scoreboard) => self.scoreboard += 1,
                    Some(SgStall::Memory) => self.memory += 1,
                    Some(SgStall::Throttle) => self.throttle += 1,
                    Some(SgStall::Collective) => self.collective += 1,
                    // A stalled SG has a reason; barrier waits count as
                    // `barrier` above.
                    _ => self.pipeline += 1,
                }
            }
        }
    }
}

/// One scheduler (issue unit) of a CU; under MIMD, one scalar core.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SchedSnapshot {
    pub index: u32,
    /// Resident SGs it issues (MIMD: thread contexts of the core).
    pub resident: u32,
    /// What its issue slots did in the last simulated cycle, and since the
    /// launch started (the fields of the launch's issue-slot breakdown).
    pub now: StallBreakdown,
    pub total: StallBreakdown,
    /// Slot of the SG it issued last.
    pub last_issued: Option<u32>,
    /// Its SGs, oldest first (only for CUs taken with detail).
    pub sgs: Vec<SgSnapshot>,
}

/// One compute unit.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CuSnapshot {
    pub id: u32,
    /// The WGs and SGs were taken (see [`LaunchRun::cores_snapshot_for`]).
    pub detailed: bool,
    pub resident_wgs: u32,
    /// Resident SGs that have not exited.
    pub live_sgs: u32,
    /// `live_sgs` over the SG slots of the CU.
    pub occupancy: f64,
    /// Registers allocated to the resident WGs (32-bit, per lane), and
    /// local memory in bytes.
    pub regs_used: u32,
    pub local_mem_used: u32,
    pub states: StateCounts,
    /// SG instructions issued in the last simulated cycle.
    pub issued_now: u32,
    /// ALU, SFU, LD/ST and matrix pipelines.
    pub pipes: Vec<PipeSnapshot>,
    pub l1: CuL1,
    /// Since the launch started: SG instructions issued, cycles with
    /// resident SGs, and WGs completed.
    pub insts: u64,
    pub active_cycles: u64,
    pub wgs_done: u64,
    /// Resident SGs summed over the cycles (`sg_cycles / active_cycles` is
    /// the CU's average number of resident SGs).
    pub sg_cycles: u64,
    pub schedulers: Vec<SchedSnapshot>,
    /// Resident WGs, by slot (only with detail).
    pub wgs: Vec<WgSnapshot>,
}

/// The text of an instruction referenced by the snapshot.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstrText {
    pub pc: u32,
    pub text: String,
}

/// The compute units of a launch at one cycle (see
/// [`LaunchRun::cores_snapshot`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuCoresSnapshot {
    /// Cycles simulated (from the launch start).
    pub cycle: u64,
    /// The launch ended.
    pub done: bool,
    pub kernel: String,
    /// `simt`, `its` or `mimd`.
    pub exec_model: String,
    /// Lanes per simulated SG (1 under MIMD), and the SG size the kernel
    /// sees (`warp_size`).
    pub sg_lanes: u32,
    pub logical_sg_size: u32,
    pub schedulers_per_cu: u32,
    pub issue_width: u32,
    /// SG slots and WG slots per CU (WG slots: the occupancy limit of this
    /// kernel).
    pub max_sgs_per_cu: u32,
    pub max_wgs_per_cu: u32,
    pub sgs_per_wg: u32,
    pub threads_per_wg: u32,
    pub regs_per_thread: u32,
    pub regs_per_cu: u32,
    pub local_mem_per_wg: u32,
    pub local_mem_per_cu: u32,
    /// WGs in the grid, dispatched so far, and completed.
    pub wgs_total: u32,
    pub wgs_dispatched: u32,
    pub wgs_done: u64,
    pub cus: Vec<CuSnapshot>,
    /// Text of every instruction the snapshot refers to, by PC.
    pub instrs: Vec<InstrText>,
}

impl GpuCoresSnapshot {
    /// The text of the instruction at `pc`, when the snapshot refers to it.
    pub fn instr(&self, pc: u32) -> Option<&str> {
        self.instrs.binary_search_by_key(&pc, |i| i.pc).ok().map(|i| self.instrs[i].text.as_str())
    }

    /// Resident SGs of every CU by state.
    pub fn states(&self) -> StateCounts {
        let mut t = StateCounts::default();
        for c in &self.cus {
            let s = &c.states;
            t.ready += s.ready;
            t.issued += s.issued;
            t.stalled += s.stalled;
            t.barrier += s.barrier;
            t.done += s.done;
            t.scoreboard += s.scoreboard;
            t.memory += s.memory;
            t.pipeline += s.pipeline;
            t.throttle += s.throttle;
            t.collective += s.collective;
        }
        t
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("snapshot serializes")
    }
}

impl LaunchRun<'_> {
    /// The compute units at this point of the launch, with every WG and SG
    /// (see the [module documentation](self)). Taking it does not change
    /// the launch.
    pub fn cores_snapshot(&self) -> GpuCoresSnapshot {
        self.run.cores_snapshot(None, None)
    }

    /// Like [`LaunchRun::cores_snapshot`], with the WGs and SGs of the CUs
    /// in `detail` only (the others carry their counts, pipelines, L1 and
    /// totals). Cheaper on large GPUs, where a viewer shows one CU at a time.
    pub fn cores_snapshot_for(&self, detail: &[u32]) -> GpuCoresSnapshot {
        self.run.cores_snapshot(Some(detail), None)
    }
}
