//! GPU launch statistics.

use super::profile::{FlopCounts, MemBytes, PcProfile, Roofline};
use crate::mem::{CacheStats, DramStats, XbarStats};
use serde::{Deserialize, Serialize};

/// What each scheduler issue slot was spent on (one slot per scheduler per
/// issue-width per cycle).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StallBreakdown {
    /// An instruction was issued.
    pub issued: u64,
    /// Best candidate waited on an ALU/SFU result (RAW/WAW on the scoreboard).
    pub scoreboard: u64,
    /// Best candidate waited on a memory result.
    pub memory: u64,
    /// Best candidate's execution pipeline was busy (structural hazard).
    pub pipeline: u64,
    /// Best candidate was a memory instruction and the SM's load/store unit
    /// was held by an earlier request waiting for a free L1 MSHR or cache
    /// port (memory back-pressure).
    #[serde(default)]
    pub mem_throttle: u64,
    /// Every candidate SG that could not issue waited at a WG barrier (or,
    /// under mimd, for the other threads of its SG at a collective): SGs at
    /// a barrier leave the ready pool, so a slot is charged here only when
    /// no candidate stalled for another reason.
    pub barrier: u64,
    /// The scheduler had no resident warps while its SM still had work.
    pub idle: u64,
    /// The SM had no work left while other SMs were still running (tail).
    pub drained: u64,
}

impl StallBreakdown {
    pub fn total(&self) -> u64 {
        self.issued
            + self.scoreboard
            + self.memory
            + self.pipeline
            + self.mem_throttle
            + self.barrier
            + self.idle
            + self.drained
    }
    pub(crate) fn add_scaled(&mut self, o: &StallBreakdown, k: u64) {
        self.issued += o.issued * k;
        self.scoreboard += o.scoreboard * k;
        self.memory += o.memory * k;
        self.pipeline += o.pipeline * k;
        self.mem_throttle += o.mem_throttle * k;
        self.barrier += o.barrier * k;
        self.idle += o.idle * k;
        self.drained += o.drained * k;
    }
    /// Fractions of all slots, in field order.
    pub fn fractions(&self) -> [(&'static str, f64); 8] {
        let t = self.total().max(1) as f64;
        [
            ("issued", self.issued as f64 / t),
            ("scoreboard", self.scoreboard as f64 / t),
            ("memory", self.memory as f64 / t),
            ("pipeline", self.pipeline as f64 / t),
            ("mem_throttle", self.mem_throttle as f64 / t),
            ("barrier", self.barrier as f64 / t),
            ("idle", self.idle as f64 / t),
            ("drained", self.drained as f64 / t),
        ]
    }
}

/// One timeline sample for one SM, covering `interval` cycles ending at `cycle`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TimelineSample {
    pub cycle: u64,
    pub sm: u32,
    /// Average resident warps over the interval.
    pub active_warps: f64,
    /// Warp instructions issued in the interval.
    pub issued: u64,
    pub stalls: StallBreakdown,
    /// Busy unit-cycles of the SM's pipelines in the interval: alu, sfu,
    /// ldst (see [`SmActivity`]).
    #[serde(default)]
    pub pipe_busy: [u64; 3],
    /// Cycles the shared-memory banks were occupied in the interval.
    #[serde(default)]
    pub smem_busy: u64,
    /// Global memory sector requests the SM sent in the interval.
    #[serde(default)]
    pub mem_requests: u64,
    /// Average SGs that waited at a WG barrier over the interval (for
    /// arrivals, a fence or the release latency).
    #[serde(default)]
    pub barrier_warps: f64,
}

/// Cumulative activity of one SM, for utilization views (the GUI's
/// architecture heat map). Busy times are unit-cycles: a unit holding an
/// instruction for 4 cycles adds 4.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SmActivity {
    /// Busy cycles of every pipeline unit, by kind. The units are those of
    /// the simulated configuration: under mimd every SIMD lane of a
    /// pipeline is a scalar unit.
    pub alu_busy: Vec<u64>,
    pub sfu_busy: Vec<u64>,
    pub ldst_busy: Vec<u64>,
    /// Busy cycles of every matrix unit.
    pub matrix_busy: Vec<u64>,
    /// Busy cycles of every custom unit, per configured unit (empty
    /// without custom units).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub custom_busy: Vec<Vec<u64>>,
    /// Cycles the shared-memory banks were occupied (one per
    /// conflict-serialized round of bank accesses).
    pub smem_busy: u64,
    /// Global memory sector requests sent to the L1 (loads) or the L2
    /// (stores and atomics).
    pub mem_requests: u64,
    /// The SM's L1 data cache: demand accesses, misses and MSHR occupancy.
    pub l1_accesses: u64,
    pub l1_misses: u64,
    pub l1_mshr_busy: u64,
    /// The part of `mem_requests` sent on to the L2: stores, atomics,
    /// L2-only loads and L1 load misses that allocated an MSHR (L1 hits and
    /// misses merged into an outstanding one stay in the SM).
    pub l2_requests: u64,
}

/// Cumulative memory-side counters at a timeline boundary (the shared L2
/// and DRAM have no per-SM samples).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemSample {
    pub cycle: u64,
    pub l2_accesses: u64,
    pub l2_misses: u64,
    pub dram_bus_busy: u64,
    pub dram_bytes: u64,
}

/// Instructions issued per execution unit class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UnitMix {
    pub alu: u64,
    pub sfu: u64,
    pub ldst: u64,
    pub ctrl: u64,
    /// Matrix-unit instructions (`tmac`).
    #[serde(default)]
    pub matrix: u64,
    /// Custom-unit instructions (`xop`).
    #[serde(default)]
    pub custom: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LaunchStats {
    pub kernel: String,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub cycles: u64,
    /// Warp-level instructions issued.
    pub warp_insts: u64,
    /// Thread-level instructions executed (active lanes, guard true).
    pub thread_insts: u64,
    /// Warp instructions per cycle (whole GPU).
    pub ipc: f64,
    pub ipc_per_sm: Vec<f64>,
    pub sm_active_cycles: Vec<u64>,
    pub sm_warp_insts: Vec<u64>,
    /// Average resident warps per active SM cycle / max warps per SM.
    pub achieved_occupancy: f64,
    pub theoretical_occupancy: f64,
    /// Resource that limits WGs per CU: `SGs`, `WGs`, `registers` or
    /// `local memory`.
    pub occupancy_limiter: String,
    pub blocks_per_sm: u32,
    pub warps_per_block: u32,
    pub regs_per_thread: u32,
    /// Average active lanes per issued warp instruction / warp size.
    pub simd_efficiency: f64,
    pub branches: u64,
    pub divergent_branches: u64,
    pub stalls: StallBreakdown,
    pub unit_mix: UnitMix,
    pub global_load_insts: u64,
    pub global_store_insts: u64,
    /// Sector transactions generated by global loads/stores (atomics are
    /// counted separately in `global_atomic_transactions`).
    pub global_load_transactions: u64,
    pub global_store_transactions: u64,
    /// Sector transactions generated by global atomics.
    pub global_atomic_transactions: u64,
    /// Bytes requested by the active lanes of global loads and stores
    /// (atomics excluded).
    pub global_requested_bytes: u64,
    /// Sector bytes moved for global loads and stores (atomics excluded).
    pub global_transferred_bytes: u64,
    /// requested / transferred bytes of global loads and stores (1.0 =
    /// perfectly coalesced). Lanes reading the same word each count their
    /// bytes as requested, so broadcast loads can exceed 1.0 (as vendor
    /// profilers' global load efficiency can exceed 100%).
    pub coalescing_efficiency: f64,
    pub shared_insts: u64,
    /// Extra serialized cycles caused by shared-memory bank conflicts.
    pub shared_bank_conflicts: u64,
    /// Rounds of bank accesses the local-memory banks served (one bank
    /// access per bank per round): per access, the cycles its conflict
    /// degree serializes it into (a vector access of `n` words per lane
    /// takes at least `n` of them).
    pub local_bank_rounds: u64,
    pub atomic_insts: u64,
    pub barriers: u64,
    pub l1: CacheStats,
    pub l2: CacheStats,
    pub dram: DramStats,
    pub l1_hit_rate: f64,
    pub l2_hit_rate: f64,
    pub timeline: Vec<TimelineSample>,
    /// Execution model of the launch: `simt`, `its` or `mimd`. Under mimd
    /// every "warp" above is one thread: `warp_insts` counts thread issue
    /// slots and `warps_per_block` threads.
    pub exec_model: String,
    /// Thread instructions (active lanes with a true guard) per cycle.
    pub thread_ipc: f64,
    /// Fraction of all issue slots that issued an instruction (for mimd, the
    /// thread-level utilization of the cores).
    pub issue_utilization: f64,
    /// Warp schedulers (simt, its) or cores (mimd) per SM.
    pub issue_units_per_sm: u32,
    /// Thread contexts per scheduler (simt, its) or core (mimd).
    pub threads_per_issue_unit: u32,
    /// Warp size of `%lane`, `%sgsize` and warp collectives.
    pub logical_warp_size: u32,
    /// Issued warp instructions by number of active lanes (index 0 ..= warp
    /// size). Under mimd every issue has exactly one lane.
    pub lane_activity: Vec<u64>,
    /// Issue-slot breakdown of every scheduler (simt, its) or core (mimd),
    /// SM-major: `num_sms * issue_units_per_sm` entries.
    pub scheduler_stalls: Vec<StallBreakdown>,
    /// its: convergence barriers that released with all their threads
    /// reconverged.
    pub reconvergences: u64,
    /// its: convergence barriers abandoned so that spinning threads cannot
    /// starve the waiting ones (forward progress).
    pub its_yields: u64,
    /// mimd: warp collectives (`sgshuffle`, `sgvote`) evaluated across threads.
    pub collectives: u64,
    /// mimd: global requests merged by `mimd.coalesce_window`.
    pub coalesce_merges: u64,
    /// Per-SM activity counters (pipelines, shared memory, L1).
    pub sm_activity: Vec<SmActivity>,
    /// Cumulative L2 and DRAM counters at every timeline boundary (with a
    /// timeline only), the last at the end of the launch.
    pub mem_timeline: Vec<MemSample>,
    /// Per-slice L2 activity when the L2 is sliced (`l2_slices > 1`; `l2`
    /// above sums the slices). Empty for one L2.
    pub l2_slices: Vec<super::noc::L2SliceStats>,
    /// Crossbar counters between the L1s and the L2 slices (zero when the
    /// crossbar is ideal and the L2 has one slice).
    pub xbar: XbarStats,
    /// Dirty L2 lines written back to DRAM when the launch ended (they are
    /// included in `dram` and `l2.writebacks`).
    pub l2_flush_lines: u64,
    /// Cycles from the end of the launch (`cycles`) until the last of those
    /// lines, and every write still queued at the DRAM, has been written.
    /// Not included in `cycles`.
    pub l2_flush_cycles: u64,
    /// Per-instruction profile, one entry per instruction of the kernel in
    /// program order.
    pub pc_profile: Vec<PcProfile>,
    /// Arithmetic operations by precision.
    pub flops: FlopCounts,
    /// Bytes moved at each memory level.
    pub mem_bytes: MemBytes,
    /// Achieved compute and DRAM bandwidth against the configured peaks.
    pub roofline: Roofline,
    /// Global memory model of the launch (`coherent` or `relaxed`).
    pub memory_model: String,
    /// relaxed: loaded elements whose value differed from global memory
    /// (an L1 copy older than a store another CU made visible).
    pub stale_loads: u64,
    /// Energy and power estimate of the launch (first-order model).
    pub energy: crate::energy::EnergyReport,
    /// Completed WG collectives (`wgreduce`, `wgscan`, `wgbcast`), one per
    /// WG and collective.
    pub wg_collectives: u64,
    /// Completed grid barriers (`grid.sync`) of a cooperative launch.
    pub grid_syncs: u64,
    /// Work-group barrier timing: instances, arrival skew, release latency,
    /// fence drain and the cycles SGs waited.
    pub barrier: BarrierStats,
    /// Every configured custom unit (`xop`): SG instructions and busy
    /// cycles summed over the CUs (empty without custom units).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub custom_units: Vec<CustomUnitStats>,
    /// Host-side figures of the Python custom units, by unit name: call
    /// times, CRC32 of their outputs, check counts and warnings. Host
    /// dependent (excluded from determinism comparisons) and cumulative
    /// since the device was created.
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub python_components: std::collections::BTreeMap<String, serde_json::Value>,
}

/// A custom unit's activity in a launch.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CustomUnitStats {
    pub name: String,
    #[serde(rename = "impl")]
    pub impl_: String,
    /// Units per CU.
    pub units: u32,
    /// SG instructions executed.
    pub insts: u64,
    /// Busy unit-cycles over every CU.
    pub busy_cycles: u64,
}

/// Work-group barrier timing of a launch (see `barrier.release_latency`).
///
/// An instance of a barrier completes at the last arrival of the SGs it
/// waits for; its waiting SGs resume at `max(completion, drain) + 1 +
/// release_latency`, where `drain` (only for a barrier with a memory fence,
/// `barrier.wait.wg`, `.dev` or `.sys`) is the completion of the arriving SGs'
/// global memory operations. The WG collectives and the grid barrier are
/// counted in the SG wait, the release latency and the slot attribution too
/// (see `sync_releases`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BarrierStats {
    /// Barrier instances completed (equal to `LaunchStats::barriers`).
    pub executed: u64,
    /// SG arrivals at `barrier.wait` (the SG waits) and at `barrier.arrive` (it
    /// runs on). Under mimd every thread is an SG.
    pub sync_arrivals: u64,
    pub arrive_arrivals: u64,
    /// Cycles from the first to the last arrival of an instance (the
    /// arrival skew, a measure of load imbalance): summed over the
    /// instances, their mean and their maximum.
    pub wait_total: u64,
    pub wait_mean: f64,
    pub wait_max: u64,
    /// Release latency added: `barrier.release_latency` once per barrier
    /// instance, WG collective and WG release at the grid barrier
    /// (`release_latency * (executed + sync_releases)`).
    pub release_latency_cycles: u64,
    /// Releases of the other synchronization points: WG collectives and WGs
    /// leaving the grid barrier (`wg_collectives` + WGs x `grid_syncs`).
    pub sync_releases: u64,
    /// Instances that carried a global memory fence, and the cycles they
    /// waited after the last arrival for its memory operations to complete.
    pub fenced: u64,
    pub fence_drain_cycles: u64,
    /// SG-cycles spent waiting at barriers, WG collectives and the grid
    /// barrier: for every waiting SG, the cycles from the one after its
    /// arrival to the one before it resumes.
    pub sg_wait_cycles: u64,
    /// `sg_wait_cycles` by the SG's index in its WG (thread index under
    /// mimd), summed over WGs: early SGs wait longest.
    pub wait_by_sg: Vec<u64>,
    /// Issue slots charged to `barrier` by the index in its WG of the SG
    /// they were attributed to (the first barrier-waiting SG in the
    /// scheduler's order); sums to `stalls.barrier`.
    pub slots_by_sg: Vec<u64>,
    /// The same per barrier id, for the ids that completed an instance.
    pub by_id: Vec<BarrierIdStats>,
}

/// Instances and arrival skew of one barrier id (see [`BarrierStats`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BarrierIdStats {
    pub id: u8,
    pub executed: u64,
    pub wait_total: u64,
    pub wait_max: u64,
}

/// An SG that waits at a WG barrier, from `LaunchRun::barrier_waits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BarrierWait {
    /// Its CU, SG slot on the CU, WG slot on the CU and index in its WG.
    pub cu: u32,
    pub sg_slot: u32,
    pub wg_slot: u32,
    pub sg_in_wg: u32,
    /// Barrier id (0 to 15; 16 for a WG collective, 17 for the grid
    /// barrier) and the PC of the instruction.
    pub id: u8,
    pub pc: u32,
    /// Cycle it arrived.
    pub since: u64,
    /// `None` while the barrier waits for arrivals; once it completed, the
    /// cycle the SG resumes (after the fence drain and release latency).
    pub release_at: Option<u64>,
    /// SGs that arrived so far and SGs the barrier waits for (both 0 once
    /// it completed; for the grid barrier, the SGs of the WG).
    pub arrived: u32,
    pub need: u32,
}

impl LaunchStats {
    /// Pretty JSON, with `schema_version` ([`crate::stats::SCHEMA_VERSION`])
    /// first.
    pub fn to_json(&self) -> String {
        crate::stats::versioned_json(self)
    }

    /// Short human-readable report.
    pub fn summary(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("kernel {}  grid {:?} WG {:?}\n", self.kernel, self.grid, self.block));
        s.push_str(&format!(
            "cycles {}  SG-insts {}  IPC {:.3}  SIMD eff {:.1}%\n",
            self.cycles,
            self.warp_insts,
            self.ipc,
            self.simd_efficiency * 100.0
        ));
        match self.exec_model.as_str() {
            "its" => s.push_str(&format!(
                "model its  thread-IPC {:.2}  divergent branches {}  reconvergences {}  yields {}\n",
                self.thread_ipc, self.divergent_branches, self.reconvergences, self.its_yields
            )),
            "mimd" => s.push_str(&format!(
                "model mimd  {} cores x {} threads per CU  thread-IPC {:.2}  core utilization {:.1}%  collectives {}  merged requests {}\n",
                self.issue_units_per_sm,
                self.threads_per_issue_unit,
                self.thread_ipc,
                self.issue_utilization * 100.0,
                self.collectives,
                self.coalesce_merges
            )),
            _ => {}
        }
        s.push_str(&format!(
            "occupancy achieved {:.1}% / theoretical {:.1}% (limited by {}, {} WGs/CU)\n",
            self.achieved_occupancy * 100.0,
            self.theoretical_occupancy * 100.0,
            self.occupancy_limiter,
            self.blocks_per_sm
        ));
        s.push_str(&format!(
            "global ld/st {}/{}  transactions {}/{}  coalescing {:.1}%  local bank conflicts {}\n",
            self.global_load_insts,
            self.global_store_insts,
            self.global_load_transactions,
            self.global_store_transactions,
            self.coalescing_efficiency * 100.0,
            self.shared_bank_conflicts
        ));
        s.push_str(&format!(
            "L1 hit {:.1}%  L2 hit {:.1}%  DRAM reads {} writes {}\n",
            self.l1_hit_rate * 100.0,
            self.l2_hit_rate * 100.0,
            self.dram.reads,
            self.dram.writes
        ));
        if !self.l2_slices.is_empty() {
            let acc: Vec<u64> = self.l2_slices.iter().map(|x| x.accesses).collect();
            let (lo, hi) = (acc.iter().min().copied().unwrap_or(0), acc.iter().max().copied().unwrap_or(0));
            let stall: u64 = self.l2_slices.iter().map(|x| x.port_stall_cycles).sum();
            s.push_str(&format!(
                "L2 slices {}  accesses per slice {lo}..{hi}  port stalls {stall}  crossbar contention {}\n",
                self.l2_slices.len(),
                self.xbar.contention_cycles
            ));
        }
        if self.l2_flush_lines > 0 {
            s.push_str(&format!(
                "L2 write-back at end: {} lines in {} cycles (not in the cycle count)\n",
                self.l2_flush_lines, self.l2_flush_cycles
            ));
        }
        let b = &self.barrier;
        if b.executed > 0 {
            s.push_str(&format!(
                "barriers {}  arrival skew mean {:.1} max {}  SG wait {} cycles  release latency {}  fence drain {}\n",
                b.executed, b.wait_mean, b.wait_max, b.sg_wait_cycles, b.release_latency_cycles, b.fence_drain_cycles
            ));
        }
        s.push_str("issue slots:");
        for (n, f) in self.stalls.fractions() {
            s.push_str(&format!(" {n} {:.1}%", f * 100.0));
        }
        s.push('\n');
        s
    }
}
