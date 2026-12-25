//! GPU configuration and presets.

use crate::mem::{CacheConfig, DramConfig, Prefetcher, Replacement, WriteMiss, XbarConfig};
use crate::types::{SimError, SimResult};
use serde::{Deserialize, Serialize};

/// Warp scheduling policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedPolicy {
    /// Loose round-robin over ready warps.
    Lrr,
    /// Greedy-then-oldest: keep issuing from the same warp until it stalls,
    /// then switch to the oldest ready warp.
    Gto,
    /// Two-level: only a small active set competes for issue; warps that
    /// stall on memory are demoted to a pending pool.
    TwoLevel,
}

/// How the threads of a kernel are scheduled for issue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecModel {
    /// Lockstep warps: one PC per warp, divergence handled by a SIMT
    /// reconvergence stack (the classic SIMT scheme).
    #[default]
    Simt,
    /// Independent thread scheduling: per-thread PCs and
    /// convergence barriers at the reconvergence points; the scheduler picks
    /// one PC group of a warp per issue.
    Its,
    /// Every thread is an independent scalar context on an array of simple
    /// in-order cores per SM (see [`MimdConfig`]). No warps issue together.
    Mimd,
}

impl ExecModel {
    pub fn name(self) -> &'static str {
        match self {
            ExecModel::Simt => "simt",
            ExecModel::Its => "its",
            ExecModel::Mimd => "mimd",
        }
    }
}

/// Independent thread scheduling parameters (`exec_model = "its"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ItsConfig {
    /// Forward-progress guarantee: when the running threads of a warp take
    /// this many backward branches of a loop that reads memory, with their
    /// registers unchanged from one iteration to the next (a spin), while
    /// other threads of the warp wait at a convergence barrier and no thread
    /// arrives at one in between, the waiting threads are released to run on
    /// their own (a yield). This is what lets an intra-warp spin lock
    /// complete: the lock holder waits for at most this many iterations of
    /// the spinning lanes. A spin whose registers change (one that counts
    /// its attempts) yields after 32 times as many back edges. Loops that
    /// only compute in registers never yield, and a loop whose lanes leave
    /// at different iterations keeps reconverging at its exit.
    pub yield_backedges: u32,
}

impl Default for ItsConfig {
    fn default() -> Self {
        ItsConfig { yield_backedges: 2 }
    }
}

/// Thread selection of a MIMD core among its hardware thread contexts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MimdThreadPolicy {
    /// Fine-grained multithreading: round robin over the ready threads,
    /// starting after the thread that issued last.
    #[default]
    Rr,
    /// Switch on stall: keep issuing from the same thread until it stalls,
    /// then switch to the oldest ready thread.
    Gto,
}

/// MIMD parameters (`exec_model = "mimd"`). Each SM becomes an array of
/// `cores_per_sm` scalar in-order cores, each with `threads_per_core`
/// hardware thread contexts and its own `issue_width` issue slots. The cores
/// share the SM's pipelines (every SIMD lane becomes a scalar unit), L1,
/// shared memory and barrier unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MimdConfig {
    /// Scalar cores per SM (0 = one per ALU lane: `alu.units * alu.lanes`).
    pub cores_per_sm: u32,
    /// Thread contexts per core (0 = the SIMT thread capacity of the SM
    /// spread over the cores: `max_warps_per_sm * warp_size / cores`).
    pub threads_per_core: u32,
    pub thread_policy: MimdThreadPolicy,
    /// Memory requests are per thread, so nothing is coalesced across
    /// threads by default (0). With N > 0, a global load or store to a sector
    /// that another core of the SM requested (same kind) within the last N
    /// cycles is merged into that request: no new transaction.
    pub coalesce_window: u32,
}

impl Default for MimdConfig {
    fn default() -> Self {
        MimdConfig { cores_per_sm: 0, threads_per_core: 0, thread_policy: MimdThreadPolicy::Rr, coalesce_window: 0 }
    }
}

/// Timing of work-group (WG) barriers (`barrier.*`). An instance of a
/// barrier completes when its last SG arrives at cycle `t`; the SGs waiting
/// at it resume at `max(t, drain) + 1 + release_latency`, where `drain` is
/// the completion of the arriving SGs' global memory operations when the
/// barrier carries a fence (`bar.sync.wg`, `.dev`, `.sys`; the cycle a
/// `membar` after them could issue) and `t` otherwise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BarrierConfig {
    /// Cycles from the completion of a barrier (last arrival, and the fence
    /// when it carries one) until its waiting SGs can issue again: the
    /// barrier unit's release signal (default 0, the SGs resume the cycle
    /// after the last arrival). Added once per barrier instance.
    pub release_latency: u32,
}

/// Where global atomics serialize at the L2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AtomicUnit {
    /// One atomic unit per 32-byte sector: atomics to any address of a
    /// sector, from all warps and SMs, are processed one after another.
    /// Within one warp instruction, distinct addresses of the sector share
    /// a pass and lanes on the same address take one pass each.
    Sector,
    /// One serialization point per 4-byte address: only atomics to the same
    /// address wait for each other (an upper bound on atomic throughput).
    Address,
}

/// A SIMD execution pipeline (one per scheduler partition, `units` total).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PipeConfig {
    /// Pipelines of this kind per SM (partitioned among schedulers).
    pub units: u32,
    /// SIMD lanes per pipeline: a warp occupies it for `warp_size / lanes` cycles.
    pub lanes: u32,
    /// Result latency in cycles.
    pub latency: u32,
}

impl Default for PipeConfig {
    fn default() -> Self {
        PipeConfig { units: 4, lanes: 16, latency: 4 }
    }
}

/// The matrix unit of a CU (one per scheduler partition by default): it
/// executes `tmac`, an SG-wide tile multiply-accumulate. A tile of M x N x K
/// multiply-accumulates occupies a unit for `ceil(M*N*K / rate)` cycles,
/// where the rate is `macs_per_cycle` for f16/bf16 inputs and
/// `int8_macs_per_cycle` for 8-bit inputs; the result D is ready `latency`
/// cycles after that.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MatrixConfig {
    /// Matrix units per CU, partitioned among the schedulers like the other
    /// pipelines (0 = none: kernels that use `tmac` are rejected).
    pub units: u32,
    /// f16 / bf16 multiply-accumulates per cycle per unit.
    pub macs_per_cycle: u32,
    /// 8-bit integer multiply-accumulates per cycle per unit.
    pub int8_macs_per_cycle: u32,
    /// Cycles from the end of the unit's occupancy to the result.
    pub latency: u32,
}

impl Default for MatrixConfig {
    fn default() -> Self {
        MatrixConfig { units: 2, macs_per_cycle: 128, int8_macs_per_cycle: 256, latency: 8 }
    }
}

/// When global stores become visible to other CUs, and whether loads can
/// return stale L1 data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryModel {
    /// Every global access takes effect in memory when it issues: all CUs
    /// see one memory and the L1s never hold stale data.
    #[default]
    Coherent,
    /// A store becomes visible to other CUs when it reaches the L2 (when
    /// the L2 has accepted it); its own CU sees it at once. A load that
    /// hits in the L1 returns the data the L1 filled the line with, which
    /// can be stale. `membar` (or `ld.acquire`) invalidates the CU's L1,
    /// `st.release` and `membar` wait for the SG's earlier accesses, and
    /// `ld.global.cg` reads at the L2.
    Relaxed,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuConfig {
    pub name: String,
    pub num_sms: u32,
    /// Threads per warp (1..=64).
    pub warp_size: u32,
    pub max_warps_per_sm: u32,
    pub max_blocks_per_sm: u32,
    /// 32-bit registers per SM.
    pub regs_per_sm: u32,
    /// Registers are allocated per thread in multiples of this.
    pub reg_alloc_granularity: u32,
    pub max_regs_per_thread: u32,
    /// Shared memory per SM in bytes.
    pub shared_mem_per_sm: u32,
    pub schedulers_per_sm: u32,
    /// Instructions each scheduler may issue per cycle (from different warps).
    pub issue_width: u32,
    pub scheduler: SchedPolicy,
    /// Active-set size per scheduler for the two-level policy.
    pub two_level_active: u32,
    pub alu: PipeConfig,
    pub sfu: PipeConfig,
    pub ldst: PipeConfig,
    /// Latency of integer div/rem (executed on the SFU, as a microcoded sequence).
    pub int_div_latency: u32,
    /// Latency of warp shuffles / votes.
    pub shfl_latency: u32,
    /// Shared-memory access latency (no conflicts).
    pub shared_latency: u32,
    pub shared_banks: u32,
    pub shared_bank_bytes: u32,
    /// Global-memory sector size used for coalescing.
    pub sector_bytes: u32,
    /// Cycles of one atomic pass at its serialization point (default 4).
    /// Lanes of a warp on the same address take one pass each; with
    /// `atomic_unit = sector`, warps on the same sector also take turns. A
    /// global atomic therefore costs `L2 latency + passes x this`, and one
    /// contended address sustains one atomic per this many cycles. (Published
    /// GPU generations range from one same-address atomic per clock to about
    /// one per nine; the default sits between them.) Shared-memory atomics serialize in
    /// the bank array at the same rate.
    pub atomic_serialize_cycles: u32,
    /// Granularity of the L2 atomic serialization points (default `sector`).
    pub atomic_unit: AtomicUnit,
    /// Cycles from block dispatch until its warps may issue.
    pub block_launch_latency: u32,
    /// Thread blocks (CTAs) the block scheduler may dispatch to *each SM*
    /// per cycle, as a block retires or at launch (default 1). A grid of `B`
    /// blocks on `S` SMs therefore needs at least `ceil(B / S)` cycles to
    /// dispatch. 0 means unlimited: every free block slot is filled at once.
    pub cta_dispatch_per_cycle: u32,
    /// Kernel launch overhead in cycles (default 200): the first block is
    /// dispatched this many cycles after the launch, modelling the front end
    /// that sets up the grid. It is part of `LaunchStats::cycles`; the issue
    /// slots of those cycles are counted as `idle`. An empty kernel of `B`
    /// blocks on `S` SMs takes at least `kernel_launch_latency + ceil(B / S)`
    /// cycles.
    pub kernel_launch_latency: u32,
    pub l1: CacheConfig,
    pub l2: CacheConfig,
    /// Device DRAM. Its timings count cycles of `dram.clock_ghz` and are
    /// converted to GPU cycles with `clock_ghz`. A configuration written
    /// before the DRAM had a clock counts them in cycles of the 1.4 GHz clock
    /// the GPU presets were derived for.
    #[serde(deserialize_with = "gpu_dram")]
    pub dram: DramConfig,
    /// GPU core clock in GHz (default 1.4): the one GPU clock. It converts
    /// cycles to seconds (energy and power, the roofline's GOP/s and GB/s)
    /// and the DRAM timings (given at `dram.clock_ghz`) to GPU cycles: at a
    /// higher clock a DRAM access costs more GPU cycles and the same time.
    pub clock_ghz: f64,
    /// Keep the contents of the caches (and the DRAM open rows) from one
    /// launch to the next on the same `Gpu`, as on real hardware when
    /// kernels run back to back (default false: every launch starts with
    /// cold caches, so a launch's result does not depend on earlier ones).
    /// Queues, MSHRs and statistics always start empty.
    pub warm_caches: bool,
    /// Sample the timeline every N cycles (0 disables it).
    pub timeline_interval: u64,
    /// Abort after this many cycles (0 = unlimited).
    pub max_cycles: u64,
    /// Host threads used to simulate the SMs of one launch (0 = automatic:
    /// 2-4 threads for GPUs with 16 or more SMs, else sequential; 1 =
    /// sequential). Results are identical for every value.
    pub host_threads: u32,
    /// Execution model: `simt` (default), `its` or `mimd`.
    pub exec_model: ExecModel,
    pub its: ItsConfig,
    pub mimd: MimdConfig,
    /// The matrix unit (`tmac`).
    pub matrix: MatrixConfig,
    /// Global memory model: `coherent` (default) or `relaxed`.
    pub memory_model: MemoryModel,
    /// Energy and power model (`energy.*`).
    pub energy: crate::energy::EnergyConfig,
    /// Address-interleaved L2 slices (default 1: one L2). `l2.size_kb`,
    /// `l2.ports` and `l2.mshrs` are totals, divided evenly among the
    /// slices; every slice has its own ports, MSHRs and sets. Slice `s`
    /// holds the addresses with `(addr / xbar.interleave_bytes) mod
    /// l2_slices = s`.
    pub l2_slices: u32,
    /// Crossbar between the CUs' L1s and the L2 slices (default ideal: no
    /// latency, unlimited bandwidth, so it has no timing effect).
    pub xbar: XbarConfig,
    /// Link between the host and the device, used by timed buffer copies
    /// (`gpu::stream`).
    pub host_link: HostLinkConfig,
    /// Timing of WG barriers (`barrier.release_latency`).
    pub barrier: BarrierConfig,
}

/// The host-device link of timed copies (see `gpu::stream`): a copy of `b`
/// bytes occupies its direction of the link for `ceil(b / bytes_per_cycle)`
/// cycles and completes `latency` cycles after its last byte was sent.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HostLinkConfig {
    /// Fixed cost of every copy in cycles (setup and the flight time).
    pub latency: u32,
    /// Bytes per cycle in each direction.
    pub bytes_per_cycle: f64,
    /// Uploads and downloads use separate directions of the link and can
    /// overlap (true), or share one (false).
    pub full_duplex: bool,
}

impl Default for HostLinkConfig {
    fn default() -> Self {
        // About 16 GB/s and 1 us at 1.4 GHz.
        HostLinkConfig { latency: 1400, bytes_per_cycle: 11.4, full_duplex: true }
    }
}

impl Default for GpuConfig {
    fn default() -> Self {
        preset("edu-small").unwrap()
    }
}

/// Caches are sectored: tags/allocation track 32-byte sectors (modelled as
/// 32-byte lines), so only touched sectors move between levels.
fn l1(kb: u32, lat: u32, mshrs: u32) -> CacheConfig {
    CacheConfig {
        name: "l1d".into(),
        size_kb: kb,
        assoc: 4,
        line_bytes: 32,
        hit_latency: lat,
        mshrs: mshrs * 4,
        ports: 4,
        replacement: Replacement::Lru,
        prefetcher: Prefetcher::None,
        // GPU L1s are write-through / no-write-allocate.
        write_miss: WriteMiss::NoAllocate,
        prefetch_throttle: true,
        ..CacheConfig::default()
    }
}

fn l2(kb: u32, lat: u32, mshrs: u32, ports: u32) -> CacheConfig {
    CacheConfig {
        name: "l2".into(),
        size_kb: kb,
        assoc: 16,
        line_bytes: 32,
        hit_latency: lat,
        mshrs: mshrs * 4,
        ports: ports * 4,
        replacement: Replacement::Lru,
        prefetcher: Prefetcher::None,
        // Byte-masked write-back L2: stores allocate without fetching.
        write_miss: WriteMiss::Validate,
        prefetch_throttle: true,
        ..CacheConfig::default()
    }
}

/// Clock of the GPU presets, and of the DRAM timings of a GPU
/// configuration that does not give `dram.clock_ghz`.
pub const GPU_CLOCK_GHZ: f64 = 1.4;

/// The GPU's DRAM: as [`DramConfig`], with a missing `clock_ghz` taken as
/// [`GPU_CLOCK_GHZ`] (the cycles the GPU DRAM values were written in), not
/// the 3 GHz of the CPU default.
fn gpu_dram<'de, D: serde::Deserializer<'de>>(d: D) -> Result<DramConfig, D::Error> {
    let mut v = serde_json::Value::deserialize(d)?;
    if let Some(o) = v.as_object_mut() {
        o.entry("clock_ghz").or_insert(serde_json::json!(GPU_CLOCK_GHZ));
    }
    serde_json::from_value(v).map_err(serde::de::Error::custom)
}

/// GDDR-like DRAM timing in GPU core cycles (1.4 GHz). `bytes_per_cycle`
/// is per channel.
fn gddr(channels: u32, bytes_per_cycle: f64, banks: u32, overhead: u32) -> DramConfig {
    DramConfig {
        clock_ghz: GPU_CLOCK_GHZ,
        t_cas: 40,
        t_rcd: 40,
        t_rp: 40,
        t_ras: 60,
        t_rrd: 8,
        t_faw: 40,
        t_ccd: 4,
        t_wtr: 8,
        t_rtw: 8,
        // Write latency about 11 ns, tWR about 17 ns, read to precharge
        // about 8.5 ns.
        t_cwl: 16,
        t_wr: 24,
        t_rtp: 12,
        // GDDR5/6-class refresh: tREFI 3.9 us, tRFC 160 ns.
        t_refi: 5460,
        t_rfc: 224,
        banks,
        row_bytes: 2048,
        bytes_per_cycle,
        channels,
        interleave_bytes: 256,
        overhead,
        write_queue: 64,
        page_timeout: 224,
        ..DramConfig::default()
    }
}

/// Names of the built-in presets.
/// Largest register file of a CU (32-bit registers).
pub const MAX_REGS_PER_CU: u32 = 1 << 20;
/// Largest local memory of a CU (bytes).
pub const MAX_LOCAL_MEM_PER_CU: u32 = 16 << 20;

pub const PRESETS: [&str; 4] = ["edu-tiny", "edu-small", "research-medium", "research-large"];

/// Built-in configurations. They are *like* contemporary GPUs, not models
/// of any specific product.
pub fn preset(name: &str) -> Option<GpuConfig> {
    let base = GpuConfig {
        name: name.to_string(),
        num_sms: 4,
        warp_size: 32,
        max_warps_per_sm: 32,
        max_blocks_per_sm: 8,
        regs_per_sm: 32768,
        reg_alloc_granularity: 8,
        max_regs_per_thread: 255,
        shared_mem_per_sm: 48 * 1024,
        schedulers_per_sm: 2,
        issue_width: 1,
        scheduler: SchedPolicy::Gto,
        two_level_active: 8,
        alu: PipeConfig { units: 2, lanes: 16, latency: 4 },
        sfu: PipeConfig { units: 2, lanes: 4, latency: 16 },
        ldst: PipeConfig { units: 2, lanes: 16, latency: 1 },
        int_div_latency: 40,
        shfl_latency: 6,
        shared_latency: 24,
        shared_banks: 32,
        shared_bank_bytes: 4,
        sector_bytes: 32,
        atomic_serialize_cycles: 4,
        atomic_unit: AtomicUnit::Sector,
        block_launch_latency: 10,
        cta_dispatch_per_cycle: 1,
        kernel_launch_latency: 200,
        l1: l1(32, 28, 32),
        l2: l2(512, 120, 256, 4),
        // 4 channels x 16 B/cycle = 64 B/cycle peak.
        dram: gddr(4, 16.0, 16, 80),
        clock_ghz: GPU_CLOCK_GHZ,
        warm_caches: false,
        timeline_interval: 0,
        max_cycles: 0,
        host_threads: 0,
        exec_model: ExecModel::Simt,
        its: ItsConfig::default(),
        mimd: MimdConfig::default(),
        l2_slices: 1,
        xbar: XbarConfig::default(),
        host_link: HostLinkConfig::default(),
        matrix: MatrixConfig::default(),
        memory_model: MemoryModel::Coherent,
        energy: crate::energy::EnergyConfig::default(),
        barrier: BarrierConfig::default(),
    };
    Some(match name {
        "edu-tiny" => GpuConfig {
            num_sms: 1,
            warp_size: 8,
            max_warps_per_sm: 32,
            max_blocks_per_sm: 4,
            regs_per_sm: 8192,
            shared_mem_per_sm: 16 * 1024,
            schedulers_per_sm: 1,
            scheduler: SchedPolicy::Lrr,
            alu: PipeConfig { units: 1, lanes: 8, latency: 4 },
            sfu: PipeConfig { units: 1, lanes: 2, latency: 16 },
            ldst: PipeConfig { units: 1, lanes: 8, latency: 1 },
            matrix: MatrixConfig { units: 1, macs_per_cycle: 64, int8_macs_per_cycle: 128, latency: 8 },
            shared_banks: 8,
            l1: l1(8, 20, 8),
            l2: l2(64, 80, 16, 1),
            dram: gddr(1, 16.0, 16, 80),
            ..base
        },
        "edu-small" => base,
        "research-medium" => GpuConfig {
            num_sms: 16,
            max_warps_per_sm: 64,
            max_blocks_per_sm: 32,
            regs_per_sm: 65536,
            shared_mem_per_sm: 96 * 1024,
            schedulers_per_sm: 4,
            alu: PipeConfig { units: 4, lanes: 16, latency: 4 },
            sfu: PipeConfig { units: 4, lanes: 4, latency: 16 },
            ldst: PipeConfig { units: 4, lanes: 8, latency: 1 },
            matrix: MatrixConfig { units: 4, macs_per_cycle: 256, int8_macs_per_cycle: 512, latency: 8 },
            l1: l1(128, 28, 64),
            l2: l2(4096, 160, 1024, 16),
            // 8 channels x 36 B/cycle ~ 290 B/cycle (~400 GB/s at 1.4 GHz).
            dram: gddr(8, 36.0, 16, 120),
            ..base
        },
        "research-large" => GpuConfig {
            num_sms: 80,
            max_warps_per_sm: 64,
            max_blocks_per_sm: 32,
            regs_per_sm: 65536,
            shared_mem_per_sm: 164 * 1024,
            schedulers_per_sm: 4,
            alu: PipeConfig { units: 4, lanes: 16, latency: 4 },
            sfu: PipeConfig { units: 4, lanes: 4, latency: 16 },
            ldst: PipeConfig { units: 4, lanes: 8, latency: 1 },
            matrix: MatrixConfig { units: 4, macs_per_cycle: 256, int8_macs_per_cycle: 512, latency: 8 },
            l1: l1(192, 30, 128),
            l2: l2(40 * 1024, 200, 4096, 64),
            // 32 channels x 34 B/cycle ~ 1.1 KB/cycle (~1.5 TB/s at 1.4 GHz).
            dram: gddr(32, 34.0, 32, 150),
            ..base
        },
        _ => return None,
    })
}

impl GpuConfig {
    pub fn validate(&self) -> SimResult<()> {
        let e = |m: &str| Err(SimError::Config(format!("gpu: {m}")));
        if self.warp_size == 0 || self.warp_size > 64 {
            return e("warp_size must be in 1..=64");
        }
        if self.num_sms == 0 || self.schedulers_per_sm == 0 || self.issue_width == 0 {
            return e("num_sms, schedulers_per_sm and issue_width must be > 0");
        }
        if self.max_warps_per_sm == 0 || self.max_blocks_per_sm == 0 {
            return e("max_warps_per_sm and max_blocks_per_sm must be > 0");
        }
        // Upper bounds keep the per-SM state (allocated up front) and the
        // derived MIMD shape within reason and free of overflow.
        if self.num_sms > 4096 || self.schedulers_per_sm > 4096 || self.max_warps_per_sm > 1 << 16 {
            return e("at most 4096 CUs, 4096 schedulers and 65536 SGs per CU");
        }
        for (n, p) in [("alu", &self.alu), ("sfu", &self.sfu), ("ldst", &self.ldst)] {
            if p.units == 0 || p.lanes == 0 || p.units > 4096 || p.lanes > 4096 {
                return Err(SimError::Config(format!("gpu: {n} needs units and lanes in 1..=4096")));
            }
        }
        if self.shared_banks == 0 || self.shared_bank_bytes == 0 || self.sector_bytes == 0 {
            return e("shared_banks, shared_bank_bytes and sector_bytes must be > 0");
        }
        if self.shared_banks > 1024 {
            return e("at most 1024 shared_banks");
        }
        if self.regs_per_sm > MAX_REGS_PER_CU {
            return e(&format!("regs_per_sm must be at most {MAX_REGS_PER_CU} (got {})", self.regs_per_sm));
        }
        if self.shared_mem_per_sm > MAX_LOCAL_MEM_PER_CU {
            return e(&format!(
                "shared_mem_per_sm (local memory per CU) must be at most {MAX_LOCAL_MEM_PER_CU} bytes (16 MiB; got {})",
                self.shared_mem_per_sm
            ));
        }
        if !self.l1.line_bytes.is_power_of_two() || self.l1.line_bytes < self.sector_bytes {
            return e("l1.line_bytes must be a power of two >= sector_bytes");
        }
        let m = &self.matrix;
        if m.units > 4096 || (m.units > 0 && (m.macs_per_cycle == 0 || m.int8_macs_per_cycle == 0)) {
            return e("matrix: at most 4096 units, and macs_per_cycle and int8_macs_per_cycle must be > 0");
        }
        let mut errs = Vec::new();
        for (k, c) in [("l1", &self.l1), ("l2", &self.l2)] {
            crate::config::check_cache(&format!("gpu: {k}"), c, &mut errs);
            if c.inclusion != crate::mem::Inclusion::NonInclusive {
                errs.push(format!("gpu: {k}.inclusion must be non_inclusive (the GPU L1s are write-through)"));
            }
        }
        // Every CU has its own L1.
        let lines = crate::config::cache_lines(&self.l1)
            .saturating_mul(self.num_sms as u64)
            .saturating_add(crate::config::cache_lines(&self.l2));
        if lines > crate::config::MAX_TOTAL_CACHE_LINES {
            errs.push(format!(
                "gpu: the L1s of {} CUs and the L2 hold {lines} lines together; at most {} (4 GiB of 64-byte lines)",
                self.num_sms,
                crate::config::MAX_TOTAL_CACHE_LINES
            ));
        }
        crate::energy::check("gpu: energy", &self.energy, &crate::energy::gpu_params(self), &mut errs);
        if !errs.is_empty() {
            return Err(SimError::Config(errs.join("; ")));
        }
        if self.exec_model == ExecModel::Its && self.its.yield_backedges == 0 {
            return e("its.yield_backedges must be > 0");
        }
        if self.l2_slices == 0 || self.l2_slices > 1024 {
            return e("l2_slices must be in 1..=1024");
        }
        if self.l2_slices > 1 {
            let s = self.l2_slices;
            if self.l2.ports < s || self.l2.mshrs < s {
                return e("l2.ports and l2.mshrs are totals over the slices: each must be at least l2_slices");
            }
            if (self.l2.size_kb as u64) * 1024 / (s as u64) < (self.l2.line_bytes.max(1) * self.l2.assoc.max(1)) as u64
            {
                return e("l2.size_kb is too small for l2_slices slices (each needs at least one set)");
            }
        }
        if self.xbar.interleave_bytes == 0
            || !self.xbar.interleave_bytes.is_power_of_two()
            || self.xbar.interleave_bytes < self.l2.line_bytes
        {
            return e("xbar.interleave_bytes must be a power of two of at least l2.line_bytes");
        }
        if self.xbar.port_bytes > u16::MAX as u32 {
            return e("xbar.port_bytes must be at most 65535");
        }
        if !(self.host_link.bytes_per_cycle > 0.0 && self.host_link.bytes_per_cycle.is_finite()) {
            return e("host_link.bytes_per_cycle must be a positive number");
        }
        if self.exec_model == ExecModel::Mimd {
            let (cores, tpc) = self.mimd_shape();
            if cores > 4096 || cores as u64 * tpc as u64 > 1 << 16 {
                return e("mimd: at most 4096 cores and 65536 thread contexts per CU");
            }
        }
        if self.barrier.release_latency > 1_000_000 {
            return e(&format!(
                "barrier.release_latency must be at most 1000000 cycles (got {})",
                self.barrier.release_latency
            ));
        }
        if !(self.clock_ghz.is_finite() && self.clock_ghz > 0.0) {
            return e(&format!("clock_ghz must be > 0 (got {})", self.clock_ghz));
        }
        let mut errs = Vec::new();
        let line = self.l1.line_bytes.max(self.l2.line_bytes).max(self.sector_bytes);
        crate::config::check_dram("dram", &self.dram, line, &mut errs);
        crate::config::check_dram_clock("dram", &self.dram, line, "clock_ghz", self.clock_ghz, &mut errs);
        if !errs.is_empty() {
            return e(&errs.join("; "));
        }
        Ok(())
    }

    /// MIMD cores per SM and thread contexts per core, with the automatic
    /// defaults resolved.
    pub fn mimd_shape(&self) -> (u32, u32) {
        let cores = match self.mimd.cores_per_sm {
            0 => self.alu.units.saturating_mul(self.alu.lanes).max(1),
            n => n,
        };
        let tpc = match self.mimd.threads_per_core {
            0 => (self.max_warps_per_sm.saturating_mul(self.warp_size) / cores).max(1),
            n => n,
        };
        (cores, tpc)
    }

    /// The configuration the SM model actually simulates. SIMT and ITS use
    /// this configuration unchanged. MIMD maps every thread onto a one-lane
    /// "warp" (its own PC, scoreboard and issue slot), every scheduler onto a
    /// core, and every SIMD lane of a pipeline onto a scalar unit, so the
    /// arithmetic throughput of the SM is unchanged.
    pub(crate) fn effective(&self) -> std::borrow::Cow<'_, GpuConfig> {
        if self.exec_model != ExecModel::Mimd {
            return std::borrow::Cow::Borrowed(self);
        }
        let (cores, tpc) = self.mimd_shape();
        let scalar = |p: PipeConfig| PipeConfig { units: p.units * p.lanes, lanes: 1, latency: p.latency };
        std::borrow::Cow::Owned(GpuConfig {
            warp_size: 1,
            schedulers_per_sm: cores,
            max_warps_per_sm: cores * tpc,
            scheduler: match self.mimd.thread_policy {
                MimdThreadPolicy::Rr => SchedPolicy::Lrr,
                MimdThreadPolicy::Gto => SchedPolicy::Gto,
            },
            alu: scalar(self.alu),
            sfu: scalar(self.sfu),
            ldst: scalar(self.ldst),
            ..self.clone()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_dram_counts_cycles_of_its_clock() {
        for p in PRESETS {
            let c = preset(p).unwrap();
            c.validate().unwrap();
            // At the preset clock the DRAM keys are GPU cycles unchanged.
            assert_eq!(c.dram.at_clock(c.clock_ghz), DramConfig { clock_ghz: 0.0, ..c.dram.clone() }, "{p}");
            assert_eq!(c.dram.at_clock(2.0 * c.clock_ghz).t_cas, 2 * c.dram.t_cas, "{p}");
        }
        // A configuration written before the DRAM had a clock: its DRAM keys
        // are cycles of 1.4 GHz, not of the CPU default's 3 GHz.
        let mut old = serde_json::to_value(preset("research-medium").unwrap()).unwrap();
        old.as_object_mut().unwrap().remove("clock_ghz");
        old["dram"].as_object_mut().unwrap().remove("clock_ghz");
        let back: GpuConfig = serde_json::from_value(old).unwrap();
        assert_eq!(back, preset("research-medium").unwrap());
        // `dram.preset` loads a technology, as for the CPU.
        let mut v = serde_json::to_value(preset("edu-small").unwrap()).unwrap();
        v["dram"]["preset"] = serde_json::json!("hbm2e");
        crate::mem::dram_presets::after_set(&mut v, "dram.preset").unwrap();
        let c: GpuConfig = serde_json::from_value(v).unwrap();
        assert_eq!((c.dram.channels, c.dram.clock_ghz, c.dram.preset.as_str()), (16, 1.6, "hbm2e"));
        // The GPU's own 80-cycle overhead keeps its time at the new clock.
        assert_eq!(c.dram.overhead, (80.0f64 * 1.6 / 1.4).round() as u32);
        c.validate().unwrap();
        let bad = GpuConfig { dram: DramConfig { bank_groups: 5, ..c.dram.clone() }, ..c.clone() };
        assert!(bad.validate().unwrap_err().to_string().contains("dram.bank_groups"));
        assert!(GpuConfig { clock_ghz: 0.0, ..c }.validate().is_err());
    }
}
