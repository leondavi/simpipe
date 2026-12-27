//! Simpipe SIMT GPU: an open, vendor-neutral GPU model for research and
//! teaching.
//!
//! * [`isa`]: the SIMT ISA (PTX-flavoured, 32-bit registers, predicates).
//! * [`asm`]: assembler, CFG analysis (automatic reconvergence points) and
//!   pretty printer.
//! * [`config`]: [`GpuConfig`] and built-in presets.
//! * [`sm`]: the cycle-level streaming-multiprocessor timing model.
//! * [`stats`]: [`LaunchStats`] and the sampled timeline.
//!
//! [`Gpu::launch`] runs a kernel to completion; [`Gpu::begin_launch`] runs
//! it in steps of a chosen number of cycles, with live statistics between
//! steps and the same final results.
//!
//! ```
//! use simpipe_core::gpu::{Gpu, preset};
//! let mut gpu = Gpu::new(preset("edu-tiny").unwrap()).unwrap();
//! let k = Gpu::assemble("
//!     .kernel fill
//!     ld.arg r0, [0]            // output pointer
//!     mov r1, %lid.x
//!     shl r2, r1, 2
//!     add r2, r2, r0
//!     st.global.u32 [r2], r1
//! ").unwrap();
//! let out = gpu.alloc(4 * 8);
//! let stats = gpu.launch(&k, [1, 1, 1], [8, 1, 1], &[out as u32]).unwrap();
//! assert_eq!(gpu.read_u32s(out, 8), (0..8).collect::<Vec<u32>>());
//! assert!(stats.cycles > 0);
//! ```

pub mod asm;
pub mod config;
pub mod f16;
pub mod init;
pub mod isa;
pub mod matrix;
pub mod noc;
pub mod opencl;
pub mod plan;
pub mod profile;
pub mod sm;
pub mod snapshot;
pub mod spirv;
pub mod stats;
pub mod stream;

#[cfg(test)]
mod barrier_tests;
#[cfg(test)]
mod compute_tests;
#[cfg(test)]
mod custom_tests;
#[cfg(test)]
mod exec_model_tests;
#[cfg(test)]
mod fuzz_tests;
#[cfg(test)]
mod opencl_tests;
#[cfg(test)]
mod slot_reuse_tests;
#[cfg(test)]
mod snapshot_tests;
#[cfg(test)]
mod stream_tests;
#[cfg(test)]
mod sync_tests;
#[cfg(test)]
mod system_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod timing_tests;

pub use asm::{assemble, assemble_all, ArgRef, Kernel, ParamKind};
pub use config::{
    preset, AtomicUnit, BarrierConfig, ExecModel, GpuConfig, HostLinkConfig, ItsConfig, MatrixConfig, MemoryModel,
    MimdConfig, MimdThreadPolicy, PipeConfig, SchedPolicy, PRESETS,
};
pub use noc::L2SliceStats;
pub use profile::{Ceiling, FlopCounts, MemBytes, PcProfile, PcStalls, Roofline};
pub use snapshot::{
    BarrierSnapshot, ConvergenceBarrier, CuL1, CuSnapshot, GpuCoresSnapshot, InstrText, PipeSnapshot, SchedSnapshot,
    SgPath, SgSnapshot, SgStall, SgState, SgWait, StateCounts, SyncKind, WgSnapshot,
};
pub use stats::{
    BarrierIdStats, BarrierStats, BarrierWait, CustomUnitStats, LaunchStats, MemSample, SmActivity, StallBreakdown,
    TimelineSample, UnitMix,
};

use crate::mem::{GuestMemory, MemSystem};
use crate::types::{SimError, SimResult};
use std::borrow::Cow;

/// Base of the device global address space (addresses are 32-bit).
pub const GLOBAL_BASE: u64 = 0x1000_0000;
/// Top of the device global address space.
pub const GLOBAL_LIMIT: u64 = 0xF000_0000;
/// Bytes of device global memory (3.5 GiB).
pub const GLOBAL_BYTES: u64 = GLOBAL_LIMIT - GLOBAL_BASE;
const ALLOC_ALIGN: u64 = 256;
/// Unmapped bytes left after every allocation, so that an access just past
/// the end of a buffer is reported as out of bounds instead of landing in
/// the next buffer.
const ALLOC_GUARD: u64 = ALLOC_ALIGN;

impl Kernel {
    /// Compile an OpenCL C kernel (via SPIR-V) into a SIMT kernel. `name`
    /// selects the kernel when the source defines several (default: first).
    pub fn from_opencl(src: &str, name: Option<&str>) -> SimResult<Kernel> {
        asm::assemble(&opencl::to_simt(src, name)?)
    }

    /// Translate a SPIR-V module (OpenCL kernel) into a SIMT kernel.
    pub fn from_spirv(bytes: &[u8], name: Option<&str>) -> SimResult<Kernel> {
        asm::assemble(&spirv::to_simt(bytes, name)?)
    }

    /// Load a kernel from a file: `.simt` (assembly), `.cl` (OpenCL C) or
    /// `.spv` (SPIR-V). Returns the kernel and its SIMT source text.
    pub fn from_file(path: &str, name: Option<&str>) -> SimResult<(Kernel, String)> {
        // A bundled kernel by name (`gpu/saxpy.simt`, `opencl/saxpy.cl`)
        // when no such file exists here.
        let found = crate::examples::resolve_gpu(path);
        let path = found.as_deref().and_then(|p| p.to_str()).unwrap_or(path);
        let lower = path.to_ascii_lowercase();
        let rd = |p: &str| {
            crate::hostpath::read_input(p, crate::hostpath::MAX_TEXT_BYTES)
                .map_err(|e| SimError::Load(format!("{p}: {e}")))
        };
        let text = if lower.ends_with(".spv") {
            spirv::to_simt(&rd(path)?, name)?
        } else {
            let src = String::from_utf8(rd(path)?).map_err(|_| SimError::Load(format!("{path}: not UTF-8 text")))?;
            if lower.ends_with(".cl") {
                opencl::to_simt(&src, name)?
            } else {
                match name {
                    Some(n) => {
                        let ks = asm::assemble_all(&src)?;
                        if !ks.iter().any(|k| k.name == n) {
                            return Err(SimError::Asm(format!(
                                "kernel `{n}` not found; available: {}",
                                ks.iter().map(|k| k.name.as_str()).collect::<Vec<_>>().join(", ")
                            )));
                        }
                        let k = ks.into_iter().find(|k| k.name == n).unwrap();
                        return Ok((k, src));
                    }
                    None => src,
                }
            }
        };
        Ok((asm::assemble(&text)?, text))
    }
}

/// A simulated GPU device: global memory plus the timing model.
pub struct Gpu {
    pub cfg: GpuConfig,
    pub mem: GuestMemory,
    alloc_top: u64,
    allocations: Vec<(u64, u64)>,
    /// Statistics of the most recent launch.
    pub last_stats: Option<LaunchStats>,
    /// Memory system of the last launch and the configuration that built
    /// it, kept with `warm_caches`.
    warm: Option<(GpuConfig, MemSystem)>,
    /// The configuration a MIMD launch simulates (see `begin_launch`).
    derived: Option<GpuConfig>,
    /// The provider of the `python:` custom units, and the instances of
    /// every custom unit (one per CU, kept across launches).
    units: crate::ext::Units,
    custom: Option<std::sync::Arc<sm::DeviceUnits>>,
}

impl Gpu {
    pub fn new(cfg: GpuConfig) -> SimResult<Self> {
        Self::with_units(cfg, crate::ext::Units::default())
    }

    /// A device whose custom units (`custom_units`) use `units` for their
    /// `python:` implementations. Built-in units are instantiated here (one
    /// per CU); a `python:` unit without a provider fails at the first launch
    /// of a kernel that uses it.
    pub fn with_units(cfg: GpuConfig, units: crate::ext::Units) -> SimResult<Self> {
        cfg.validate()?;
        let custom = sm::DeviceUnits::build(&cfg, &units)?;
        Ok(Gpu {
            cfg,
            mem: GuestMemory::new(),
            alloc_top: GLOBAL_BASE,
            allocations: Vec::new(),
            last_stats: None,
            warm: None,
            derived: None,
            units,
            custom,
        })
    }

    /// The custom-unit instances for the current configuration (rebuilt
    /// when `cfg` changed since they were built).
    pub(crate) fn custom_units(&mut self) -> SimResult<Option<std::sync::Arc<sm::DeviceUnits>>> {
        let stale = match &self.custom {
            Some(d) => !d.matches(&self.cfg),
            None => !self.cfg.custom_units.is_empty(),
        };
        if stale {
            self.custom = sm::DeviceUnits::build(&self.cfg, &self.units)?;
        }
        Ok(self.custom.clone())
    }

    /// Create a device from a preset name.
    pub fn from_preset(name: &str) -> SimResult<Self> {
        let cfg = preset(name).ok_or_else(|| {
            SimError::Config(format!("unknown GPU preset `{name}` (available: {})", PRESETS.join(", ")))
        })?;
        Self::new(cfg)
    }

    /// Assemble SIMT source into a kernel (first kernel in the source).
    pub fn assemble(src: &str) -> SimResult<Kernel> {
        asm::assemble(src)
    }

    /// Allocate `bytes` of zeroed global memory; returns the device address.
    /// Panics when the device is out of memory (see [`Gpu::try_alloc`]).
    pub fn alloc(&mut self, bytes: u64) -> u64 {
        self.try_alloc(bytes).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Allocate `bytes` of zeroed global memory; returns the device address,
    /// or an error when the device address space is exhausted. Allocations
    /// are 256-byte aligned and separated by an unmapped guard of 256 bytes.
    pub fn try_alloc(&mut self, bytes: u64) -> SimResult<u64> {
        let addr = self.alloc_top;
        let size = bytes.max(1).checked_next_multiple_of(ALLOC_ALIGN);
        let top = size.and_then(|s| addr.checked_add(s)).and_then(|t| t.checked_add(ALLOC_GUARD));
        let (Some(size), Some(top)) = (size, top.filter(|&t| t <= GLOBAL_LIMIT)) else {
            return Err(SimError::Config(format!(
                "device out of memory: cannot allocate {bytes} bytes ({} bytes free)",
                GLOBAL_LIMIT.saturating_sub(addr + ALLOC_GUARD)
            )));
        };
        self.alloc_top = top;
        self.allocations.push((addr, bytes));
        // Explicitly zero (memory may be reused after `free_all`): the pages
        // already allocated there are cleared in place; the others read as
        // zero until written, so nothing as large as the buffer is allocated.
        self.mem.zero_range(addr, size);
        Ok(addr)
    }

    /// Address space that [`Gpu::try_alloc`] of `bytes` takes on a fresh
    /// device: the size rounded up to the alignment, plus the guard (`None`
    /// when that overflows). Allocations fit while the sum of their
    /// footprints stays within [`GLOBAL_BYTES`].
    pub fn alloc_footprint(bytes: u64) -> Option<u64> {
        bytes.max(1).checked_next_multiple_of(ALLOC_ALIGN)?.checked_add(ALLOC_GUARD)
    }

    /// Release every allocation.
    pub fn free_all(&mut self) {
        self.alloc_top = GLOBAL_BASE;
        self.allocations.clear();
    }

    /// Live allocations as (address, requested bytes).
    pub fn allocations(&self) -> &[(u64, u64)] {
        &self.allocations
    }

    pub fn write(&mut self, addr: u64, data: &[u8]) {
        self.mem.write_bytes(addr, data);
    }

    pub fn read(&mut self, addr: u64, out: &mut [u8]) {
        self.mem.read_bytes(addr, out);
    }

    /// Write `v` at `addr` (little-endian), through a small buffer however
    /// long `v` is.
    pub fn write_u32s(&mut self, addr: u64, v: &[u32]) {
        let mut bytes = Vec::with_capacity(4 * v.len().min(16 << 10));
        for (i, chunk) in v.chunks(16 << 10).enumerate() {
            bytes.clear();
            bytes.extend(chunk.iter().flat_map(|x| x.to_le_bytes()));
            self.write(addr + 4 * (i as u64) * (16 << 10), &bytes);
        }
    }

    pub fn write_i32s(&mut self, addr: u64, v: &[i32]) {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.write(addr, &bytes);
    }

    pub fn write_f32s(&mut self, addr: u64, v: &[f32]) {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.write(addr, &bytes);
    }

    pub fn read_u32s(&mut self, addr: u64, n: usize) -> Vec<u32> {
        let mut b = vec![0u8; n * 4];
        self.read(addr, &mut b);
        b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    pub fn read_i32s(&mut self, addr: u64, n: usize) -> Vec<i32> {
        self.read_u32s(addr, n).into_iter().map(|v| v as i32).collect()
    }

    pub fn read_f32s(&mut self, addr: u64, n: usize) -> Vec<f32> {
        self.read_u32s(addr, n).into_iter().map(f32::from_bits).collect()
    }

    /// Theoretical occupancy for a kernel and block size:
    /// (blocks per SM, limiting resource, fraction of max warps).
    pub fn occupancy(&self, k: &Kernel, block: [u32; 3]) -> SimResult<(u32, String, f64)> {
        let tpb = block.iter().map(|&d| d as u64).product::<u64>();
        if tpb == 0 || tpb > 4096 {
            return Err(SimError::Config(
                "work-group (WG) dimensions must be >= 1 and at most 4096 threads in all".into(),
            ));
        }
        let tpb = tpb as u32;
        let cfg = self.cfg.effective();
        let (n, lim, _) = sm::occupancy(&cfg, k, tpb)?;
        let wpb = tpb.div_ceil(cfg.warp_size);
        Ok((n, lim.to_string(), (n * wpb) as f64 / cfg.max_warps_per_sm as f64))
    }

    /// Launch `k` on a `grid` of `block`-sized thread blocks. `params` are
    /// the kernel's 32-bit parameters (read with `ld.arg rN, [index]`);
    /// pass device addresses as `addr as u32`. Caches start cold unless
    /// `cfg.warm_caches` is set.
    pub fn launch(&mut self, k: &Kernel, grid: [u32; 3], block: [u32; 3], params: &[u32]) -> SimResult<LaunchStats> {
        self.begin_launch(k, grid, block, params)?.finish()
    }

    /// Launch `k` cooperatively: every WG of the grid is resident at once,
    /// so the kernel may synchronize the whole grid with `grid.sync`. The
    /// launch is rejected when the grid does not fit on the device at once
    /// (see [`Gpu::occupancy`]). Otherwise it runs exactly like
    /// [`Gpu::launch`].
    pub fn launch_cooperative(
        &mut self,
        k: &Kernel,
        grid: [u32; 3],
        block: [u32; 3],
        params: &[u32],
    ) -> SimResult<LaunchStats> {
        self.begin_launch_cooperative(k, grid, block, params)?.finish()
    }

    /// [`Gpu::begin_launch`] for a cooperative launch (see
    /// [`Gpu::launch_cooperative`]).
    pub fn begin_launch_cooperative<'a>(
        &'a mut self,
        k: &'a Kernel,
        grid: [u32; 3],
        block: [u32; 3],
        params: &'a [u32],
    ) -> SimResult<LaunchRun<'a>> {
        self.begin_launch_with(k, grid, block, params, true)
    }

    /// Start a launch that can be advanced step by step (see [`LaunchRun`]),
    /// for example to watch its statistics while it runs. Running it to the
    /// end, in steps of any size, gives exactly the results of
    /// [`Gpu::launch`].
    ///
    /// ```
    /// use simpipe_core::gpu::{Gpu, preset};
    /// let mut gpu = Gpu::new(preset("edu-tiny").unwrap()).unwrap();
    /// let k = Gpu::assemble("
    ///     .kernel fill
    ///     ld.arg r0, [0]
    ///     mov r1, %lid.x
    ///     shl r2, r1, 2
    ///     add r2, r2, r0
    ///     st.global.u32 [r2], r1
    /// ").unwrap();
    /// let out = gpu.alloc(4 * 64);
    /// let params = [out as u32];
    /// let mut run = gpu.begin_launch(&k, [2, 1, 1], [32, 1, 1], &params).unwrap();
    /// while run.step(100).unwrap() {
    ///     let live = run.stats();
    ///     assert_eq!(live.cycles, run.cycle());
    /// }
    /// let stats = run.finish().unwrap();
    /// assert_eq!(gpu.read_u32s(out, 4), [0, 1, 2, 3]);
    /// assert!(stats.cycles > 0);
    /// ```
    pub fn begin_launch<'a>(
        &'a mut self,
        k: &'a Kernel,
        grid: [u32; 3],
        block: [u32; 3],
        params: &'a [u32],
    ) -> SimResult<LaunchRun<'a>> {
        self.begin_launch_with(k, grid, block, params, false)
    }

    fn begin_launch_with<'a>(
        &'a mut self,
        k: &'a Kernel,
        grid: [u32; 3],
        block: [u32; 3],
        params: &'a [u32],
        cooperative: bool,
    ) -> SimResult<LaunchRun<'a>> {
        if !cooperative {
            sm::needs_cooperative(
                k,
                "Gpu::launch_cooperative, `simpipe gpu --cooperative`, Device.launch(..., cooperative=True)",
            )?;
        }
        let units = self.custom_units()?;
        let Gpu { cfg, mem, allocations, last_stats, warm, derived, .. } = self;
        let cfg: &'a GpuConfig = cfg;
        // MIMD simulates a derived configuration (see `GpuConfig::effective`);
        // collectives still act on warps of the configured `warp_size`.
        let eff: &'a GpuConfig = match cfg.effective() {
            Cow::Borrowed(c) => c,
            Cow::Owned(c) => derived.insert(c),
        };
        let mut eng = sm::Engine::new(eff, k, params, grid, block, mem, allocations)?;
        eng.set_units(units.as_ref())?;
        eng.set_logical_warp(cfg.warp_size);
        if cooperative {
            eng.set_cooperative()?;
        }
        if let Some((c, ms)) = warm.take() {
            if cfg.warm_caches && same_memory(&c, eff) {
                eng = eng.with_memory(ms);
            }
        }
        Ok(LaunchRun { run: eng.start(), eff, warm_caches: cfg.warm_caches, warm, last_stats, error: None })
    }
}

impl Gpu {
    /// The memory system kept from the last launch (see `warm_caches`),
    /// with its timing state and statistics reset, if `eff` can use it.
    pub(crate) fn take_warm_memory(&mut self, eff: &GpuConfig) -> Option<MemSystem> {
        let (c, mut ms) = self.warm.take()?;
        if !self.cfg.warm_caches || !same_memory(&c, eff) {
            return None;
        }
        ms.reset_timing();
        ms.reset_stats();
        Some(ms)
    }

    /// Keep `ms` for the next launch when `warm_caches` is set.
    pub(crate) fn keep_warm_memory(&mut self, eff: &GpuConfig, ms: MemSystem) {
        if self.cfg.warm_caches {
            self.warm = Some((eff.clone(), ms));
        }
    }
}

/// Two configurations build the same memory system.
fn same_memory(a: &GpuConfig, b: &GpuConfig) -> bool {
    (a.num_sms, &a.l1, &a.l2, &a.dram, a.l2_slices, &a.xbar, a.clock_ghz)
        == (b.num_sms, &b.l1, &b.l2, &b.dram, b.l2_slices, &b.xbar, b.clock_ghz)
}

/// A launch in progress, started by [`Gpu::begin_launch`]. It borrows the
/// device until it is finished or dropped (dropping it abandons the launch;
/// global memory keeps what the launch wrote so far).
///
/// The launch can be advanced in steps of any number of cycles and its
/// statistics inspected between steps; the final statistics and memory
/// contents do not depend on the steps taken.
pub struct LaunchRun<'a> {
    run: sm::Stepper<'a>,
    /// The simulated configuration.
    eff: &'a GpuConfig,
    warm_caches: bool,
    warm: &'a mut Option<(GpuConfig, MemSystem)>,
    last_stats: &'a mut Option<LaunchStats>,
    /// The error that ended the launch.
    error: Option<SimError>,
}

/// Steps shorter than this many cycles are simulated without host threads
/// (starting them costs more than they save; results are the same).
const PARALLEL_MIN_STEP: u64 = 256;

impl LaunchRun<'_> {
    /// Atomic serialization points the launch keeps (bounded-memory tests).
    #[cfg(test)]
    pub(crate) fn atomic_points(&self) -> usize {
        self.run.atomic_points()
    }

    /// Advance by at most `cycles` simulated cycles, stopping exactly at the
    /// limit (also inside a stretch of idle cycles). Returns `Ok(true)`
    /// while the launch is unfinished. Errors (deadlock, `max_cycles`, a
    /// faulting kernel) are those [`Gpu::launch`] reports; after an error
    /// the launch is over, later steps return `Ok(false)` and
    /// [`LaunchRun::finish`] returns the error again.
    pub fn step(&mut self, cycles: u64) -> SimResult<bool> {
        if self.is_done() {
            return Ok(false);
        }
        let limit = self.run.cycle().saturating_add(cycles);
        match self.run.advance(limit, cycles >= PARALLEL_MIN_STEP) {
            Ok(done) => Ok(!done),
            Err(e) => {
                self.error = Some(e.clone());
                Err(e)
            }
        }
    }

    /// Cycles simulated so far.
    pub fn cycle(&self) -> u64 {
        self.run.cycle()
    }

    /// The launch ended, successfully or with an error.
    pub fn is_done(&self) -> bool {
        self.error.is_some() || self.run.is_done()
    }

    /// The error that ended the launch, if any.
    pub fn error(&self) -> Option<&SimError> {
        self.error.as_ref()
    }

    /// Statistics of the cycles simulated so far, with the fields of the
    /// final statistics (`cycles` is the cycles so far; timeline windows
    /// that are still open are left out). Taking them does not change the
    /// launch. Once the launch ended they equal [`LaunchRun::finish`]'s.
    pub fn stats(&self) -> LaunchStats {
        self.run.stats()
    }

    /// Every SG that waits at a work-group barrier now (for the other SGs
    /// to arrive, for a fence to drain or for the release latency), CU by CU
    /// in SG-slot order. Taking it does not change the launch.
    pub fn barrier_waits(&self) -> Vec<BarrierWait> {
        self.run.barrier_waits()
    }

    /// `n` bytes of global memory at `addr`, as the launch has written it
    /// so far.
    pub fn read_bytes(&self, addr: u64, n: usize) -> Vec<u8> {
        let mut b = vec![0u8; n];
        self.run.memory().peek_bytes(addr, &mut b);
        b
    }

    /// Global memory as the launch has written it so far.
    pub fn read_u32s(&self, addr: u64, n: usize) -> Vec<u32> {
        let mut b = vec![0u8; n * 4];
        self.run.memory().peek_bytes(addr, &mut b);
        b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    /// Run the launch to its end and return its statistics, exactly those
    /// of [`Gpu::launch`] (which also become the device's `last_stats`).
    pub fn finish(self) -> SimResult<LaunchStats> {
        if let Some(e) = self.error {
            return Err(e);
        }
        let (stats, ms) = self.run.finish()?;
        if self.warm_caches {
            *self.warm = Some((self.eff.clone(), ms));
        }
        *self.last_stats = Some(stats.clone());
        Ok(stats)
    }
}
