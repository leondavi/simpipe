//! Simpipe SIMT GPU: an open, NVIDIA-*like* (but not NVIDIA-exact) GPU
//! model for research and teaching.
//!
//! * [`isa`]: the SIMT ISA (PTX-flavoured, 32-bit registers, predicates).
//! * [`asm`]: assembler, CFG analysis (automatic reconvergence points) and
//!   pretty printer.
//! * [`config`]: [`GpuConfig`] and built-in presets.
//! * [`sm`]: the cycle-level streaming-multiprocessor timing model.
//! * [`stats`]: [`LaunchStats`] and the sampled timeline.
//!
//! ```
//! use simpipe_core::gpu::{Gpu, preset};
//! let mut gpu = Gpu::new(preset("edu-tiny").unwrap()).unwrap();
//! let k = Gpu::assemble("
//!     .kernel fill
//!     ld.param r0, [0]          // output pointer
//!     mov r1, %tid.x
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
pub mod isa;
pub mod opencl;
pub mod sm;
pub mod spirv;
pub mod stats;

#[cfg(test)]
mod exec_model_tests;
#[cfg(test)]
mod fuzz_tests;
#[cfg(test)]
mod opencl_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod timing_tests;

pub use asm::{assemble, assemble_all, Kernel};
pub use config::{
    preset, AtomicUnit, ExecModel, GpuConfig, ItsConfig, MimdConfig, MimdThreadPolicy, PipeConfig, SchedPolicy, PRESETS,
};
pub use stats::{LaunchStats, MemSample, SmActivity, StallBreakdown, TimelineSample, UnitMix};

use crate::mem::{GuestMemory, MemSystem};
use crate::types::{SimError, SimResult};

/// Base of the device global address space (addresses are 32-bit).
pub const GLOBAL_BASE: u64 = 0x1000_0000;
/// Top of the device global address space.
pub const GLOBAL_LIMIT: u64 = 0xF000_0000;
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
        let lower = path.to_ascii_lowercase();
        let rd = |p: &str| std::fs::read(p).map_err(|e| SimError::Load(format!("{p}: {e}")));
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
}

impl Gpu {
    pub fn new(cfg: GpuConfig) -> SimResult<Self> {
        cfg.validate()?;
        Ok(Gpu {
            cfg,
            mem: GuestMemory::new(),
            alloc_top: GLOBAL_BASE,
            allocations: Vec::new(),
            last_stats: None,
            warm: None,
        })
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
        // Explicitly zero (memory may be reused after `free_all`).
        let zeros = vec![0u8; size as usize];
        self.mem.write_bytes(addr, &zeros);
        Ok(addr)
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

    pub fn write_u32s(&mut self, addr: u64, v: &[u32]) {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.write(addr, &bytes);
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
    /// the kernel's 32-bit parameters (read with `ld.param rN, [index]`);
    /// pass device addresses as `addr as u32`. Caches start cold unless
    /// `cfg.warm_caches` is set.
    pub fn launch(&mut self, k: &Kernel, grid: [u32; 3], block: [u32; 3], params: &[u32]) -> SimResult<LaunchStats> {
        // MIMD simulates a derived configuration (see `GpuConfig::effective`);
        // collectives still act on warps of the configured `warp_size`.
        let cfg = self.cfg.effective();
        let mut eng = sm::Engine::new(&cfg, k, params, grid, block, &mut self.mem, &self.allocations)?;
        eng.set_logical_warp(self.cfg.warp_size);
        if let Some((c, ms)) = self.warm.take() {
            let same_memory = (c.num_sms, &c.l1, &c.l2, &c.dram) == (cfg.num_sms, &cfg.l1, &cfg.l2, &cfg.dram);
            if self.cfg.warm_caches && same_memory {
                eng = eng.with_memory(ms);
            }
        }
        let (stats, ms) = eng.run_keep()?;
        if self.cfg.warm_caches {
            self.warm = Some((cfg.into_owned(), ms));
        }
        self.last_stats = Some(stats.clone());
        Ok(stats)
    }
}
