//! Custom hardware units behind generic traits (no Python here).
//!
//! A CPU custom unit is reached by the RISC-V custom-0 instruction `cx`
//! (`custom.units`); a GPU custom unit by the SIMT instruction `xop`
//! (`custom_units` of a GPU configuration). Units named `builtin:<kind>`
//! are implemented in Rust and always available; units named
//! `python:<module>:<qualname>` need a [`UnitProvider`], which the Python
//! bindings pass in through [`crate::sim::RunIo::units`].

use std::sync::Arc;

pub use crate::config::{CustomConfig, CustomMem, CustomUnit};
pub use crate::gpu::config::GpuCustomUnit;

pub mod builtin_gpu;

use crate::config::SimConfig;
use crate::gpu::config::GpuConfig;
use crate::types::{SimError, SimResult};

pub trait UnitMemory {
    /// Guest bytes at `addr` (strict-memory and fault rules apply). Err(addr) = fault.
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), u64>;
    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), u64>;
}

/// One call of a CPU custom unit (`cx.<slot>.<func> rd, rs1, rs2`).
#[derive(Clone, Copy, Debug)]
pub struct CxCall {
    pub func: u8,
    pub rs1: u64,
    pub rs2: u64,
    /// The argument registers set with `cx.setarg` (per hart and slot).
    pub args: [u64; 8],
    pub core: u32,
    pub hart: u32,
    pub pc: u64,
    pub seq: u64,
}

/// The result of a [`CxCall`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CxReply {
    /// Written to `rd`.
    pub rd: u64,
    /// Dynamic result latency (default: the unit's `latency`).
    pub latency: Option<u32>,
    /// Dynamic occupancy of the unit (default: from `pipelined`/`interval`).
    pub busy: Option<u32>,
    /// Bytes the call read and wrote in guest memory.
    pub mem_bytes: u64,
    /// The operation was queued (an asynchronous op, completed by a later
    /// flush); counted in the unit's `queued` statistic.
    pub queued: bool,
}

/// The dynamic timing of one custom-unit instruction, as the timing models
/// read it ([`crate::isa::Frontend::custom_timing`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CxTiming {
    /// Compute latency in cycles, from the start of the operation.
    pub latency: u32,
    /// Cycles the unit stays occupied: from issue for a pipelined unit,
    /// from the start of the operation for a non-pipelined one.
    pub busy: u32,
    /// The operation starts at least this many cycles after issue (the
    /// unit's memory-port bandwidth for its inputs).
    pub mem_floor: u32,
    /// The unit is not pipelined: it stays occupied while the operation
    /// waits for its inputs, then for `busy` cycles from its start.
    pub blocking: bool,
}

pub trait CustomUnitImpl: Send {
    /// `c.hart` is the caller's hart within the core; `mem` is that hart's memory.
    fn call(&mut self, c: &CxCall, mem: &mut dyn UnitMemory) -> Result<CxReply, String>;
    /// Complete hart `hart`'s queued operations (its fence, a non-queued op it
    /// issues, its program exit, end of run). Queues are per hart.
    fn flush(&mut self, _hart: u32, _mem: &mut dyn UnitMemory) -> Result<(), String> {
        Ok(())
    }
    /// Host-side summary for stats["python_components"][name] (host dependent).
    fn report(&self) -> Option<serde_json::Value> {
        None
    }
}

/// One SG-wide instruction of a GPU custom unit (`xop.<name>.<func>`).
#[derive(Clone, Copy, Debug)]
pub struct SgCall {
    pub func: u8,
    pub sg_size: u32,
    /// Registers per lane of each source operand (0 = absent).
    pub src_regs: [u8; 3],
    /// Registers per lane of the destination.
    pub dst_regs: u8,
    /// Active-lane mask.
    pub active: u64,
    pub cu: u32,
    pub wg: [u32; 3],
    pub sg: u32,
    pub pc: u32,
}

/// The timing result of an [`SgCall`].
#[derive(Clone, Copy, Debug, Default)]
pub struct SgReply {
    pub latency: Option<u32>,
    pub busy: Option<u32>,
}

pub trait GpuUnitImpl: Send {
    /// srcs[i]: lane-major words (lane * src_regs[i] + r); dst likewise (dst_regs per lane).
    fn execute(&mut self, c: &SgCall, srcs: [&[u32]; 3], dst: &mut [u32]) -> Result<SgReply, String>;
    fn report(&self) -> Option<serde_json::Value> {
        None
    }
}

pub trait UnitProvider: Send + Sync {
    /// One instance per core (shared by its harts).
    fn cpu_unit(&self, u: &CustomUnit, core: u32) -> SimResult<Box<dyn CustomUnitImpl>>;
    /// One instance per CU, owned by that SM (no lock; SMs may run on several
    /// host threads). Created with the `Gpu` device, kept across launches.
    fn gpu_unit(&self, u: &GpuCustomUnit, cu: u32) -> SimResult<Box<dyn GpuUnitImpl>>;
}

/// `Option<Arc<dyn UnitProvider>>` with a manual `Debug`, so `RunIo` keeps `#[derive(Debug)]`.
#[derive(Clone, Default)]
pub struct Units(pub Option<Arc<dyn UnitProvider>>);

impl std::fmt::Debug for Units {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() { "Units(Some)" } else { "Units(None)" })
    }
}

mod builtin_cpu;
mod cpu;

pub use builtin_cpu::KINDS as BUILTIN_CPU_KINDS;
pub use cpu::{
    attach_functional, finish_functional, CoreUnits, CustomPort, GuestUnitMemory, MAX_CALL_LINES, RING_ENTRIES,
    SIMPIPE_CX,
};

/// The functional-unit pools of the custom units, appended to a core's
/// `fus` (pool `fus.len() + i` is unit `i`): one pool per unit, named after
/// it, with `count` units serving its slot's class.
pub fn custom_pools(cfg: &SimConfig) -> Vec<crate::config::FuPool> {
    cfg.custom
        .units
        .iter()
        .map(|u| crate::config::FuPool {
            name: u.name.clone(),
            count: u.count,
            ops: vec![crate::config::FuOp {
                class: crate::types::OpClass::custom(u.slot),
                latency: u.latency,
                pipelined: u.pipelined,
                interval: u.interval,
            }],
        })
        .collect()
}

/// Refuse `what` (a feature that takes or runs checkpoints) when the
/// configuration has custom units: their state is not saved in checkpoints.
pub fn refuse_checkpoints(cfg: &SimConfig, what: &str) -> SimResult<()> {
    if cfg.custom.units.is_empty() {
        Ok(())
    } else {
        Err(SimError::Config(format!(
            "{what} are not available with custom units (custom.units): custom units' state is not saved in \
             checkpoints"
        )))
    }
}

/// Built-in units (`builtin:*`), always available.
pub fn builtin_cpu_unit(u: &CustomUnit, core: u32) -> SimResult<Box<dyn CustomUnitImpl>> {
    builtin_cpu::unit(u, core)
}

/// Built-in GPU units (`builtin:*`), always available.
pub fn builtin_gpu_unit(u: &GpuCustomUnit, cu: u32) -> SimResult<Box<dyn GpuUnitImpl>> {
    builtin_gpu::make(u, cu)
}

/// `(unit name, impl, path)` of a unit that needs Python (`python:*`).
pub type PythonUnit = (String, String, String);

/// Every unit of a CPU configuration that needs Python (`python:*`),
/// wherever the configuration declares it: `custom.units`, and the
/// `custom_units` of its heterogeneous GPU (`gpu.preset` with the `gpu.set`
/// overrides applied exactly as the simulation applies them, so the units
/// found are the units it builds, however the JSON is written).
///
/// This is the one scan behind the Python-mode gate (CLI and app), the
/// consent list and component copies of `arch install`, and the list of
/// units a delegated run may import. It fails when the GPU overrides do
/// not apply (the simulation could not be built either).
pub fn python_units(cfg: &SimConfig) -> SimResult<Vec<PythonUnit>> {
    let mut units: Vec<PythonUnit> = cfg
        .custom
        .units
        .iter()
        .filter(|u| u.impl_.starts_with("python:"))
        .map(|u| (u.name.clone(), u.impl_.clone(), u.path.clone()))
        .collect();
    if let Some(g) = cfg.gpu.gpu_config()? {
        units.extend(python_gpu_units(&g));
    }
    Ok(units)
}

/// Every unit of a GPU configuration that needs Python (`python:*`): its
/// `custom_units`, the overrides of a plan or of `simpipe gpu -s` already
/// applied (see [`python_units`]).
pub fn python_gpu_units(cfg: &GpuConfig) -> Vec<PythonUnit> {
    cfg.custom_units
        .iter()
        .filter(|u| u.impl_.starts_with("python:"))
        .map(|u| (u.name.clone(), u.impl_.clone(), u.path.clone()))
        .collect()
}
