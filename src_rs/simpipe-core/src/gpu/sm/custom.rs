//! Custom units (`xop`): configured in `GpuConfig::custom_units`, reached
//! by `xop.<name>[.<func>] D, A[, B[, C]]`.
//!
//! * **Instances.** A device holds one instance of every unit per CU
//!   ([`DeviceUnits`], built with the device and kept across launches).
//!   Each SM calls only its own CU's instances, so SMs still simulate in
//!   parallel with built-in units. A Python unit forces one host thread
//!   (its per-CU instances share one Python object).
//! * **Operands.** The SM gathers the source vectors (registers are kept
//!   register-major in `Warp::regs`) into lane-major words (word
//!   `lane * R + r` for an operand of `R` registers per lane: the `tmac`
//!   fragment layout), and passes the destination's current words too; the
//!   unit's result is scattered back to every lane (a unit leaves inactive
//!   lanes as they were).
//! * **Timing.** The unit is occupied for the call's `busy` cycles (default
//!   `interval`, at least 1) and the destination is ready `max(latency,
//!   busy)` cycles after issue (`latency` defaults to the unit's). The
//!   units of a CU are partitioned among the schedulers like the other
//!   pipelines. Custom pipes live in [`SmCustom`], outside the fixed
//!   pipeline arrays, so a configuration without custom units runs the
//!   same code as before.

use super::*;
use crate::ext::{GpuCustomUnit, GpuUnitImpl, SgCall, Units};
use std::collections::BTreeMap;

/// `Deps::unit` values from here on are custom pipes: `CUSTOM_BASE + i` is
/// `cfg.custom_units[i]` (at most `NO_UNIT - CUSTOM_BASE` units).
pub(crate) const CUSTOM_BASE: u8 = 4;

type Instance = Arc<Mutex<Box<dyn GpuUnitImpl>>>;

/// The custom-unit instances of a device: one per unit and CU.
pub(crate) struct DeviceUnits {
    /// The units and CU count they were built for (a device rebuilds them
    /// when its configuration changes).
    units: Vec<GpuCustomUnit>,
    cus: u32,
    /// `[unit][cu]`; `None` for a Python unit without a provider (a kernel
    /// that uses it fails at launch).
    inst: Vec<Vec<Option<Instance>>>,
    /// A Python unit is configured: the SMs are simulated on one host thread.
    pub(crate) serial: bool,
}

impl DeviceUnits {
    /// The instances for `cfg` (None without custom units). `units`
    /// provides the `python:` ones.
    pub(crate) fn build(cfg: &GpuConfig, units: &Units) -> SimResult<Option<Arc<DeviceUnits>>> {
        if cfg.custom_units.is_empty() {
            return Ok(None);
        }
        let mut inst = Vec::with_capacity(cfg.custom_units.len());
        let mut serial = false;
        for u in &cfg.custom_units {
            let python = u.impl_.starts_with("python:");
            serial |= python;
            let mut per_cu = Vec::with_capacity(cfg.num_sms as usize);
            for cu in 0..cfg.num_sms {
                let i = match (&units.0, python) {
                    (_, false) => Some(crate::ext::builtin_gpu_unit(u, cu)?),
                    (Some(p), true) => Some(p.gpu_unit(u, cu)?),
                    (None, true) => None,
                };
                per_cu.push(i.map(|b| Arc::new(Mutex::new(b))));
            }
            inst.push(per_cu);
        }
        Ok(Some(Arc::new(DeviceUnits { units: cfg.custom_units.clone(), cus: cfg.num_sms, inst, serial })))
    }

    /// Built for this configuration's units and CUs.
    pub(crate) fn matches(&self, cfg: &GpuConfig) -> bool {
        self.cus == cfg.num_sms && self.units == cfg.custom_units
    }

    /// The host-side summaries of the units that have one (Python units),
    /// by unit name; cumulative since the device was created.
    pub(crate) fn report(&self) -> BTreeMap<String, serde_json::Value> {
        let mut out = BTreeMap::new();
        for (u, per_cu) in self.units.iter().zip(&self.inst) {
            let Some(Some(i)) = per_cu.first() else { continue };
            if let Some(r) = i.lock().ok().and_then(|g| g.report()) {
                out.insert(u.name.clone(), r);
            }
        }
        out
    }
}

/// One custom unit's pipes on one SM.
#[derive(Clone)]
pub(super) struct CuPipe {
    imp: Option<Instance>,
    /// Busy cycles of each unit, and in all.
    pub(super) pipe_busy: Vec<u64>,
    pub(super) total: u64,
    /// SG instructions executed.
    pub(super) insts: u64,
    /// Operand buffers (lane-major words), kept to avoid allocating.
    src: [Vec<u32>; 3],
    dst: Vec<u32>,
}

/// The custom pipes of an SM, one entry per configured unit.
#[derive(Clone, Default)]
pub(super) struct SmCustom {
    pub(super) pipes: Vec<CuPipe>,
}

impl SmCustom {
    pub(super) fn new(cfg: &GpuConfig) -> SmCustom {
        SmCustom {
            pipes: cfg
                .custom_units
                .iter()
                .map(|u| CuPipe {
                    imp: None,
                    pipe_busy: vec![0; u.units as usize],
                    total: 0,
                    insts: 0,
                    src: Default::default(),
                    dst: Vec::new(),
                })
                .collect(),
        }
    }

    /// The statistics-only part (for `Sm::snapshot`).
    pub(super) fn counters(&self) -> SmCustom {
        SmCustom {
            pipes: self
                .pipes
                .iter()
                .map(|p| CuPipe {
                    imp: None,
                    pipe_busy: p.pipe_busy.clone(),
                    total: p.total,
                    insts: p.insts,
                    src: Default::default(),
                    dst: Vec::new(),
                })
                .collect(),
        }
    }

    /// Count `occ` busy cycles of pipe `u` of `Deps::unit` value `kind`.
    #[cold]
    #[inline(never)]
    pub(super) fn occupy(&mut self, kind: usize, u: usize, occ: u64) {
        let p = &mut self.pipes[kind - CUSTOM_BASE as usize];
        p.pipe_busy[u] += occ;
        p.total += occ;
    }
}

fn configured(cfg: &GpuConfig) -> String {
    if cfg.custom_units.is_empty() {
        "none".into()
    } else {
        cfg.custom_units.iter().map(|u| u.name.as_str()).collect::<Vec<_>>().join(", ")
    }
}

/// The `custom_units` index of each name in `k.xop_names`, with the
/// launch-time checks of `xop`: the name is configured and the model is not
/// mimd.
pub(super) fn resolve(cfg: &GpuConfig, k: &Kernel) -> SimResult<Vec<u8>> {
    if k.xop_names.is_empty() {
        return Ok(Vec::new());
    }
    let mut map = Vec::with_capacity(k.xop_names.len());
    for (i, name) in k.xop_names.iter().enumerate() {
        let ins = k.instrs.iter().find(|ins| matches!(ins.op, Opcode::Xop { name, .. } if name as usize == i));
        let at = || format!("kernel `{}` line {}", k.name, ins.map_or(0, |i| i.line));
        if cfg.exec_model == ExecModel::Mimd {
            return Err(SimError::Config(format!(
                "{}: xop is an SG-wide instruction and is not available under exec_model = mimd",
                at()
            )));
        }
        let Some(u) = cfg.custom_units.iter().position(|u| &u.name == name) else {
            return Err(SimError::Config(format!(
                "{}: xop.{name}: no custom unit named `{name}` (configured: {})",
                at(),
                configured(cfg)
            )));
        };
        map.push(u as u8);
    }
    Ok(map)
}

/// The error of a launch that needs a Python unit without a provider.
fn no_provider(u: &GpuCustomUnit) -> SimError {
    SimError::Config(format!(
        "custom unit `{}` ({}) needs Python components: run it from Python with python_components=True, \
         or enable Python mode (simpipe python enable / app Settings)",
        u.name, u.impl_
    ))
}

impl Engine<'_> {
    /// Give the SMs the instances of the custom units the kernel uses.
    /// Fails for a Python unit without a provider.
    pub(crate) fn set_units(&mut self, du: Option<&Arc<DeviceUnits>>) -> SimResult<()> {
        self.serial = du.is_some_and(|d| d.serial);
        self.units = du.cloned();
        if self.xop_units.is_empty() {
            return Ok(());
        }
        let du = match du {
            Some(d) if d.matches(&self.cfg) => d,
            _ => return Err(SimError::Other("the device's custom units do not match its configuration".into())),
        };
        let mut used: Vec<u8> = self.xop_units.clone();
        used.sort_unstable();
        used.dedup();
        for &u in &used {
            let u = u as usize;
            for sm in &mut self.sms {
                let inst = du.inst[u][sm.id as usize].clone().ok_or_else(|| no_provider(&self.cfg.custom_units[u]))?;
                sm.cx.pipes[u].imp = Some(inst);
            }
        }
        Ok(())
    }

    /// Custom-unit statistics and Python summaries of the launch.
    pub(super) fn custom_stats(&self, sms: &[Sm], st: &mut LaunchStats) {
        if self.cfg.custom_units.is_empty() {
            return;
        }
        st.custom_units = self
            .cfg
            .custom_units
            .iter()
            .enumerate()
            .map(|(i, u)| CustomUnitStats {
                name: u.name.clone(),
                impl_: u.impl_.clone(),
                units: u.units,
                insts: sms.iter().map(|s| s.cx.pipes.get(i).map_or(0, |p| p.insts)).sum(),
                busy_cycles: sms.iter().map(|s| s.cx.pipes.get(i).map_or(0, |p| p.total)).sum(),
            })
            .collect();
        if let Some(du) = &self.units {
            st.python_components = du.report();
        }
        add_energy(&self.cfg, st);
    }
}

/// Add the custom units' energy (`energy_pj` per SG instruction, 50 pJ
/// when 0) to the launch's energy report.
fn add_energy(cfg: &GpuConfig, st: &mut LaunchStats) {
    let v = cfg.energy.vdd / crate::energy::REF_VDD;
    let dyn_k = cfg.energy.dynamic_scale * v * v;
    let mut added = 0.0;
    for (u, s) in cfg.custom_units.iter().zip(&st.custom_units) {
        if s.insts == 0 {
            continue;
        }
        let pj = if u.energy_pj > 0.0 { u.energy_pj } else { 50.0 };
        let j = s.insts as f64 * pj * 1e-12 * dyn_k;
        added += j;
        st.energy.components.push(crate::energy::EnergyComponent {
            name: format!("cu.custom.{}", u.name),
            dynamic_j: j,
            static_j: 0.0,
        });
    }
    if added > 0.0 {
        let e = &mut st.energy;
        e.dynamic_j += added;
        e.total_j += added;
        e.avg_power_w = if e.seconds > 0.0 { e.total_j / e.seconds } else { 0.0 };
        e.energy_per_inst_nj = if st.warp_insts > 0 { e.total_j * 1e9 / st.warp_insts as f64 } else { 0.0 };
        e.edp_js = e.total_j * e.seconds;
    }
}

/// The register range of an `xop` operand (empty when absent).
fn operand(o: &Operand) -> (usize, usize) {
    match *o {
        Operand::Vec { base, n } => (base as usize, n as usize),
        _ => (0, 0),
    }
}

/// Execute `xop` (custom unit `ui`) for SG `w` with active lanes `gmask`:
/// gather, call this SM's instance, scatter D. Returns (busy, latency).
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
pub(super) fn exec(
    cfg: &GpuConfig,
    k: &Kernel,
    ins: &Instr,
    pc: usize,
    ui: usize,
    cx: &mut SmCustom,
    w: &mut Warp,
    gmask: u64,
    ws: usize,
    cu: u32,
    wg: [u32; 3],
    sg: u32,
) -> SimResult<(u64, u64)> {
    let unit = &cfg.custom_units[ui];
    let p = &mut cx.pipes[ui];
    let Some(imp) = p.imp.clone() else {
        return Err(SimError::Other(format!("custom unit `{}` has no instance on CU {cu}", unit.name)));
    };
    let Opcode::Xop { func, .. } = ins.op else { unreachable!("xop") };
    let mut src_regs = [0u8; 3];
    for (i, o) in ins.srcs[..3].iter().enumerate() {
        let (base, r) = operand(o);
        src_regs[i] = r as u8;
        let buf = &mut p.src[i];
        buf.clear();
        buf.resize(ws * r, 0);
        for reg in 0..r {
            let row = &w.regs[(base + reg) * ws..(base + reg + 1) * ws];
            for (lane, &v) in row.iter().enumerate() {
                buf[lane * r + reg] = v;
            }
        }
    }
    let (dbase, dr) = operand(&ins.dst);
    p.dst.clear();
    p.dst.resize(ws * dr, 0);
    for reg in 0..dr {
        let row = &w.regs[(dbase + reg) * ws..(dbase + reg + 1) * ws];
        for (lane, &v) in row.iter().enumerate() {
            p.dst[lane * dr + reg] = v;
        }
    }
    let call =
        SgCall { func, sg_size: ws as u32, src_regs, dst_regs: dr as u8, active: gmask, cu, wg, sg, pc: pc as u32 };
    let reply = {
        let mut g = imp.lock().map_err(|_| SimError::Other(format!("custom unit `{}`: poisoned", unit.name)))?;
        g.execute(&call, [&p.src[0], &p.src[1], &p.src[2]], &mut p.dst)
    };
    let reply = reply.map_err(|message| SimError::Component {
        unit: unit.name.clone(),
        pc: pc as u64,
        message: format!(
            "kernel `{}` line {} (pc {pc}) [WG ({},{},{}) SG {sg}, CU {cu}]: {message}",
            k.name, ins.line, wg[0], wg[1], wg[2]
        ),
    })?;
    if p.dst.len() != ws * dr {
        return Err(SimError::Other(format!("custom unit `{}` resized its destination", unit.name)));
    }
    for reg in 0..dr {
        let row = &mut w.regs[(dbase + reg) * ws..(dbase + reg + 1) * ws];
        for (lane, v) in row.iter_mut().enumerate() {
            *v = p.dst[lane * dr + reg];
        }
    }
    p.insts += 1;
    let busy = reply.busy.unwrap_or(unit.interval).max(1) as u64;
    let lat = (reply.latency.unwrap_or(unit.latency).max(1) as u64).max(busy);
    Ok((busy, lat))
}
