//! A first-order energy and power model.
//!
//! Energy is estimated after a run from its activity counters:
//!
//! ```text
//! E = sum over events (count x energy per event) + sum over structures (static power x time)
//! ```
//!
//! The per-event energies and static powers form a parameter table (see
//! [`cpu_params`] and [`gpu_params`]). Its defaults are simpipe's own
//! round-number estimates for a generic 16 nm-class FinFET process at 0.8 V
//! ([`TECHNOLOGY`]); they scale with the size of each structure: SRAM arrays
//! with the square root of their capacity and with their associativity,
//! multi-ported core structures with the square root of their entries and of
//! their port count (issue width). Every value can be replaced by name, with
//! `energy.overrides` or an `energy.table` file, and the whole table scaled by
//! supply voltage (dynamic energy with V², static power with V) and by two
//! global factors.
//!
//! The model is meant for comparing configurations and programs, not for
//! absolute power sign-off: it has no clock gating detail, no wire or
//! interconnect model beyond what is folded into the per-access energies, no
//! temperature dependence and no circuit-level calibration.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::config::{CoreModel, SimConfig};
use crate::gpu::{GpuConfig, LaunchStats};
use crate::mem::{CacheConfig, CacheStats, DramConfig, DramStats};
use crate::stats::SimStats;
use crate::types::OpClass;

/// Technology assumed by the default parameter table.
pub const TECHNOLOGY: &str = "generic 16 nm-class FinFET, 0.8 V";
/// Supply voltage of the default table.
pub const REF_VDD: f64 = 0.8;

/// Energy model settings of a CPU configuration (`energy.*`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EnergyConfig {
    /// Supply voltage: dynamic energy scales with (vdd / 0.8)², static
    /// power with vdd / 0.8.
    pub vdd: f64,
    /// Factor on every dynamic energy.
    pub dynamic_scale: f64,
    /// Factor on every static power.
    pub static_scale: f64,
    /// Parameter values that replace the defaults, by name (see the
    /// parameter table, `simpipe config --energy-table`).
    pub overrides: BTreeMap<String, f64>,
    /// File (TOML or JSON, a flat table of name = value) with more
    /// replacements; `overrides` win over it. Empty: none.
    pub table: String,
}

impl Default for EnergyConfig {
    fn default() -> Self {
        EnergyConfig {
            vdd: REF_VDD,
            dynamic_scale: 1.0,
            static_scale: 1.0,
            overrides: BTreeMap::new(),
            table: String::new(),
        }
    }
}

/// One entry of the parameter table.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Param {
    pub name: String,
    pub value: f64,
    /// `pJ` (per event) or `mW` (static power).
    pub unit: String,
    pub about: String,
}

/// Energy of one component of the chip.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EnergyComponent {
    /// Structure: `fetch`, `rob`, `fu.alu`, `l1d`, `l2.0`, `dram`, ... (a
    /// `.N` suffix names the core of a multi-core run).
    pub name: String,
    pub dynamic_j: f64,
    pub static_j: f64,
}

impl EnergyComponent {
    pub fn total_j(&self) -> f64 {
        self.dynamic_j + self.static_j
    }
}

/// Energy, power and their breakdown for a run or a kernel launch.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EnergyReport {
    /// Simulated time the static power is charged over.
    pub seconds: f64,
    pub total_j: f64,
    pub dynamic_j: f64,
    pub static_j: f64,
    /// Total energy / time.
    pub avg_power_w: f64,
    /// Total energy per instruction (CPU) or per SG instruction (GPU), nJ.
    pub energy_per_inst_nj: f64,
    /// Energy-delay product, J x s.
    pub edp_js: f64,
    pub components: Vec<EnergyComponent>,
    /// Problems met while building the parameter table (an unreadable
    /// table file); empty normally.
    pub note: String,
}

impl EnergyReport {
    /// Total energy of the components whose name is `name` or starts with
    /// `name.` (all cores' `fetch`, every `l2` instance, every `fu.*`).
    pub fn of(&self, name: &str) -> f64 {
        self.components
            .iter()
            .filter(|c| c.name == name || c.name.strip_prefix(name).is_some_and(|r| r.starts_with('.')))
            .map(EnergyComponent::total_j)
            .sum()
    }

    /// Fraction of the total energy spent in [`EnergyReport::of`] `name`.
    pub fn share(&self, name: &str) -> f64 {
        if self.total_j > 0.0 {
            self.of(name) / self.total_j
        } else {
            0.0
        }
    }

    /// Short human-readable section: totals and the largest components.
    pub fn report(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let _ = writeln!(
            s,
            "energy        : {} total ({} dynamic, {} static) over {}",
            fmt_j(self.total_j),
            fmt_j(self.dynamic_j),
            fmt_j(self.static_j),
            fmt_s(self.seconds)
        );
        let _ = writeln!(
            s,
            "power         : {:.3} W average  {:.3} nJ/inst  EDP {:.3e} J*s",
            self.avg_power_w, self.energy_per_inst_nj, self.edp_js
        );
        let mut parts: Vec<&EnergyComponent> = self.components.iter().collect();
        parts.sort_by(|a, b| b.total_j().total_cmp(&a.total_j()).then_with(|| a.name.cmp(&b.name)));
        for c in parts {
            let _ = writeln!(
                s,
                "  {:<14} {:>12}  {:>5.1}%  (dynamic {}, static {})",
                c.name,
                fmt_j(c.total_j()),
                if self.total_j > 0.0 { c.total_j() * 100.0 / self.total_j } else { 0.0 },
                fmt_j(c.dynamic_j),
                fmt_j(c.static_j)
            );
        }
        if !self.note.is_empty() {
            let _ = writeln!(s, "  note: {}", self.note);
        }
        s
    }
}

fn fmt_j(j: f64) -> String {
    let a = j.abs();
    if a >= 1.0 {
        format!("{j:.3} J")
    } else if a >= 1e-3 {
        format!("{:.3} mJ", j * 1e3)
    } else if a >= 1e-6 {
        format!("{:.3} uJ", j * 1e6)
    } else {
        format!("{:.3} nJ", j * 1e9)
    }
}

fn fmt_s(t: f64) -> String {
    if t >= 1e-3 {
        format!("{:.3} ms", t * 1e3)
    } else {
        format!("{:.3} us", t * 1e6)
    }
}

// ------------------------------------------------------------------ table

struct Table(Vec<Param>);

impl Table {
    fn add(&mut self, name: impl Into<String>, value: f64, unit: &str, about: impl Into<String>) {
        self.0.push(Param { name: name.into(), value, unit: unit.into(), about: about.into() });
    }
}

/// Square-root growth with a size ratio (wire length grows with the side of
/// an array whose area grows with its size).
fn grow(ratio: f64) -> f64 {
    ratio.max(1e-6).sqrt()
}

/// Per-access energy (pJ) of an SRAM cache: 18 pJ for 32 KiB, 8-way, 64-byte
/// lines, growing with the square root of capacity, with associativity (ways
/// read in parallel) and with the line size.
pub fn cache_access_pj(c: &CacheConfig) -> f64 {
    let kb = c.size_kb.max(1) as f64;
    18.0 * grow(kb / 32.0) * (0.6 + 0.05 * c.assoc.max(1) as f64) * (0.4 + 0.6 * c.line_bytes.max(4) as f64 / 64.0)
}

/// Leakage of an SRAM cache (mW): 0.045 mW per KiB.
pub fn cache_static_mw(c: &CacheConfig) -> f64 {
    0.045 * c.size_kb.max(1) as f64
}

fn cache_params(t: &mut Table, key: &str, c: &CacheConfig) {
    let a = cache_access_pj(c);
    t.add(
        format!("{key}.access_pj"),
        a,
        "pJ",
        format!("{key} tag and data lookup (demand, upper-level prefetch, victim)"),
    );
    t.add(format!("{key}.fill_pj"), a, "pJ", format!("{key} line written in (fill) or read out (dirty eviction)"));
    t.add(format!("{key}.static_mw"), cache_static_mw(c), "mW", format!("{key} leakage, per instance"));
}

fn dram_params(t: &mut Table, d: &DramConfig, access_bytes: u32) {
    let b = access_bytes.max(1) as f64;
    t.add("dram.read_pj", 62.5 * b, "pJ", format!("DRAM read of one {access_bytes}-byte request (62.5 pJ/byte)"));
    t.add("dram.write_pj", 68.75 * b, "pJ", format!("DRAM write of one {access_bytes}-byte request (68.75 pJ/byte)"));
    t.add("dram.activate_pj", 1800.0, "pJ", "DRAM row activate and precharge");
    t.add("dram.refresh_pj", 500_000.0, "pJ", "refresh of one channel (all banks)");
    let _ = d;
    t.add("dram.static_mw", 150.0, "mW", "DRAM background power per channel");
}

/// Storage of the branch predictor in kilobits (direction tables and BTB).
fn bpred_kbits(cfg: &SimConfig) -> f64 {
    use crate::bpred::DirKind;
    let b = &cfg.bpred;
    let pht = (1u64 << b.table_bits.min(30)) as f64 * 2.0;
    let dir = match b.kind {
        DirKind::Tage => crate::bpred::tage::storage_bits(b) as f64,
        DirKind::Tournament => 3.0 * pht,
        DirKind::Bimodal | DirKind::Gshare => pht,
        _ => 0.0,
    };
    let btb = b.btb_entries as f64 * 64.0;
    (dir + btb) / 1000.0
}

/// Core structures, with the weight each takes of the core's static power.
const OOO_PARTS: &[(&str, f64)] = &[
    ("fetch", 0.10),
    ("decode", 0.10),
    ("rename", 0.10),
    ("rob", 0.12),
    ("iq", 0.10),
    ("lsq", 0.08),
    ("regfile", 0.15),
    ("fu", 0.15),
    ("bpred", 0.10),
];
const INORDER_PARTS: &[(&str, f64)] =
    &[("fetch", 0.15), ("decode", 0.15), ("iq", 0.10), ("lsq", 0.05), ("regfile", 0.20), ("fu", 0.25), ("bpred", 0.10)];

/// Default energy of one operation of each class (pJ, 64-bit datapath; SIMD
/// 128-bit; vector classes: one beat of `vector.datapath_bits`, scaled
/// linearly from 128 bits; loads and stores: address generation only, the
/// cache access is counted at the cache).
fn op_pj(c: OpClass, vec_bits: u32) -> f64 {
    let beat = vec_bits.max(64) as f64 / 128.0;
    use OpClass::*;
    match c {
        Nop => 0.3,
        IntAlu => 1.5,
        IntMul => 6.0,
        IntDiv => 20.0,
        FpAdd => 6.0,
        FpMul => 8.0,
        FpFma => 11.0,
        FpDiv => 25.0,
        FpSqrt => 30.0,
        FpCvt => 4.0,
        FpMisc => 2.5,
        SimdAlu => 6.0,
        SimdMul => 15.0,
        Load | Store => 1.5,
        Atomic => 3.0,
        Branch | Jump => 1.5,
        System => 1.5,
        Fence => 1.0,
        VecAlu => 6.0 * beat,
        VecMul => 15.0 * beat,
        VecFp => 16.0 * beat,
        VecDiv => 40.0 * beat,
        VecPerm => 5.0 * beat,
        Prefetch => 1.5,
        // A custom unit's call (`custom.units[i].energy_pj`, 0 = this).
        Custom0 | Custom1 | Custom2 | Custom3 => 50.0,
    }
}

/// The default CPU parameter table of `cfg`, before overrides.
pub fn cpu_params(cfg: &SimConfig) -> Vec<Param> {
    let mut t = Table(Vec::new());
    let ooo = cfg.model == CoreModel::Ooo;
    let o = &cfg.ooo;
    let i = &cfg.inorder;
    // Size and port ratios to the reference out-of-order core (ooo-medium).
    let (fw, rw, iw, cw) = if ooo {
        (
            o.fetch_width as f64 / 4.0,
            o.rename_width as f64 / 4.0,
            o.issue_width as f64 / 6.0,
            o.commit_width as f64 / 4.0,
        )
    } else {
        (i.fetch_width as f64 / 4.0, 0.0, i.issue_width as f64 / 6.0, i.issue_width as f64 / 4.0)
    };
    let rob = o.rob_size as f64 / 192.0;
    let iq = if ooo { o.iq_size as f64 / 96.0 } else { 0.25 };
    let lsq = if ooo { (o.lq_size as f64 + o.sq_size as f64) / 112.0 } else { i.store_buffer as f64 / 112.0 };
    // Physical registers; an in-order core has the architectural ones per thread.
    let prf =
        if ooo { (o.int_phys_regs as f64 + o.fp_phys_regs as f64) / 340.0 } else { 64.0 * i.threads as f64 / 340.0 };
    t.add(
        "fetch_pj",
        4.0 * grow(fw),
        "pJ",
        "fetch of one micro-op (fetch buffer, alignment; the L1I access is counted at l1i)",
    );
    t.add("decode_pj", 6.0 * grow(fw), "pJ", "decode of one fetched micro-op");
    if ooo {
        t.add(
            "rename_pj",
            8.0 * grow(rw) * prf.max(1e-6).powf(0.25),
            "pJ",
            "rename of one micro-op (map table, free list)",
        );
        t.add("rob_pj", 5.0 * grow(rob) * grow(rw), "pJ", "ROB access (write at rename, read at commit)");
    }
    t.add("iq_pj", 10.0 * grow(iq) * grow(iw), "pJ", "issue-queue or scoreboard access (insert, wake-up and select)");
    t.add("lsq_pj", 8.0 * grow(lsq), "pJ", "load/store queue or store buffer access (insert, search)");
    t.add("regfile_read_pj", 3.0 * grow(prf) * grow(iw), "pJ", "register-file read (two per issued micro-op)");
    t.add("regfile_write_pj", 4.0 * grow(prf) * grow(iw), "pJ", "register-file write (one per issued micro-op)");
    t.add("commit_pj", 2.0 * grow(cw), "pJ", "retirement of one micro-op");
    t.add(
        "bpred_pj",
        8.0 * grow(bpred_kbits(cfg) / 450.0),
        "pJ",
        "branch predictor and BTB lookup (one per fetch cycle)",
    );
    for c in OpClass::ALL {
        // A custom class costs its unit's `energy_pj` (0: the default).
        let unit = cfg.custom.units.iter().find(|u| c.is_custom() && OpClass::custom(u.slot) == c);
        let (pj, about) = match unit {
            Some(u) => (
                if u.energy_pj > 0.0 { u.energy_pj } else { op_pj(c, cfg.vector.datapath_bits) },
                format!("custom unit {}, one call (custom.units energy_pj)", u.name),
            ),
            None => (op_pj(c, cfg.vector.datapath_bits), format!("functional unit, one {} operation", c.name())),
        };
        t.add(format!("op.{}_pj", c.name()), pj, "pJ", about);
    }
    // Clock tree and pipeline latches, per cycle; core leakage. Both grow
    // with the core's size.
    let area = if ooo {
        0.20 * fw + 0.15 * iw + 0.25 * rob + 0.10 * iq + 0.10 * lsq + 0.20 * prf
    } else {
        0.25 * i.issue_width as f64 * (1.0 + 0.3 * (i.threads.max(1) - 1) as f64)
    };
    t.add("clock_pj", 60.0 * area, "pJ", "clock tree and pipeline latches, per core cycle");
    t.add("core.static_mw", 150.0 * area, "mW", "core leakage (shared among its structures), per core");
    cache_params(&mut t, "l1i", &cfg.mem.l1i);
    cache_params(&mut t, "l1d", &cfg.mem.l1d);
    if let Some(c) = &cfg.mem.l2 {
        cache_params(&mut t, "l2", c);
    }
    if let Some(c) = &cfg.mem.l3 {
        cache_params(&mut t, "l3", c);
    }
    let last = cfg.mem.l3.as_ref().or(cfg.mem.l2.as_ref()).unwrap_or(&cfg.mem.l1d);
    dram_params(&mut t, &cfg.mem.dram, last.line_bytes);
    t.0
}

/// The default GPU parameter table of `cfg`, before overrides.
pub fn gpu_params(cfg: &GpuConfig) -> Vec<Param> {
    let mut t = Table(Vec::new());
    let sg = cfg.warp_size.max(1) as f64 / 32.0;
    t.add("cu.issue_pj", 12.0 * grow(sg), "pJ", "fetch, decode and scheduling of one SG instruction");
    t.add("cu.alu_pj", 1.2, "pJ", "ALU operation, per active thread");
    t.add("cu.sfu_pj", 6.0, "pJ", "special-function operation, per active thread");
    t.add("cu.ldst_pj", 1.5, "pJ", "load/store address and coalescing, per active thread");
    t.add("cu.ctrl_pj", 0.3, "pJ", "control instruction, per active thread");
    t.add("cu.matrix_fp16_pj", 0.6, "pJ", "matrix unit: one f16/bf16 multiply-accumulate (f32 accumulation)");
    t.add("cu.matrix_int8_pj", 0.25, "pJ", "matrix unit: one 8-bit multiply-accumulate (32-bit accumulation)");
    let rf = cfg.regs_per_sm.max(1) as f64 / 65536.0;
    t.add(
        "cu.regfile_pj",
        2.4 * grow(rf),
        "pJ",
        "register-file operands (two reads, one write) per thread instruction",
    );
    let lm = cfg.shared_mem_per_sm.max(1) as f64 / 49152.0;
    let banks = cfg.shared_banks.max(1) as f64 / 32.0;
    t.add("cu.local_pj", 25.0 * grow(lm) * grow(banks), "pJ", "local-memory access, per round of bank accesses");
    t.add("cu.clock_pj", 30.0 * grow(sg), "pJ", "clock tree and latches, per CU cycle");
    t.add("cu.static_mw", 25.0 + 10.0 * rf + 5.0 * lm, "mW", "CU leakage (shared among its pipelines), per CU");
    cache_params(&mut t, "l1", &cfg.l1);
    // A sliced L2: every access looks up one slice, a smaller array.
    let slices = cfg.l2_slices.max(1);
    let slice = CacheConfig { size_kb: (cfg.l2.size_kb / slices).max(1), ..cfg.l2.clone() };
    cache_params(&mut t, "l2", &slice);
    // On-chip wires across the die grow with its side (the square root of
    // the CU count).
    let span = cfg.num_sms.max(1) as f64 / 16.0;
    t.add("xbar.byte_pj", 0.8 * grow(span), "pJ", "crossbar traversal, per byte (requests and responses)");
    dram_params(&mut t, &cfg.dram, cfg.l2.line_bytes);
    t.0
}

/// Parse a table file: a flat TOML or JSON table of name = number.
pub fn load_table(path: &str) -> Result<BTreeMap<String, f64>, String> {
    let text = crate::hostpath::read_input_string(path, crate::hostpath::MAX_TEXT_BYTES)
        .map_err(|e| format!("energy table {path}: {e}"))?;
    let v: serde_json::Value = if crate::hostpath::has_extension(path, "json") {
        serde_json::from_str(&text).map_err(|e| format!("energy table {path}: {e}"))?
    } else {
        let t: toml::Value = toml::from_str(&text).map_err(|e| format!("energy table {path}: {e}"))?;
        serde_json::to_value(t).map_err(|e| format!("energy table {path}: {e}"))?
    };
    let mut out = BTreeMap::new();
    let obj = v.as_object().ok_or_else(|| format!("energy table {path}: expected a table of name = value"))?;
    for (k, x) in obj {
        let n = x.as_f64().ok_or_else(|| format!("energy table {path}: `{k}` must be a number"))?;
        out.insert(k.clone(), n);
    }
    Ok(out)
}

/// Check the settings against the parameter names of `defaults`; every
/// problem is pushed to `errs` with its `path`.
pub fn check(path: &str, e: &EnergyConfig, defaults: &[Param], errs: &mut Vec<String>) {
    for (k, v) in [("vdd", e.vdd), ("dynamic_scale", e.dynamic_scale), ("static_scale", e.static_scale)] {
        if !(v.is_finite() && v >= 0.0) || (k == "vdd" && v <= 0.0) {
            errs.push(format!(
                "{path}.{k} must be a finite number {} (got {v})",
                if k == "vdd" { "> 0" } else { ">= 0" }
            ));
        }
    }
    let mut named: Vec<(String, f64, String)> =
        e.overrides.iter().map(|(k, v)| (k.clone(), *v, format!("{path}.overrides"))).collect();
    if !e.table.is_empty() {
        match load_table(&e.table) {
            Ok(m) => named.extend(m.into_iter().map(|(k, v)| (k, v, e.table.clone()))),
            Err(m) => errs.push(format!("{path}.table: {m}")),
        }
    }
    for (k, v, at) in named {
        if !defaults.iter().any(|p| p.name == k) {
            let near = defaults
                .iter()
                .map(|p| p.name.as_str())
                .min_by_key(|p| crate::config::edit_distance(p, &k))
                .filter(|p| crate::config::edit_distance(p, &k) <= 3)
                .map(|p| format!(", did you mean `{p}`?"))
                .unwrap_or_default();
            errs.push(format!("{at}: unknown energy parameter `{k}`{near}"));
        } else if !(v.is_finite() && v >= 0.0) {
            errs.push(format!("{at}: energy parameter `{k}` must be a finite number >= 0 (got {v})"));
        }
    }
}

/// The table after the file's and the configuration's replacements, as a
/// name -> value map, and a note if the file could not be read.
pub fn resolve(defaults: Vec<Param>, e: &EnergyConfig) -> (BTreeMap<String, f64>, String) {
    let mut m: BTreeMap<String, f64> = defaults.into_iter().map(|p| (p.name, p.value)).collect();
    let mut note = String::new();
    let mut set = |k: &str, v: f64| {
        if let Some(x) = m.get_mut(k) {
            *x = v;
        }
    };
    if !e.table.is_empty() {
        match load_table(&e.table) {
            Ok(t) => t.iter().for_each(|(k, v)| set(k, *v)),
            Err(msg) => note = msg,
        }
    }
    for (k, v) in &e.overrides {
        set(k, *v);
    }
    (m, note)
}

/// The parameter table of `cfg` with its replacements applied.
pub fn cpu_table(cfg: &SimConfig) -> Vec<Param> {
    apply(cpu_params(cfg), &cfg.energy)
}

/// The GPU parameter table of `cfg` with its replacements applied.
pub fn gpu_table(cfg: &GpuConfig) -> Vec<Param> {
    apply(gpu_params(cfg), &cfg.energy)
}

fn apply(defaults: Vec<Param>, e: &EnergyConfig) -> Vec<Param> {
    let (m, _) = resolve(defaults.clone(), e);
    defaults.into_iter().map(|p| Param { value: m[&p.name], ..p }).collect()
}

// ------------------------------------------------------------------ report

/// Accumulates components in pJ and pJ-equivalent of static energy.
struct Sum<'a> {
    p: &'a BTreeMap<String, f64>,
    dyn_k: f64,
    stat_k: f64,
    seconds: f64,
    parts: Vec<EnergyComponent>,
}

impl Sum<'_> {
    fn v(&self, k: &str) -> f64 {
        self.p.get(k).copied().unwrap_or(0.0)
    }

    fn part(&mut self, name: &str) -> &mut EnergyComponent {
        let i = match self.parts.iter().position(|c| c.name == name) {
            Some(i) => i,
            None => {
                self.parts.push(EnergyComponent { name: name.into(), ..Default::default() });
                self.parts.len() - 1
            }
        };
        &mut self.parts[i]
    }

    /// `n` events of parameter `k` (pJ) in component `name`.
    fn events(&mut self, name: &str, n: f64, k: &str) {
        let j = n * self.v(k) * 1e-12 * self.dyn_k;
        self.part(name).dynamic_j += j;
    }

    /// Static power `mw` over the run in component `name`.
    fn leak(&mut self, name: &str, mw: f64) {
        let j = mw * 1e-3 * self.seconds * self.stat_k;
        self.part(name).static_j += j;
    }

    fn cache(&mut self, name: &str, key: &str, s: &CacheStats) {
        let lookups = s.accesses + s.prefetch_requests + s.victim_fills;
        let fills = s.misses.saturating_sub(s.mshr_merges)
            + s.prefetches
            + s.prefetch_request_misses
            + s.victim_fills
            + s.writebacks;
        self.events(name, lookups as f64, &format!("{key}.access_pj"));
        self.events(name, fills as f64, &format!("{key}.fill_pj"));
    }

    /// `cfg` must be the DRAM configuration converted to core cycles
    /// ([`DramConfig::at_clock`]), as the controller ran it.
    fn dram(&mut self, d: &DramStats, cfg: &DramConfig, cycles: u64) {
        self.events("dram", d.reads as f64, "dram.read_pj");
        self.events("dram", d.writes as f64, "dram.write_pj");
        self.events("dram", (d.row_misses + d.row_conflicts) as f64, "dram.activate_pj");
        let refreshes = if cfg.t_refi > 0 { cfg.channels as u64 * (cycles / cfg.t_refi as u64) } else { 0 };
        self.events("dram", refreshes as f64, "dram.refresh_pj");
        let mw = self.v("dram.static_mw") * cfg.channels as f64;
        self.leak("dram", mw);
    }

    fn finish(self, insts: u64, note: String) -> EnergyReport {
        let dynamic_j: f64 = self.parts.iter().map(|c| c.dynamic_j).sum();
        let static_j: f64 = self.parts.iter().map(|c| c.static_j).sum();
        let total_j = dynamic_j + static_j;
        EnergyReport {
            seconds: self.seconds,
            total_j,
            dynamic_j,
            static_j,
            avg_power_w: if self.seconds > 0.0 { total_j / self.seconds } else { 0.0 },
            energy_per_inst_nj: if insts > 0 { total_j * 1e9 / insts as f64 } else { 0.0 },
            edp_js: total_j * self.seconds,
            components: self.parts,
            note,
        }
    }
}

fn scales(e: &EnergyConfig) -> (f64, f64) {
    let v = e.vdd / REF_VDD;
    (e.dynamic_scale * v * v, e.static_scale * v)
}

/// The cache level (`l1i`, `l1d`, `l2`, `l3`) a cache of the statistics belongs to.
fn level_of(cfg: &SimConfig, name: &str) -> Option<&'static str> {
    let m = &cfg.mem;
    let levels = [("l1i", Some(&m.l1i)), ("l1d", Some(&m.l1d)), ("l2", m.l2.as_ref()), ("l3", m.l3.as_ref())];
    levels.iter().find_map(|(k, c)| {
        let n = &c.as_ref()?.name;
        (name == n || name.strip_prefix(n.as_str()).is_some_and(|r| r.starts_with('.'))).then_some(*k)
    })
}

/// Energy of a CPU run.
pub fn cpu_report(cfg: &SimConfig, st: &SimStats) -> EnergyReport {
    let (p, note) = resolve(cpu_params(cfg), &cfg.energy);
    let (dyn_k, stat_k) = scales(&cfg.energy);
    let seconds = st.cycles as f64 / (cfg.freq_ghz.max(1e-6) * 1e9);
    let mut s = Sum { p: &p, dyn_k, stat_k, seconds, parts: Vec::new() };
    let ooo = cfg.model == CoreModel::Ooo;
    let base = if ooo { &cfg.ooo.fus } else { &cfg.inorder.fus };
    // The pools the core simulates: custom units add one each.
    let with_custom: Vec<crate::config::FuPool>;
    let fus: &[crate::config::FuPool] = if cfg.custom.units.is_empty() {
        base
    } else {
        with_custom = base.iter().cloned().chain(crate::ext::custom_pools(cfg)).collect();
        &with_custom
    };
    let pool_of = |c: OpClass| fus.iter().find(|p| p.ops.iter().any(|o| o.class == c)).map(|p| p.name.as_str());
    let multi = st.cores.len() > 1;
    let has_bpred = ooo || cfg.inorder.branch_prediction;
    for c in &st.cores {
        let sfx = if multi { format!(".{}", c.core) } else { String::new() };
        let n = |base: &str| format!("{base}{sfx}");
        let a = &c.activity;
        let fetch_cycles: u64 = a.fetch_hist.iter().skip(1).sum();
        s.events(&n("fetch"), a.fetched as f64, "fetch_pj");
        s.events(&n("decode"), a.fetched as f64, "decode_pj");
        if ooo {
            // Rename works per slot (a macro-fused pair takes one); the ROB
            // and the issue queue per entry (a fused branch keeps its own).
            let dispatched = a.renamed + a.fused;
            s.events(&n("rename"), a.renamed as f64, "rename_pj");
            s.events(&n("rob"), (dispatched + c.uops) as f64, "rob_pj");
            s.events(&n("iq"), (dispatched + a.issued) as f64, "iq_pj");
        } else {
            s.events(&n("iq"), a.issued as f64, "iq_pj");
        }
        s.events(&n("lsq"), (2 * c.loads + c.stores) as f64, "lsq_pj");
        s.events(&n("regfile"), 2.0 * a.issued as f64, "regfile_read_pj");
        s.events(&n("regfile"), a.issued as f64, "regfile_write_pj");
        s.events(&n("commit"), c.uops as f64, "commit_pj");
        // An in-order core without branch prediction has no predictor.
        if has_bpred {
            s.events(&n("bpred"), fetch_cycles as f64, "bpred_pj");
        }
        // Functional units: committed operations by class, plus the
        // micro-ops that executed but did not commit (wrong-path ones, and
        // correct-path ones squashed after they issued) at the cost of a
        // simple integer operation. Squashed micro-ops that never issued
        // cost no functional-unit energy. (Fetch, rename, window and
        // register-file activity and cache accesses already include them.)
        for cls in OpClass::ALL {
            let k = c.op_mix.get(cls.name()).copied().unwrap_or(0);
            if k > 0 {
                let pool = pool_of(cls).unwrap_or("other");
                s.events(&n(&format!("fu.{pool}")), k as f64, &format!("op.{}_pj", cls.name()));
            }
        }
        // (Committed no-ops issue nowhere, so `issued - uops` would hide one
        // squashed micro-op per committed no-op.)
        let squashed = if ooo { a.squashed_issued } else { a.issued.saturating_sub(c.uops) };
        if squashed > 0 {
            let pool = pool_of(OpClass::IntAlu).unwrap_or("other");
            s.events(&n(&format!("fu.{pool}")), squashed as f64, "op.int_alu_pj");
        }
        s.events(&n("clock"), st.cycles as f64, "clock_pj");
        // Core leakage, shared among the structures; the functional units'
        // share is split among the pools by unit count.
        let core_mw = s.v("core.static_mw");
        let parts = if ooo { OOO_PARTS } else { INORDER_PARTS };
        for (name, w) in parts {
            if *name == "bpred" && !has_bpred {
                continue;
            }
            if *name == "fu" {
                let units: u32 = fus.iter().map(|p| p.count).sum();
                for pool in fus {
                    let f = pool.count as f64 / units.max(1) as f64;
                    s.leak(&n(&format!("fu.{}", pool.name)), core_mw * w * f);
                }
            } else {
                s.leak(&n(name), core_mw * w);
            }
        }
    }
    for c in &st.caches {
        if let Some(key) = level_of(cfg, &c.name) {
            s.cache(&c.name, key, &c.stats);
            let mut mw = s.v(&format!("{key}.static_mw"));
            if key == "l3" {
                // The slices of a sliced L3 share its leakage.
                mw /= crate::mem::coherence::l3_slices(cfg).max(1) as f64;
            }
            s.leak(&c.name, mw);
        }
    }
    s.dram(&st.dram, &cfg.mem.dram.at_clock(cfg.freq_ghz), st.cycles);
    s.finish(st.insts, note)
}

/// Energy of a GPU kernel launch.
pub fn gpu_report(cfg: &GpuConfig, st: &LaunchStats) -> EnergyReport {
    let (p, note) = resolve(gpu_params(cfg), &cfg.energy);
    let (dyn_k, stat_k) = scales(&cfg.energy);
    // The launch and its end-of-kernel L2 write-back, whose DRAM writes are
    // counted below: the same time base as the roofline.
    let cycles = st.cycles + st.l2_flush_cycles;
    let seconds = cycles as f64 / (cfg.clock_ghz.max(1e-6) * 1e9);
    let mut s = Sum { p: &p, dyn_k, stat_k, seconds, parts: Vec::new() };
    let m = &st.unit_mix;
    let sg_insts = (m.alu + m.sfu + m.ldst + m.ctrl + m.matrix).max(1) as f64;
    // Active threads per SG instruction, spread over the units by their
    // share of SG instructions.
    let threads = |k: u64| st.thread_insts as f64 * k as f64 / sg_insts;
    s.events("cu.issue", st.warp_insts as f64, "cu.issue_pj");
    s.events("cu.alu", threads(m.alu), "cu.alu_pj");
    s.events("cu.alu", threads(m.ctrl), "cu.ctrl_pj");
    s.events("cu.sfu", threads(m.sfu), "cu.sfu_pj");
    s.events("cu.ldst", threads(m.ldst), "cu.ldst_pj");
    // The matrix unit is priced per multiply-accumulate (the flop counts
    // hold two operations per MAC), not per thread instruction.
    s.events("cu.matrix", st.flops.matrix_fp16 as f64 / 2.0, "cu.matrix_fp16_pj");
    s.events("cu.matrix", st.flops.matrix_int8 as f64 / 2.0, "cu.matrix_int8_pj");
    s.events("cu.regfile", st.thread_insts as f64, "cu.regfile_pj");
    // One event per round of bank accesses: a vector access of n words per
    // lane takes n even without conflicts.
    s.events("cu.local", st.local_bank_rounds as f64, "cu.local_pj");
    let cus = cfg.num_sms as f64;
    s.events("cu.clock", st.cycles as f64 * cus, "cu.clock_pj");
    let cu_mw = s.v("cu.static_mw") * cus;
    // The CU's leakage is shared among its structures. Matrix units take 0.05
    // of it per unit (at most 0.3), whether or not the kernel uses them, and
    // the others share the rest in fixed proportions, so the total is
    // `cu.static_mw` per CU whatever the configuration.
    let matrix = (0.05 * cfg.matrix.units as f64).min(0.3);
    for (name, w) in
        [("cu.issue", 0.2), ("cu.alu", 0.3), ("cu.sfu", 0.1), ("cu.ldst", 0.1), ("cu.regfile", 0.2), ("cu.local", 0.1)]
    {
        s.leak(name, cu_mw * w * (1.0 - matrix));
    }
    if matrix > 0.0 {
        s.leak("cu.matrix", cu_mw * matrix);
    }
    s.cache("l1", "l1", &st.l1);
    let l1_mw = s.v("l1.static_mw") * cus;
    s.leak("l1", l1_mw);
    s.cache("l2", "l2", &st.l2);
    let l2_mw = s.v("l2.static_mw") * cfg.l2_slices.max(1) as f64;
    s.leak("l2", l2_mw);
    let xbar_bytes = st.xbar.request_bytes + st.xbar.response_bytes;
    if xbar_bytes > 0 {
        s.events("xbar", xbar_bytes as f64, "xbar.byte_pj");
    }
    s.dram(&st.dram, &cfg.dram.at_clock(cfg.clock_ghz), cycles);
    s.finish(st.warp_insts, note)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::preset;
    use crate::stats::{CoreActivity, CoreStats, NamedCacheStats};

    /// Statistics of a run of `k` x a fixed activity over `cycles`.
    fn stats(cfg: &SimConfig, k: u64, cycles: u64) -> SimStats {
        let mut fetch_hist = CoreActivity::hist(4);
        fetch_hist[4] = 100 * k;
        let activity =
            CoreActivity { fetched: 400 * k, renamed: 390 * k, issued: 380 * k, fetch_hist, ..Default::default() };
        let core = CoreStats {
            cycles,
            insts: 350 * k,
            uops: 370 * k,
            loads: 90 * k,
            stores: 40 * k,
            squashed_uops: 10 * k,
            op_mix: [("int_alu".to_string(), 200 * k), ("load".to_string(), 90 * k), ("fp_fma".into(), 20 * k)].into(),
            activity,
            ..Default::default()
        };
        let cache = |name: &str| NamedCacheStats {
            name: name.into(),
            stats: CacheStats {
                accesses: 100 * k,
                misses: 10 * k,
                hits: 90 * k,
                writebacks: 2 * k,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut st = SimStats {
            cycles,
            insts: 350 * k,
            cores: vec![core],
            caches: ["l1i", "l1d", "l2", "l3"].iter().map(|n| cache(n)).collect(),
            ..Default::default()
        };
        st.dram = DramStats { reads: 5 * k, writes: 2 * k, row_misses: 3 * k, ..Default::default() };
        let _ = cfg;
        st
    }

    fn no_refresh() -> SimConfig {
        let mut c = preset("ooo-medium").unwrap();
        c.mem.dram.t_refi = 0;
        c
    }

    /// Functional-unit energy is charged for executed micro-ops only:
    /// squashed micro-ops that never issued cost none, those that issued
    /// (wrong-path or squashed correct-path, `squashed_issued`) cost a
    /// simple integer op each, whatever `issued - uops` says (committed
    /// no-ops never issue).
    #[test]
    fn only_executed_micro_ops_cost_functional_unit_energy() {
        let cfg = no_refresh();
        let fu = |issued: u64, squashed_issued: u64, squashed: u64| {
            let mut st = stats(&cfg, 1, 1000);
            st.cores[0].activity.issued = issued;
            st.cores[0].activity.squashed_issued = squashed_issued;
            st.cores[0].squashed_uops = squashed;
            cpu_report(&cfg, &st).components.iter().find(|c| c.name == "fu.alu").unwrap().dynamic_j
        };
        // 370 committed micro-ops: 0 or 10 squashed ones that never issued
        // cost the same; 10 issued but not committed cost 10 integer ops.
        assert_eq!(fu(370, 0, 0), fu(370, 0, 10));
        let one = cpu_table(&cfg).iter().find(|p| p.name == "op.int_alu_pj").unwrap().value * 1e-12;
        assert!((fu(380, 10, 10) - fu(370, 0, 10) - 10.0 * one).abs() < 1e-20);
        // With 10 committed no-ops, `issued` equals the committed micro-ops
        // although 10 squashed ones issued: they are charged all the same.
        assert!((fu(370, 10, 10) - fu(370, 0, 10) - 10.0 * one).abs() < 1e-20);
    }

    #[test]
    fn dynamic_energy_is_linear_in_activity() {
        let cfg = no_refresh();
        let (a, b) = (cpu_report(&cfg, &stats(&cfg, 1, 1000)), cpu_report(&cfg, &stats(&cfg, 3, 1000)));
        assert!(a.dynamic_j > 0.0);
        // Same time: same static energy, and three times the dynamic energy
        // except the clock, which runs per cycle.
        assert!((b.static_j - a.static_j).abs() < 1e-18);
        let clock = |r: &EnergyReport| r.of("clock");
        let (da, db) = (a.dynamic_j - clock(&a), b.dynamic_j - clock(&b));
        assert!((db - 3.0 * da).abs() < 1e-9 * db, "{da} {db}");
        for (x, y) in a.components.iter().zip(&b.components) {
            if x.name != "clock" {
                assert!((y.dynamic_j - 3.0 * x.dynamic_j).abs() <= 1e-9 * y.dynamic_j.max(1e-30), "{}", x.name);
            }
        }
    }

    #[test]
    fn zero_activity_costs_static_energy_and_clock_only() {
        let cfg = no_refresh();
        let r = cpu_report(&cfg, &stats(&cfg, 0, 3_000_000));
        // One millisecond at 3 GHz.
        assert!((r.seconds - 1e-3).abs() < 1e-12);
        assert!((r.dynamic_j - r.of("clock")).abs() < 1e-15, "{r:?}");
        let mut quiet = cfg.clone();
        quiet.energy.overrides.insert("clock_pj".into(), 0.0);
        let q = cpu_report(&quiet, &stats(&quiet, 0, 3_000_000));
        assert_eq!(q.dynamic_j, 0.0);
        // Static energy is the sum of the static powers times the time.
        let p: BTreeMap<String, f64> = cpu_table(&quiet).into_iter().map(|p| (p.name, p.value)).collect();
        let mw = p["core.static_mw"]
            + p["l1i.static_mw"]
            + p["l1d.static_mw"]
            + p["l2.static_mw"]
            + p["l3.static_mw"]
            + p["dram.static_mw"] * cfg.mem.dram.channels as f64;
        assert!((q.static_j - mw * 1e-3 * 1e-3).abs() < 1e-12 * q.static_j, "{} vs {}", q.static_j, mw * 1e-6);
        assert!((q.avg_power_w - mw * 1e-3).abs() < 1e-9);
    }

    #[test]
    fn voltage_and_overrides_scale_the_table() {
        let cfg = no_refresh();
        let st = stats(&cfg, 2, 10_000);
        let base = cpu_report(&cfg, &st);
        let mut hv = cfg.clone();
        hv.energy.vdd = 1.6;
        let r = cpu_report(&hv, &st);
        assert!((r.dynamic_j - 4.0 * base.dynamic_j).abs() < 1e-9 * r.dynamic_j);
        assert!((r.static_j - 2.0 * base.static_j).abs() < 1e-9 * r.static_j);
        let mut o = cfg.clone();
        o.energy.overrides.insert("l1d.access_pj".into(), 0.0);
        o.energy.overrides.insert("l1d.fill_pj".into(), 0.0);
        assert_eq!(cpu_report(&o, &st).components.iter().find(|c| c.name == "l1d").unwrap().dynamic_j, 0.0);
    }

    #[test]
    fn cache_energy_grows_with_capacity_and_associativity() {
        let c = |kb, assoc| CacheConfig { size_kb: kb, assoc, ..Default::default() };
        assert!((cache_access_pj(&c(32, 8)) - 18.0).abs() < 1e-9);
        assert!(cache_access_pj(&c(64, 8)) > cache_access_pj(&c(32, 8)));
        assert!(cache_access_pj(&c(32, 16)) > cache_access_pj(&c(32, 8)));
        assert!(cache_static_mw(&c(4096, 16)) > cache_static_mw(&c(512, 8)));
    }

    #[test]
    fn unknown_and_negative_parameters_are_reported() {
        let cfg = preset("ooo-medium").unwrap();
        let mut e = EnergyConfig::default();
        e.overrides.insert("l1d.acess_pj".into(), 3.0);
        e.overrides.insert("fetch_pj".into(), -1.0);
        e.vdd = 0.0;
        let mut errs = vec![];
        check("energy", &e, &cpu_params(&cfg), &mut errs);
        let all = errs.join("; ");
        assert!(all.contains("unknown energy parameter `l1d.acess_pj`, did you mean `l1d.access_pj`?"), "{all}");
        assert!(all.contains("`fetch_pj` must be a finite number >= 0"), "{all}");
        assert!(all.contains("energy.vdd must be"), "{all}");
    }

    #[test]
    fn table_files_replace_defaults_and_overrides_win() {
        let dir = std::env::temp_dir().join(format!("simpipe-energy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.toml");
        std::fs::write(&path, "fetch_pj = 7.0\n\"l2.static_mw\" = 1.0\n").unwrap();
        let mut cfg = preset("ooo-medium").unwrap();
        cfg.energy.table = path.to_string_lossy().into_owned();
        cfg.energy.overrides.insert("fetch_pj".into(), 9.0);
        let t: BTreeMap<String, f64> = cpu_table(&cfg).into_iter().map(|p| (p.name, p.value)).collect();
        assert_eq!((t["fetch_pj"], t["l2.static_mw"]), (9.0, 1.0));
        let mut errs = vec![];
        check("energy", &cfg.energy, &cpu_params(&cfg), &mut errs);
        assert!(errs.is_empty(), "{errs:?}");
        cfg.energy.table = dir.join("missing.toml").to_string_lossy().into_owned();
        check("energy", &cfg.energy, &cpu_params(&cfg), &mut errs);
        assert!(errs[0].starts_with("energy.table: energy table"), "{errs:?}");
        assert!(!cpu_report(&cfg, &stats(&cfg, 1, 100)).note.is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
