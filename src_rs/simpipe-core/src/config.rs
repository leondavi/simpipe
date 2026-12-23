//! Simulation configuration: a single serde-serializable tree with named
//! presets, dotted-path overrides (`ooo.rob_size=256`) and JSON/TOML I/O.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bpred::{BpredConfig, DirKind};
use crate::mem::{CacheConfig, DramConfig, Prefetcher, Replacement};
use crate::types::{OpClass, SimError, SimResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CoreModel {
    /// Multithreaded in-order pipeline (the classic simpipe model).
    InOrder,
    /// Out-of-order superscalar core.
    Ooo,
}

/// One operation class served by a functional-unit pool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FuOp {
    pub class: OpClass,
    pub latency: u32,
    /// Fully pipelined (one new op per cycle per unit) or blocking.
    #[serde(default = "yes")]
    pub pipelined: bool,
}

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FuPool {
    pub name: String,
    pub count: u32,
    pub ops: Vec<FuOp>,
}

fn fu(class: OpClass, latency: u32) -> FuOp {
    FuOp { class, latency, pipelined: true }
}
fn fu_np(class: OpClass, latency: u32) -> FuOp {
    FuOp { class, latency, pipelined: false }
}

/// Default functional units, scaled by core width.
pub fn default_fus(alus: u32, muls: u32, fpus: u32, loads: u32, stores: u32) -> Vec<FuPool> {
    use OpClass::*;
    vec![
        FuPool { name: "alu".into(), count: alus, ops: vec![fu(IntAlu, 1), fu(Branch, 1), fu(Jump, 1), fu(Nop, 1)] },
        FuPool { name: "muldiv".into(), count: muls, ops: vec![fu(IntMul, 3), fu_np(IntDiv, 18)] },
        FuPool {
            name: "fpu".into(),
            count: fpus,
            ops: vec![
                fu(FpAdd, 3),
                fu(FpMul, 4),
                fu(FpFma, 4),
                fu(FpCvt, 3),
                fu(FpMisc, 2),
                fu(SimdAlu, 1),
                fu(SimdMul, 4),
                fu_np(FpDiv, 12),
                fu_np(FpSqrt, 16),
            ],
        },
        FuPool { name: "load".into(), count: loads, ops: vec![fu(Load, 1), fu(Atomic, 1)] },
        FuPool { name: "store".into(), count: stores, ops: vec![fu(Store, 1)] },
        FuPool { name: "system".into(), count: 1, ops: vec![fu(System, 1), fu(Fence, 1)] },
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemDepPolicy {
    /// Loads wait until every older store address is known.
    Conservative,
    /// Loads speculate; a store-set predictor learns violating pairs.
    /// Violations squash and refetch the load and younger instructions.
    StoreSets,
    /// Loads wait only for truly aliasing older stores (upper bound).
    Oracle,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OooConfig {
    pub fetch_width: u32,
    /// Bytes per fetch block (fetch stops at block boundary).
    pub fetch_block_bytes: u32,
    /// Taken branches the fetch unit can follow per cycle.
    pub max_taken_per_cycle: u32,
    pub fetch_buffer: u32,
    /// Cycles from fetch to rename (decode pipeline depth, incl. L1I hit).
    pub frontend_latency: u32,
    pub rename_width: u32,
    pub issue_width: u32,
    pub commit_width: u32,
    pub rob_size: u32,
    pub iq_size: u32,
    pub lq_size: u32,
    pub sq_size: u32,
    pub store_buffer: u32,
    pub int_phys_regs: u32,
    pub fp_phys_regs: u32,
    /// Extra cycles to redirect fetch after a branch resolves as mispredicted.
    pub mispredict_penalty: u32,
    /// Bubble when a direct branch misses in the BTB (redirect at decode).
    pub decode_redirect_penalty: u32,
    pub mem_dep: MemDepPolicy,
    pub store_forward_latency: u32,
    pub fus: Vec<FuPool>,
}

impl Default for OooConfig {
    fn default() -> Self {
        OooConfig {
            fetch_width: 4,
            fetch_block_bytes: 32,
            max_taken_per_cycle: 1,
            fetch_buffer: 32,
            frontend_latency: 5,
            rename_width: 4,
            issue_width: 6,
            commit_width: 4,
            rob_size: 192,
            iq_size: 96,
            lq_size: 64,
            sq_size: 48,
            store_buffer: 16,
            int_phys_regs: 180,
            fp_phys_regs: 160,
            mispredict_penalty: 3,
            decode_redirect_penalty: 2,
            mem_dep: MemDepPolicy::StoreSets,
            // Store-to-load forwarding latency after address generation; about
            // the L1D hit latency, as on contemporary cores.
            store_forward_latency: 4,
            fus: default_fus(4, 1, 2, 2, 1),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThreadPolicy {
    /// Round-robin among threads with a ready instruction.
    Rr,
    /// Round-robin, but keep the current thread while its next instruction
    /// is an event instruction (load, branch, mul/div), so events issue
    /// back-to-back (classic simpipe EVENT policy, as in v1 `Issue.py`).
    Event,
    /// Coarse-grained: switch only when the current thread stalls.
    Coarse,
    /// ICOUNT: favour the thread with the fewest instructions in flight.
    Icount,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InOrderConfig {
    /// Hardware threads (fine-grained multithreading).
    pub threads: u32,
    pub fetch_width: u32,
    /// Per-thread fetch queue (instruction queue) size.
    pub fetch_queue: u32,
    /// Extra fetch delay in cycles on top of the L1I access (the legacy
    /// PREFETCH_DELAY parameter).
    pub fetch_delay: u32,
    /// Legacy non-pipelined fetch: a thread may not issue a new fetch until
    /// the previous one has delivered (simpipe v1 semantics). When false
    /// (default) fetch is pipelined: one request per cycle per thread, with
    /// I-cache misses still blocking.
    pub fetch_blocking: bool,
    pub issue_width: u32,
    /// Execute stages between issue and commit (pipeline depth).
    pub execute_stages: u32,
    /// Bypass network: results usable after FU latency rather than at writeback.
    pub forwarding: bool,
    pub thread_policy: ThreadPolicy,
    /// Use the branch predictor; otherwise every taken branch flushes.
    pub branch_prediction: bool,
    /// Stage (cycles after issue) at which branches resolve.
    pub branch_resolve_stage: u32,
    pub mispredict_penalty: u32,
    pub fus: Vec<FuPool>,
}

impl Default for InOrderConfig {
    fn default() -> Self {
        InOrderConfig {
            threads: 1,
            fetch_width: 2,
            fetch_queue: 8,
            fetch_delay: 0,
            fetch_blocking: false,
            issue_width: 1,
            execute_stages: 4,
            forwarding: true,
            thread_policy: ThreadPolicy::Rr,
            branch_prediction: true,
            branch_resolve_stage: 2,
            mispredict_penalty: 1,
            fus: default_fus(1, 1, 1, 1, 1),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemConfig {
    /// Every access hits with L1 latency (isolates the core).
    pub perfect: bool,
    pub l1i: CacheConfig,
    pub l1d: CacheConfig,
    pub l2: Option<CacheConfig>,
    pub l3: Option<CacheConfig>,
    pub dram: DramConfig,
}

impl Default for MemConfig {
    fn default() -> Self {
        MemConfig {
            perfect: false,
            l1i: CacheConfig {
                name: "l1i".into(),
                size_kb: 32,
                assoc: 8,
                hit_latency: 1,
                mshrs: 4,
                ports: 1,
                prefetcher: Prefetcher::NextLine { degree: 1 },
                ..Default::default()
            },
            l1d: CacheConfig {
                name: "l1d".into(),
                size_kb: 32,
                assoc: 8,
                hit_latency: 4,
                mshrs: 16,
                ports: 3,
                prefetcher: Prefetcher::Stride { degree: 2, table: 64 },
                ..Default::default()
            },
            l2: Some(CacheConfig {
                name: "l2".into(),
                size_kb: 512,
                assoc: 8,
                hit_latency: 14,
                mshrs: 32,
                ports: 1,
                replacement: Replacement::Plru,
                prefetcher: Prefetcher::NextLine { degree: 1 },
                ..Default::default()
            }),
            l3: Some(CacheConfig {
                name: "l3".into(),
                size_kb: 4096,
                assoc: 16,
                hit_latency: 40,
                mshrs: 64,
                ports: 1,
                replacement: Replacement::Srrip,
                prefetcher: Prefetcher::None,
                ..Default::default()
            }),
            dram: DramConfig::default(),
        }
    }
}

/// SMARTS-style statistical sampling (used by `Simulation::run_sampled`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplingConfig {
    /// Instructions measured in detail per sampling unit.
    pub unit_insts: u64,
    /// Detailed (unmeasured) warm-up instructions before each unit.
    pub detail_warmup_insts: u64,
    /// Distance between the starts of consecutive units, in instructions.
    /// Instructions between units are functionally warmed (caches, predictors).
    pub interval_insts: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        SamplingConfig { unit_insts: 10_000, detail_warmup_insts: 2_000, interval_insts: 1_000_000 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SimControl {
    /// Stop after this many committed instructions (0 = run to completion).
    pub max_insts: u64,
    /// Stop after this many cycles (0 = no limit).
    pub max_cycles: u64,
    /// Instructions executed functionally (caches/predictors warmed) before timing.
    pub warmup_insts: u64,
    /// Fast-forward this many instructions purely functionally (no warming).
    pub fast_forward_insts: u64,
    /// Only time the region between `simpipe_roi(1)` and `simpipe_roi(0)`.
    pub roi_only: bool,
    /// Keep a ring of the last N instructions' pipeline timestamps (0 = off).
    pub pipeview_capacity: u32,
    /// Time-series sample interval in cycles (0 = off).
    pub sample_interval: u64,
    /// Per-PC cycle attribution profile.
    pub profile: bool,
    /// Echo program stdout while simulating.
    pub echo_stdout: bool,
    /// Abort if no instruction commits for this many cycles (deadlock guard).
    pub deadlock_cycles: u64,
    pub sampling: SamplingConfig,
}

impl Default for SimControl {
    fn default() -> Self {
        SimControl {
            max_insts: 0,
            max_cycles: 0,
            warmup_insts: 0,
            fast_forward_insts: 0,
            roi_only: false,
            pipeview_capacity: 0,
            sample_interval: 0,
            profile: false,
            echo_stdout: false,
            deadlock_cycles: 1_000_000,
            sampling: SamplingConfig::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SimConfig {
    pub name: String,
    pub model: CoreModel,
    /// Independent cores (each runs its own copy of the program).
    pub cores: u32,
    /// Core clock in GHz (only used to convert cycles to time in reports).
    pub freq_ghz: f64,
    pub ooo: OooConfig,
    pub inorder: InOrderConfig,
    pub bpred: BpredConfig,
    pub mem: MemConfig,
    pub sim: SimControl,
}

impl Default for SimConfig {
    fn default() -> Self {
        preset("ooo-medium").unwrap()
    }
}

pub const PRESETS: &[(&str, &str)] = &[
    ("inorder-scalar", "Scalar in-order pipeline, 4 execute stages, bimodal predictor (classic 5-stage RISC)"),
    ("inorder-dual", "Dual-issue in-order core with gshare (Cortex-A55 / SiFive U74 class)"),
    ("simpipe-mt", "Original simpipe: 4-thread fine-grained MT in-order barrel, EVENT policy, no prediction"),
    ("ooo-small", "2-wide out-of-order, 64-entry ROB (efficiency core class)"),
    ("ooo-medium", "4-wide out-of-order, 192-entry ROB, TAGE (Cortex-A76 / SonicBOOM class)"),
    ("ooo-large", "8-wide fetch, 6-wide rename, 512-entry ROB (modern big-core class)"),
    ("ideal", "Very wide OoO with perfect caches and predictor (limit studies)"),
];

/// Build a named preset.
pub fn preset(name: &str) -> Option<SimConfig> {
    let base = SimConfig {
        name: name.to_string(),
        model: CoreModel::Ooo,
        cores: 1,
        freq_ghz: 3.0,
        ooo: OooConfig::default(),
        inorder: InOrderConfig::default(),
        bpred: BpredConfig::default(),
        mem: MemConfig::default(),
        sim: SimControl::default(),
    };
    let mut c = base;
    match name {
        "ooo-medium" => {}
        "ooo-small" => {
            c.ooo = OooConfig {
                fetch_width: 2,
                fetch_block_bytes: 16,
                fetch_buffer: 16,
                frontend_latency: 4,
                rename_width: 2,
                issue_width: 3,
                commit_width: 2,
                rob_size: 64,
                iq_size: 32,
                lq_size: 24,
                sq_size: 16,
                store_buffer: 8,
                int_phys_regs: 96,
                fp_phys_regs: 64,
                fus: default_fus(2, 1, 1, 1, 1),
                ..OooConfig::default()
            };
            c.bpred.kind = DirKind::Gshare;
            c.mem.l2.as_mut().unwrap().size_kb = 256;
            c.mem.l3 = None;
        }
        "ooo-large" => {
            c.ooo = OooConfig {
                fetch_width: 8,
                fetch_block_bytes: 64,
                max_taken_per_cycle: 2,
                fetch_buffer: 64,
                frontend_latency: 6,
                rename_width: 6,
                issue_width: 10,
                commit_width: 8,
                rob_size: 512,
                iq_size: 200,
                lq_size: 192,
                sq_size: 114,
                store_buffer: 32,
                int_phys_regs: 280,
                fp_phys_regs: 332,
                fus: default_fus(5, 2, 4, 3, 2),
                ..OooConfig::default()
            };
            c.mem.l1i.ports = 2;
            c.mem.l1i.size_kb = 64;
            c.bpred.tage_tables = 10;
            c.bpred.tage_table_bits = 11;
            c.bpred.tage_max_history = 640;
            c.bpred.btb_entries = 8192;
            c.mem.l1d.size_kb = 48;
            c.mem.l1d.assoc = 12;
            c.mem.l1d.hit_latency = 5;
            c.ooo.store_forward_latency = 5;
            c.mem.l2.as_mut().unwrap().size_kb = 2048;
            c.mem.l2.as_mut().unwrap().assoc = 16;
            c.mem.l3.as_mut().unwrap().size_kb = 16384;
        }
        "ideal" => {
            c.ooo = OooConfig {
                fetch_width: 16,
                fetch_block_bytes: 128,
                max_taken_per_cycle: 16,
                fetch_buffer: 256,
                frontend_latency: 1,
                rename_width: 16,
                issue_width: 16,
                commit_width: 16,
                rob_size: 2048,
                iq_size: 1024,
                lq_size: 1024,
                sq_size: 1024,
                store_buffer: 256,
                int_phys_regs: 4096,
                fp_phys_regs: 4096,
                mispredict_penalty: 0,
                decode_redirect_penalty: 0,
                mem_dep: MemDepPolicy::Oracle,
                fus: default_fus(16, 8, 8, 8, 8),
                ..OooConfig::default()
            };
            c.mem.l1i.ports = 16;
            c.mem.l1d.ports = 16;
            c.bpred.kind = DirKind::Perfect;
            c.mem.perfect = true;
        }
        "inorder-scalar" => {
            c.model = CoreModel::InOrder;
            c.inorder = InOrderConfig { fetch_width: 1, ..InOrderConfig::default() };
            c.bpred.kind = DirKind::Bimodal;
            c.mem.l3 = None;
            c.mem.l2.as_mut().unwrap().size_kb = 256;
        }
        "inorder-dual" => {
            c.model = CoreModel::InOrder;
            c.inorder = InOrderConfig {
                fetch_width: 4,
                fetch_queue: 16,
                issue_width: 2,
                execute_stages: 5,
                fus: default_fus(2, 1, 1, 1, 1),
                ..InOrderConfig::default()
            };
            c.bpred.kind = DirKind::Gshare;
            c.mem.l3 = None;
        }
        "simpipe-mt" => {
            c.model = CoreModel::InOrder;
            c.inorder = InOrderConfig {
                threads: 4,
                fetch_width: 4,
                fetch_queue: 8,
                fetch_delay: 2,
                fetch_blocking: true,
                issue_width: 1,
                execute_stages: 4,
                forwarding: false,
                thread_policy: ThreadPolicy::Event,
                branch_prediction: false,
                branch_resolve_stage: 3,
                mispredict_penalty: 0,
                fus: default_fus(1, 1, 1, 1, 1),
            };
            c.bpred.kind = DirKind::StaticNotTaken;
            c.mem.perfect = true;
        }
        _ => return None,
    }
    Some(c)
}

impl SimConfig {
    pub fn from_json(s: &str) -> SimResult<Self> {
        serde_json::from_str(s).map_err(|e| SimError::Config(e.to_string()))
    }
    pub fn from_toml(s: &str) -> SimResult<Self> {
        toml::from_str(s).map_err(|e| SimError::Config(e.to_string()))
    }
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap()
    }
    pub fn to_toml(&self) -> String {
        toml::to_string_pretty(self).unwrap_or_else(|e| format!("# toml error: {e}"))
    }

    /// Load from a file (.json or .toml). A file may also contain
    /// `preset = "<name>"` plus partial overrides.
    pub fn from_file(path: &str) -> SimResult<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| SimError::Config(format!("{path}: {e}")))?;
        let v: Value = if path.ends_with(".toml") {
            let t: toml::Value = toml::from_str(&text).map_err(|e| SimError::Config(e.to_string()))?;
            serde_json::to_value(t).map_err(|e| SimError::Config(e.to_string()))?
        } else {
            serde_json::from_str(&text).map_err(|e| SimError::Config(e.to_string()))?
        };
        Self::from_partial(v)
    }

    /// Merge a partial JSON tree (optionally naming a `preset`) over a preset.
    pub fn from_partial(v: Value) -> SimResult<Self> {
        let base_name = v.get("preset").and_then(|p| p.as_str()).unwrap_or("ooo-medium").to_string();
        let base = preset(&base_name).ok_or_else(|| SimError::Config(format!("unknown preset `{base_name}`")))?;
        let mut tree = serde_json::to_value(&base).unwrap();
        merge(&mut tree, &v);
        if let Some(o) = tree.as_object_mut() {
            o.remove("preset");
        }
        serde_json::from_value(tree).map_err(|e| SimError::Config(e.to_string()))
    }

    /// Set a value by dotted path, e.g. `ooo.rob_size` = `256`,
    /// `mem.l2` = `null`, `bpred.kind` = `gshare`. The value is parsed as JSON
    /// and falls back to a string.
    pub fn set(&mut self, path: &str, value: &str) -> SimResult<()> {
        let parsed: Value = serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.to_string()));
        self.set_value(path, parsed)
    }

    pub fn set_value(&mut self, path: &str, value: Value) -> SimResult<()> {
        let mut tree = serde_json::to_value(&*self).unwrap();
        let mut node = &mut tree;
        let parts: Vec<&str> = path.split('.').collect();
        for (i, p) in parts.iter().enumerate() {
            let last = i == parts.len() - 1;
            node = match node {
                Value::Object(map) => {
                    if !map.contains_key(*p) {
                        let keys: Vec<_> = map.keys().cloned().collect();
                        return Err(SimError::Config(format!(
                            "unknown config key `{p}` in `{path}` (valid: {})",
                            keys.join(", ")
                        )));
                    }
                    if last {
                        map.insert(p.to_string(), value);
                        break;
                    }
                    map.get_mut(*p).unwrap()
                }
                Value::Array(arr) => {
                    let idx: usize = p.parse().map_err(|_| SimError::Config(format!("expected index in `{path}`")))?;
                    if idx >= arr.len() {
                        return Err(SimError::Config(format!("index {idx} out of range in `{path}`")));
                    }
                    if last {
                        arr[idx] = value;
                        break;
                    }
                    &mut arr[idx]
                }
                Value::Null => {
                    return Err(SimError::Config(format!("`{path}`: parent is null (disabled)")));
                }
                _ => return Err(SimError::Config(format!("`{path}`: cannot index into a scalar"))),
            };
        }
        *self = serde_json::from_value(tree).map_err(|e| SimError::Config(format!("{path}: {e}")))?;
        Ok(())
    }

    pub fn get(&self, path: &str) -> Option<Value> {
        let tree = serde_json::to_value(self).ok()?;
        let mut node = &tree;
        for p in path.split('.') {
            node = match node {
                Value::Object(m) => m.get(p)?,
                Value::Array(a) => a.get(p.parse::<usize>().ok()?)?,
                _ => return None,
            };
        }
        Some(node.clone())
    }

    pub fn validate(&self) -> SimResult<()> {
        let o = &self.ooo;
        let bad = |m: &str| Err(SimError::Config(m.to_string()));
        if self.cores == 0 {
            return bad("cores must be >= 1");
        }
        if o.fetch_width == 0 || o.rename_width == 0 || o.issue_width == 0 || o.commit_width == 0 {
            return bad("ooo widths must be >= 1");
        }
        if o.rob_size < o.rename_width || o.iq_size == 0 || o.lq_size == 0 || o.sq_size == 0 {
            return bad("ooo window sizes too small");
        }
        if o.int_phys_regs <= 32 || o.fp_phys_regs <= 32 {
            return bad("physical register files must exceed the architectural registers \
                 (int_phys_regs > 32 and fp_phys_regs > 32; RISC-V reserves 31/32, x86 17/16)");
        }
        let i = &self.inorder;
        if i.threads == 0 || i.issue_width == 0 || i.fetch_width == 0 || i.fetch_queue == 0 {
            return bad("inorder threads/widths/queue must be >= 1");
        }
        Ok(())
    }
}

fn merge(dst: &mut Value, src: &Value) {
    match (dst, src) {
        (Value::Object(d), Value::Object(s)) => {
            for (k, v) in s {
                match d.get_mut(k) {
                    Some(dv) if dv.is_object() && v.is_object() => merge(dv, v),
                    _ => {
                        d.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        (d, s) => *d = s.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn presets_roundtrip_and_set() {
        for (p, _) in PRESETS {
            let c = preset(p).unwrap();
            c.validate().unwrap();
            let j = c.to_json();
            assert_eq!(SimConfig::from_json(&j).unwrap(), c);
            let _ = c.to_toml();
        }
        let mut c = SimConfig::default();
        c.set("ooo.rob_size", "256").unwrap();
        assert_eq!(c.ooo.rob_size, 256);
        c.set("bpred.kind", "gshare").unwrap();
        assert_eq!(c.bpred.kind, DirKind::Gshare);
        c.set("mem.l3", "null").unwrap();
        assert!(c.mem.l3.is_none());
        assert!(c.set("ooo.nope", "1").is_err());
        let p = SimConfig::from_partial(serde_json::json!({"preset": "ooo-small", "ooo": {"rob_size": 80}})).unwrap();
        assert_eq!(p.ooo.rob_size, 80);
        assert_eq!(p.ooo.fetch_width, 2);
    }
}
