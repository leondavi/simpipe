//! Simulation configuration: a single serde-serializable tree with named
//! presets, dotted-path overrides (`ooo.rob_size=256`) and JSON/TOML I/O.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bpred::{BpredConfig, DirKind, UpdateAt};
use crate::energy::EnergyConfig;
use crate::mem::{CacheConfig, DramConfig, Inclusion, PhysAlloc, Prefetcher, Replacement};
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
    /// Cycles before the unit accepts another operation of this class, for
    /// partially pipelined units such as radix-16 dividers. 0 = 1 cycle if
    /// `pipelined`, else the whole latency.
    #[serde(default)]
    pub interval: u32,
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
    FuOp { class, latency, pipelined: true, interval: 0 }
}
fn fu_np(class: OpClass, latency: u32) -> FuOp {
    FuOp { class, latency, pipelined: false, interval: 0 }
}

/// Default functional units, scaled by core width.
///
/// Integer and floating-point division (and square root) run on one
/// iterative divider each, separate from the pipelined multipliers and FP
/// units, as in published mobile and desktop cores (a divide blocks only
/// later divides; one divider per issue port). The dividers are listed last so the indices of the other pools
/// (`ooo.fus.N`) stay stable.
pub fn default_fus(alus: u32, muls: u32, fpus: u32, loads: u32, stores: u32) -> Vec<FuPool> {
    use OpClass::*;
    vec![
        FuPool { name: "alu".into(), count: alus, ops: vec![fu(IntAlu, 1), fu(Branch, 1), fu(Jump, 1), fu(Nop, 1)] },
        FuPool { name: "mul".into(), count: muls, ops: vec![fu(IntMul, 3)] },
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
            ],
        },
        FuPool { name: "load".into(), count: loads, ops: vec![fu(Load, 1), fu(Atomic, 1), fu(Prefetch, 1)] },
        FuPool { name: "store".into(), count: stores, ops: vec![fu(Store, 1)] },
        FuPool { name: "system".into(), count: 1, ops: vec![fu(System, 1), fu(Fence, 1)] },
        FuPool { name: "div".into(), count: 1, ops: vec![fu_np(IntDiv, 18)] },
        FuPool { name: "fpdiv".into(), count: 1, ops: vec![fu_np(FpDiv, 12), fu_np(FpSqrt, 16)] },
        // RISC-V vector unit: one pipelined pipe processing one datapath
        // beat per cycle (`vector.datapath_bits`), and an iterative divider.
        FuPool { name: "vec".into(), count: 1, ops: vec![fu(VecAlu, 2), fu(VecMul, 4), fu(VecFp, 4), fu(VecPerm, 3)] },
        FuPool { name: "vecdiv".into(), count: 1, ops: vec![fu_np(VecDiv, 12)] },
    ]
}

/// Custom hardware units of every core (`custom.units`), reached by the
/// RISC-V custom-0 instruction `cx` (see [`crate::ext`]). Always serialized,
/// even when empty, so files that list units pass the unknown-key check.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CustomConfig {
    pub units: Vec<CustomUnit>,
}

/// One custom unit (`custom.units[i]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CustomUnit {
    /// Unique name, `[a-z][a-z0-9_]{0,15}`; also the name of its
    /// functional-unit pool.
    pub name: String,
    /// `funct3` of the custom-0 instruction, 0..=3, unique.
    pub slot: u8,
    /// `builtin:<kind>` or `python:<module>:<qualname>`.
    #[serde(rename = "impl")]
    pub impl_: String,
    /// Free-form parameters, validated by the implementation.
    pub params: serde_json::Map<String, Value>,
    /// Python units: directory put on `sys.path` (relative to the file that
    /// set it).
    pub path: String,
    /// Units per core (1..=64).
    pub count: u32,
    /// Result latency in cycles (>= 1).
    pub latency: u32,
    /// As for [`FuOp`]: fully pipelined, or blocking.
    pub pipelined: bool,
    /// As for [`FuOp`]: cycles between operations (0 = derived).
    pub interval: u32,
    /// The instruction serializes like a fence.
    pub serialize: bool,
    /// Memory traffic model of the unit's gathers and scatters.
    pub mem: CustomMem,
    /// `cached`: an extra throughput cap of the unit's memory port (0 =
    /// none). `bandwidth`: the only memory timing (0 = not timed).
    pub mem_bytes_per_cycle: f64,
    /// Energy per call in pJ (0 = 50 pJ).
    pub energy_pj: f64,
}

impl Default for CustomUnit {
    fn default() -> Self {
        CustomUnit {
            name: String::new(),
            slot: 0,
            impl_: String::new(),
            params: serde_json::Map::new(),
            path: String::new(),
            count: 1,
            latency: 1,
            pipelined: true,
            interval: 0,
            serialize: false,
            mem: CustomMem::Cached,
            mem_bytes_per_cycle: 0.0,
            energy_pj: 0.0,
        }
    }
}

/// How a custom unit's memory accesses are timed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CustomMem {
    /// Gathered and scattered lines go through the core's L1D at issue.
    #[default]
    Cached,
    /// A bandwidth term only (`mem_bytes_per_cycle`); the caches see nothing.
    Bandwidth,
}

/// The optional `[arch]` table of an architecture file: metadata, never
/// part of a configuration.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ArchMeta {
    pub name: String,
    pub description: String,
    /// `cpu` or `gpu`.
    pub kind: String,
    pub author: String,
    pub version: String,
    pub tags: Vec<String>,
}

/// Keys of the `[arch]` table.
const ARCH_META_KEYS: &[&str] = &["name", "description", "kind", "author", "version", "tags"];

/// Remove a top-level `arch` table from a configuration tree. `kind`
/// defaults to `gpu` when the tree's keys are GPU keys, else `cpu`.
///
/// In a TOML file every key after the `[arch]` header belongs to that
/// table, so a file that starts with `[arch]` and then sets `preset = ...`
/// puts `preset` in it. Keys of the table that are not metadata are
/// therefore configuration keys: they move to the top level (a key also set
/// there keeps the top-level value).
pub fn split_arch_meta(mut v: Value) -> (Option<ArchMeta>, Value) {
    let Some(obj) = v.as_object_mut() else { return (None, v) };
    if !obj.get("arch").is_some_and(Value::is_object) {
        return (None, v);
    }
    let Some(Value::Object(mut table)) = obj.remove("arch") else { unreachable!("checked") };
    let extra: Vec<String> = table.keys().filter(|k| !ARCH_META_KEYS.contains(&k.as_str())).cloned().collect();
    for k in extra {
        let val = table.remove(&k).expect("listed");
        obj.entry(k).or_insert(val);
    }
    let raw = Value::Object(table);
    let mut meta: ArchMeta = serde_json::from_value(raw.clone()).unwrap_or_else(|_| ArchMeta {
        // Keep what can be read of a malformed table.
        name: raw.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
        description: raw.get("description").and_then(Value::as_str).unwrap_or_default().to_string(),
        kind: raw.get("kind").and_then(Value::as_str).unwrap_or_default().to_string(),
        ..Default::default()
    });
    if meta.kind.is_empty() {
        meta.kind = if is_gpu_tree(&v) { "gpu" } else { "cpu" }.into();
    }
    (Some(meta), v)
}

/// Whether a (partial) configuration tree describes a GPU: it names a GPU
/// preset or has keys only GPU configurations have.
fn is_gpu_tree(v: &Value) -> bool {
    const GPU_KEYS: &[&str] = &["num_sms", "warp_size", "max_warps_per_sm", "sfu", "ldst", "custom_units", "l2_slices"];
    let preset = v.get("preset").and_then(Value::as_str).unwrap_or("");
    crate::gpu::PRESETS.contains(&preset) || v.as_object().is_some_and(|o| GPU_KEYS.iter().any(|k| o.contains_key(*k)))
}

/// Make the relative `path` of every custom unit in `tree` absolute,
/// relative to `dir` (the current directory when `None`): the units of
/// `custom.units` and those the heterogeneous GPU's overrides declare
/// (`gpu.set`).
fn absolute_unit_paths(tree: &mut Value, dir: Option<&std::path::Path>) {
    let mut absolute = |p: &str| -> Option<String> {
        if p.is_empty() || std::path::Path::new(p).is_absolute() {
            return None;
        }
        let joined = match dir {
            Some(d) => d.join(p),
            None => std::path::PathBuf::from(p),
        };
        std::path::absolute(&joined).ok().map(|abs| abs.to_string_lossy().into_owned())
    };
    if let Some(units) = tree.pointer_mut("/custom/units").and_then(Value::as_array_mut) {
        for u in units {
            let Some(p) = u.get("path").and_then(Value::as_str) else { continue };
            if let Some(abs) = absolute(p) {
                u["path"] = Value::String(abs);
            }
        }
    }
    if let Some(set) = tree.pointer_mut("/gpu/set").and_then(Value::as_array_mut) {
        for kv in set {
            let Some(s) = kv.as_str() else { continue };
            if let Some(new) = crate::hetero::map_setting_unit_paths(s, &mut absolute) {
                *kv = Value::String(new);
            }
        }
    }
}

/// The RISC-V vector unit (the "V" extension).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VectorConfig {
    /// VLEN: bits per vector register (a power of two, 128 to 1024).
    /// Programs see it through `vlenb` and the vl that vsetvli returns.
    pub vlen: u32,
    /// Bits of a vector register the vector unit processes per beat (per
    /// cycle per pipe): `datapath_bits / SEW` elements per cycle. A power of
    /// two from 64 to `vlen`.
    pub datapath_bits: u32,
}

impl Default for VectorConfig {
    fn default() -> Self {
        VectorConfig { vlen: 128, datapath_bits: 128 }
    }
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
    /// Fetch blocks per cycle: each taken branch, and each sequential
    /// crossing of a fetch-block boundary, starts a new block.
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
    /// Committed stores the store buffer writes to the L1D per cycle.
    pub store_drain_width: u32,
    pub int_phys_regs: u32,
    pub fp_phys_regs: u32,
    /// Physical vector registers (RISC-V V reserves 32 architectural ones
    /// per hardware thread). 0 (the default) sizes the file for the thread
    /// count: 32 x `threads` + 32, which is 64 with one thread (see
    /// [`OooConfig::vec_regs`]).
    pub vec_phys_regs: u32,
    /// Extra cycles to redirect fetch after a branch resolves as mispredicted.
    pub mispredict_penalty: u32,
    /// Bubble when a direct branch misses in the BTB (redirect at decode).
    pub decode_redirect_penalty: u32,
    pub mem_dep: MemDepPolicy,
    pub store_forward_latency: u32,
    /// x86: fuse a flag-setting ALU instruction with the conditional branch
    /// that follows it into one rename and commit slot. Only those slots
    /// are saved: the branch keeps its own ROB entry, issue-queue entry and
    /// issue slot.
    pub macro_fusion: bool,
    pub fus: Vec<FuPool>,
    /// After a misprediction, fetch and execute the predicted (wrong) path
    /// until the branch resolves: its micro-ops occupy the window and the
    /// functional units and its loads access the caches. Off: fetch stalls
    /// until the branch resolves.
    pub wrong_path: bool,
    /// Hardware threads sharing the core (simultaneous multithreading,
    /// 1 to 8). Each has its own architectural state, rename map and return
    /// stack; `smt` says how they share the rest.
    pub threads: u32,
    /// How simultaneous threads share the core (with `threads` > 1).
    pub smt: SmtConfig,
}

impl OooConfig {
    /// Physical vector registers: `vec_phys_regs`, or with 0 (automatic)
    /// 32 architectural registers per hardware thread plus 32 to rename.
    pub fn vec_regs(&self) -> u32 {
        if self.vec_phys_regs == 0 {
            32 * self.threads.max(1) + 32
        } else {
            self.vec_phys_regs
        }
    }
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
            store_drain_width: 1,
            int_phys_regs: 180,
            fp_phys_regs: 160,
            vec_phys_regs: 0,
            // With the 5-stage frontend, a mispredicted branch's successor
            // is fetched 11 cycles after the branch, as published for mobile
            // performance-class cores (and used by LLVM's models of them).
            mispredict_penalty: 4,
            decode_redirect_penalty: 2,
            mem_dep: MemDepPolicy::StoreSets,
            // Store-to-load forwarding latency after address generation; about
            // the L1D hit latency, as on contemporary cores.
            store_forward_latency: 4,
            macro_fusion: true,
            fus: default_fus(4, 1, 2, 2, 1),
            wrong_path: false,
            threads: 1,
            smt: SmtConfig::default(),
        }
    }
}

/// How the simultaneous threads of an out-of-order core pick the fetch port.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmtFetchPolicy {
    /// Round-robin among the threads that can fetch this cycle.
    Rr,
    /// The thread with the fewest micro-ops in the front end and the issue
    /// queue (ties in round-robin order), which favours threads that move
    /// through the window quickly.
    Icount,
}

/// How the simultaneous threads share one structure of the core.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmtSharing {
    /// One pool: any thread may take any free entry.
    Shared,
    /// Each thread owns an equal share (`size / threads`, rounded down).
    Partitioned,
}

/// Branch history of simultaneous threads (the prediction tables, BTB and
/// indirect predictor are always shared; return stacks are per thread).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmtBpredHistory {
    /// Each thread keeps its own global, path and predictor histories.
    PerThread,
    /// One history interleaves the outcomes of every thread.
    Shared,
}

/// Simultaneous multithreading of the out-of-order core (`ooo.threads`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SmtConfig {
    pub fetch_policy: SmtFetchPolicy,
    pub bpred_history: SmtBpredHistory,
    pub rob: SmtSharing,
    pub iq: SmtSharing,
    pub lq: SmtSharing,
    pub sq: SmtSharing,
    /// Renaming (physical) registers of every file.
    pub regs: SmtSharing,
    pub store_buffer: SmtSharing,
}

impl Default for SmtConfig {
    fn default() -> Self {
        // Queues that hold instructions in program order are split, the
        // issue queue and the register files are pooled.
        SmtConfig {
            fetch_policy: SmtFetchPolicy::Icount,
            bpred_history: SmtBpredHistory::PerThread,
            rob: SmtSharing::Partitioned,
            iq: SmtSharing::Shared,
            lq: SmtSharing::Partitioned,
            sq: SmtSharing::Partitioned,
            regs: SmtSharing::Shared,
            store_buffer: SmtSharing::Partitioned,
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
    /// Coarse-grained: switch when the current thread stalls or its
    /// `switch_quantum` expires; a switch costs `switch_penalty` cycles.
    Coarse,
    /// ICOUNT: favour the thread with the fewest instructions in flight.
    /// Ties go to the thread that issued last (not round-robin).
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
    /// COARSE: cycles a thread may keep the core while others are ready
    /// (0 = until it stalls).
    pub switch_quantum: u32,
    /// COARSE: issue cycles lost on a thread switch (pipeline drain).
    pub switch_penalty: u32,
    /// Use the branch predictor; otherwise every taken branch flushes.
    pub branch_prediction: bool,
    /// Stage (cycles after issue) at which branches resolve.
    pub branch_resolve_stage: u32,
    pub mispredict_penalty: u32,
    /// Store-buffer entries: a store holds one until its cache write
    /// completes, and stores stall issue while all are busy.
    pub store_buffer: u32,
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
            switch_quantum: 0,
            switch_penalty: 0,
            branch_prediction: true,
            branch_resolve_stage: 2,
            mispredict_penalty: 1,
            store_buffer: 8,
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
    /// Placement of the cores' addresses in physical memory: `identity` or
    /// `random_4k` (pseudo-random 4 KiB frames, deterministic).
    pub phys_alloc: PhysAlloc,
    /// Cache coherence of a multithreaded run on several cores.
    pub coherence: crate::mem::coherence::CoherenceConfig,
    /// On-chip interconnect and L3 slices.
    pub noc: crate::mem::noc::NocConfig,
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
            phys_alloc: PhysAlloc::Identity,
            coherence: Default::default(),
            noc: Default::default(),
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
        SamplingConfig { unit_insts: 10_000, detail_warmup_insts: 5_000, interval_insts: 1_000_000 }
    }
}

/// Default of `sim.max_samples` (65,536 samples, about 3 MB).
pub const DEFAULT_MAX_SAMPLES: u64 = 65_536;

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
    /// Most time-series samples kept (0 = no limit). When a run reaches it,
    /// adjacent samples merge in pairs and the interval doubles, so the
    /// series always covers the whole run in at most this many samples, and
    /// equals the series of a run with the coarser interval.
    pub max_samples: u64,
    /// Per-PC cycle attribution profile.
    pub profile: bool,
    /// Echo program stdout while simulating.
    pub echo_stdout: bool,
    /// Abort if no instruction commits for this many cycles (deadlock guard).
    pub deadlock_cycles: u64,
    /// Stop with an error at the first unimplemented syscall (otherwise it
    /// returns -ENOSYS and is counted in `unknown_syscalls`).
    pub strict_syscalls: bool,
    /// Stop with an error at a load or store to a page the program never
    /// mapped (outside its ELF segments, stack, heap and mmaps), such as a
    /// null or wild pointer, instead of reading zero or creating the page.
    pub strict_memory: bool,
    /// Stop with an error when a program's memory exceeds this many MiB
    /// (pages it has written, per hardware thread; 0 = no limit), instead of
    /// exhausting the host's memory. The files it writes share the limit:
    /// a write beyond it fails with `ENOSPC`.
    pub max_guest_mem_mb: u64,
    pub sampling: SamplingConfig,
    /// Run the (single) program as one multithreaded process: the threads it
    /// creates with `clone` (pthreads) share its memory and are scheduled
    /// onto every hardware context (`cores` x `inorder.threads` or `ooo.threads`). Off: every
    /// hardware context runs its own copy of a program.
    pub multithreaded: bool,
    /// Multithreaded processes: instructions a thread may run before it is
    /// preempted in favour of a ready thread (round robin, when there are
    /// more runnable threads than hardware contexts). 0 = never preempt.
    pub thread_quantum: u64,
    /// Multithreaded processes: where a runnable thread goes when several
    /// hardware contexts are idle (`spread` over the cores first, or
    /// `compact`: fill a core's hardware contexts first).
    pub thread_placement: crate::threads::ThreadPlacement,
    /// Multithreaded processes: operating-system costs in cycles (timing
    /// runs; all zero by default).
    pub os: crate::threads::OsCosts,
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
            max_samples: DEFAULT_MAX_SAMPLES,
            profile: false,
            echo_stdout: false,
            deadlock_cycles: 1_000_000,
            strict_syscalls: false,
            strict_memory: false,
            max_guest_mem_mb: 8192,
            sampling: SamplingConfig::default(),
            multithreaded: false,
            thread_quantum: crate::threads::DEFAULT_QUANTUM,
            thread_placement: Default::default(),
            os: Default::default(),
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
    /// Core clock in GHz: converts cycles to time in reports and in the time
    /// programs read (`crate::guest_time`), and the DRAM timings (counted at
    /// `mem.dram.clock_ghz`) to core cycles.
    pub freq_ghz: f64,
    pub ooo: OooConfig,
    pub inorder: InOrderConfig,
    pub bpred: BpredConfig,
    pub mem: MemConfig,
    pub sim: SimControl,
    /// A GPU driven by the program (heterogeneous mode, see `hetero`).
    pub gpu: crate::hetero::HeteroConfig,
    /// Energy and power model (`energy.*`).
    pub energy: EnergyConfig,
    pub vector: VectorConfig,
    /// Custom hardware units (`custom.units`, see [`crate::ext`]).
    pub custom: CustomConfig,
}

impl Default for SimConfig {
    fn default() -> Self {
        preset("ooo-medium").unwrap()
    }
}

pub const PRESETS: &[(&str, &str)] = &[
    ("inorder-scalar", "Scalar in-order pipeline, 4 execute stages, bimodal predictor (classic 5-stage RISC)"),
    ("inorder-dual", "Dual-issue in-order core with gshare (embedded application class)"),
    ("simpipe-mt", "Original simpipe: 4-thread fine-grained MT in-order barrel, EVENT policy, no prediction"),
    ("ooo-small", "2-wide out-of-order, 64-entry ROB (efficiency core class)"),
    ("ooo-medium", "4-wide out-of-order, 192-entry ROB, TAGE (mobile performance class)"),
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
        gpu: Default::default(),
        energy: EnergyConfig::default(),
        vector: VectorConfig::default(),
        custom: CustomConfig::default(),
    };
    let mut c = base;
    match name {
        "ooo-medium" => {
            // Mobile performance class: 4-cycle load-to-use (1 AGU cycle +
            // 3-cycle L1D);
            // store-to-load forwarding is no slower than an L1D hit.
            c.mem.l1d.hit_latency = 3;
            c.ooo.store_forward_latency = 3;
            // Mobile performance-class BTBs: a 16-entry first level redirects
            // with no bubble; the larger second and main levels are slower
            // (published core disclosures). One bubble models both.
            c.bpred.btb_l0_entries = 16;
            c.bpred.btb_bubble = 1;
        }
        "ooo-small" => {
            c.ooo = OooConfig {
                fetch_width: 2,
                fetch_block_bytes: 16,
                fetch_buffer: 16,
                // 4 + 4 + 2 = 10-cycle mispredict loop (efficiency-class cores:
                // 10 in LLVM's scheduling models).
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
            // Efficiency-class BTBs: 32 entries with zero-bubble taken
            // branches, then one taken branch every three cycles (published
            // microbenchmark measurements of efficiency-class cores).
            c.bpred.btb_l0_entries = 32;
            c.bpred.btb_bubble = 2;
            c.mem.l2.as_mut().unwrap().size_kb = 256;
            c.mem.l3 = None;
        }
        "ooo-large" => {
            c.ooo = OooConfig {
                fetch_width: 8,
                fetch_block_bytes: 64,
                max_taken_per_cycle: 2,
                fetch_buffer: 64,
                // Deep x86-class frontend (fetch, predecode, decode, micro-op
                // queue, allocate): with a 5-cycle redirect the successor of a
                // mispredicted branch is fetched 17 cycles later (the published
                // best case of modern big cores).
                frontend_latency: 10,
                mispredict_penalty: 5,
                rename_width: 6,
                issue_width: 10,
                commit_width: 8,
                rob_size: 512,
                iq_size: 200,
                lq_size: 192,
                sq_size: 114,
                store_buffer: 32,
                store_drain_width: 2,
                int_phys_regs: 280,
                fp_phys_regs: 332,
                fus: default_fus(5, 2, 4, 3, 2),
                ..OooConfig::default()
            };
            // Modern big-core dividers (published instruction tables): 64-bit
            // integer divide latency 14 to 18, one every 10 cycles; FP64
            // divide latency 13, one every 4 cycles; FP64 square root latency
            // 13, one every 4.5 cycles.
            for p in c.ooo.fus.iter_mut() {
                for op in p.ops.iter_mut() {
                    (op.latency, op.interval) = match op.class {
                        OpClass::IntDiv => (16, 10),
                        OpClass::FpDiv => (13, 4),
                        OpClass::FpSqrt => (13, 5),
                        _ => (op.latency, op.interval),
                    };
                }
            }
            c.mem.l1i.ports = 2;
            c.mem.l1i.size_kb = 64;
            c.bpred.tage_tables = 10;
            c.bpred.tage_table_bits = 11;
            c.bpred.tage_max_history = 640;
            c.bpred.btb_entries = 8192;
            // Modern big cores handle about 128 taken branches back to back; a
            // miss there that hits the next BTB level costs one cycle
            // (published microbenchmark measurements).
            c.bpred.btb_l0_entries = 128;
            c.bpred.btb_bubble = 1;
            c.mem.l1d.size_kb = 48;
            c.mem.l1d.assoc = 12;
            // Modern big-core class: 5-cycle load-to-use (1 AGU cycle + 4-cycle L1D).
            c.mem.l1d.hit_latency = 4;
            c.ooo.store_forward_latency = 4;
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
                store_drain_width: 8,
                int_phys_regs: 4096,
                fp_phys_regs: 4096,
                mispredict_penalty: 0,
                decode_redirect_penalty: 0,
                mem_dep: MemDepPolicy::Oracle,
                fus: default_fus(16, 8, 8, 8, 8),
                ..OooConfig::default()
            };
            // As many dividers as multipliers and FP units (limit study).
            for p in c.ooo.fus.iter_mut().filter(|p| p.name.ends_with("div")) {
                p.count = 8;
            }
            c.mem.l1i.ports = 16;
            c.mem.l1d.ports = 16;
            c.bpred.kind = DirKind::Perfect;
            // Indirect targets learn at once (no training delay).
            c.bpred.update_at = UpdateAt::Fetch;
            c.mem.perfect = true;
        }
        "inorder-scalar" => {
            c.model = CoreModel::InOrder;
            // Branches resolve in EX and the target is fetched next: a
            // 2-cycle misprediction bubble.
            c.inorder = InOrderConfig { fetch_width: 1, branch_resolve_stage: 1, ..InOrderConfig::default() };
            // Classic 5-stage pipeline: address in EX, data in MEM, forwarded
            // to EX: a 2-cycle load-to-use (1 AGU cycle + 1-cycle L1D).
            c.mem.l1d.hit_latency = 1;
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
                // 6 lost fetch cycles per misprediction: embedded
                // application-class cores lose 4 to 8 (core manuals, LLVM).
                branch_resolve_stage: 3,
                mispredict_penalty: 3,
                fus: default_fus(2, 1, 1, 1, 1),
                ..InOrderConfig::default()
            };
            // Embedded application class: 3-cycle load-to-use
            // (1 AGU cycle + 2-cycle L1D).
            c.mem.l1d.hit_latency = 2;
            c.bpred.kind = DirKind::Gshare;
            // A 48-entry first-level BTB gives zero-bubble taken branches,
            // others take 3 cycles (published microbenchmark measurements).
            // The fetch queue hides most of these bubbles.
            c.bpred.btb_l0_entries = 48;
            c.bpred.btb_bubble = 2;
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
                switch_quantum: 0,
                switch_penalty: 0,
                branch_prediction: false,
                branch_resolve_stage: 3,
                mispredict_penalty: 0,
                store_buffer: 8,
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
    /// Hardware threads of each core: `inorder.threads` or `ooo.threads`.
    /// A multithreaded process has `cores` times this many hardware contexts.
    pub fn hw_threads_per_core(&self) -> usize {
        match self.model {
            CoreModel::InOrder => self.inorder.threads as usize,
            CoreModel::Ooo => self.ooo.threads as usize,
        }
    }

    pub fn from_json(s: &str) -> SimResult<Self> {
        let v: Value = serde_json::from_str(s).map_err(|e| SimError::Config(e.to_string()))?;
        let (_, v) = split_arch_meta(v);
        reject_unknown_keys(&v, &serde_json::to_value(SimConfig::default()).unwrap())?;
        serde_json::from_value(v).map_err(|e| SimError::Config(e.to_string()))
    }
    pub fn from_toml(s: &str) -> SimResult<Self> {
        let (_, v) = split_arch_meta(toml_tree(s)?);
        reject_unknown_keys(&v, &serde_json::to_value(SimConfig::default()).unwrap())?;
        serde_json::from_value(v).map_err(|e| SimError::Config(e.to_string()))
    }
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap()
    }
    /// The configuration as TOML. TOML has no null, so a removed cache
    /// level is written `l2 = false` / `l3 = false`, which the TOML readers
    /// take as removed.
    pub fn to_toml(&self) -> String {
        let mut out = toml::to_string_pretty(self).unwrap_or_else(|e| format!("# toml error: {e}"));
        let removed: String = [("l2", &self.mem.l2), ("l3", &self.mem.l3)]
            .iter()
            .filter(|(_, l)| l.is_none())
            .map(|(n, _)| format!("{n} = false\n"))
            .collect();
        if !removed.is_empty() {
            out = out.replacen("\n[mem]\n", &format!("\n[mem]\n{removed}"), 1);
        }
        out
    }

    /// Load from a file (.json or .toml). A file may also contain
    /// `preset = "<name>"` plus partial overrides.
    pub fn from_file(path: &str) -> SimResult<Self> {
        Self::from_file_over(path, "ooo-medium")
    }

    /// Like [`SimConfig::from_file`], merging over preset `base` when the
    /// file names no `preset` of its own.
    pub fn from_file_over(path: &str, base: &str) -> SimResult<Self> {
        let text = crate::hostpath::read_input_string(path, crate::hostpath::MAX_TEXT_BYTES)
            .map_err(|e| SimError::Config(format!("{path}: {e}")))?;
        let v: Value = if crate::hostpath::has_extension(path, "toml") {
            toml_tree(&text).map_err(|e| {
                SimError::Config(format!("{path}: {}", e.to_string().trim_start_matches("config error: ")))
            })?
        } else {
            serde_json::from_str(&text).map_err(|e| SimError::Config(format!("{path}: {e}")))?
        };
        let (_, mut v) = split_arch_meta(v);
        // Python components' directories are relative to the file.
        absolute_unit_paths(&mut v, Some(std::path::Path::new(path).parent().unwrap_or(std::path::Path::new(""))));
        Self::from_partial_over(v, base)
    }

    /// Merge a partial JSON tree (optionally naming a `preset`) over a preset.
    pub fn from_partial(v: Value) -> SimResult<Self> {
        Self::from_partial_over(v, "ooo-medium")
    }

    /// Like [`SimConfig::from_partial`], with preset `base` used when the
    /// tree names no `preset`.
    pub fn from_partial_over(v: Value, base: &str) -> SimResult<Self> {
        let (_, mut v) = split_arch_meta(v);
        absolute_unit_paths(&mut v, None);
        let base_name = v.get("preset").and_then(|p| p.as_str()).unwrap_or(base).to_string();
        let base = preset(&base_name).ok_or_else(|| SimError::Config(format!("unknown preset `{base_name}`")))?;
        let mut tree = serde_json::to_value(&base).unwrap();
        reject_unknown_keys(&v, &tree)?;
        // A DRAM preset in the tree is loaded first; the keys given with it
        // override its values.
        if let Some(name) = v.pointer("/mem/dram/preset").cloned() {
            if let Some(f) = v.get("freq_ghz").cloned() {
                tree["freq_ghz"] = f;
            }
            tree["mem"]["dram"]["preset"] = name;
            crate::mem::dram_presets::after_set(&mut tree, "mem.dram.preset")?;
        }
        merge(&mut tree, &v);
        if let Some(o) = tree.as_object_mut() {
            o.remove("preset");
        }
        serde_json::from_value(tree).map_err(|e| SimError::Config(e.to_string()))
    }

    /// Set a value by dotted path, e.g. `ooo.rob_size` = `256`,
    /// `mem.l2` = `null`, `bpred.kind` = `gshare`. The value is parsed as
    /// with [`parse_setting`]. Setting `mem.dram.preset` loads that DRAM
    /// technology into the DRAM keys.
    pub fn set(&mut self, path: &str, value: &str) -> SimResult<()> {
        self.set_value(path, parse_setting(value))
    }

    /// Apply a list of `(path, value)` overrides with [`SimConfig::set`]:
    /// those that set a prefetcher's `kind` (or a whole prefetcher) first,
    /// then the others in their order, so a prefetcher parameter in the
    /// list applies to the new kind wherever it appears (see
    /// [`crate::mem::prefetch::kind_first`]). A parameter the new kind does
    /// not have is an error.
    pub fn set_all<K: AsRef<str>, V: AsRef<str>>(&mut self, pairs: &[(K, V)]) -> SimResult<()> {
        let mut order: Vec<&(K, V)> = pairs.iter().collect();
        crate::mem::prefetch::kind_first(&mut order, |kv| kv.0.as_ref());
        for (k, v) in order {
            self.set(k.as_ref().trim(), v.as_ref().trim())?;
        }
        Ok(())
    }

    pub fn set_value(&mut self, path: &str, value: Value) -> SimResult<()> {
        let mut tree = serde_json::to_value(&*self).unwrap();
        let kind_of = crate::mem::prefetch::kind_target(path);
        let old_kind = kind_of
            .as_ref()
            .and_then(|p| tree.pointer(&format!("{p}/kind")))
            .and_then(Value::as_str)
            .map(str::to_string);
        let mut node = &mut tree;
        let parts: Vec<&str> = path.split('.').collect();
        for (i, p) in parts.iter().enumerate() {
            let last = i == parts.len() - 1;
            node = match node {
                Value::Object(map) => {
                    if !map.contains_key(*p) {
                        if i > 0 && parts[i - 1] == "prefetcher" && map.contains_key("kind") {
                            return Err(SimError::Config(crate::mem::prefetch::unknown_param(path, p, map)));
                        }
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
        crate::mem::dram_presets::after_set(&mut tree, path)?;
        if let Some(p) = &kind_of {
            crate::mem::prefetch::after_kind_set(&mut tree, p, old_kind.as_deref());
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

    /// Check every parameter and report all problems at once, each with its
    /// dotted path, instead of silently clamping degenerate values.
    pub fn validate(&self) -> SimResult<()> {
        let mut errs: Vec<String> = Vec::new();
        let mut need = |ok: bool, msg: String| {
            if !ok {
                errs.push(msg);
            }
        };
        need(self.cores >= 1, "cores must be >= 1".into());
        need(
            self.sim.max_samples != 1,
            "sim.max_samples must be 0 (no limit) or at least 2 (adjacent samples merge in pairs)".into(),
        );
        // Cores and hardware threads get disjoint address-space tags in bits 48..56 and 56..64.
        need(self.cores <= 256, format!("cores must be <= 256 (got {})", self.cores));
        need(self.freq_ghz.is_finite() && self.freq_ghz > 0.0, format!("freq_ghz must be > 0 (got {})", self.freq_ghz));
        let o = &self.ooo;
        for (k, v) in [
            ("fetch_width", o.fetch_width),
            ("rename_width", o.rename_width),
            ("issue_width", o.issue_width),
            ("commit_width", o.commit_width),
            ("iq_size", o.iq_size),
            ("lq_size", o.lq_size),
            ("sq_size", o.sq_size),
            ("store_buffer", o.store_buffer),
            ("store_drain_width", o.store_drain_width),
            ("max_taken_per_cycle", o.max_taken_per_cycle),
        ] {
            need(v >= 1, format!("ooo.{k} must be >= 1"));
        }
        // Structures allocated up front: beyond these sizes a typo would
        // exhaust host memory (or take minutes to allocate) instead of
        // failing with a message.
        for (k, v) in [
            ("ooo.rob_size", o.rob_size),
            ("ooo.iq_size", o.iq_size),
            ("ooo.lq_size", o.lq_size),
            ("ooo.sq_size", o.sq_size),
            ("ooo.store_buffer", o.store_buffer),
            ("ooo.fetch_buffer", o.fetch_buffer),
            ("inorder.fetch_queue", self.inorder.fetch_queue),
            ("inorder.store_buffer", self.inorder.store_buffer),
            ("ooo.int_phys_regs", o.int_phys_regs),
            ("ooo.fp_phys_regs", o.fp_phys_regs),
            ("ooo.vec_phys_regs", o.vec_phys_regs),
        ] {
            need(v <= MAX_QUEUE, format!("{k} must be <= {MAX_QUEUE} (got {v})"));
        }
        need(
            self.sim.max_samples <= MAX_SAMPLES,
            format!("sim.max_samples must be <= {MAX_SAMPLES} (got {})", self.sim.max_samples),
        );
        need(o.fetch_buffer >= o.fetch_width, "ooo.fetch_buffer must be >= ooo.fetch_width".into());
        need(o.rob_size >= o.rename_width.max(1), "ooo.rob_size must be >= ooo.rename_width".into());
        need(
            o.fetch_block_bytes >= 4 && o.fetch_block_bytes.is_power_of_two(),
            format!("ooo.fetch_block_bytes must be a power of two >= 4 (got {})", o.fetch_block_bytes),
        );
        need(
            o.int_phys_regs > 32 && o.fp_phys_regs > 32,
            "ooo.int_phys_regs and ooo.fp_phys_regs must exceed the architectural registers (> 32; \
             RISC-V reserves 31/32, x86 17/16)"
                .into(),
        );
        // RISC-V reserves 32 architectural vector registers, and one micro-op
        // can write as many vector registers as it has destinations (a vector
        // load piece writes two): fewer free registers could never rename it.
        let min_vec = 32 + crate::types::MicroOp::default().dsts.len() as u32;
        need(
            o.vec_phys_regs == 0 || o.vec_phys_regs >= min_vec,
            format!(
                "ooo.vec_phys_regs must be >= {min_vec} (32 architectural + 2 per micro-op; got {})",
                o.vec_phys_regs
            ),
        );
        check_fus("ooo.fus", &o.fus, &mut errs);
        check_smt(o, &mut errs);
        let i = &self.inorder;
        for (k, v) in [
            ("threads", i.threads),
            ("fetch_width", i.fetch_width),
            ("issue_width", i.issue_width),
            ("execute_stages", i.execute_stages),
        ] {
            if v == 0 {
                errs.push(format!("inorder.{k} must be >= 1"));
            }
        }
        if i.threads > 256 {
            errs.push(format!("inorder.threads must be <= 256 (got {})", i.threads));
        }
        if i.store_buffer == 0 {
            errs.push("inorder.store_buffer must be >= 1".into());
        }
        if i.fetch_queue < i.fetch_width.max(1) {
            errs.push("inorder.fetch_queue must be >= inorder.fetch_width (fetch could never proceed)".into());
        }
        check_fus("inorder.fus", &i.fus, &mut errs);
        let b = &self.bpred;
        for (k, v, lo, hi) in [
            ("table_bits", b.table_bits, 1, 24),
            ("history_bits", b.history_bits, 1, 63),
            ("indirect_bits", b.indirect_bits, 2, 20),
            ("tage_tables", b.tage_tables, 1, 16),
            ("tage_table_bits", b.tage_table_bits, 1, 24),
            ("tage_tag_bits", b.tage_tag_bits, 4, 16),
            ("tage_tag_spread", b.tage_tag_spread, 0, 8),
            ("btb_assoc", b.btb_assoc, 1, 64),
            ("ras_entries", b.ras_entries, 1, 1 << 16),
        ] {
            if !(lo..=hi).contains(&v) {
                errs.push(format!("bpred.{k} must be in {lo}..={hi} (got {v})"));
            }
        }
        for (k, v, hi) in [
            ("btb_entries", b.btb_entries, 1 << 20),
            ("btb_l0_entries", b.btb_l0_entries, 4096),
            ("tage_max_history", b.tage_max_history, 1 << 16),
        ] {
            if v > hi {
                errs.push(format!("bpred.{k} must be <= {hi} (got {v})"));
            }
        }
        if b.btb_entries < b.btb_assoc.max(1) {
            errs.push(format!("bpred.btb_entries must be >= bpred.btb_assoc (got {})", b.btb_entries));
        }
        for (k, v, lo, hi) in [
            ("perceptron_tables", b.perceptron_tables, 1, 32),
            ("perceptron_table_bits", b.perceptron_table_bits, 4, 16),
            ("perceptron_history", b.perceptron_history, 1, 256),
            ("loop_bits", b.loop_bits, 1, 12),
            ("sc_tables", b.sc_tables, 1, 8),
            ("sc_table_bits", b.sc_table_bits, 4, 16),
            ("ittage_tables", b.ittage_tables, 1, 16),
            ("ittage_table_bits", b.ittage_table_bits, 4, 20),
            ("ittage_tag_bits", b.ittage_tag_bits, 4, 16),
            ("ittage_max_history", b.ittage_max_history, 8, 4096),
        ] {
            if !(lo..=hi).contains(&v) {
                errs.push(format!("bpred.{k} must be in {lo}..={hi} (got {v})"));
            }
        }
        if b.perceptron_history < b.perceptron_tables || b.perceptron_history > 16 * b.perceptron_tables {
            errs.push(format!(
                "bpred.perceptron_history must be between bpred.perceptron_tables and 16 x bpred.perceptron_tables \
                 (history segments are 1 to 32 bits; got {} bits for {} tables)",
                b.perceptron_history, b.perceptron_tables
            ));
        }
        let m = &self.mem;
        check_cache("mem.l1i", &m.l1i, &mut errs);
        check_cache("mem.l1d", &m.l1d, &mut errs);
        for (k, c) in [("mem.l1i", &m.l1i), ("mem.l1d", &m.l1d)] {
            if c.inclusion != Inclusion::NonInclusive {
                errs.push(format!("{k}.inclusion must be non_inclusive (an L1 has no level above it)"));
            }
        }
        if let Some(c) = &m.l2 {
            check_cache("mem.l2", c, &mut errs);
        }
        if let Some(c) = &m.l3 {
            check_cache("mem.l3", c, &mut errs);
        }
        // Each core has its own L1s and L2; the L3 is shared.
        let private: u64 = [Some(&m.l1i), Some(&m.l1d), m.l2.as_ref()].into_iter().flatten().map(cache_lines).sum();
        let lines = private.saturating_mul(self.cores as u64) + m.l3.as_ref().map_or(0, cache_lines);
        if lines > MAX_TOTAL_CACHE_LINES {
            errs.push(format!(
                "the caches of all {} cores hold {lines} lines together (size_kb x 1024 / line_bytes, the L1s and \
                 L2 once per core); at most {MAX_TOTAL_CACHE_LINES} (4 GiB of 64-byte lines)",
                self.cores
            ));
        }
        // The largest transfer the DRAM serves: a line of any cache level
        // (or of an attached GPU, which shares the DRAM).
        let gpu_line = self.gpu.gpu_config().ok().flatten().map_or(0, |g| g.l1.line_bytes.max(g.l2.line_bytes));
        let line = [Some(&m.l1i), Some(&m.l1d), m.l2.as_ref(), m.l3.as_ref()]
            .into_iter()
            .flatten()
            .map(|c| c.line_bytes)
            .fold(gpu_line, u32::max)
            .min(MAX_LINE_BYTES); // (a longer line has its own error)
        check_dram("mem.dram", &m.dram, line, &mut errs);
        check_dram_clock("mem.dram", &m.dram, line, "freq_ghz", self.freq_ghz, &mut errs);
        crate::mem::coherence::check(self, &mut errs);
        crate::energy::check("energy", &self.energy, &crate::energy::cpu_params(self), &mut errs);
        let v = &self.vector;
        let vlen_ok = (128..=1024).contains(&v.vlen) && v.vlen.is_power_of_two();
        if !vlen_ok {
            errs.push(format!("vector.vlen must be a power of two from 128 to 1024 (got {})", v.vlen));
        }
        let dp_max = if vlen_ok { v.vlen } else { 1024 };
        if !(64..=dp_max).contains(&v.datapath_bits) || !v.datapath_bits.is_power_of_two() {
            errs.push(format!(
                "vector.datapath_bits must be a power of two from 64 to vector.vlen (got {})",
                v.datapath_bits
            ));
        }
        let sp = &self.sim.sampling;
        if sp.unit_insts == 0 {
            errs.push("sim.sampling.unit_insts must be >= 1".into());
        }
        if sp.interval_insts == 0 {
            errs.push("sim.sampling.interval_insts must be >= 1".into());
        }
        if self.sim.multithreaded {
            for (k, set) in [
                ("sim.warmup_insts", self.sim.warmup_insts > 0),
                ("sim.fast_forward_insts", self.sim.fast_forward_insts > 0),
                ("sim.roi_only", self.sim.roi_only),
            ] {
                if set {
                    errs.push(format!("{k} is not supported with sim.multithreaded"));
                }
            }
        }
        let os = &self.sim.os;
        for (k, v) in [
            ("syscall_cycles", os.syscall_cycles),
            ("context_switch_cycles", os.context_switch_cycles),
            ("futex_wake_cycles", os.futex_wake_cycles),
        ] {
            if v > crate::threads::OsCosts::MAX {
                errs.push(format!("sim.os.{k} must be <= {} cycles (got {v})", crate::threads::OsCosts::MAX));
            }
        }
        if let Err(e) = self.gpu.gpu_config() {
            // The message without its own `config error: ` (this one has it).
            let m = match e {
                SimError::Config(m) => m,
                e => e.to_string(),
            };
            errs.push(format!("gpu: {m}"));
        }
        check_custom(self, &mut errs);
        if errs.is_empty() {
            Ok(())
        } else {
            Err(SimError::Config(errs.join("; ")))
        }
    }
}

/// The value of a `KEY=VALUE` override: JSON where it parses (`256`,
/// `null`, `[...]`), else the text as a string (`gshare`).
///
/// A list or object that is not valid JSON only because of single
/// backslashes (a Windows path written as is, `"path":"C:\Users\me"`) is
/// read with every backslash taken literally. Text that is valid JSON is
/// read as JSON, so `"C:\new"` holds a newline: forward slashes
/// (`C:/Users/me`) or doubled backslashes are the unambiguous spellings of
/// a Windows path.
pub fn parse_setting(text: &str) -> Value {
    if let Ok(v) = serde_json::from_str(text) {
        return v;
    }
    if text.starts_with(['[', '{']) && text.contains('\\') {
        if let Ok(v) = serde_json::from_str(&text.replace('\\', "\\\\")) {
            return v;
        }
    }
    Value::String(text.to_string())
}

/// Most units of one custom unit (`custom.units[i].count`).
pub const MAX_CUSTOM_COUNT: u32 = 64;

/// A custom unit name: `[a-z][a-z0-9_]{0,15}`.
pub fn valid_unit_name(s: &str) -> bool {
    let b = s.as_bytes();
    (1..=16).contains(&b.len())
        && b[0].is_ascii_lowercase()
        && b.iter().all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_')
}

/// A Python implementation reference: `python:<module>:<qualname>`, both
/// dotted identifiers.
pub fn valid_python_impl(s: &str) -> bool {
    let ident = |p: &str| {
        let mut c = p.chars();
        c.next().is_some_and(|f| f.is_alphabetic() || f == '_') && c.all(|ch| ch.is_alphanumeric() || ch == '_')
    };
    let dotted = |p: &str| !p.is_empty() && p.split('.').all(ident);
    match s.strip_prefix("python:").and_then(|r| r.split_once(':')) {
        Some((m, q)) => dotted(m) && dotted(q),
        None => false,
    }
}

/// The checks of `custom.units` (see [`crate::ext`]).
fn check_custom(c: &SimConfig, errs: &mut Vec<String>) {
    let units = &c.custom.units;
    if units.is_empty() {
        return;
    }
    if units.len() > 4 {
        errs.push(format!("custom.units has {} units; at most 4 (one per slot 0..=3)", units.len()));
    }
    if c.sim.multithreaded {
        errs.push("custom units are not supported with sim.multithreaded in this version".into());
    }
    for (path, fus) in [("ooo.fus", &c.ooo.fus), ("inorder.fus", &c.inorder.fus)] {
        for (k, p) in fus.iter().enumerate() {
            if p.ops.iter().any(|o| o.class.is_custom()) {
                errs.push(format!(
                    "{path}.{k} ({}) serves a custom* class: the timing of custom units is set in custom.units",
                    p.name
                ));
            }
        }
    }
    let pools = match c.model {
        CoreModel::Ooo => &c.ooo.fus,
        CoreModel::InOrder => &c.inorder.fus,
    };
    for (i, u) in units.iter().enumerate() {
        let at = format!("custom.units.{i}");
        if !valid_unit_name(&u.name) {
            errs.push(format!("{at}.name `{}` must match [a-z][a-z0-9_]{{0,15}}", u.name));
        }
        if units[..i].iter().any(|o| o.name == u.name) {
            errs.push(format!("{at}.name `{}` is used by another unit", u.name));
        }
        if pools.iter().any(|p| p.name == u.name) {
            errs.push(format!("{at}.name `{}` is the name of a functional-unit pool", u.name));
        }
        if u.slot > 3 {
            errs.push(format!("{at}.slot ({}) must be 0..=3", u.slot));
        } else if units[..i].iter().any(|o| o.slot == u.slot) {
            errs.push(format!("{at}.slot {} is used by another unit", u.slot));
        }
        if let Some(kind) = u.impl_.strip_prefix("builtin:") {
            if !crate::ext::BUILTIN_CPU_KINDS.contains(&kind) {
                errs.push(format!(
                    "{at}.impl `{}`: unknown built-in unit (built-in: {})",
                    u.impl_,
                    crate::ext::BUILTIN_CPU_KINDS.join(", ")
                ));
            } else if let Err(e) = crate::ext::builtin_cpu_unit(u, 0) {
                errs.push(e.to_string().trim_start_matches("config error: ").to_string());
            }
        } else if u.impl_.starts_with("python:") {
            if !valid_python_impl(&u.impl_) {
                errs.push(format!("{at}.impl `{}` must be python:<module>:<qualname>", u.impl_));
            }
        } else {
            errs.push(format!("{at}.impl `{}` must be builtin:<kind> or python:<module>:<qualname>", u.impl_));
        }
        if u.count == 0 || u.count > MAX_CUSTOM_COUNT {
            errs.push(format!("{at}.count must be in 1..={MAX_CUSTOM_COUNT} (got {})", u.count));
        }
        if u.latency == 0 || u.latency > 1 << 20 {
            errs.push(format!("{at}.latency must be in 1..={} (got {})", 1 << 20, u.latency));
        }
        if u.interval > 1 << 20 {
            errs.push(format!("{at}.interval must be <= {} (got {})", 1 << 20, u.interval));
        }
        for (k, v) in [("mem_bytes_per_cycle", u.mem_bytes_per_cycle), ("energy_pj", u.energy_pj)] {
            if !v.is_finite() || v < 0.0 {
                errs.push(format!("{at}.{k} must be >= 0 (got {v})"));
            }
        }
    }
}

/// Largest queue, buffer, window or register file accepted (entries).
const MAX_QUEUE: u32 = 1 << 16;
/// Largest `sim.max_samples` other than 0 (no limit).
pub const MAX_SAMPLES: u64 = 1 << 20;
/// Largest cache (`size_kb`): 1 GiB.
pub const MAX_CACHE_KB: u32 = 1 << 20;
/// Most lines in one cache (each costs host memory): 1 GiB of 64-byte lines.
pub const MAX_CACHE_LINES: u64 = 1 << 24;
/// Most lines in all the caches of a machine together.
pub const MAX_TOTAL_CACHE_LINES: u64 = 1 << 26;
/// Largest associativity of a cache.
pub const MAX_CACHE_WAYS: u32 = 1 << 16;
/// Largest MSHR count and port count of a cache (1 << 20 stands for
/// "never limits" in latency studies).
pub const MAX_CACHE_MSHRS: u32 = 1 << 20;
/// Longest cache line (bytes).
pub const MAX_LINE_BYTES: u32 = 4096;
/// Most DRAM channels, and banks per channel.
pub const MAX_DRAM_CHANNELS: u32 = 64;
pub const MAX_DRAM_BANKS: u32 = 1024;
/// Most units in one functional-unit pool.
pub const MAX_FU_COUNT: u32 = 1024;

/// Lines of a cache (`size_kb x 1024 / line_bytes`).
pub fn cache_lines(c: &CacheConfig) -> u64 {
    c.size_kb as u64 * 1024 / c.line_bytes.max(1) as u64
}

/// Simultaneous multithreading of the out-of-order core: the thread count,
/// and a share of at least one entry of every partitioned structure.
fn check_smt(o: &OooConfig, errs: &mut Vec<String>) {
    let n = o.threads;
    if !(1..=8).contains(&n) {
        errs.push(format!("ooo.threads must be in 1..=8 (got {n})"));
        return;
    }
    if n == 1 {
        return;
    }
    // Every thread keeps its architectural registers out of the files (up
    // to 32 per file), and a micro-op renames up to two of them.
    for (k, v) in [("int_phys_regs", o.int_phys_regs), ("fp_phys_regs", o.fp_phys_regs)] {
        let min = 32 * n + 2 * if o.smt.regs == SmtSharing::Partitioned { n } else { 1 };
        if v < min {
            errs.push(format!(
                "ooo.{k} must be >= {min} with ooo.threads = {n} (32 architectural registers per thread plus 2 to \
                 rename{}; got {v}): a file sized for one thread is too small, set for example -s ooo.{k}={}",
                if o.smt.regs == SmtSharing::Partitioned { " in each thread's share" } else { "" },
                min.max(v + 32 * (n - 1))
            ));
        }
    }
    let s = &o.smt;
    for (k, size, sharing) in [
        ("rob_size", o.rob_size, s.rob),
        ("iq_size", o.iq_size, s.iq),
        ("lq_size", o.lq_size, s.lq),
        ("sq_size", o.sq_size, s.sq),
        ("store_buffer", o.store_buffer, s.store_buffer),
    ] {
        if sharing == SmtSharing::Partitioned && size < n {
            errs.push(format!(
                "ooo.{k} must be >= ooo.threads ({n}) when it is partitioned (each thread needs one entry; got {size})"
            ));
        }
    }
}

fn check_fus(path: &str, fus: &[FuPool], errs: &mut Vec<String>) {
    if fus.is_empty() {
        errs.push(format!("{path} must define at least one functional-unit pool"));
    }
    for (k, p) in fus.iter().enumerate() {
        if p.count == 0 || p.count > MAX_FU_COUNT {
            errs.push(format!("{path}.{k}.count ({}) must be in 1..={MAX_FU_COUNT} (got {})", p.name, p.count));
        }
        if p.ops.is_empty() {
            errs.push(format!("{path}.{k}.ops ({}) must list at least one op class", p.name));
        }
        for (j, op) in p.ops.iter().enumerate() {
            if op.latency == 0 {
                errs.push(format!("{path}.{k}.ops.{j}.latency ({} {}) must be >= 1", p.name, op.class));
            }
        }
    }
}

/// Validate one cache level (shared with the GPU configuration).
pub fn check_cache(path: &str, c: &CacheConfig, errs: &mut Vec<String>) {
    if c.size_kb == 0 {
        errs.push(format!("{path}.size_kb must be >= 1"));
    }
    if c.assoc == 0 {
        errs.push(format!("{path}.assoc must be >= 1"));
    }
    if c.line_bytes < 4 || !c.line_bytes.is_power_of_two() {
        errs.push(format!("{path}.line_bytes must be a power of two >= 4 (got {})", c.line_bytes));
    }
    if c.size_kb > 0 && c.assoc > 0 && (c.size_kb as u64 * 1024) < c.assoc as u64 * c.line_bytes.max(1) as u64 {
        errs.push(format!("{path}: size_kb too small for assoc x line_bytes (less than one set)"));
    }
    if c.mshrs == 0 {
        errs.push(format!("{path}.mshrs must be >= 1"));
    }
    if c.ports == 0 {
        errs.push(format!("{path}.ports must be >= 1"));
    }
    // The tag array is allocated up front.
    if c.size_kb > MAX_CACHE_KB {
        errs.push(format!("{path}.size_kb must be <= {MAX_CACHE_KB} (1 GiB; got {})", c.size_kb));
    } else if c.line_bytes > 0 && cache_lines(c) > MAX_CACHE_LINES {
        errs.push(format!(
            "{path} holds {} lines (size_kb x 1024 / line_bytes); at most {MAX_CACHE_LINES} (1 GiB of 64-byte lines)",
            cache_lines(c)
        ));
    }
    if c.line_bytes > MAX_LINE_BYTES {
        errs.push(format!("{path}.line_bytes must be <= {MAX_LINE_BYTES} (got {})", c.line_bytes));
    }
    // A write-validate level keeps the valid bytes of a partly written line
    // in a 128-bit mask, which a write-back carries down byte by byte.
    if c.write_miss == crate::mem::WriteMiss::Validate && c.line_bytes > 128 {
        errs.push(format!(
            "{path}.line_bytes must be <= 128 with write_miss = \"validate\", which tracks the valid bytes of each \
             line (got {}; use write_miss = \"fetch\" or \"no_allocate\" for longer lines)",
            c.line_bytes
        ));
    }
    for (k, v, max) in
        [("assoc", c.assoc, MAX_CACHE_WAYS), ("mshrs", c.mshrs, MAX_CACHE_MSHRS), ("ports", c.ports, MAX_CACHE_MSHRS)]
    {
        if v > max {
            errs.push(format!("{path}.{k} must be <= {max} (got {v})"));
        }
    }
    if crate::mem::replacement::find(c.replacement.name()).is_none() {
        errs.push(format!(
            "{path}.replacement: unknown policy `{}` (valid: {})",
            c.replacement.name(),
            crate::mem::replacement::names().join(", ")
        ));
    }
    let line = c.line_bytes.max(4).next_power_of_two();
    let ways = c.assoc.max(1) as usize;
    let sets = (c.size_kb.max(1) as usize * 1024 / line as usize / ways).max(1);
    let g = crate::mem::replacement::Geometry { sets, ways, line_bytes: line };
    if let Err(e) = crate::mem::prefetch::build(&c.prefetcher, &g) {
        let sep = if e.starts_with("unknown") { ": " } else { "." };
        errs.push(format!("{path}.prefetcher{sep}{e}"));
    }
}

/// The longest time one access can keep a bank busy between two refreshes,
/// in the units of `d`'s timings: the refresh itself (tRFC), the activate
/// (tRCD), the column slot (`max(t_ccd, burst)`) and the wait before the
/// precharge (tRTP after a read, CWL + burst + tWR after a write), or tRAS
/// if that is longer, and the precharge (tRP). `burst` is the transfer
/// time of `access_bytes`. The controller places every row cycle inside one
/// refresh interval, so `t_refi` must exceed this. Returns the cycle and
/// the burst.
pub fn dram_row_cycle(d: &DramConfig, access_bytes: u32) -> (u64, u64) {
    let burst = (access_bytes.max(1) as f64 / d.bytes_per_cycle.max(0.01)).ceil() as u64;
    let col = (d.t_ccd as u64).max(burst);
    let pre = (d.t_rtp as u64).max(d.t_cwl as u64 + burst + d.t_wr as u64);
    (d.t_rfc as u64 + d.t_rcd as u64 + (d.t_ras as u64).max(col + pre) + d.t_rp as u64, burst)
}

/// Validate the DRAM model (shared with the GPU configuration);
/// `access_bytes` is the largest transfer it serves (a cache line).
pub fn check_dram(path: &str, d: &DramConfig, access_bytes: u32, errs: &mut Vec<String>) {
    for (k, v) in [("channels", d.channels), ("banks", d.banks), ("t_ccd", d.t_ccd), ("write_queue", d.write_queue)] {
        if v == 0 {
            errs.push(format!("{path}.{k} must be >= 1"));
        }
    }
    // Per-channel and per-bank state is allocated up front.
    for (k, v, max) in [
        ("channels", d.channels, MAX_DRAM_CHANNELS),
        ("banks", d.banks, MAX_DRAM_BANKS),
        ("write_queue", d.write_queue, MAX_QUEUE),
    ] {
        if v > max {
            errs.push(format!("{path}.{k} must be <= {max} (got {v})"));
        }
    }
    if !(d.bytes_per_cycle.is_finite() && d.bytes_per_cycle >= 1.0) {
        errs.push(format!("{path}.bytes_per_cycle must be >= 1 (got {})", d.bytes_per_cycle));
    }
    if d.interleave_bytes < 64 || !d.interleave_bytes.is_power_of_two() {
        errs.push(format!("{path}.interleave_bytes must be a power of two >= 64 (got {})", d.interleave_bytes));
    }
    if d.row_bytes < d.interleave_bytes.max(64) || !d.row_bytes.is_power_of_two() {
        errs.push(format!("{path}.row_bytes must be a power of two >= interleave_bytes (got {})", d.row_bytes));
    }
    if d.t_refi != 0 && d.bytes_per_cycle.is_finite() && d.bytes_per_cycle >= 1.0 {
        let (row_cycle, burst) = dram_row_cycle(d, access_bytes);
        if (d.t_refi as u64) <= row_cycle {
            errs.push(format!(
                "{path}.t_refi must be 0 (no refresh) or longer than a refresh plus the longest row cycle, t_rfc + \
                 t_rcd + max(t_ras, max(t_ccd, burst) + max(t_rtp, t_cwl + burst + t_wr)) + t_rp = {row_cycle} \
                 (burst = {burst} cycles for a {access_bytes}-byte line; got {}): lower the timings or raise t_refi",
                d.t_refi
            ));
        }
    }
    if !crate::mem::DRAM_PRESET_NAMES.contains(&d.preset.as_str()) {
        errs.push(format!(
            "{path}.preset must be one of {} (got `{}`)",
            crate::mem::DRAM_PRESET_NAMES.join(", "),
            d.preset
        ));
    }
    if !(d.clock_ghz.is_finite() && (0.0..=100.0).contains(&d.clock_ghz)) {
        errs.push(format!(
            "{path}.clock_ghz must be 0 (timings in core cycles) or in (0, 100] GHz (got {})",
            d.clock_ghz
        ));
    }
    if d.bank_groups == 0 || d.bank_groups > d.banks.max(1) || !d.banks.is_multiple_of(d.bank_groups.max(1)) {
        errs.push(format!("{path}.bank_groups must be >= 1 and divide banks = {} (got {})", d.banks, d.bank_groups));
    }
    for (k, long, short, sk) in [
        ("t_ccd_l", d.t_ccd_l, d.t_ccd, "t_ccd"),
        ("t_rrd_l", d.t_rrd_l, d.t_rrd, "t_rrd"),
        ("t_wtr_l", d.t_wtr_l, d.t_wtr, "t_wtr"),
    ] {
        if long != 0 && long < short {
            errs.push(format!("{path}.{k} must be 0 (same as {sk}) or >= {sk} = {short} (got {long})"));
        }
    }
}

/// Validate the DRAM data rate at the core clock `core_ghz` (the root key
/// `clock_key`): the bus must move at least 1/16 byte per core cycle.
pub fn check_dram_clock(
    path: &str,
    d: &DramConfig,
    access_bytes: u32,
    clock_key: &str,
    core_ghz: f64,
    errs: &mut Vec<String>,
) {
    if !(core_ghz > 0.0 && core_ghz.is_finite()) || d.clock_ghz <= 0.0 {
        return;
    }
    let per_core_cycle = d.bytes_per_cycle * d.clock_ghz / core_ghz;
    if per_core_cycle < 1.0 / 16.0 {
        errs.push(format!(
            "{path}: bytes_per_cycle x clock_ghz / {clock_key} = {per_core_cycle:.4} bytes per core cycle; it must be \
             at least 1/16"
        ));
    }
    // Rounding each timing up to whole core cycles can break the invariants
    // checked in DRAM clocks (at a very low core clock): check them again on
    // the values the controller will use.
    let c = d.at_clock(core_ghz);
    let (row, _) = dram_row_cycle(&c, access_bytes);
    // (Reported once: in DRAM cycles by `check_dram` if it fails there.)
    if c.t_refi != 0 && (c.t_refi as u64) <= row && (d.t_refi as u64) > dram_row_cycle(d, access_bytes).0 {
        errs.push(format!(
            "{path}: at {clock_key} = {core_ghz} the refresh interval is {} core cycles, not more than a refresh \
             plus the longest row cycle ({row} core cycles) after rounding up; raise {clock_key} or {path}.t_refi",
            c.t_refi
        ));
    }
    if c.t_ccd == 0 {
        errs.push(format!("{path}: at {clock_key} = {core_ghz}, t_ccd rounds to 0 core cycles; raise {clock_key}"));
    }
}

/// Unknown keys would otherwise be ignored silently. Optional cache levels
/// disabled in `base` are checked against the default ones.
fn reject_unknown_keys(v: &Value, base: &Value) -> SimResult<()> {
    let mut reference = base.clone();
    let full = serde_json::to_value(SimConfig::default()).unwrap();
    if let (Some(r), Some(f)) = (reference.pointer_mut("/mem"), full.pointer("/mem")) {
        for lvl in ["l2", "l3"] {
            if r.get(lvl).map(|x| x.is_null()).unwrap_or(false) {
                r[lvl] = f[lvl].clone();
            }
        }
    }
    let mut errs = Vec::new();
    check_keys(v, &reference, "", &mut errs);
    if errs.is_empty() {
        Ok(())
    } else {
        Err(SimError::Config(errs.join("; ")))
    }
}

/// Reject keys of a partial configuration that do not exist in `base`,
/// suggesting the closest valid key.
fn check_keys(partial: &Value, base: &Value, path: &str, errs: &mut Vec<String>) {
    let (Value::Object(p), Value::Object(b)) = (partial, base) else {
        if let (Value::Array(p), Value::Array(b)) = (partial, base) {
            if let Some(proto) = b.first() {
                for (i, v) in p.iter().enumerate() {
                    check_keys(v, proto, &format!("{path}.{i}"), errs);
                }
            }
        }
        return;
    };
    // Internally tagged enums (`kind`) have per-variant fields. An empty
    // object in the base is a free-form map (for example
    // `energy.overrides`), whose keys are validated by its own check.
    if p.contains_key("kind") || b.contains_key("kind") || b.is_empty() {
        return;
    }
    for (k, v) in p {
        if path.is_empty() && k == "preset" {
            continue;
        }
        let here = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
        match b.get(k) {
            Some(bv) => check_keys(v, bv, &here, errs),
            None => {
                let near = b.keys().min_by_key(|c| edit_distance(c, k)).filter(|c| edit_distance(c, k) <= 3);
                let at = if path.is_empty() { "the top level".to_string() } else { format!("`{path}`") };
                let hint = near.map(|c| format!(", did you mean `{c}`?")).unwrap_or_default();
                errs.push(format!("unknown key `{k}` in {at}{hint}"));
            }
        }
    }
}

pub(crate) fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for j in 0..b.len() {
            let cur = row[j + 1];
            row[j + 1] = if ca == b[j] { prev } else { 1 + prev.min(row[j]).min(row[j + 1]) };
            prev = cur;
        }
    }
    row[b.len()]
}

/// A TOML configuration (complete or partial) as a JSON tree, with the
/// cache levels written `false` (see [`SimConfig::to_toml`]) as null.
fn toml_tree(text: &str) -> SimResult<Value> {
    let t: toml::Value = toml::from_str(text).map_err(|e| SimError::Config(e.to_string()))?;
    let mut v = serde_json::to_value(t).map_err(|e| SimError::Config(e.to_string()))?;
    if let Some(mem) = v.get_mut("mem").and_then(Value::as_object_mut) {
        for level in ["l2", "l3"] {
            if let Some(l) = mem.get_mut(level) {
                if *l == Value::Bool(false) {
                    *l = Value::Null;
                }
            }
        }
    }
    Ok(v)
}

/// Merge the partial tree `src` into `dst`, object by object (arrays and
/// values are replaced; so is a prefetcher of another kind, see
/// [`crate::mem::prefetch::replaces_on_merge`]).
fn merge(dst: &mut Value, src: &Value) {
    match (dst, src) {
        (Value::Object(d), Value::Object(s)) => {
            for (k, v) in s {
                match d.get_mut(k) {
                    Some(dv)
                        if dv.is_object() && v.is_object() && !crate::mem::prefetch::replaces_on_merge(k, dv, v) =>
                    {
                        merge(dv, v)
                    }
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
    fn settings_are_json_or_text_and_windows_paths_need_no_doubling() {
        assert_eq!(parse_setting("256"), Value::from(256));
        assert_eq!(parse_setting("null"), Value::Null);
        assert_eq!(parse_setting("gshare"), Value::from("gshare"));
        assert_eq!(parse_setting(""), Value::from(""));
        // JSON escapes, a doubled backslash included, read as JSON.
        assert_eq!(parse_setting(r#"[{"path":"C:\\Users\\me","impl":"pyth\u006fn:m:X"}]"#)[0]["path"], "C:\\Users\\me");
        assert_eq!(parse_setting(r#"[{"impl":"pyth\u006fn:m:X"}]"#)[0]["impl"], "python:m:X");
        // Single backslashes that are not all escapes: taken literally.
        let raw = r#"[{"name":"x","path":"C:\Users\runner\AppData\Local\Temp\test_x"}]"#;
        assert_eq!(parse_setting(raw)[0]["path"], r"C:\Users\runner\AppData\Local\Temp\test_x");
        assert_eq!(parse_setting(r#"{"p":"\\server\share"}"#)["p"], r"\\server\share");
        // Still not JSON, or not a list or object: the text itself.
        assert_eq!(parse_setting(r#"[{"p":"C:\x"#), Value::from(r#"[{"p":"C:\x"#));
        assert_eq!(parse_setting(r"C:\Users\me"), Value::from(r"C:\Users\me"));
    }

    #[test]
    fn presets_roundtrip_and_set() {
        for (p, _) in PRESETS {
            let c = preset(p).unwrap();
            c.validate().unwrap();
            let j = c.to_json();
            assert_eq!(SimConfig::from_json(&j).unwrap(), c);
            assert_eq!(SimConfig::from_toml(&c.to_toml()).unwrap(), c, "{p}");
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

    #[test]
    fn removed_cache_levels_survive_toml() {
        // TOML has no null: a removed level used to vanish from the file and
        // come back from the preset the file was merged over.
        let mut c = preset("ooo-medium").unwrap();
        c.mem.l2 = None;
        c.mem.l3 = None;
        let t = c.to_toml();
        assert!(t.contains("[mem]\nl2 = false\nl3 = false\n"), "{t}");
        assert_eq!(SimConfig::from_toml(&t).unwrap(), c);
        let dir = std::env::temp_dir().join(format!("simpipe-toml-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("c.toml");
        std::fs::write(&path, &t).unwrap();
        assert_eq!(SimConfig::from_file(path.to_str().unwrap()).unwrap(), c);
        std::fs::write(&path, "preset = \"ooo-large\"\n[mem]\nl3 = false\n").unwrap();
        let p = SimConfig::from_file(path.to_str().unwrap()).unwrap();
        assert!(p.mem.l3.is_none() && p.mem.l2.is_some());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn energy_overrides_load_from_a_file_and_bad_names_are_rejected() {
        let c = SimConfig::from_toml("[energy.overrides]\n\"l2.access_pj\" = 30\n").unwrap();
        assert_eq!(c.energy.overrides.get("l2.access_pj").copied(), Some(30.0));
        c.validate().unwrap();
        let bad = SimConfig::from_toml("[energy.overrides]\n\"l2.acess_pj\" = 30\n")
            .and_then(|c| c.validate().map(|_| c))
            .unwrap_err()
            .to_string();
        assert!(bad.contains("l2.acess_pj"), "{bad}");
    }

    #[test]
    fn unknown_keys_are_rejected_with_a_suggestion() {
        let e = SimConfig::from_partial(serde_json::json!({"ooo": {"rob_sise": 999}})).unwrap_err().to_string();
        assert!(e.contains("unknown key `rob_sise` in `ooo`, did you mean `rob_size`?"), "{e}");
        // Levels disabled in the base preset are checked against the default.
        let e = SimConfig::from_partial(serde_json::json!({"preset": "ooo-small", "mem": {"l3": {"asoc": 4}}}))
            .unwrap_err()
            .to_string();
        assert!(e.contains("`asoc` in `mem.l3`"), "{e}");
        let e = SimConfig::from_toml("name = \"x\"\n[sim]\nmax_inst = 5\n").unwrap_err().to_string();
        assert!(e.contains("did you mean `max_insts`?"), "{e}");
        // Tagged enums keep their per-variant fields.
        SimConfig::from_partial(
            serde_json::json!({"mem": {"l1d": {"prefetcher": {"kind": "stride", "degree": 4, "table": 32}}}}),
        )
        .unwrap();
    }

    /// The refresh invariant holds in DRAM clocks but breaks once every
    /// timing is rounded up to whole cycles of a very slow core.
    #[test]
    fn dram_invariants_are_checked_after_the_conversion() {
        let mut c = preset("ooo-small").unwrap();
        let d = &mut c.mem.dram;
        d.t_refi = d.t_rfc + d.t_ras + d.t_rp + d.t_rcd + 1;
        c.validate().unwrap();
        c.freq_ghz = 0.05;
        let e = c.validate().unwrap_err().to_string();
        assert!(e.contains("mem.dram: at freq_ghz = 0.05 the refresh interval is 21 core cycles"), "{e}");
        c.mem.dram.t_refi *= 2;
        c.validate().unwrap();
    }

    #[test]
    fn degenerate_values_are_reported_with_paths() {
        let mut c = SimConfig::default();
        for (k, v) in [
            ("mem.l1d.assoc", "0"),
            ("mem.l1d.line_bytes", "48"),
            ("mem.l2.mshrs", "0"),
            ("ooo.fus.0.count", "0"),
            ("mem.dram.channels", "0"),
            ("freq_ghz", "0"),
            ("bpred.btb_entries", "0"),
            ("inorder.fetch_queue", "1"),
            ("inorder.threads", "100000"),
            ("cores", "300"),
        ] {
            c.set(k, v).unwrap();
        }
        let e = c.validate().unwrap_err().to_string();
        for want in [
            "mem.l1d.assoc",
            "mem.l1d.line_bytes",
            "mem.l2.mshrs",
            "ooo.fus.0.count",
            "mem.dram.channels",
            "freq_ghz",
            "bpred.btb_entries",
            "inorder.fetch_queue",
            "inorder.threads must be <= 256",
            "cores must be <= 256",
        ] {
            assert!(e.contains(want), "missing `{want}` in: {e}");
        }
    }

    #[test]
    fn dram_presets_load_and_later_keys_override_them() {
        // `-s mem.dram.preset=NAME` loads the device keys; keys set after
        // it change them (in nCK of the preset's clock).
        let mut c = SimConfig::default();
        c.set("mem.dram.preset", "ddr5-4800").unwrap();
        assert_eq!(c.mem.dram, crate::mem::DramConfig::preset_named("ddr5-4800").unwrap());
        assert_eq!((c.mem.dram.clock_ghz, c.mem.dram.t_cas, c.mem.dram.bank_groups), (2.4, 40, 8));
        c.set("mem.dram.t_cas", "44").unwrap();
        assert_eq!((c.mem.dram.t_cas, c.mem.dram.preset.as_str()), (44, "ddr5-4800"));
        c.validate().unwrap();
        let e = SimConfig::default().set("mem.dram.preset", "ddr9").unwrap_err().to_string();
        assert!(e.contains("unknown DRAM preset `ddr9`") && e.contains("lpddr5-6400"), "{e}");
        // In a file the preset is loaded first and the keys beside it win,
        // whatever their order.
        let p =
            SimConfig::from_partial(serde_json::json!({"mem": {"dram": {"t_rcd": 50, "preset": "hbm2e"}}})).unwrap();
        assert_eq!((p.mem.dram.t_rcd, p.mem.dram.channels, p.mem.dram.preset.as_str()), (50, 16, "hbm2e"));
        let t = SimConfig::from_toml(&p.to_toml()).unwrap();
        assert_eq!(t, p);
        // A complete configuration (as Python passes it) keeps its keys.
        assert_eq!(SimConfig::from_partial(serde_json::to_value(&p).unwrap()).unwrap(), p);
        // A file written before DRAM timings had a clock counts them in
        // cycles of 3 GHz (the clock of every CPU preset).
        let mut old = serde_json::to_value(SimConfig::default()).unwrap();
        let dram = old["mem"]["dram"].as_object_mut().unwrap();
        for k in ["preset", "clock_ghz", "bank_groups", "t_ccd_l", "t_rrd_l", "t_wtr_l"] {
            dram.remove(k);
        }
        assert_eq!(SimConfig::from_json(&old.to_string()).unwrap(), SimConfig::default());
        assert_eq!(SimConfig::from_partial(old).unwrap(), SimConfig::default());
    }

    #[test]
    fn dram_keys_are_validated() {
        let mut c = SimConfig::default();
        for (k, v) in [
            ("mem.dram.bank_groups", "3"),
            ("mem.dram.t_ccd_l", "2"),
            ("mem.dram.clock_ghz", "-1"),
            ("mem.dram.preset", "\"custom\""),
        ] {
            c.set(k, v).unwrap();
        }
        c.mem.dram.preset = "ddr2".into();
        let e = c.validate().unwrap_err().to_string();
        for want in [
            "mem.dram.bank_groups must be >= 1 and divide banks = 16 (got 3)",
            "mem.dram.t_ccd_l must be 0 (same as t_ccd) or >= t_ccd = 8 (got 2)",
            "mem.dram.clock_ghz must be 0",
            "mem.dram.preset must be one of",
        ] {
            assert!(e.contains(want), "missing `{want}` in: {e}");
        }
        let mut c = SimConfig::default();
        c.set("mem.dram.preset", "lpddr5-6400").unwrap();
        c.freq_ghz = 300.0;
        let e = c.validate().unwrap_err().to_string();
        assert!(e.contains("bytes per core cycle"), "{e}");
    }

    #[test]
    fn oversized_structures_are_rejected_before_allocation() {
        // A BTB or ROB of 4e9 entries used to allocate (and initialise)
        // hundreds of gigabytes instead of failing.
        let mut c = SimConfig::default();
        for k in [
            "ooo.rob_size",
            "ooo.iq_size",
            "ooo.lq_size",
            "ooo.sq_size",
            "ooo.store_buffer",
            "ooo.fetch_buffer",
            "inorder.fetch_queue",
            "inorder.store_buffer",
            "bpred.btb_entries",
            "bpred.btb_l0_entries",
            "bpred.tage_max_history",
        ] {
            c.set(k, "4000000000").unwrap();
        }
        let e = c.validate().unwrap_err().to_string();
        for want in [
            "ooo.rob_size must be <= 65536",
            "ooo.iq_size",
            "ooo.lq_size",
            "ooo.sq_size",
            "ooo.store_buffer must be <= 65536",
            "ooo.fetch_buffer must be <=",
            "inorder.fetch_queue must be <=",
            "inorder.store_buffer must be <=",
            "bpred.btb_entries must be <= 1048576",
            "bpred.btb_l0_entries must be <= 4096",
            "bpred.tage_max_history must be <= 65536",
        ] {
            assert!(e.contains(want), "missing `{want}` in: {e}");
        }
        for p in PRESETS {
            preset(p.0).unwrap().validate().unwrap();
        }
    }
    #[test]
    fn predictor_names_and_sizes_are_validated() {
        let mut c = SimConfig::default();
        let e = c.set("bpred.kind", "gshrae").unwrap_err().to_string();
        assert!(e.contains("unknown branch direction predictor `gshrae`") && e.contains("tage_sc_l"), "{e}");
        let e = c.set("bpred.indirect_kind", "btb").unwrap_err().to_string();
        assert!(e.contains("unknown indirect target predictor `btb` (registered: table, ittage)"), "{e}");
        for (k, v) in [("bpred.kind", "perceptron"), ("bpred.indirect_kind", "ittage")] {
            c.set(k, v).unwrap();
        }
        assert_eq!((c.bpred.kind, c.bpred.indirect_kind), (DirKind::Perceptron, crate::bpred::IndirectKind::Ittage));
        c.validate().unwrap();
        for (k, v) in [
            ("bpred.perceptron_tables", "8"),
            ("bpred.perceptron_history", "300"),
            ("bpred.loop_bits", "0"),
            ("bpred.sc_tables", "9"),
            ("bpred.ittage_tag_bits", "17"),
            ("bpred.ittage_max_history", "4"),
        ] {
            c.set(k, v).unwrap();
        }
        let e = c.validate().unwrap_err().to_string();
        for want in [
            "bpred.perceptron_history must be in 1..=256",
            "bpred.perceptron_history must be between bpred.perceptron_tables and 16 x",
            "bpred.loop_bits must be in 1..=12",
            "bpred.sc_tables must be in 1..=8",
            "bpred.ittage_tag_bits must be in 4..=16",
            "bpred.ittage_max_history must be in 8..=4096",
        ] {
            assert!(e.contains(want), "missing `{want}` in: {e}");
        }
        // Older configurations without the new keys still load, with defaults.
        let c = SimConfig::from_partial(serde_json::json!({"bpred": {"kind": "tournament"}})).unwrap();
        assert_eq!(c.bpred.indirect_kind, crate::bpred::IndirectKind::Table);
    }
}
