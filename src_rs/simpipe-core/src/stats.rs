//! Statistics reported by timing models.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::bpred::BpredStats;
use crate::mem::{CacheStats, DramStats};
use crate::meta::RunMeta;
use crate::types::{Addr, OpClass};

/// Top-down (TMA level 1/2) issue-slot accounting at the rename/dispatch stage.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct TopDown {
    pub slots: u64,
    pub retiring: u64,
    pub bad_speculation: u64,
    pub frontend_bound: u64,
    pub backend_memory: u64,
    pub backend_core: u64,
}

impl TopDown {
    pub fn fractions(&self) -> [(&'static str, f64); 5] {
        let s = self.slots.max(1) as f64;
        [
            ("retiring", self.retiring as f64 / s),
            ("bad_speculation", self.bad_speculation as f64 / s),
            ("frontend_bound", self.frontend_bound as f64 / s),
            ("backend_memory", self.backend_memory as f64 / s),
            ("backend_core", self.backend_core as f64 / s),
        ]
    }
}

/// Reasons the rename/dispatch stage stalled (cycles).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct DispatchStalls {
    pub rob_full: u64,
    pub iq_full: u64,
    pub lq_full: u64,
    pub sq_full: u64,
    pub int_regs_full: u64,
    pub fp_regs_full: u64,
    pub serialize: u64,
    pub fetch_empty: u64,
    pub mispredict_recovery: u64,
    pub icache_stall: u64,
    pub memory_order_violations: u64,
    pub store_buffer_full: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Sample {
    pub cycle: u64,
    pub insts: u64,
    pub ipc: f64,
    pub l1d_miss_rate: f64,
    pub branch_mpki: f64,
    /// Reorder-buffer entries in use at the sample, mean over the
    /// out-of-order cores (0 with in-order cores).
    pub rob_occupancy: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ThreadStats {
    pub tid: u32,
    pub insts: u64,
    pub uops: u64,
    pub exit_code: Option<i64>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct PcProfile {
    pub pc: Addr,
    pub count: u64,
    /// Cycles this PC sat at the head of the commit window without committing.
    pub stall_cycles: u64,
}

/// Cumulative activity of a core's structures, for utilization views such
/// as the GUI's architecture heat map. Every field is a plain sum over the
/// simulated cycles (skipped idle cycles included), so the difference of two
/// snapshots gives the activity of the interval between them.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CoreActivity {
    /// Micro-ops delivered by fetch (all hardware threads).
    pub fetched: u64,
    /// Cycles by number of micro-ops fetched in the cycle (index = count,
    /// the last entry also counts larger groups): entry `i` is how often the
    /// fetch group filled lane `i`.
    pub fetch_hist: Vec<u64>,
    /// Micro-ops renamed and dispatched into the window (out-of-order).
    pub renamed: u64,
    /// Cycles by number of micro-ops renamed (out-of-order).
    pub rename_hist: Vec<u64>,
    /// Micro-ops issued to a functional unit.
    pub issued: u64,
    /// Cycles by number of micro-ops issued.
    pub issue_hist: Vec<u64>,
    /// Committed micro-ops per cycle histogram (out-of-order).
    pub commit_hist: Vec<u64>,
    /// Occupancy sums (entries x cycles) of the queues and windows.
    pub fetch_queue_occ: u64,
    pub rob_occ: u64,
    pub iq_occ: u64,
    pub lq_occ: u64,
    pub sq_occ: u64,
    /// Store-buffer entries x cycles (in-order: booked when the store
    /// issues, for the cycles until its write completes).
    pub store_buffer_occ: u64,
    /// Renamed (non-architectural) physical registers in use x cycles.
    pub int_regs_occ: u64,
    pub fp_regs_occ: u64,
    /// Busy cycles of every unit of every functional-unit pool, in the
    /// order of the configuration's pools (`ooo.fus` / `inorder.fus`).
    pub fu_unit_busy: Vec<Vec<u64>>,
}

impl CoreActivity {
    /// Histogram with `width + 1` buckets (0 ..= width).
    pub fn hist(width: u32) -> Vec<u64> {
        vec![0; width.clamp(1, 4096) as usize + 1]
    }

    /// Count `k` cycles with `n` events in a histogram.
    #[inline(always)]
    pub fn bump(h: &mut [u64], n: usize, k: u64) {
        let last = h.len().saturating_sub(1);
        if let Some(b) = h.get_mut(n.min(last)) {
            *b += k;
        }
    }

    /// Element-wise sum (histograms and unit vectors are padded as needed).
    pub fn merge(&mut self, o: &CoreActivity) {
        fn addv(a: &mut Vec<u64>, b: &[u64]) {
            if a.len() < b.len() {
                a.resize(b.len(), 0);
            }
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
        self.fetched += o.fetched;
        self.renamed += o.renamed;
        self.issued += o.issued;
        addv(&mut self.fetch_hist, &o.fetch_hist);
        addv(&mut self.rename_hist, &o.rename_hist);
        addv(&mut self.issue_hist, &o.issue_hist);
        addv(&mut self.commit_hist, &o.commit_hist);
        self.fetch_queue_occ += o.fetch_queue_occ;
        self.rob_occ += o.rob_occ;
        self.iq_occ += o.iq_occ;
        self.lq_occ += o.lq_occ;
        self.sq_occ += o.sq_occ;
        self.store_buffer_occ += o.store_buffer_occ;
        self.int_regs_occ += o.int_regs_occ;
        self.fp_regs_occ += o.fp_regs_occ;
        if self.fu_unit_busy.len() < o.fu_unit_busy.len() {
            self.fu_unit_busy.resize(o.fu_unit_busy.len(), Vec::new());
        }
        for (a, b) in self.fu_unit_busy.iter_mut().zip(&o.fu_unit_busy) {
            addv(a, b);
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct CoreStats {
    pub core: u32,
    pub model: String,
    pub cycles: u64,
    pub insts: u64,
    pub uops: u64,
    pub ipc: f64,
    pub cpi: f64,
    pub threads: Vec<ThreadStats>,
    pub bpred: BpredStats,
    pub branch_mpki: f64,
    pub topdown: TopDown,
    pub stalls: DispatchStalls,
    pub op_mix: BTreeMap<String, u64>,
    pub squashed_uops: u64,
    pub loads: u64,
    pub stores: u64,
    pub store_forwards: u64,
    pub avg_rob_occupancy: f64,
    pub avg_iq_occupancy: f64,
    pub avg_load_latency: f64,
    pub fu_busy: BTreeMap<String, u64>,
    /// Structure activity counters (utilization views).
    #[serde(default)]
    pub activity: CoreActivity,
}

impl CoreStats {
    pub fn finalize(&mut self) {
        self.ipc = if self.cycles > 0 { self.insts as f64 / self.cycles as f64 } else { 0.0 };
        self.cpi = if self.insts > 0 { self.cycles as f64 / self.insts as f64 } else { 0.0 };
        self.branch_mpki =
            if self.insts > 0 { self.bpred.mispredicts as f64 * 1000.0 / self.insts as f64 } else { 0.0 };
    }

    pub fn count_op(mix: &mut [u64; OpClass::COUNT], c: OpClass) {
        mix[c.idx()] += 1;
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct NamedCacheStats {
    pub name: String,
    #[serde(flatten)]
    pub stats: CacheStats,
    pub miss_rate: f64,
    pub mpki: f64,
}

/// Detailed warm-up per sampling unit below which the sampled IPC estimate
/// is measurably biased low (pipeline and speculative state start cold).
pub const MIN_UNBIASED_DETAIL_WARMUP: u64 = 2000;

/// Results of a sampled (SMARTS-style) simulation.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SampledStats {
    pub units: u64,
    pub unit_insts: u64,
    /// Detailed, unmeasured instructions before each unit.
    #[serde(default)]
    pub detail_warmup_insts: u64,
    pub interval_insts: u64,
    /// All instructions executed (functionally warmed + detailed).
    pub total_insts: u64,
    pub measured_insts: u64,
    pub measured_cycles: u64,
    pub cpi_mean: f64,
    pub cpi_stddev: f64,
    /// Half-width of the 95% confidence interval of the mean CPI.
    pub cpi_ci95: f64,
    /// `cpi_ci95 / cpi_mean`.
    pub rel_error_95: f64,
    pub ipc_estimate: f64,
    pub cycles_estimate: f64,
    /// Per-unit (instructions, cycles).
    pub unit_samples: Vec<(u64, u64)>,
    pub host_seconds: f64,
    /// Aggregate detailed statistics over all measured and warm-up windows.
    pub detailed: SimStats,
}

impl SampledStats {
    pub fn report(&self) -> String {
        let mut s = format!(
            "sampled simulation: {} units of {} insts (after {} detailed warm-up insts) every {} insts\n  \
             estimated IPC {:.4} (CPI {:.4} ± {:.4} at 95%, ±{:.2}%)\n  \
             estimated cycles {:.0} for {} instructions ({} measured), host {:.2}s\n",
            self.units,
            self.unit_insts,
            self.detail_warmup_insts,
            self.interval_insts,
            self.ipc_estimate,
            self.cpi_mean,
            self.cpi_ci95,
            self.rel_error_95 * 100.0,
            self.cycles_estimate,
            self.total_insts,
            self.measured_insts,
            self.host_seconds
        );
        if self.detail_warmup_insts < MIN_UNBIASED_DETAIL_WARMUP {
            s.push_str(&format!(
                "  warning: with less than {MIN_UNBIASED_DETAIL_WARMUP} detailed warm-up instructions per unit the \
                 estimate is biased towards a lower IPC (by up to about 5% on an out-of-order core), which the \
                 confidence interval does not include; raise sim.sampling.detail_warmup_insts\n"
            ));
        }
        s
    }
}

/// Complete results of a CPU simulation.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SimStats {
    pub config_name: String,
    pub isa: String,
    pub cycles: u64,
    pub insts: u64,
    pub ipc: f64,
    pub sim_seconds: f64,
    pub host_seconds: f64,
    /// Simulated kilo-instructions per host second.
    pub kips: f64,
    pub cores: Vec<CoreStats>,
    pub caches: Vec<NamedCacheStats>,
    pub dram: DramStats,
    pub samples: Vec<Sample>,
    pub profile: Vec<PcProfile>,
    pub exit_code: Option<i64>,
    pub stop_reason: String,
    /// Unimplemented syscalls (the ISA's numbers) answered with -ENOSYS,
    /// summed over hardware threads: number -> count.
    #[serde(default)]
    pub unknown_syscalls: std::collections::BTreeMap<u64, u64>,
    /// What produced these results (version, configuration, program digests).
    #[serde(default)]
    pub meta: RunMeta,
}

impl SimStats {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap()
    }

    /// Flat key -> number map (handy for sweeps / DataFrames).
    pub fn flat(&self) -> Vec<(String, f64)> {
        let mut out = vec![];
        let v = serde_json::to_value(self).unwrap();
        fn walk(prefix: &str, v: &serde_json::Value, out: &mut Vec<(String, f64)>) {
            match v {
                serde_json::Value::Number(n) => out.push((prefix.to_string(), n.as_f64().unwrap_or(0.0))),
                serde_json::Value::Bool(b) => out.push((prefix.to_string(), *b as u8 as f64)),
                serde_json::Value::Object(m) => {
                    for (k, v) in m {
                        if k == "samples" || k == "profile" || k == "threads" || k == "meta" || k == "activity" {
                            continue;
                        }
                        let p = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
                        walk(&p, v, out);
                    }
                }
                serde_json::Value::Array(a) => {
                    for (i, v) in a.iter().enumerate() {
                        let key = v
                            .get("name")
                            .and_then(|n| n.as_str())
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| i.to_string());
                        walk(&format!("{prefix}.{key}"), v, out);
                    }
                }
                _ => {}
            }
        }
        walk("", &v, &mut out);
        out
    }

    /// Miss rate of a cache level over all its instances: `"l1d"` covers
    /// `l1d` (one core) or `l1d.0`, `l1d.1`, ... (one per core). `None` if
    /// the level does not exist.
    pub fn level_miss_rate(&self, level: &str) -> Option<f64> {
        let (mut acc, mut miss, mut found) = (0u64, 0u64, false);
        for c in &self.caches {
            let same = c.name == level || c.name.strip_prefix(level).is_some_and(|r| r.starts_with('.'));
            if same {
                found = true;
                acc += c.stats.accesses;
                miss += c.stats.misses;
            }
        }
        found.then_some(if acc > 0 { miss as f64 / acc as f64 } else { 0.0 })
    }

    /// All cores combined into one record, for chip-wide views of a
    /// multi-core run (the only core of a single-core run unchanged).
    ///
    /// Event counts (instructions, branches, top-down slots, stall cycles,
    /// loads...) are summed, `cycles` is the sum of the cores' cycles (so
    /// stall counts divided by it are fractions of core-cycles), occupancies
    /// are core-cycle-weighted means, the load latency is load-weighted, and
    /// `ipc`/`cpi` are chip-wide (this run's `ipc`, and its inverse).
    pub fn all_cores(&self) -> CoreStats {
        if self.cores.len() <= 1 {
            return self.cores.first().cloned().unwrap_or_default();
        }
        fn add(a: &mut serde_json::Value, b: &serde_json::Value) {
            use serde_json::Value;
            match (a, b) {
                (Value::Number(x), Value::Number(y)) => {
                    if let (Some(p), Some(q)) = (x.as_u64(), y.as_u64()) {
                        *x = (p + q).into();
                    }
                }
                (Value::Object(x), Value::Object(y)) => {
                    for (k, v) in y {
                        match x.get_mut(k) {
                            Some(e) => add(e, v),
                            None => {
                                x.insert(k.clone(), v.clone());
                            }
                        }
                    }
                }
                (Value::Array(x), Value::Array(y)) => x.extend(y.iter().cloned()),
                _ => {}
            }
        }
        let mut sum = serde_json::to_value(&self.cores[0]).unwrap_or_default();
        for c in &self.cores[1..] {
            add(&mut sum, &serde_json::to_value(c).unwrap_or_default());
        }
        let mut all: CoreStats = serde_json::from_value(sum).unwrap_or_default();
        let wsum = |f: &dyn Fn(&CoreStats) -> (f64, f64)| {
            let (num, den) = self.cores.iter().map(f).fold((0.0, 0.0), |a, b| (a.0 + b.0 * b.1, a.1 + b.1));
            if den > 0.0 {
                num / den
            } else {
                0.0
            }
        };
        all.avg_rob_occupancy = wsum(&|c| (c.avg_rob_occupancy, c.cycles as f64));
        all.avg_iq_occupancy = wsum(&|c| (c.avg_iq_occupancy, c.cycles as f64));
        all.avg_load_latency = wsum(&|c| (c.avg_load_latency, c.loads as f64));
        all.activity = CoreActivity::default();
        for c in &self.cores {
            all.activity.merge(&c.activity);
        }
        all.core = 0;
        all.ipc = self.ipc;
        all.cpi = if self.insts > 0 { self.cycles as f64 / self.insts as f64 } else { 0.0 };
        all.branch_mpki = self.branch_mpki();
        all
    }

    /// Misses per 1000 instructions of a cache level over all its instances
    /// and all instructions (see [`SimStats::level_miss_rate`]).
    pub fn level_mpki(&self, level: &str) -> Option<f64> {
        let mut miss = None;
        for c in &self.caches {
            if c.name == level || c.name.strip_prefix(level).is_some_and(|r| r.starts_with('.')) {
                *miss.get_or_insert(0u64) += c.stats.misses;
            }
        }
        miss.map(|m| if self.insts > 0 { m as f64 * 1000.0 / self.insts as f64 } else { 0.0 })
    }

    /// Branch mispredictions per 1000 instructions over all cores.
    pub fn branch_mpki(&self) -> f64 {
        let mp: u64 = self.cores.iter().map(|c| c.bpred.mispredicts).sum();
        if self.insts > 0 {
            mp as f64 * 1000.0 / self.insts as f64
        } else {
            0.0
        }
    }

    /// Human-readable summary report.
    pub fn report(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let _ = writeln!(s, "==================== simpipe report ====================");
        let _ = writeln!(s, "config        : {} ({})", self.config_name, self.isa);
        let _ = writeln!(s, "stop reason   : {}", self.stop_reason);
        if let Some(c) = self.exit_code {
            let _ = writeln!(s, "exit code     : {c}");
        }
        let _ = writeln!(s, "cycles        : {}", self.cycles);
        let _ = writeln!(s, "instructions  : {}", self.insts);
        let _ = writeln!(s, "IPC           : {:.4}", self.ipc);
        let _ = writeln!(s, "host time     : {:.3}s ({:.1} KIPS)", self.host_seconds, self.kips);
        for c in &self.cores {
            let _ = writeln!(s, "--- core {} [{}]", c.core, c.model);
            let _ = writeln!(s, "  IPC {:.4}  CPI {:.4}  uops {}  squashed {}", c.ipc, c.cpi, c.uops, c.squashed_uops);
            let _ = writeln!(
                s,
                "  branches {}  mispredicts {}  MPKI {:.2}  accuracy {:.2}%",
                c.bpred.branches,
                c.bpred.mispredicts,
                c.branch_mpki,
                c.bpred.accuracy() * 100.0
            );
            if c.topdown.slots > 0 {
                let f = c.topdown.fractions();
                let _ = writeln!(
                    s,
                    "  top-down: retiring {:.1}%  bad-spec {:.1}%  frontend {:.1}%  backend-mem {:.1}%  backend-core {:.1}%",
                    f[0].1 * 100.0,
                    f[1].1 * 100.0,
                    f[2].1 * 100.0,
                    f[3].1 * 100.0,
                    f[4].1 * 100.0
                );
            }
            if c.avg_rob_occupancy > 0.0 {
                let _ = writeln!(
                    s,
                    "  avg ROB occ {:.1}  IQ occ {:.1}  avg load latency {:.1}  store->load forwards {}",
                    c.avg_rob_occupancy, c.avg_iq_occupancy, c.avg_load_latency, c.store_forwards
                );
            }
        }
        for c in &self.caches {
            let _ = writeln!(
                s,
                "{:<5} accesses {:>10}  miss rate {:>6.2}%  MPKI {:>7.2}  mshr-merge {}  prefetch {}/{} useful",
                c.name,
                c.stats.accesses,
                c.miss_rate * 100.0,
                c.mpki,
                c.stats.mshr_merges,
                c.stats.prefetches,
                c.stats.useful_prefetches
            );
        }
        let d = &self.dram;
        if d.reads + d.writes > 0 {
            let _ = writeln!(
                s,
                "dram  reads {}  writes {}  row-hit {:.1}%  avg latency {:.1}",
                d.reads,
                d.writes,
                d.row_hits as f64 * 100.0 / (d.row_hits + d.row_misses + d.row_conflicts).max(1) as f64,
                d.total_latency as f64 / (d.reads + d.writes).max(1) as f64
            );
        }
        s
    }
}
