//! Statistics reported by timing models.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::bpred::BpredStats;
use crate::mem::{CacheStats, DramStats};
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

/// Results of a sampled (SMARTS-style) simulation.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SampledStats {
    pub units: u64,
    pub unit_insts: u64,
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
        format!(
            "sampled simulation: {} units of {} insts every {} insts\n  \
             estimated IPC {:.4} (CPI {:.4} ± {:.4} at 95%, ±{:.2}%)\n  \
             estimated cycles {:.0} for {} instructions ({} measured), host {:.2}s\n",
            self.units,
            self.unit_insts,
            self.interval_insts,
            self.ipc_estimate,
            self.cpi_mean,
            self.cpi_ci95,
            self.rel_error_95 * 100.0,
            self.cycles_estimate,
            self.total_insts,
            self.measured_insts,
            self.host_seconds
        )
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
                        if k == "samples" || k == "profile" || k == "threads" {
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
