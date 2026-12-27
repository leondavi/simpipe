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
    // Level 2 (out-of-order cores). `backend_memory` splits by what the
    // oldest micro-op waits for: a load served by the L1D, the L2, the L3
    // (and any deeper cache) or memory, or a full store buffer.
    #[serde(default)]
    pub memory_l1: u64,
    #[serde(default)]
    pub memory_l2: u64,
    #[serde(default)]
    pub memory_l3: u64,
    #[serde(default)]
    pub memory_dram: u64,
    #[serde(default)]
    pub memory_store: u64,
    /// `frontend_bound` slots of cycles in which the front end delivered
    /// nothing (I-cache misses, redirects).
    #[serde(default)]
    pub frontend_latency: u64,
    /// `frontend_bound` slots of cycles in which it delivered some micro-ops,
    /// but fewer than the rename width.
    #[serde(default)]
    pub frontend_bandwidth: u64,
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
    /// No free physical vector register (RISC-V V).
    #[serde(default)]
    pub vec_regs_full: u64,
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
    /// Cycles this PC sat at the head of the commit window without committing
    /// (out-of-order cores), or at the head of its thread's issue queue,
    /// fetched but unable to issue (in-order cores).
    pub stall_cycles: u64,
    /// Committed loads and stores of this PC that missed in the L1D, and of
    /// those the ones that also missed in the L2 and in the L3 (or the
    /// deepest cache level).
    #[serde(default)]
    pub l1d_misses: u64,
    #[serde(default)]
    pub l2_misses: u64,
    #[serde(default)]
    pub l3_misses: u64,
    /// Committed mispredicted branches.
    #[serde(default)]
    pub mispredicts: u64,
    /// Committed loads, and their mean latency from issue to data (cycles).
    #[serde(default)]
    pub loads: u64,
    #[serde(default)]
    pub avg_load_latency: f64,
    /// `stall_cycles` by cause (they sum to `stall_cycles`): the head is a
    /// load (out-of-order) or waits for one (in-order) served by the L1D,
    /// the L2, the L3 or memory, the store buffer is full (in-order: or must
    /// drain first), or the head waits for operands or a functional unit
    /// (`stall_core`).
    #[serde(default)]
    pub stall_l1: u64,
    #[serde(default)]
    pub stall_l2: u64,
    #[serde(default)]
    pub stall_l3: u64,
    #[serde(default)]
    pub stall_dram: u64,
    #[serde(default)]
    pub stall_store: u64,
    #[serde(default)]
    pub stall_core: u64,
    /// Cycles lost to the misprediction recovery of this branch (fetch
    /// blocked or on the wrong path, then the redirect), in thread-cycles.
    #[serde(default)]
    pub bad_spec_cycles: u64,
}

impl PcProfile {
    /// Columns a profile can be sorted by (see [`PcProfile::sort_key`]).
    pub const SORT_KEYS: [&'static str; 9] =
        ["cycles", "count", "stall", "misses", "l2_misses", "l3_misses", "mispredicts", "load_latency", "bad_spec"];

    /// Sort key of a column name (descending order is the useful one):
    /// `cycles` = executions + stall cycles (the default), `misses` = L1D
    /// misses, `load_latency` = total load latency (count x mean).
    pub fn sort_key(&self, key: &str) -> Option<f64> {
        Some(match key {
            "cycles" => (self.count + self.stall_cycles) as f64,
            "count" => self.count as f64,
            "stall" => self.stall_cycles as f64,
            "misses" | "l1d_misses" => self.l1d_misses as f64,
            "l2_misses" => self.l2_misses as f64,
            "l3_misses" => self.l3_misses as f64,
            "mispredicts" => self.mispredicts as f64,
            "load_latency" => self.avg_load_latency * self.loads as f64,
            "bad_spec" => self.bad_spec_cycles as f64,
            _ => return None,
        })
    }

    /// Sort `profile` by column `key`, largest first (ties by PC).
    pub fn sort_by(profile: &mut [PcProfile], key: &str) -> Result<(), String> {
        if PcProfile::default().sort_key(key).is_none() {
            return Err(format!("unknown profile column `{key}` (valid: {})", PcProfile::SORT_KEYS.join(", ")));
        }
        profile.sort_by(|a, b| {
            let (x, y) = (a.sort_key(key).unwrap_or(0.0), b.sort_key(key).unwrap_or(0.0));
            y.total_cmp(&x).then(a.pc.cmp(&b.pc))
        });
        Ok(())
    }

    /// One entry per PC from the entries of several cores (threads of one
    /// program run the same code on different cores): the counters add up
    /// and `avg_load_latency` is the mean over all the loads. The result is
    /// in PC order.
    pub fn merge_by_pc(entries: Vec<PcProfile>) -> Vec<PcProfile> {
        let mut by_pc: BTreeMap<Addr, PcProfile> = BTreeMap::new();
        for e in entries {
            let Some(m) = by_pc.get_mut(&e.pc) else {
                by_pc.insert(e.pc, e);
                continue;
            };
            let loads = m.loads + e.loads;
            if loads > 0 {
                m.avg_load_latency =
                    (m.avg_load_latency * m.loads as f64 + e.avg_load_latency * e.loads as f64) / loads as f64;
            }
            m.loads = loads;
            m.count += e.count;
            m.stall_cycles += e.stall_cycles;
            m.l1d_misses += e.l1d_misses;
            m.l2_misses += e.l2_misses;
            m.l3_misses += e.l3_misses;
            m.mispredicts += e.mispredicts;
            m.stall_l1 += e.stall_l1;
            m.stall_l2 += e.stall_l2;
            m.stall_l3 += e.stall_l3;
            m.stall_dram += e.stall_dram;
            m.stall_store += e.stall_store;
            m.stall_core += e.stall_core;
            m.bad_spec_cycles += e.bad_spec_cycles;
        }
        by_pc.into_values().collect()
    }
}

/// Wrong-path execution counters (`ooo.wrong_path = true`).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct WrongPathStats {
    /// Mispredictions whose wrong path was fetched.
    pub episodes: u64,
    /// Episodes in which the wrong path stopped before the branch resolved,
    /// at an instruction it must not execute (system call, serializing
    /// instruction, illegal instruction, fault, write to unallocated memory).
    pub stopped: u64,
    /// Wrong-path micro-ops fetched, renamed into the window and issued to
    /// a functional unit.
    pub fetched: u64,
    pub renamed: u64,
    pub executed: u64,
    /// Wrong-path loads and software prefetches that accessed the L1D, and
    /// how many of them missed in the L1D, the L2 and the L3 (or the
    /// deepest level).
    pub loads: u64,
    pub l1d_misses: u64,
    pub l2_misses: u64,
    pub l3_misses: u64,
    /// I-cache lines the wrong path fetched, and how many missed.
    pub icache_accesses: u64,
    pub icache_misses: u64,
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
    /// Rename slots used (out-of-order): micro-ops renamed and dispatched
    /// into the window, where a macro-fused compare-and-branch pair takes
    /// one slot (its branch is counted in `fused`).
    pub renamed: u64,
    /// Macro-fused branches dispatched into the window (x86 out-of-order
    /// with `ooo.macro_fusion`). Each shares the rename slot of its
    /// flag-setting instruction, so it is not in `renamed`, but has its own
    /// ROB and issue-queue entry: `renamed + fused` micro-ops entered the
    /// window. Left out when zero.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub fused: u64,
    /// Cycles by number of rename slots used (out-of-order).
    pub rename_hist: Vec<u64>,
    /// Micro-ops issued to a functional unit.
    pub issued: u64,
    /// The part of `issued` that was then squashed (out-of-order:
    /// wrong-path micro-ops, and correct-path ones flushed after they
    /// issued and fetched again).
    #[serde(default)]
    pub squashed_issued: u64,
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
    #[serde(default)]
    pub vec_regs_occ: u64,
    /// Busy cycles of every unit of every functional-unit pool, in the
    /// order of the configuration's pools (`ooo.fus` / `inorder.fus`).
    pub fu_unit_busy: Vec<Vec<u64>>,
    /// The part of `fu_unit_busy` that lies after the core's last cycle (an
    /// operation's whole occupancy is booked when it issues): live views
    /// subtract it. Left out when nothing is booked ahead.
    #[serde(default, skip_serializing_if = "all_zero")]
    pub fu_unit_ahead: Vec<Vec<u64>>,
    /// The part of `store_buffer_occ` that lies after the core's last cycle
    /// (in-order: booked when the store issues).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub store_buffer_ahead: u64,
}

fn all_zero(v: &[Vec<u64>]) -> bool {
    v.iter().all(|u| u.iter().all(|&x| x == 0))
}

fn is_zero(v: &u64) -> bool {
    *v == 0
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
        self.fused += o.fused;
        self.issued += o.issued;
        self.squashed_issued += o.squashed_issued;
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
        self.vec_regs_occ += o.vec_regs_occ;
        if self.fu_unit_busy.len() < o.fu_unit_busy.len() {
            self.fu_unit_busy.resize(o.fu_unit_busy.len(), Vec::new());
        }
        for (a, b) in self.fu_unit_busy.iter_mut().zip(&o.fu_unit_busy) {
            addv(a, b);
        }
        self.store_buffer_ahead += o.store_buffer_ahead;
        if self.fu_unit_ahead.len() < o.fu_unit_ahead.len() {
            self.fu_unit_ahead.resize(o.fu_unit_ahead.len(), Vec::new());
        }
        for (a, b) in self.fu_unit_ahead.iter_mut().zip(&o.fu_unit_ahead) {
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
    /// Wrong-path execution (out-of-order cores with `ooo.wrong_path`).
    #[serde(default)]
    pub wrong_path: WrongPathStats,
    /// Per hardware thread of a simultaneously multithreaded out-of-order
    /// core (`ooo.threads` > 1; empty otherwise).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub smt_threads: Vec<SmtThreadStats>,
}

/// One hardware thread of a simultaneously multithreaded out-of-order core.
/// Its top-down slots are its own renamed micro-ops plus an equal share of
/// the core's lost slots, so the threads' slots sum to the core's; its
/// dispatch stalls count the cycles this thread was held back.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SmtThreadStats {
    /// The thread's number within its core, and its hardware thread id.
    pub thread: u32,
    pub tid: u32,
    /// Cycles until the thread's last instruction left the core (the run's
    /// cycles while it runs).
    pub cycles: u64,
    pub insts: u64,
    pub uops: u64,
    /// `insts / cycles`.
    pub ipc: f64,
    /// Cycles the fetch port served this thread, and their fraction of all
    /// fetch cycles (the fetch-slot split).
    pub fetch_cycles: u64,
    pub fetch_share: f64,
    pub fetched_uops: u64,
    pub renamed_uops: u64,
    pub squashed_uops: u64,
    /// Branch mispredictions of this thread.
    pub mispredicts: u64,
    /// Mean reorder-buffer and issue-queue entries held, and the fraction of
    /// the core's occupancy (entries x cycles) they are.
    pub avg_rob_occupancy: f64,
    pub avg_iq_occupancy: f64,
    pub rob_share: f64,
    pub iq_share: f64,
    pub topdown: TopDown,
    pub stalls: DispatchStalls,
    pub exit_code: Option<i64>,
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

/// Version of the JSON results (`simpipe run/gpu/sweep --json`, the Python
/// statistics): every result object carries it as `schema_version`. It
/// grows when a field is removed or changes meaning; new fields keep it.
/// Results without the field come from simpipe 0.1.7 or earlier.
pub const SCHEMA_VERSION: u32 = 1;

/// `inner` serialized with `schema_version` ([`SCHEMA_VERSION`]) as its
/// first field. `inner` must serialize as a JSON object.
#[derive(Serialize)]
pub struct Versioned<'a, T: Serialize> {
    schema_version: u32,
    #[serde(flatten)]
    inner: &'a T,
}

/// See [`Versioned`].
pub fn versioned<T: Serialize>(inner: &T) -> Versioned<'_, T> {
    Versioned { schema_version: SCHEMA_VERSION, inner }
}

/// `inner` as pretty JSON with `schema_version` first.
pub fn versioned_json<T: Serialize>(inner: &T) -> String {
    serde_json::to_string_pretty(&versioned(inner)).unwrap_or_default()
}

/// Fewest measured units a sampled simulation estimates from: with fewer
/// the estimates are `None` (`null` in JSON) and [`SampledStats::warning`]
/// says why.
pub const MIN_SAMPLE_UNITS: u64 = 2;

/// The shortest sampled unit, in instructions: `sim.sampling.unit_insts`
/// below it is raised to it (and the run warns).
pub const MIN_SAMPLE_UNIT: u64 = 100;

/// Results of a sampled (SMARTS-style) simulation. The estimates are
/// `None` (`null` in JSON) when fewer than [`MIN_SAMPLE_UNITS`] units were
/// measured.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SampledStats {
    pub units: u64,
    /// The unit used: `sim.sampling.unit_insts`, at least [`MIN_SAMPLE_UNIT`].
    pub unit_insts: u64,
    /// Detailed, unmeasured instructions before each unit.
    #[serde(default)]
    pub detail_warmup_insts: u64,
    /// The interval used: `sim.sampling.interval_insts`, at least the unit
    /// plus the detailed warm-up.
    pub interval_insts: u64,
    /// The unit asked for (`sim.sampling.unit_insts`), before the minimum.
    #[serde(default)]
    pub requested_unit_insts: u64,
    /// The interval asked for (`sim.sampling.interval_insts`), before the
    /// minimum.
    #[serde(default)]
    pub requested_interval_insts: u64,
    /// All instructions executed (functionally warmed + detailed).
    pub total_insts: u64,
    pub measured_insts: u64,
    pub measured_cycles: u64,
    pub cpi_mean: Option<f64>,
    pub cpi_stddev: Option<f64>,
    /// Half-width of the 95% confidence interval of the mean CPI.
    pub cpi_ci95: Option<f64>,
    /// `cpi_ci95 / cpi_mean`.
    pub rel_error_95: Option<f64>,
    pub ipc_estimate: Option<f64>,
    pub cycles_estimate: Option<f64>,
    /// Per-unit (instructions, cycles).
    pub unit_samples: Vec<(u64, u64)>,
    pub host_seconds: f64,
    /// Aggregate detailed statistics over all measured and warm-up windows.
    pub detailed: SimStats,
}

impl SampledStats {
    /// Why there is no estimate (fewer than [`MIN_SAMPLE_UNITS`] units
    /// measured), or None.
    pub fn warning(&self) -> Option<String> {
        (self.units < MIN_SAMPLE_UNITS).then(|| {
            format!(
                "too few sample units for an estimate: {} measured, at least {MIN_SAMPLE_UNITS} needed; lower the \
                 interval (sim.sampling.interval_insts) or the detailed warm-up \
                 (sim.sampling.detail_warmup_insts), or run more instructions",
                self.units
            )
        })
    }

    /// How the unit or interval asked for was raised to its minimum (a unit
    /// of [`MIN_SAMPLE_UNIT`] instructions, an interval of the unit plus the
    /// detailed warm-up), or None if both were used as given.
    pub fn adjustment(&self) -> Option<String> {
        // Statistics saved before these fields existed read them as 0.
        let unit = self.requested_unit_insts != 0 && self.requested_unit_insts != self.unit_insts;
        let interval = self.requested_interval_insts != 0 && self.requested_interval_insts != self.interval_insts;
        let mut parts = Vec::new();
        if unit {
            parts.push(format!(
                "unit {} raised to {} instructions (the minimum)",
                self.requested_unit_insts, self.unit_insts
            ));
        }
        if interval {
            parts.push(format!(
                "interval {} raised to {} instructions (the unit plus {} detailed warm-up instructions)",
                self.requested_interval_insts, self.interval_insts, self.detail_warmup_insts
            ));
        }
        (!parts.is_empty()).then(|| format!("sampling {}", parts.join("; ")))
    }

    /// Pretty JSON, with `schema_version` ([`SCHEMA_VERSION`]) first.
    pub fn to_json(&self) -> String {
        versioned_json(self)
    }

    pub fn report(&self) -> String {
        let estimate = match (self.ipc_estimate, self.cpi_mean, self.cpi_ci95, self.rel_error_95, self.cycles_estimate)
        {
            (Some(ipc), Some(cpi), Some(ci), Some(rel), Some(cycles)) => format!(
                "estimated IPC {ipc:.4} (CPI {cpi:.4} ± {ci:.4} at 95%, ±{:.2}%)\n  estimated cycles {cycles:.0}",
                rel * 100.0
            ),
            _ => "no estimate (too few units)\n  estimated cycles unavailable".to_string(),
        };
        let mut s = format!(
            "sampled simulation: {} units of {} insts (after {} detailed warm-up insts) every {} insts\n  \
             {estimate} for {} instructions ({} measured), host {:.2}s\n",
            self.units,
            self.unit_insts,
            self.detail_warmup_insts,
            self.interval_insts,
            self.total_insts,
            self.measured_insts,
            self.host_seconds
        );
        if let Some(w) = self.adjustment() {
            s.push_str(&format!("  warning: {w}\n"));
        }
        if let Some(w) = self.warning() {
            s.push_str(&format!("  warning: {w}\n"));
        }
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
    /// Cache coherence (multithreaded runs on several cores).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coherence: Option<crate::mem::coherence::CoherenceStats>,
    /// On-chip interconnect (`mem.noc.topology`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noc: Option<crate::mem::noc::NocStats>,
    /// Threads and scheduling (`sim.multithreaded`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threading: Option<crate::threads::ThreadingStats>,
    /// GPU results of a heterogeneous run (see `hetero`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<crate::hetero::HeteroStats>,
    /// Energy and power estimate (first-order model, see `energy`).
    #[serde(default)]
    pub energy: crate::energy::EnergyReport,
    /// Region of interest of a multithreaded run (see `multicore`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roi: Option<crate::multicore::RoiStats>,
    /// Custom units (`custom.units`), per core and unit.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub custom_units: Vec<CustomUnitStats>,
    /// Host-side summaries of Python components, by unit name (host
    /// dependent, like `host_seconds`).
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub python_components: std::collections::BTreeMap<String, serde_json::Value>,
}

/// Statistics of one custom unit of one core (deterministic).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CustomUnitStats {
    pub core: u32,
    pub name: String,
    pub slot: u8,
    #[serde(rename = "impl")]
    pub impl_: String,
    /// Calls of the unit's functions (not `cx.setarg` or `cx.fence`).
    pub calls: u64,
    /// Calls per function: func -> count.
    pub func_calls: std::collections::BTreeMap<u8, u64>,
    /// Calls that were queued (asynchronous ops).
    pub queued: u64,
    /// Flushes of queued operations.
    pub flushes: u64,
    /// Cycles the unit's pool was occupied.
    pub busy_cycles: u64,
    /// Correct-path calls whose dynamic timing was lost (ring overflow).
    pub timing_fallbacks: u64,
}

impl SimStats {
    /// Pretty JSON, with `schema_version` ([`SCHEMA_VERSION`]) first.
    pub fn to_json(&self) -> String {
        versioned_json(self)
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
        self.report_with(false)
    }

    /// The summary report; `full_threads` lists every core and thread of a
    /// multithreaded run instead of the busiest ones (`--threads-report`).
    pub fn report_with(&self, full_threads: bool) -> String {
        use std::fmt::Write;
        let compact = crate::multicore::compact(self, full_threads);
        let mut s = String::new();
        let _ = writeln!(s, "==================== simpipe report ====================");
        let _ = writeln!(s, "config        : {} ({})", self.config_name, self.isa);
        let _ = writeln!(s, "stop reason   : {}", self.stop_reason);
        if let Some(c) = self.exit_code {
            let _ = writeln!(s, "exit code     : {c}");
        }
        for w in &self.meta.warnings {
            let _ = writeln!(s, "warning       : {w}");
        }
        let _ = writeln!(s, "cycles        : {}", self.cycles);
        let _ = writeln!(s, "instructions  : {}", self.insts);
        let _ = writeln!(s, "IPC           : {:.4}", self.ipc);
        let _ = writeln!(s, "host time     : {:.3}s ({:.1} KIPS)", self.host_seconds, self.kips);
        for c in self.cores.iter().take(if compact { 0 } else { usize::MAX }) {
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
            // No top-down breakdown when nothing was timed (it would read as
            // all front-end stalls).
            if c.topdown.slots > 0 && c.insts > 0 {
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
            for t in &c.smt_threads {
                let f = t.topdown.fractions();
                let _ = writeln!(
                    s,
                    "  thread {}: IPC {:.4}  insts {}  fetch {:.1}%  ROB {:.1}%  IQ {:.1}%  retiring {:.1}%  bad-spec \
                     {:.1}%  frontend {:.1}%  backend {:.1}%",
                    t.thread,
                    t.ipc,
                    t.insts,
                    t.fetch_share * 100.0,
                    t.rob_share * 100.0,
                    t.iq_share * 100.0,
                    f[0].1 * 100.0,
                    f[1].1 * 100.0,
                    f[2].1 * 100.0,
                    (f[3].1 + f[4].1) * 100.0
                );
            }
            let w = &c.wrong_path;
            if w.episodes > 0 {
                let _ = writeln!(
                    s,
                    "  wrong path: {} episodes  uops fetched {}  executed {}  loads {} (L1D misses {})",
                    w.episodes, w.fetched, w.executed, w.loads, w.l1d_misses
                );
            }
        }
        if compact {
            s.push_str(&crate::multicore::cache_summary(self));
        }
        for c in self.caches.iter().take(if compact { 0 } else { usize::MAX }) {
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
        s.push_str(&crate::multicore::report_section(self, full_threads));
        if let Some(c) = &self.coherence {
            let _ = writeln!(
                s,
                "coherence ({}): c2c {}  invalidations {}  upgrades {}  downgrades {}  coherence misses {} \
                 (true sharing {}, false sharing {})",
                c.protocol,
                c.c2c_transfers,
                c.invalidations,
                c.upgrades,
                c.downgrades,
                c.coherence_misses,
                c.true_sharing_misses,
                c.false_sharing_misses
            );
            for (a, n) in c.false_sharing_lines.iter().take(3) {
                let _ = writeln!(s, "  false sharing: line 0x{a:x} {n} misses");
            }
            crate::mem::coherence::report_more(c, &mut s);
        }
        if let Some(n) = &self.noc {
            let _ = writeln!(
                s,
                "noc ({}): messages {}  avg hops {:.2}  avg latency {:.1}  contention cycles {}",
                n.topology,
                n.messages,
                n.avg_hops(),
                n.avg_latency(),
                n.contention_cycles
            );
            crate::mem::coherence::report_noc(n, self.cycles, &mut s);
        }
        if !self.custom_units.is_empty() {
            let _ = writeln!(s, "custom units:");
            let _ = writeln!(
                s,
                "  {:<4} {:<16} {:>4} {:<26} {:>10} {:>8} {:>8} {:>12} {:>9}",
                "core", "unit", "slot", "impl", "calls", "queued", "flushes", "busy cycles", "fallback"
            );
            for u in &self.custom_units {
                let _ = writeln!(
                    s,
                    "  {:<4} {:<16} {:>4} {:<26} {:>10} {:>8} {:>8} {:>12} {:>9}",
                    u.core, u.name, u.slot, u.impl_, u.calls, u.queued, u.flushes, u.busy_cycles, u.timing_fallbacks
                );
            }
        }
        for (name, r) in &self.python_components {
            let n = |k: &str| r.get(k).and_then(serde_json::Value::as_f64).unwrap_or(0.0);
            let _ = writeln!(
                s,
                "python component {name}: calls {}  p50 {:.2} us  p99 {:.2} us  share of host time {:.1}%",
                n("calls"),
                n("p50_ns") / 1e3,
                n("p99_ns") / 1e3,
                n("share_of_host_time") * 100.0
            );
        }
        let e = &self.energy;
        if e.total_j > 0.0 {
            let _ = writeln!(
                s,
                "energy {:.4} mJ  avg power {:.3} W  {:.3} nJ/inst  (first-order model; --energy for the breakdown)",
                e.total_j * 1e3,
                e.avg_power_w,
                e.energy_per_inst_nj
            );
        }
        s
    }
}
