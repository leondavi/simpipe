//! Kernel profile: per-instruction counters, operation counts by precision,
//! bytes moved at each memory level and a roofline summary.

use super::config::GpuConfig;
use super::isa::{Opcode, Ty};
use serde::{Deserialize, Serialize};

/// Issue slots lost while the SG at the head of a scheduler's candidate
/// list waited at this instruction, by reason (see `StallBreakdown`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PcStalls {
    pub scoreboard: u64,
    pub memory: u64,
    pub pipeline: u64,
    pub mem_throttle: u64,
    pub barrier: u64,
}

impl PcStalls {
    pub fn total(&self) -> u64 {
        self.scoreboard + self.memory + self.pipeline + self.mem_throttle + self.barrier
    }
    /// Add `n` slots of the reason with index `r` (field order).
    pub(crate) fn add(&mut self, r: usize, n: u64) {
        match r {
            0 => self.scoreboard += n,
            1 => self.memory += n,
            2 => self.pipeline += n,
            3 => self.mem_throttle += n,
            _ => self.barrier += n,
        }
    }
}

/// Counters of one instruction of the kernel, summed over all SGs and CUs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PcProfile {
    pub pc: u32,
    /// Source line of the instruction.
    pub line: u32,
    /// The instruction as assembly.
    pub text: String,
    /// SG instructions issued.
    pub execs: u64,
    /// Thread instructions: active lanes whose guard was true.
    pub thread_execs: u64,
    /// Issue-slot stalls attributed to SGs waiting to issue this instruction.
    pub stalls: PcStalls,
    /// Global memory: 32-byte sectors and 128-byte segments (transactions)
    /// requested.
    pub sectors: u64,
    pub transactions: u64,
    /// Local memory: extra serialized cycles from bank conflicts.
    pub bank_conflicts: u64,
    /// A barrier instruction: SG-cycles its SGs waited there (see
    /// `BarrierStats::sg_wait_cycles`).
    pub barrier_wait: u64,
}

/// Arithmetic operations executed, by precision class. A fused
/// multiply-add counts as two operations, an add, subtract or multiply as
/// one (per element of a packed register); `dot4` counts eight 8-bit
/// operations per lane, a `tmac` 2 x M x N x K.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FlopCounts {
    /// f32 add, sub, mul, fma/mad on the ALU.
    pub fp32: u64,
    /// f16 operations on the ALU (`.f16x2`).
    pub fp16: u64,
    /// bf16 operations on the ALU (`.bf16x2`).
    pub bf16: u64,
    /// 8-bit integer operations of `dot4` on the ALU.
    pub int8: u64,
    /// f16 / bf16 multiply-accumulates on the matrix unit (two operations
    /// each, f32 accumulation).
    pub matrix_fp16: u64,
    /// 8-bit integer multiply-accumulates on the matrix unit.
    pub matrix_int8: u64,
    /// Special-function operations (rcp, sqrt, rsqrt, sin, cos, ex2, lg2,
    /// f32 div), one per lane; not part of the floating-point totals.
    pub sfu: u64,
}

impl FlopCounts {
    /// Floating-point operations of every precision.
    pub fn float_total(&self) -> u64 {
        self.fp32 + self.fp16 + self.bf16 + self.matrix_fp16
    }
    /// All arithmetic operations (floating point and 8-bit integer).
    pub fn total(&self) -> u64 {
        self.float_total() + self.int8 + self.matrix_int8
    }

    /// Count `execs` executions of one SG instruction with `lanes` active
    /// lanes in all (the sum over the executions).
    pub(crate) fn count(&mut self, op: Opcode, ty: Ty, src_ty: Ty, execs: u64, lanes: u64) {
        use Opcode as O;
        let per_lane = match op {
            O::Add | O::Sub | O::Mul => 1,
            O::Fma | O::Mad => 2,
            _ => 0,
        };
        match op {
            O::Dot4 => self.int8 += 8 * lanes,
            O::Tmac(tile) => {
                // Per execution: the tile's operations, whatever the lanes.
                let ops = 2 * super::matrix::macs(tile) * execs;
                if matches!(src_ty, Ty::S8 | Ty::U8) {
                    self.matrix_int8 += ops;
                } else {
                    self.matrix_fp16 += ops;
                }
            }
            O::Rcp | O::Sqrt | O::Rsqrt | O::Sin | O::Cos | O::Ex2 | O::Lg2 => self.sfu += lanes,
            O::Div if ty == Ty::F32 => self.sfu += lanes,
            _ if per_lane == 0 => {}
            _ => match ty {
                Ty::F32 => self.fp32 += per_lane * lanes,
                Ty::F16x2 => self.fp16 += 2 * per_lane * lanes,
                Ty::Bf16x2 => self.bf16 += 2 * per_lane * lanes,
                _ => {}
            },
        }
    }
}

/// Bytes moved at each level of the memory hierarchy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemBytes {
    /// Local (work-group shared) memory: bytes accessed by active lanes.
    pub local: u64,
    /// L1 data caches: demand accesses x line size.
    pub l1: u64,
    /// L2: accesses (L1 misses, stores, atomics) x line size.
    pub l2: u64,
    /// DRAM data bus bytes (reads and writes, the end-of-launch write-back
    /// included).
    pub dram: u64,
}

/// Peak and achieved rate of one class of operations.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Ceiling {
    /// `fp32`, `fp16`, `bf16`, `int8`, `matrix_fp16`, `matrix_int8`, or a
    /// memory level: `dram`, `l2`, `l1`, `local`.
    pub name: String,
    /// Peak operations (or bytes) per cycle of the whole GPU.
    pub peak_per_cycle: f64,
    /// Achieved operations (or bytes) per cycle over the launch.
    pub achieved_per_cycle: f64,
}

/// Roofline summary of a launch: achieved compute and DRAM bandwidth
/// against the configured peaks.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Roofline {
    /// The clock used to turn cycles into seconds (`clock_ghz`).
    pub clock_ghz: f64,
    /// Operation class with the most operations: its peak is the compute
    /// roof. Empty for a launch without arithmetic.
    pub class: String,
    /// Operations of all classes per DRAM byte.
    pub arithmetic_intensity: f64,
    /// Operations per cycle (all classes) and their rate in GFLOP/s (or
    /// GOP/s).
    pub achieved_ops_per_cycle: f64,
    pub achieved_gops: f64,
    /// Compute roof of `class`, per cycle and in GOP/s.
    pub peak_ops_per_cycle: f64,
    pub peak_gops: f64,
    /// DRAM bytes per cycle and GB/s, achieved and peak.
    pub achieved_dram_bytes_per_cycle: f64,
    pub achieved_dram_gbs: f64,
    pub peak_dram_bytes_per_cycle: f64,
    pub peak_dram_gbs: f64,
    /// Arithmetic intensity at which the compute and DRAM roofs meet.
    pub ridge_point: f64,
    /// `min(compute roof, intensity x DRAM roof)` per cycle.
    pub attainable_ops_per_cycle: f64,
    /// `compute` (intensity at or above the ridge point), `memory` (below
    /// it) or `none` (no arithmetic and no DRAM traffic).
    pub bound: String,
    /// Achieved / attainable.
    pub efficiency: f64,
    /// Every compute and memory roof with its achieved rate.
    pub ceilings: Vec<Ceiling>,
}

/// ALU lane operations one CU can sustain per cycle on `cfg` (the
/// configured, not the MIMD-derived, configuration): the lanes the ALU
/// pipelines keep busy, at most what the schedulers issue.
pub fn cu_alu_lane_ops(cfg: &GpuConfig) -> u64 {
    // An SG holds a pipeline for ceil(sg_size / lanes) cycles (`sm.rs`), so
    // lanes beyond the SG size, or left over in the last pass, do no work;
    // under MIMD every lane is a scalar unit.
    let (units, lanes) = (cfg.alu.units as u64, cfg.alu.lanes.max(1) as u64);
    let mimd = cfg.exec_model == crate::gpu::config::ExecModel::Mimd;
    let ws = cfg.warp_size.max(1) as u64;
    let busy = if mimd { units * lanes } else { units * ws / ws.div_ceil(lanes) };
    // Each scheduler issues at most `issue_width` instructions per cycle,
    // each of one SG's lanes (one thread on a MIMD core).
    let issue = if mimd {
        cfg.mimd_shape().0 as u64 * cfg.issue_width as u64
    } else {
        cfg.schedulers_per_sm as u64 * cfg.issue_width as u64 * ws
    };
    busy.min(issue)
}

/// Peak operations per cycle of each class on `cfg` (the configured, not
/// the MIMD-derived, configuration: the hardware is the same).
pub fn compute_peaks(cfg: &GpuConfig) -> [(&'static str, f64); 6] {
    let sms = cfg.num_sms as f64;
    // One fma (two operations) per ALU lane operation.
    let fp32 = sms * cu_alu_lane_ops(cfg) as f64 * 2.0;
    let mx = sms * cfg.matrix.units as f64 * 2.0;
    [
        ("fp32", fp32),
        ("fp16", 2.0 * fp32),
        ("bf16", 2.0 * fp32),
        // dot4: eight operations per lane where an fma has two.
        ("int8", 4.0 * fp32),
        ("matrix_fp16", mx * cfg.matrix.macs_per_cycle as f64),
        ("matrix_int8", mx * cfg.matrix.int8_macs_per_cycle as f64),
    ]
}

/// The roofline of a launch over `cycles` cycles (the launch and its
/// end-of-launch write-back, whose bytes `bytes.dram` includes).
pub fn roofline(cfg: &GpuConfig, cycles: u64, flops: &FlopCounts, bytes: &MemBytes) -> Roofline {
    let cyc = cycles.max(1) as f64;
    let ghz = cfg.clock_ghz;
    let peaks = compute_peaks(cfg);
    let counts = [flops.fp32, flops.fp16, flops.bf16, flops.int8, flops.matrix_fp16, flops.matrix_int8];
    let mut ceilings: Vec<Ceiling> = peaks
        .iter()
        .zip(counts)
        .map(|(&(name, peak), n)| Ceiling {
            name: name.to_string(),
            peak_per_cycle: peak,
            achieved_per_cycle: n as f64 / cyc,
        })
        .collect();
    // `dram.bytes_per_cycle` is per DRAM cycle; the memory system runs it
    // at the GPU clock (`DramConfig::at_clock`), and so does the roof.
    let dram_peak = cfg.dram.at_clock(cfg.clock_ghz).bytes_per_cycle * cfg.dram.channels as f64;
    let l2_peak = (cfg.l2.ports * cfg.l2.line_bytes) as f64;
    let l1_peak = cfg.num_sms as f64 * (cfg.l1.ports * cfg.l1.line_bytes) as f64;
    let local_peak = cfg.num_sms as f64 * (cfg.shared_banks * cfg.shared_bank_bytes) as f64;
    for (name, peak, b) in [
        ("dram", dram_peak, bytes.dram),
        ("l2", l2_peak, bytes.l2),
        ("l1", l1_peak, bytes.l1),
        ("local", local_peak, bytes.local),
    ] {
        ceilings.push(Ceiling { name: name.to_string(), peak_per_cycle: peak, achieved_per_cycle: b as f64 / cyc });
    }
    let total = flops.total();
    let (class, peak) =
        match counts.iter().enumerate().filter(|(_, &n)| n > 0).max_by_key(|(i, &n)| (n, usize::MAX - i)) {
            Some((i, _)) => (peaks[i].0.to_string(), peaks[i].1),
            None => (String::new(), peaks[0].1),
        };
    let ai = if bytes.dram == 0 {
        if total > 0 {
            f64::INFINITY
        } else {
            0.0
        }
    } else {
        total as f64 / bytes.dram as f64
    };
    let ridge = if dram_peak > 0.0 { peak / dram_peak } else { f64::INFINITY };
    let attainable = peak.min(ai * dram_peak);
    let achieved = total as f64 / cyc;
    let bound = if total == 0 && bytes.dram == 0 {
        "none"
    } else if ai >= ridge {
        "compute"
    } else {
        "memory"
    };
    let dram_bpc = bytes.dram as f64 / cyc;
    Roofline {
        clock_ghz: cfg.clock_ghz,
        class,
        // JSON has no infinity: a launch without DRAM traffic reports 0
        // here and `compute` as its bound.
        arithmetic_intensity: if ai.is_finite() { ai } else { 0.0 },
        achieved_ops_per_cycle: achieved,
        achieved_gops: achieved * ghz,
        peak_ops_per_cycle: peak,
        peak_gops: peak * ghz,
        achieved_dram_bytes_per_cycle: dram_bpc,
        achieved_dram_gbs: dram_bpc * ghz,
        peak_dram_bytes_per_cycle: dram_peak,
        peak_dram_gbs: dram_peak * ghz,
        ridge_point: if ridge.is_finite() { ridge } else { 0.0 },
        attainable_ops_per_cycle: attainable,
        bound: bound.to_string(),
        efficiency: if attainable > 0.0 { achieved / attainable } else { 0.0 },
        ceilings,
    }
}

impl super::stats::LaunchStats {
    /// Human-readable profile: operations by precision, bytes per memory
    /// level, the roofline, and the instructions ranked by issue slots
    /// spent on them (issued plus stalled), at most `top` of them (0 = all).
    pub fn profile_report(&self, top: usize) -> String {
        let mut s = String::new();
        let f = &self.flops;
        s.push_str(&format!(
            "operations: fp32 {}  fp16 {}  bf16 {}  int8 {}  matrix fp16 {}  matrix int8 {}  (sfu {})\n",
            f.fp32, f.fp16, f.bf16, f.int8, f.matrix_fp16, f.matrix_int8, f.sfu
        ));
        let b = &self.mem_bytes;
        s.push_str(&format!("bytes: local {}  L1 {}  L2 {}  DRAM {}\n", b.local, b.l1, b.l2, b.dram));
        let r = &self.roofline;
        if r.class.is_empty() {
            s.push_str("roofline: no arithmetic");
        } else {
            s.push_str(&format!(
                "roofline: {} {:.1} GOP/s of {:.1} peak ({:.2} op/cycle of {:.0})",
                r.class, r.achieved_gops, r.peak_gops, r.achieved_ops_per_cycle, r.peak_ops_per_cycle
            ));
        }
        s.push_str(&format!(
            "; DRAM {:.1} GB/s of {:.1}; intensity {:.3} op/B (ridge {:.2}): {} bound, {:.1}% of attainable\n",
            r.achieved_dram_gbs,
            r.peak_dram_gbs,
            r.arithmetic_intensity,
            r.ridge_point,
            r.bound,
            r.efficiency * 100.0
        ));
        let mut rows: Vec<&PcProfile> = self.pc_profile.iter().filter(|p| p.execs + p.stalls.total() > 0).collect();
        rows.sort_by_key(|p| (std::cmp::Reverse(p.execs + p.stalls.total()), p.pc));
        let n = if top == 0 { rows.len() } else { top.min(rows.len()) };
        let total: u64 = self.pc_profile.iter().map(|p| p.execs + p.stalls.total()).sum::<u64>().max(1);
        s.push_str(&format!(
            "{:>4} {:>5} {:<38} {:>6} {:>8} {:>6} {:>9} {:>9} {:>9} {:>9} {:>9} {:>7} {:>6}\n",
            "pc",
            "line",
            "instruction",
            "slots%",
            "SG-insts",
            "lanes",
            "scorebd",
            "memory",
            "pipeline",
            "throttle",
            "barrier",
            "sectors",
            "bankc"
        ));
        for p in &rows[..n] {
            let mut text = p.text.clone();
            if text.chars().count() > 38 {
                text = text.chars().take(37).collect::<String>() + "~";
            }
            s.push_str(&format!(
                "{:>4} {:>5} {:<38} {:>5.1}% {:>8} {:>6.1} {:>9} {:>9} {:>9} {:>9} {:>9} {:>7} {:>6}\n",
                p.pc,
                p.line,
                text,
                100.0 * (p.execs + p.stalls.total()) as f64 / total as f64,
                p.execs,
                p.thread_execs as f64 / p.execs.max(1) as f64,
                p.stalls.scoreboard,
                p.stalls.memory,
                p.stalls.pipeline,
                p.stalls.mem_throttle,
                p.stalls.barrier,
                p.sectors,
                p.bank_conflicts
            ));
        }
        if n < rows.len() {
            s.push_str(&format!("({} more instructions)\n", rows.len() - n));
        }
        s.push_str(&self.barrier_report());
        s
    }

    /// The barrier part of [`profile_report`](Self::profile_report): the
    /// launch totals and, per barrier instruction, its executions, the issue
    /// slots charged to it and the SG-cycles spent waiting there. Empty for
    /// a kernel without barriers.
    pub fn barrier_report(&self) -> String {
        let b = &self.barrier;
        let bars: Vec<&PcProfile> =
            self.pc_profile.iter().filter(|p| p.text.starts_with("barrier.") && p.execs > 0).collect();
        if b.executed == 0 && bars.is_empty() {
            return String::new();
        }
        let mut s = format!(
            "barriers: {} executed ({} barrier.wait and {} barrier.arrive arrivals); arrival skew mean {:.1} max {} cycles; \
             release latency {} cycles; {} fenced, fence drain {} cycles; SG wait {} cycles; barrier slots {}\n",
            b.executed,
            b.sync_arrivals,
            b.arrive_arrivals,
            b.wait_mean,
            b.wait_max,
            b.release_latency_cycles,
            b.fenced,
            b.fence_drain_cycles,
            b.sg_wait_cycles,
            b.slots_by_sg.iter().sum::<u64>()
        );
        if b.wait_by_sg.iter().any(|&w| w > 0) && b.wait_by_sg.len() <= 64 {
            let w: Vec<String> = b.wait_by_sg.iter().map(|w| w.to_string()).collect();
            s.push_str(&format!("SG wait by SG index in the WG: {}\n", w.join(" ")));
        }
        if !bars.is_empty() {
            s.push_str(&format!(
                "{:>4} {:>5} {:<38} {:>8} {:>9} {:>11}\n",
                "pc", "line", "barrier", "SG-insts", "slots", "SG wait"
            ));
            for p in bars {
                s.push_str(&format!(
                    "{:>4} {:>5} {:<38} {:>8} {:>9} {:>11}\n",
                    p.pc, p.line, p.text, p.execs, p.stalls.barrier, p.barrier_wait
                ));
            }
        }
        s
    }
}
