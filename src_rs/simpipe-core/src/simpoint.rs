//! SimPoint flow: simulate a few representative intervals of a long program
//! from checkpoints and combine their CPI with the SimPoint weights.
//!
//! 1. Write basic-block vectors of a functional run ([`crate::bbv`],
//!    `simpipe exec PROG --bbv prog.bb --bbv-interval N`).
//! 2. Run the SimPoint tool on them; it writes the chosen intervals
//!    (`.simpoints`: lines `<interval index> <cluster>`) and their weights
//!    (`.weights`: lines `<weight> <cluster>`).
//! 3. [`SimpointPlan::new`] turns those into checkpoint positions: interval
//!    `i` starts at instruction `i * N`; its checkpoint is taken `warmup`
//!    instructions earlier so that caches and predictors can be warmed
//!    functionally after the restore (`simpipe checkpoint PROG --simpoints
//!    ... -o DIR` writes the checkpoints and the plan, `simpoints.json`).
//! 4. [`run_plan`] restores every checkpoint under one timing configuration,
//!    warms up, simulates `N` instructions in detail and reports the weighted
//!    CPI, `sum(w_i * CPI_i) / sum(w_i)`, and IPC = 1 / CPI (`simpipe
//!    simpoint DIR -p PRESET`).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::checkpoint::{Checkpoint, CkptAt};
use crate::config::SimConfig;
use crate::sim::{Program, Simulation};
use crate::types::{SimError, SimResult};

/// File name of the plan written next to the checkpoints.
pub const PLAN_FILE: &str = "simpoints.json";

/// One simulation point of a plan.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct PlanPoint {
    /// SimPoint cluster id.
    pub cluster: u64,
    /// Interval index (the interval starts at instruction `index * interval`).
    pub index: u64,
    /// Weight of the cluster (fraction of the program's intervals).
    pub weight: f64,
    /// Instruction count at which the checkpoint is taken.
    pub start: u64,
    /// Instructions of functional warm-up after the restore (`index *
    /// interval - start`; less than the plan's warm-up near the start).
    pub warmup: u64,
    /// Checkpoint file, relative to the plan's directory.
    pub checkpoint: String,
}

/// Simulation points and how to run them.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SimpointPlan {
    /// Instructions per interval (the `--bbv-interval` used for the vectors).
    pub interval: u64,
    /// Requested functional warm-up before each interval.
    pub warmup: u64,
    pub points: Vec<PlanPoint>,
}

/// Parse SimPoint's `.simpoints` and `.weights` files into (index, cluster,
/// weight) triples, in the order of the `.simpoints` file.
pub fn parse_simpoints(simpoints: &str, weights: &str) -> SimResult<Vec<(u64, u64, f64)>> {
    fn pairs<T: std::str::FromStr>(text: &str, what: &str) -> SimResult<Vec<(T, u64)>> {
        let mut v = Vec::new();
        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut it = line.split_whitespace();
            let bad = || SimError::Config(format!("{what} line {}: expected two numbers, got `{line}`", n + 1));
            let a = it.next().and_then(|x| x.parse::<T>().ok()).ok_or_else(bad)?;
            let b = it.next().and_then(|x| x.parse::<u64>().ok()).ok_or_else(bad)?;
            if it.next().is_some() {
                return Err(bad());
            }
            v.push((a, b));
        }
        Ok(v)
    }
    let points: Vec<(u64, u64)> = pairs(simpoints, "simpoints")?;
    let weights: Vec<(f64, u64)> = pairs(weights, "weights")?;
    if points.is_empty() {
        return Err(SimError::Config("the simpoints file lists no simulation points".into()));
    }
    let mut out = Vec::new();
    for (index, cluster) in points {
        let w = weights
            .iter()
            .find(|w| w.1 == cluster)
            .map(|w| w.0)
            .ok_or_else(|| SimError::Config(format!("no weight for cluster {cluster} in the weights file")))?;
        if !(w.is_finite() && w >= 0.0) {
            return Err(SimError::Config(format!("weight of cluster {cluster} must be >= 0 (got {w})")));
        }
        if out.iter().any(|&(_, c, _)| c == cluster) {
            return Err(SimError::Config(format!("cluster {cluster} is listed twice in the simpoints file")));
        }
        out.push((index, cluster, w));
    }
    Ok(out)
}

impl SimpointPlan {
    /// A plan for `points` ((index, cluster, weight), see [`parse_simpoints`]).
    pub fn new(points: &[(u64, u64, f64)], interval: u64, warmup: u64) -> SimResult<Self> {
        if interval == 0 {
            return Err(SimError::Config("the simpoint interval must be at least 1 instruction".into()));
        }
        let points = points
            .iter()
            .map(|&(index, cluster, weight)| {
                let begin = index.checked_mul(interval).ok_or_else(|| {
                    SimError::Config(format!("interval {index} of {interval} instructions is out of range"))
                })?;
                let start = begin.saturating_sub(warmup);
                Ok(PlanPoint {
                    cluster,
                    index,
                    weight,
                    start,
                    warmup: begin - start,
                    checkpoint: format!("simpoint-{cluster}.ckpt"),
                })
            })
            .collect::<SimResult<Vec<_>>>()?;
        Ok(SimpointPlan { interval, warmup, points })
    }

    /// Checkpoint positions, in the order of `points`.
    pub fn positions(&self) -> Vec<CkptAt> {
        self.points.iter().map(|p| CkptAt::Insts(p.start)).collect()
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap()
    }

    /// Read the plan of a checkpoint directory.
    pub fn read_dir(dir: &Path) -> SimResult<Self> {
        let path = dir.join(PLAN_FILE);
        let text = crate::hostpath::read_input_string(&path, crate::hostpath::MAX_TEXT_BYTES)
            .map_err(|e| SimError::Load(format!("{}: {e}", path.display())))?;
        let plan: SimpointPlan =
            serde_json::from_str(&text).map_err(|e| SimError::Load(format!("{}: {e}", path.display())))?;
        if plan.interval == 0 || plan.points.is_empty() {
            return Err(SimError::Load(format!("{}: no interval or no points", path.display())));
        }
        Ok(plan)
    }
}

/// Run `fe` functionally, save a checkpoint for every point of `plan` into
/// `dir` (created if needed) and write the plan there ([`PLAN_FILE`]).
pub fn save_plan(
    fe: &mut dyn crate::isa::Frontend,
    symbols: &std::collections::BTreeMap<crate::types::Addr, String>,
    program: &crate::meta::ProgramMeta,
    args: &[String],
    plan: &SimpointPlan,
    dir: &Path,
) -> SimResult<()> {
    let ckpts = crate::checkpoint::take_checkpoints(fe, symbols, program, args, &plan.positions())?;
    std::fs::create_dir_all(dir).map_err(|e| SimError::Other(format!("{}: {e}", dir.display())))?;
    for (c, p) in ckpts.iter().zip(&plan.points) {
        c.write(&dir.join(&p.checkpoint).to_string_lossy())?;
    }
    let path = dir.join(PLAN_FILE);
    std::fs::write(&path, plan.to_json()).map_err(|e| SimError::Other(format!("{}: {e}", path.display())))
}

/// Result of one simulation point.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct PointResult {
    pub cluster: u64,
    pub index: u64,
    pub weight: f64,
    /// Detailed instructions and cycles of the interval.
    pub insts: u64,
    pub cycles: u64,
    pub cpi: f64,
    pub ipc: f64,
}

/// Weighted combination of the simulation points.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SimpointResult {
    pub config_name: String,
    pub interval: u64,
    pub points: Vec<PointResult>,
    /// Sum of the weights (1 when every cluster is simulated).
    pub total_weight: f64,
    /// `sum(w_i * CPI_i) / sum(w_i)`.
    pub weighted_cpi: f64,
    /// `1 / weighted_cpi`.
    pub weighted_ipc: f64,
}

impl SimpointResult {
    /// Combine per-point results.
    pub fn combine(config_name: &str, interval: u64, points: Vec<PointResult>) -> Self {
        let total: f64 = points.iter().map(|p| p.weight).sum();
        let cpi = if total > 0.0 { points.iter().map(|p| p.weight * p.cpi).sum::<f64>() / total } else { 0.0 };
        SimpointResult {
            config_name: config_name.to_string(),
            interval,
            points,
            total_weight: total,
            weighted_cpi: cpi,
            weighted_ipc: if cpi > 0.0 { 1.0 / cpi } else { 0.0 },
        }
    }

    /// Human-readable table.
    pub fn report(&self) -> String {
        let mut s = format!(
            "simpoints on {} ({} instructions per interval)\n{:>8} {:>10} {:>8} {:>12} {:>12} {:>8}\n",
            self.config_name, self.interval, "cluster", "interval", "weight", "insts", "cycles", "CPI"
        );
        for p in &self.points {
            s.push_str(&format!(
                "{:>8} {:>10} {:>8.4} {:>12} {:>12} {:>8.4}\n",
                p.cluster, p.index, p.weight, p.insts, p.cycles, p.cpi
            ));
        }
        s.push_str(&format!(
            "weighted CPI {:.4}  IPC {:.4}  (total weight {:.4})\n",
            self.weighted_cpi, self.weighted_ipc, self.total_weight
        ));
        s
    }
}

/// Simulate one point: restore, warm up, run `interval` instructions.
pub fn run_point(ckpt: &Checkpoint, point: &PlanPoint, interval: u64, cfg: &SimConfig) -> SimResult<PointResult> {
    let mut c = cfg.clone();
    c.sim.warmup_insts = point.warmup;
    c.sim.max_insts = interval;
    c.sim.echo_stdout = false;
    let mut sim = Simulation::new(c, &Program::Checkpoint(ckpt.clone()), &[])?;
    let st = sim.run()?;
    let cpi = if st.insts > 0 { st.cycles as f64 / st.insts as f64 } else { 0.0 };
    Ok(PointResult {
        cluster: point.cluster,
        index: point.index,
        weight: point.weight,
        insts: st.insts,
        cycles: st.cycles,
        cpi,
        ipc: st.ipc,
    })
}

/// Simulate every point of the plan in `dir` under `cfg` on `jobs` host
/// threads (results do not depend on it) and combine them.
pub fn run_plan(dir: &Path, cfg: &SimConfig, jobs: usize) -> SimResult<SimpointResult> {
    crate::ext::refuse_checkpoints(cfg, "SimPoint runs")?;
    let plan = SimpointPlan::read_dir(dir)?;
    let results = crate::par::map_indexed(plan.points.len(), jobs.max(1), |i| {
        let p = &plan.points[i];
        let path = dir.join(&p.checkpoint);
        let ckpt = Checkpoint::read(&path.to_string_lossy())?;
        run_point(&ckpt, p, plan.interval, cfg)
            .map_err(|e| SimError::Other(format!("simpoint {} ({}): {e}", p.cluster, path.display())))
    });
    let points = results.into_iter().collect::<SimResult<Vec<_>>>()?;
    Ok(SimpointResult::combine(&cfg.name, plan.interval, points))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simpoint_files_parse_into_a_plan() {
        let pts = parse_simpoints("12 0\n3 1\n# comment\n\n0 2\n", "0.5 0\n0.3 1\n0.2 2\n").unwrap();
        assert_eq!(pts, vec![(12, 0, 0.5), (3, 1, 0.3), (0, 2, 0.2)]);
        let plan = SimpointPlan::new(&pts, 1000, 1500).unwrap();
        let starts: Vec<(u64, u64)> = plan.points.iter().map(|p| (p.start, p.warmup)).collect();
        assert_eq!(starts, vec![(10_500, 1500), (1500, 1500), (0, 0)]);
        assert_eq!(plan.points[1].checkpoint, "simpoint-1.ckpt");
        assert!(parse_simpoints("1 0\n", "0.5 1\n").unwrap_err().to_string().contains("no weight for cluster 0"));
        assert!(parse_simpoints("1 0 7\n", "1 0\n").is_err());
        assert!(parse_simpoints("", "").is_err());
        assert!(parse_simpoints("1 0\n2 0\n", "1 0\n").is_err());
    }

    #[test]
    fn weighted_cpi_combines_points() {
        let p = |cluster, weight, cpi: f64| PointResult { cluster, weight, cpi, ipc: 1.0 / cpi, ..Default::default() };
        let r = SimpointResult::combine("x", 100, vec![p(0, 0.75, 1.0), p(1, 0.25, 3.0)]);
        assert!((r.weighted_cpi - 1.5).abs() < 1e-12);
        assert!((r.weighted_ipc - 1.0 / 1.5).abs() < 1e-12);
        // Weights that do not sum to one are normalized.
        let r = SimpointResult::combine("x", 100, vec![p(0, 3.0, 1.0), p(1, 1.0, 3.0)]);
        assert!((r.weighted_cpi - 1.5).abs() < 1e-12);
    }
}
