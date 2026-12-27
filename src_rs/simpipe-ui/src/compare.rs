//! A/B comparison of two CPU runs.
//!
//! A run comes from a statistics JSON (what `simpipe run --json` and the
//! app's own export write), from the run on screen, or from running the
//! loaded program on two configurations side by side. The key statistics are
//! extracted into [`Metric`]s, and [`deltas`] pairs them up: the difference,
//! the relative change and whether it is an improvement.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;

use simpipe_core::config::{self, SimConfig};
use simpipe_core::stats::{SampledStats, SimStats};

use crate::worker::Source;

/// Which direction of change is an improvement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Better {
    Higher,
    Lower,
    /// Neither (a count that only describes the run).
    Neutral,
}

/// How a metric's values are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// A plain number with this many decimals.
    Num(u8),
    /// An event count (thousands separators).
    Count,
    /// A fraction shown as a percentage; differences are percentage points.
    Percent,
    /// Cycles with one decimal.
    Cycles,
}

/// One statistic of one run.
#[derive(Clone, Debug, PartialEq)]
pub struct Metric {
    /// Stable identifier, used to pair the metrics of two runs.
    pub key: String,
    pub group: &'static str,
    pub label: String,
    pub value: f64,
    pub unit: Unit,
    pub better: Better,
}

fn m(
    key: impl Into<String>,
    group: &'static str,
    label: impl Into<String>,
    value: f64,
    unit: Unit,
    better: Better,
) -> Metric {
    Metric { key: key.into(), group, label: label.into(), value, unit, better }
}

/// Summary of a sampled run (its estimates replace the detailed totals;
/// None when it measured too few units for an estimate).
#[derive(Clone, Debug, PartialEq)]
pub struct Sampled {
    pub ipc_estimate: Option<f64>,
    pub cycles_estimate: Option<f64>,
    pub total_insts: u64,
    pub rel_error_95: Option<f64>,
}

/// One side of a comparison.
#[derive(Clone, Debug)]
pub struct Run {
    /// Short name shown in headers and legends.
    pub label: String,
    /// Where it came from (a file, the run on screen, a configuration).
    pub origin: String,
    pub stats: SimStats,
    pub sampled: Option<Sampled>,
}

impl Run {
    pub fn new(label: impl Into<String>, origin: impl Into<String>, stats: SimStats) -> Run {
        Run { label: label.into(), origin: origin.into(), stats, sampled: None }
    }

    pub fn metrics(&self) -> Vec<Metric> {
        let mut v = metrics(&self.stats);
        if let Some(s) = &self.sampled {
            for x in v.iter_mut() {
                match (x.key.as_str(), s.ipc_estimate, s.cycles_estimate) {
                    ("ipc", Some(ipc), _) => x.value = ipc,
                    ("cpi", Some(ipc), _) if ipc > 0.0 => x.value = 1.0 / ipc,
                    ("cycles", _, Some(c)) => x.value = c,
                    ("insts", _, _) => x.value = s.total_insts as f64,
                    _ => {}
                }
            }
        }
        v
    }
}

/// Cache levels in the order they first appear: `l1d.0`, `l1d.1`, `l2` give
/// `l1d`, `l2`.
pub fn cache_levels(st: &SimStats) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for c in &st.caches {
        let base = match c.name.split_once('.') {
            Some((b, r)) if r.chars().all(|ch| ch.is_ascii_digit()) => b,
            _ => c.name.as_str(),
        };
        if !out.iter().any(|l| l == base) {
            out.push(base.to_string());
        }
    }
    out
}

fn level_label(level: &str) -> String {
    level.to_uppercase()
}

/// The key statistics of a run, over all cores.
pub fn metrics(st: &SimStats) -> Vec<Metric> {
    use Better::*;
    let core = st.all_cores();
    let cpi = if st.insts > 0 { st.cycles as f64 / st.insts as f64 } else { 0.0 };
    let mut v = vec![
        m("ipc", "Performance", "IPC", st.ipc, Unit::Num(3), Higher),
        m("cpi", "Performance", "CPI", cpi, Unit::Num(3), Lower),
        m("cycles", "Performance", "Cycles", st.cycles as f64, Unit::Count, Lower),
        m("insts", "Performance", "Instructions", st.insts as f64, Unit::Count, Neutral),
    ];
    let td = &core.topdown;
    if td.slots > 0 {
        let s = td.slots as f64;
        for (key, label, val, b) in [
            ("td.retiring", "Retiring", td.retiring, Higher),
            ("td.bad_speculation", "Bad speculation", td.bad_speculation, Lower),
            ("td.frontend_bound", "Frontend bound", td.frontend_bound, Lower),
            ("td.backend_memory", "Backend memory", td.backend_memory, Lower),
            ("td.backend_core", "Backend core", td.backend_core, Lower),
        ] {
            v.push(m(key, "Top-down (share of slots)", label, val as f64 / s, Unit::Percent, b));
        }
    }
    if core.bpred.branches > 0 {
        v.push(m("branch.mpki", "Branches", "Branch MPKI", st.branch_mpki(), Unit::Num(2), Lower));
        v.push(m("branch.accuracy", "Branches", "Prediction accuracy", core.bpred.accuracy(), Unit::Percent, Higher));
    }
    for lv in cache_levels(st) {
        let name = level_label(&lv);
        if let Some(r) = st.level_miss_rate(&lv) {
            v.push(m(format!("cache.{lv}.miss_rate"), "Caches", format!("{name} miss rate"), r, Unit::Percent, Lower));
        }
        if let Some(x) = st.level_mpki(&lv) {
            v.push(m(format!("cache.{lv}.mpki"), "Caches", format!("{name} MPKI"), x, Unit::Num(2), Lower));
        }
    }
    if core.loads > 0 {
        v.push(m("mem.load_latency", "Memory", "Avg load latency", core.avg_load_latency, Unit::Cycles, Lower));
    }
    let d = &st.dram;
    if d.reads > 0 {
        v.push(m("dram.reads", "Memory", "DRAM reads", d.reads as f64, Unit::Count, Lower));
        v.push(m(
            "dram.read_latency",
            "Memory",
            "DRAM avg read latency",
            d.total_latency as f64 / d.reads as f64,
            Unit::Cycles,
            Lower,
        ));
        let rows = d.row_hits + d.row_misses + d.row_conflicts;
        if rows > 0 {
            v.push(m(
                "dram.row_hit_rate",
                "Memory",
                "DRAM row-hit rate",
                d.row_hits as f64 / rows as f64,
                Unit::Percent,
                Higher,
            ));
        }
    }
    if core.avg_rob_occupancy > 0.0 {
        v.push(m("core.rob_occupancy", "Memory", "Avg ROB occupancy", core.avg_rob_occupancy, Unit::Num(1), Neutral));
    }
    v
}

/// The verdict on one difference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Better,
    Worse,
    Same,
    /// Not comparable (missing on one side, or a neutral metric that changed).
    NotRated,
}

/// One row of the comparison table.
#[derive(Clone, Debug, PartialEq)]
pub struct Delta {
    pub key: String,
    pub group: &'static str,
    pub label: String,
    pub unit: Unit,
    pub a: Option<f64>,
    pub b: Option<f64>,
    /// `b - a`.
    pub diff: Option<f64>,
    /// `(b - a) / |a|` (None when `a` is zero or missing).
    pub rel: Option<f64>,
    pub verdict: Verdict,
}

/// Relative tolerance below which two values count as the same.
const SAME: f64 = 1e-9;

/// Pair the metrics of A and B by key: A's order first, then the metrics
/// only B has (a cache level A lacks, for example).
pub fn deltas(a: &[Metric], b: &[Metric]) -> Vec<Delta> {
    let mut out = Vec::new();
    let mut row = |x: Option<&Metric>, y: Option<&Metric>| {
        let Some(base) = x.or(y) else { return };
        let (va, vb) = (x.map(|v| v.value), y.map(|v| v.value));
        let diff = va.zip(vb).map(|(p, q)| q - p);
        let rel = va.zip(diff).and_then(|(p, d)| (p.abs() > 0.0).then(|| d / p.abs()));
        let verdict = match (va, vb, diff) {
            (Some(p), Some(q), Some(d)) => {
                if d.abs() <= SAME * p.abs().max(q.abs()).max(1e-12) {
                    Verdict::Same
                } else {
                    match base.better {
                        Better::Higher if d > 0.0 => Verdict::Better,
                        Better::Lower if d < 0.0 => Verdict::Better,
                        Better::Neutral => Verdict::NotRated,
                        _ => Verdict::Worse,
                    }
                }
            }
            _ => Verdict::NotRated,
        };
        out.push(Delta {
            key: base.key.clone(),
            group: base.group,
            label: base.label.clone(),
            unit: base.unit,
            a: va,
            b: vb,
            diff,
            rel,
            verdict,
        });
    };
    for x in a {
        row(Some(x), b.iter().find(|y| y.key == x.key));
    }
    for y in b.iter().filter(|y| !a.iter().any(|x| x.key == y.key)) {
        row(None, Some(y));
    }
    out
}

/// Format a value of a metric.
pub fn fmt_value(v: f64, unit: Unit) -> String {
    match unit {
        Unit::Num(d) => format!("{v:.*}", d as usize),
        Unit::Count => crate::widgets::fmt_sep(v.round().max(0.0) as u64),
        Unit::Percent => format!("{:.2}%", v * 100.0),
        Unit::Cycles => format!("{v:.1} cyc"),
    }
}

/// Format a difference `b - a` with its sign (percentage points for percentages).
pub fn fmt_diff(d: f64, unit: Unit) -> String {
    let sign = if d > 0.0 {
        "+"
    } else if d < 0.0 {
        "-"
    } else {
        ""
    };
    let a = d.abs();
    match unit {
        Unit::Num(dec) => format!("{sign}{a:.*}", dec as usize),
        Unit::Count => format!("{sign}{}", crate::widgets::fmt_sep(a.round() as u64)),
        Unit::Percent => format!("{sign}{:.2} pp", a * 100.0),
        Unit::Cycles => format!("{sign}{a:.1}"),
    }
}

/// Format a relative change: "+12.3%".
pub fn fmt_rel(r: f64) -> String {
    let sign = if r > 0.0 {
        "+"
    } else if r < 0.0 {
        "-"
    } else {
        ""
    };
    format!("{sign}{:.1}%", r.abs() * 100.0)
}

/// Headline of a comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    /// Cycles of A over cycles of B (above 1: B is faster).
    pub speedup: f64,
    /// The runs committed different numbers of instructions, so cycles do
    /// not compare like for like (IPC still does).
    pub insts_differ: bool,
}

pub fn summary(a: &[Metric], b: &[Metric]) -> Option<Summary> {
    let get = |v: &[Metric], k: &str| v.iter().find(|x| x.key == k).map(|x| x.value);
    let (ca, cb) = (get(a, "cycles")?, get(b, "cycles")?);
    let (ia, ib) = (get(a, "insts")?, get(b, "insts")?);
    if ca <= 0.0 || cb <= 0.0 {
        return None;
    }
    Some(Summary { speedup: ca / cb, insts_differ: (ia - ib).abs() > 0.5 })
}

impl Summary {
    pub fn text(&self) -> String {
        if self.insts_differ {
            return "The runs committed different numbers of instructions: compare IPC and rates, not cycles."
                .to_string();
        }
        let s = self.speedup;
        if (s - 1.0).abs() < 1e-9 {
            "A and B take the same number of cycles.".to_string()
        } else if s > 1.0 {
            format!("B is {:.3}x faster than A ({:.1}% fewer cycles).", s, (1.0 - 1.0 / s) * 100.0)
        } else {
            format!("B is {:.3}x slower than A ({:.1}% more cycles).", 1.0 / s, (1.0 / s - 1.0) * 100.0)
        }
    }
}

/// A time series of the runs' periodic samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeriesKind {
    Ipc,
    L1dMiss,
    BranchMpki,
    RobOccupancy,
}

impl SeriesKind {
    pub const ALL: [SeriesKind; 4] =
        [SeriesKind::Ipc, SeriesKind::L1dMiss, SeriesKind::BranchMpki, SeriesKind::RobOccupancy];
    pub fn label(self) -> &'static str {
        match self {
            SeriesKind::Ipc => "IPC",
            SeriesKind::L1dMiss => "L1D miss rate (%)",
            SeriesKind::BranchMpki => "Branch MPKI",
            SeriesKind::RobOccupancy => "ROB occupancy",
        }
    }
}

/// Points of one sampled series, against committed instructions (`by_insts`)
/// or cycles.
pub fn series(st: &SimStats, kind: SeriesKind, by_insts: bool) -> Vec<[f64; 2]> {
    st.samples
        .iter()
        .map(|s| {
            let x = if by_insts { s.insts as f64 } else { s.cycle as f64 };
            let y = match kind {
                SeriesKind::Ipc => s.ipc,
                SeriesKind::L1dMiss => s.l1d_miss_rate * 100.0,
                SeriesKind::BranchMpki => s.branch_mpki,
                SeriesKind::RobOccupancy => s.rob_occupancy,
            };
            [x, y]
        })
        .collect()
}

/// Centred moving average of the y values over `window` points (odd;
/// shorter at the ends). The x values are kept.
pub fn smooth(points: &[[f64; 2]], window: usize) -> Vec<[f64; 2]> {
    let half = window / 2;
    if half == 0 {
        return points.to_vec();
    }
    let n = points.len();
    let mut prefix = vec![0.0; n + 1];
    for (i, p) in points.iter().enumerate() {
        prefix[i + 1] = prefix[i] + p[1];
    }
    (0..n)
        .map(|i| {
            let (lo, hi) = (i.saturating_sub(half), (i + half + 1).min(n));
            [points[i][0], (prefix[hi] - prefix[lo]) / (hi - lo) as f64]
        })
        .collect()
}

/// The smoothing window for `n` samples: about 5% of them, odd, at least 1.
pub fn smooth_window(n: usize) -> usize {
    (n / 20) | 1
}

/// The comparison table as CSV.
pub fn csv(a: &Run, b: &Run, rows: &[Delta]) -> String {
    let q = |s: &str| format!("\"{}\"", s.replace('"', "\"\""));
    let mut s = format!(
        "group,metric,key,{},{},diff,rel_change\n",
        q(&format!("A: {}", a.label)),
        q(&format!("B: {}", b.label))
    );
    let n = |v: Option<f64>| v.map(|x| format!("{x}")).unwrap_or_default();
    for r in rows {
        s.push_str(&format!(
            "{},{},{},{},{},{},{}\n",
            q(r.group),
            q(&r.label),
            r.key,
            n(r.a),
            n(r.b),
            n(r.diff),
            n(r.rel)
        ));
    }
    s
}

// ------------------------------------------------------------------ loading
/// Read a statistics JSON: a CPU run (`simpipe run --json`, the app's
/// export) or a sampled run (`--sample`). GPU launch results are refused
/// with an explanation.
pub fn parse_run(text: &str, label: &str, origin: &str) -> Result<Run, String> {
    if let Ok(st) = serde_json::from_str::<SimStats>(text) {
        return Ok(Run::new(label, origin, st));
    }
    if let Ok(sm) = serde_json::from_str::<SampledStats>(text) {
        let mut r = Run::new(label, origin, sm.detailed.clone());
        r.sampled = Some(Sampled {
            ipc_estimate: sm.ipc_estimate,
            cycles_estimate: sm.cycles_estimate,
            total_insts: sm.total_insts,
            rel_error_95: sm.rel_error_95,
        });
        return Ok(r);
    }
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("not a JSON file: {e}"))?;
    let gpu = |v: &serde_json::Value| v.get("warp_insts").is_some() || v.get("kernel").is_some();
    if gpu(&v) || v.as_array().is_some_and(|a| a.first().is_some_and(gpu)) {
        return Err("this is a GPU launch result; the comparison view compares CPU runs".into());
    }
    let why = serde_json::from_value::<SimStats>(v).err().map(|e| e.to_string()).unwrap_or_default();
    Err(format!("not a simpipe statistics file: {why}"))
}

pub fn load_run(path: &Path, label: &str) -> Result<Run, String> {
    let text = simpipe_core::hostpath::read_input_string(path, simpipe_core::hostpath::MAX_TEXT_BYTES)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    parse_run(&text, label, &path.display().to_string()).map_err(|e| format!("{}: {e}", path.display()))
}

// ---------------------------------------------------------- two-config runs
/// The base configuration of one side.
#[derive(Clone, Debug, PartialEq)]
pub enum Base {
    /// The configuration in the left panel.
    Current,
    Preset(String),
    /// A JSON or TOML configuration file.
    File(String),
}

impl Base {
    pub fn label(&self) -> String {
        match self {
            Base::Current => "Current configuration".into(),
            Base::Preset(p) => p.clone(),
            Base::File(f) => Path::new(f).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or(f.clone()),
        }
    }
}

/// Split `key=value` overrides at commas, semicolons and new lines, except
/// inside brackets (`ooo.fus=[...]`).
pub fn parse_overrides(text: &str) -> Result<Vec<(String, String)>, String> {
    let mut parts = Vec::new();
    let (mut depth, mut cur) = (0i32, String::new());
    for ch in text.chars() {
        match ch {
            '[' | '{' => depth += 1,
            ']' | '}' => depth -= 1,
            _ => {}
        }
        if depth <= 0 && matches!(ch, ',' | ';' | '\n') {
            parts.push(std::mem::take(&mut cur));
        } else {
            cur.push(ch);
        }
    }
    parts.push(cur);
    parts
        .into_iter()
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .map(|p| match p.split_once('=') {
            Some((k, v)) if !k.trim().is_empty() => Ok((k.trim().to_string(), v.trim().to_string())),
            _ => Err(format!("`{p}` is not key=value")),
        })
        .collect()
}

/// The configuration of one side: the base, then the overrides, with the
/// comparison's run settings (an instruction limit, periodic samples for
/// the time series, no pipeline capture).
pub fn build_config(base: &Base, overrides: &str, current: &SimConfig, max_insts: u64) -> Result<SimConfig, String> {
    let mut cfg = match base {
        Base::Current => current.clone(),
        Base::Preset(p) => config::preset(p).ok_or_else(|| format!("unknown preset `{p}`"))?,
        Base::File(f) => SimConfig::from_file(f).map_err(|e| e.to_string())?,
    };
    let mut pairs = parse_overrides(overrides)?;
    simpipe_core::mem::prefetch::kind_first(&mut pairs, |kv| kv.0.as_str());
    for (k, v) in pairs {
        cfg.set(&k, &v).map_err(|e| format!("{k}={v}: {e}"))?;
    }
    cfg.sim.pipeview_capacity = 0;
    cfg.sim.profile = false;
    cfg.sim.echo_stdout = false;
    if cfg.sim.sample_interval == 0 {
        cfg.sim.sample_interval = 2000;
    }
    if max_insts > 0 {
        cfg.sim.max_insts = max_insts;
    }
    cfg.validate().map_err(|e| e.to_string())?;
    Ok(cfg)
}

/// Background runs of A and B. They run in steps through the sweep's
/// cancellable path ([`crate::sweep::run_cancellable`]): [`Runner::cancel`],
/// or dropping the runner, stops both within a step.
pub struct Runner {
    rx: Receiver<(usize, Result<SimStats, String>)>,
    pub pending: [bool; 2],
    pub labels: [String; 2],
    cancel: Arc<AtomicBool>,
}

impl Runner {
    pub fn start(source: Source, cfgs: [SimConfig; 2], labels: [String; 2]) -> Runner {
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        // Each thread holds a sender: the channel disconnects when both end.
        for (i, cfg) in cfgs.into_iter().enumerate() {
            let (tx, source, cancel) = (tx.clone(), source.clone(), cancel.clone());
            thread::spawn(move || {
                if let Some(r) = crate::sweep::run_cancellable(&cancel, || source.build(cfg)) {
                    let _ = tx.send((i, r));
                }
            });
        }
        Runner { rx, pending: [true, true], labels, cancel }
    }

    /// Stop both runs; what has not finished is abandoned. Returns the sides
    /// that were still running.
    pub fn cancel(&mut self) -> Vec<usize> {
        // Results that arrived in the meantime still count.
        let _ = self.drain();
        self.cancel.store(true, Ordering::Relaxed);
        let left = (0..2).filter(|&i| self.pending[i]).collect();
        self.pending = [false, false];
        left
    }

    /// Both run threads have ended (a cancelled run ends within a step).
    #[cfg(test)]
    fn threads_ended(&self) -> bool {
        matches!(self.rx.try_recv(), Err(mpsc::TryRecvError::Disconnected))
    }

    fn drain(&mut self) -> Vec<(usize, Result<SimStats, String>)> {
        let mut out = Vec::new();
        while let Ok((i, r)) = self.rx.try_recv() {
            if i < 2 && self.pending[i] {
                self.pending[i] = false;
                out.push((i, r));
            }
        }
        out
    }

    /// Results that arrived since the last poll.
    pub fn poll(&mut self) -> Vec<(usize, Result<SimStats, String>)> {
        let mut out = self.drain();
        // A thread that died without sending (a panic) ends its side too.
        if out.is_empty() && self.pending.iter().any(|p| *p) {
            if let Err(mpsc::TryRecvError::Disconnected) = self.rx.try_recv() {
                for (i, p) in self.pending.iter_mut().enumerate() {
                    if *p {
                        *p = false;
                        out.push((i, Err("the simulation stopped unexpectedly".into())));
                    }
                }
            }
        }
        out
    }

    pub fn busy(&self) -> bool {
        self.pending.iter().any(|p| *p)
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simpipe_core::stats::{CoreStats, NamedCacheStats, Sample};

    fn metric(key: &str, v: f64, better: Better) -> Metric {
        m(key, "g", key, v, Unit::Num(2), better)
    }

    #[test]
    fn deltas_rate_changes_by_direction() {
        let a = vec![
            metric("ipc", 1.0, Better::Higher),
            metric("cycles", 1000.0, Better::Lower),
            metric("insts", 500.0, Better::Neutral),
            metric("same", 2.0, Better::Lower),
            metric("zero", 0.0, Better::Lower),
        ];
        let b = vec![
            metric("cycles", 800.0, Better::Lower),
            metric("ipc", 1.25, Better::Higher),
            metric("insts", 600.0, Better::Neutral),
            metric("same", 2.0, Better::Lower),
            metric("zero", 3.0, Better::Lower),
            metric("only_b", 7.0, Better::Higher),
        ];
        let d = deltas(&a, &b);
        let keys: Vec<&str> = d.iter().map(|r| r.key.as_str()).collect();
        assert_eq!(keys, ["ipc", "cycles", "insts", "same", "zero", "only_b"], "A's order, then B's extras");
        assert_eq!(d[0].diff, Some(0.25));
        assert_eq!(d[0].rel, Some(0.25));
        assert_eq!(d[0].verdict, Verdict::Better);
        assert_eq!(d[1].diff, Some(-200.0));
        assert_eq!(d[1].rel, Some(-0.2));
        assert_eq!(d[1].verdict, Verdict::Better, "fewer cycles is better");
        assert_eq!(d[2].verdict, Verdict::NotRated, "neutral metrics are not rated");
        assert_eq!(d[3].verdict, Verdict::Same);
        assert_eq!(d[3].rel, Some(0.0));
        assert_eq!(d[4].rel, None, "no relative change from zero");
        assert_eq!(d[4].verdict, Verdict::Worse);
        assert_eq!((d[5].a, d[5].b, d[5].diff, d[5].verdict), (None, Some(7.0), None, Verdict::NotRated));
        // Swapping A and B mirrors every rated verdict.
        let r = deltas(&b, &a);
        assert_eq!(r.iter().find(|x| x.key == "ipc").unwrap().verdict, Verdict::Worse);
        assert_eq!(r.iter().find(|x| x.key == "only_b").unwrap().b, None);
    }

    #[test]
    fn tiny_float_noise_counts_as_same() {
        let a = vec![metric("x", 0.1 + 0.2, Better::Higher)];
        let b = vec![metric("x", 0.3, Better::Higher)];
        assert_eq!(deltas(&a, &b)[0].verdict, Verdict::Same);
    }

    #[test]
    fn formatting() {
        assert_eq!(fmt_value(0.12345, Unit::Percent), "12.35%");
        assert_eq!(fmt_value(1234567.0, Unit::Count), "1,234,567");
        assert_eq!(fmt_value(1.23456, Unit::Num(3)), "1.235");
        assert_eq!(fmt_value(4.25, Unit::Cycles), "4.2 cyc");
        assert_eq!(fmt_diff(-0.0125, Unit::Percent), "-1.25 pp");
        assert_eq!(fmt_diff(2500.0, Unit::Count), "+2,500");
        assert_eq!(fmt_diff(0.0, Unit::Num(2)), "0.00");
        assert_eq!(fmt_rel(-0.2), "-20.0%");
        assert_eq!(fmt_rel(0.0512), "+5.1%");
    }

    fn stats(cycles: u64, insts: u64) -> SimStats {
        let mut core = CoreStats { cycles, insts, loads: 10, avg_load_latency: 4.0, ..Default::default() };
        core.topdown.slots = 400;
        core.topdown.retiring = 100;
        core.topdown.backend_memory = 300;
        core.bpred.branches = 100;
        core.bpred.mispredicts = 5;
        let cache = |name: &str, acc: u64, miss: u64| {
            let mut c = NamedCacheStats { name: name.into(), ..Default::default() };
            c.stats.accesses = acc;
            c.stats.misses = miss;
            c
        };
        SimStats {
            config_name: "test".into(),
            cycles,
            insts,
            ipc: insts as f64 / cycles as f64,
            cores: vec![core],
            caches: vec![cache("l1i", 100, 1), cache("l1d", 200, 20), cache("l2", 21, 7)],
            samples: vec![
                Sample { cycle: 100, insts: 50, ipc: 0.5, l1d_miss_rate: 0.1, ..Default::default() },
                Sample { cycle: 200, insts: 150, ipc: 1.0, l1d_miss_rate: 0.05, ..Default::default() },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn metrics_cover_the_key_statistics() {
        let st = stats(2000, 1000);
        let v = metrics(&st);
        let get = |k: &str| v.iter().find(|x| x.key == k).map(|x| x.value);
        assert_eq!(get("ipc"), Some(0.5));
        assert_eq!(get("cpi"), Some(2.0));
        assert_eq!(get("td.retiring"), Some(0.25));
        assert_eq!(get("td.backend_memory"), Some(0.75));
        assert_eq!(get("branch.mpki"), Some(5.0));
        assert_eq!(get("branch.accuracy"), Some(0.95));
        assert_eq!(get("cache.l1d.miss_rate"), Some(0.1));
        assert_eq!(get("cache.l1d.mpki"), Some(20.0));
        assert_eq!(get("cache.l2.mpki"), Some(7.0));
        assert_eq!(get("mem.load_latency"), Some(4.0));
        assert_eq!(get("dram.reads"), None, "no DRAM traffic, no DRAM rows");
        assert_eq!(cache_levels(&st), ["l1i", "l1d", "l2"]);
        let mut multi = st.clone();
        multi.caches[1].name = "l1d.0".into();
        let mut c1 = multi.caches[1].clone();
        c1.name = "l1d.1".into();
        multi.caches.insert(2, c1);
        assert_eq!(cache_levels(&multi), ["l1i", "l1d", "l2"]);
    }

    #[test]
    fn summary_reports_speedup() {
        let a = metrics(&stats(2000, 1000));
        let b = metrics(&stats(1600, 1000));
        let s = summary(&a, &b).unwrap();
        assert_eq!(s.speedup, 1.25);
        assert!(!s.insts_differ);
        assert_eq!(s.text(), "B is 1.250x faster than A (20.0% fewer cycles).");
        let s = summary(&b, &a).unwrap();
        assert_eq!(s.text(), "B is 1.250x slower than A (25.0% more cycles).");
        let c = metrics(&stats(1600, 900));
        assert!(summary(&a, &c).unwrap().insts_differ);
    }

    #[test]
    fn series_follow_instructions_or_cycles() {
        let st = stats(2000, 1000);
        assert_eq!(series(&st, SeriesKind::Ipc, true), vec![[50.0, 0.5], [150.0, 1.0]]);
        assert_eq!(series(&st, SeriesKind::L1dMiss, false), vec![[100.0, 10.0], [200.0, 5.0]]);
    }

    #[test]
    fn moving_average() {
        let pts = vec![[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 10.0], [4.0, 5.0]];
        assert_eq!(smooth(&pts, 1), pts, "a window of one changes nothing");
        let s = smooth(&pts, 3);
        assert_eq!(s.iter().map(|p| p[0]).collect::<Vec<_>>(), vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!(s.iter().map(|p| p[1]).collect::<Vec<_>>(), vec![1.5, 2.0, 5.0, 6.0, 7.5]);
        assert!(smooth(&[], 5).is_empty());
        assert_eq!(smooth_window(10), 1);
        assert_eq!(smooth_window(400), 21);
        assert_eq!(smooth_window(500) % 2, 1);
    }

    #[test]
    fn statistics_json_round_trips() {
        let st = stats(2000, 1000);
        let run = parse_run(&st.to_json(), "A", "a.json").unwrap();
        assert_eq!(run.stats, st);
        assert!(run.sampled.is_none());
        // A sampled run: its estimates replace the detailed totals.
        let sm = SampledStats {
            ipc_estimate: Some(1.6),
            cycles_estimate: Some(12_500.0),
            total_insts: 20_000,
            detailed: st.clone(),
            ..Default::default()
        };
        let run = parse_run(&serde_json::to_string_pretty(&sm).unwrap(), "B", "b.json").unwrap();
        let v = run.metrics();
        let get = |k: &str| v.iter().find(|x| x.key == k).map(|x| x.value);
        assert_eq!(get("ipc"), Some(1.6));
        assert_eq!(get("cycles"), Some(12_500.0));
        assert_eq!(get("insts"), Some(20_000.0));
        assert_eq!(get("cpi"), Some(0.625));
        assert_eq!(get("cache.l1d.miss_rate"), Some(0.1), "rates come from the detailed windows");
    }

    #[test]
    fn gpu_and_foreign_files_are_refused_clearly() {
        let gpu = simpipe_core::gpu::LaunchStats { kernel: "k".into(), ..Default::default() };
        let e = parse_run(&gpu.to_json(), "A", "g.json").unwrap_err();
        assert!(e.contains("GPU launch"), "{e}");
        let e = parse_run(&format!("[{}]", gpu.to_json()), "A", "g.json").unwrap_err();
        assert!(e.contains("GPU launch"), "{e}");
        assert!(parse_run("{\"x\": 1}", "A", "x.json").unwrap_err().contains("not a simpipe statistics file"));
        assert!(parse_run("nope", "A", "x.json").unwrap_err().contains("not a JSON file"));
    }

    #[test]
    fn overrides_split_outside_brackets() {
        assert_eq!(
            parse_overrides("ooo.rob_size=64, l1d.size_kb = 16\nbpred.kind=gshare;").unwrap(),
            vec![
                ("ooo.rob_size".to_string(), "64".to_string()),
                ("l1d.size_kb".to_string(), "16".to_string()),
                ("bpred.kind".to_string(), "gshare".to_string())
            ]
        );
        assert_eq!(parse_overrides("a=[1, 2], b=3").unwrap()[0], ("a".to_string(), "[1, 2]".to_string()));
        assert!(parse_overrides("  ").unwrap().is_empty());
        assert!(parse_overrides("rob").unwrap_err().contains("not key=value"));
    }

    #[test]
    fn configs_take_base_overrides_and_run_settings() {
        let cur = config::preset("ooo-medium").unwrap();
        let c = build_config(&Base::Preset("ooo-small".into()), "ooo.rob_size=48", &cur, 5000).unwrap();
        assert_eq!(c.name, "ooo-small");
        assert_eq!(c.ooo.rob_size, 48);
        assert_eq!(c.sim.max_insts, 5000);
        assert_eq!(c.sim.pipeview_capacity, 0);
        assert!(c.sim.sample_interval > 0, "time series need samples");
        let c = build_config(&Base::Current, "", &cur, 0).unwrap();
        assert_eq!(c.ooo.rob_size, cur.ooo.rob_size);
        assert_eq!(c.sim.max_insts, cur.sim.max_insts, "0 keeps the configuration's limit");
        assert!(build_config(&Base::Preset("nope".into()), "", &cur, 0).unwrap_err().contains("unknown preset"));
        assert!(build_config(&Base::Current, "no.such.key=1", &cur, 0).unwrap_err().starts_with("no.such.key=1:"));
    }

    const LOOP: &str = "    .text\n_start:\n    li t0, 20000\n1:  addi t1, t1, 1\n    xor t2, t2, t1\n    \
                        addi t0, t0, -1\n    bnez t0, 1b\n    li a0, 0\n    li a7, 93\n    ecall\n";

    #[test]
    fn runner_results_match_a_direct_run() {
        let src = Source::Program {
            prog: simpipe_core::sim::Program::RiscvAsm(LOOP.into()),
            name: "loop.s".into(),
            args: vec![],
            io: Default::default(),
        };
        let cur = config::preset("ooo-medium").unwrap();
        let ca = build_config(&Base::Current, "", &cur, 0).unwrap();
        let cb = build_config(&Base::Preset("inorder-scalar".into()), "", &cur, 0).unwrap();
        let run_once = |cfg: SimConfig| src.build(cfg).unwrap().run().unwrap();
        let direct = [run_once(ca.clone()), run_once(cb.clone())];
        let mut r = Runner::start(src, [ca, cb], ["A".into(), "B".into()]);
        let mut got: [Option<SimStats>; 2] = [None, None];
        let t0 = std::time::Instant::now();
        while r.busy() && t0.elapsed().as_secs() < 120 {
            for (i, res) in r.poll() {
                got[i] = Some(res.unwrap());
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let [a, b] = got;
        let (a, b) = (a.unwrap(), b.unwrap());
        // Same program, same configuration: the same cycles (host timing aside).
        assert_eq!((a.cycles, a.insts), (direct[0].cycles, direct[0].insts));
        assert_eq!((b.cycles, b.insts), (direct[1].cycles, direct[1].insts));
        assert_eq!(a.insts, b.insts, "both run the whole program");
        assert!(a.cycles < b.cycles, "the out-of-order core is faster on this loop");
        assert!(a.samples.len() >= 2, "time series are recorded");
        let s = summary(&metrics(&a), &metrics(&b)).unwrap();
        assert!(s.speedup < 1.0);
    }

    /// A program that never ends, run with no instruction limit.
    fn endless() -> Source {
        Source::Program {
            prog: simpipe_core::sim::Program::RiscvAsm(".text\n_start:\n1:\n  addi t0, t0, 1\n  j 1b\n".into()),
            name: "endless.s".into(),
            args: vec![],
            io: Default::default(),
        }
    }

    /// Cancel stops both runs of an endless program within moments, and
    /// they report nothing; dropping a runner cancels it too.
    #[test]
    fn cancelled_runs_of_an_endless_program_stop() {
        let cur = config::preset("ooo-small").unwrap();
        let cfg = |b: &str| build_config(&Base::Preset(b.into()), "", &cur, 0).unwrap();
        assert_eq!(cfg("ooo-small").sim.max_insts, 0, "no instruction limit");
        let mut r = Runner::start(endless(), [cfg("ooo-small"), cfg("inorder-scalar")], ["A".into(), "B".into()]);
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(r.busy() && r.poll().is_empty());
        assert!(!r.threads_ended());
        assert_eq!(r.cancel(), vec![0, 1], "both were still running");
        assert!(!r.busy());
        let t0 = std::time::Instant::now();
        while !r.threads_ended() && t0.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(r.threads_ended(), "threads still running {:?} after the cancel", t0.elapsed());
        assert!(t0.elapsed().as_secs() < 5);
        assert!(r.poll().is_empty(), "a cancelled run reports nothing");
        // Dropping the runner (a new comparison, the app closing) cancels it.
        let r = Runner::start(endless(), [cfg("ooo-small"), cfg("ooo-small")], ["A".into(), "B".into()]);
        let flag = r.cancel.clone();
        drop(r);
        assert!(flag.load(Ordering::Relaxed), "a dropped runner's runs are cancelled");
    }
}
