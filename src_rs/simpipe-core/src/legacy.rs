//! The parameters of the original simpipe (v1) on this engine.
//!
//! simpipe v1 was a Python model of a multithreaded in-order pipeline that
//! replays gem5 FlexCPU RISC-V traces, by David Leon and Yossi Eni. Its
//! sources and history are at <https://github.com/leondavi/legacy_simpipe>
//! ([`REPOSITORY`]). This module maps its parameters (`Definitions.py`) onto
//! the in-order multithreaded core of the [`BASE_PRESET`] preset, so v1
//! experiments run here, at native speed:
//!
//! * [`PARAMS`] lists the v1 parameters, their defaults and accepted aliases;
//! * [`Params`] holds a set of values and [`Params::to_config`] translates
//!   them into a [`SimConfig`];
//! * [`run`] replays a trace with them, and [`regression`] runs the v1
//!   regression permutations ([`default_rgr`], or any [`Axis`] list) in
//!   parallel, returning one [`Row`] per point in a fixed order.
//!
//! The CLI exposes this as `simpipe legacy`, the Python API as
//! `simpipe.legacy`.

use serde::ser::{Serialize, SerializeMap, Serializer};
use serde_json::Value;

use crate::bpred::DirKind;
use crate::config::{self, SimConfig, ThreadPolicy};
use crate::sim::Simulation;
use crate::stats::SimStats;
use crate::{SimError, SimResult};

/// The repository of the original Python model.
pub const REPOSITORY: &str = "https://github.com/leondavi/legacy_simpipe";

/// The preset that v1 parameters are applied to.
pub const BASE_PRESET: &str = "simpipe-mt";

/// The v1 `ISSUE_POLICY` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IssuePolicy {
    /// Round-robin.
    Rr,
    /// Keep the thread while it issues event instructions.
    Event,
    /// v1's EVENT with anomaly detection (modelled as EVENT).
    EventAe,
    /// Coarse-grained switching.
    Coarse,
    /// v1's round-robin with persistent anomaly handling (modelled as RR).
    RrAnomalyPersistent,
    /// Fewest instructions in flight first.
    Icount,
}

impl IssuePolicy {
    /// Every policy, in the order they are listed.
    pub const ALL: [IssuePolicy; 6] = [
        IssuePolicy::Rr,
        IssuePolicy::Event,
        IssuePolicy::EventAe,
        IssuePolicy::Coarse,
        IssuePolicy::RrAnomalyPersistent,
        IssuePolicy::Icount,
    ];

    /// The v1 name.
    pub fn name(self) -> &'static str {
        match self {
            IssuePolicy::Rr => "RR",
            IssuePolicy::Event => "EVENT",
            IssuePolicy::EventAe => "EVENT_AE",
            IssuePolicy::Coarse => "COARSE",
            IssuePolicy::RrAnomalyPersistent => "RR_ANOMALY_PERSISTENT",
            IssuePolicy::Icount => "ICOUNT",
        }
    }

    /// The engine's thread-selection policy (`inorder.thread_policy`).
    pub fn thread_policy(self) -> ThreadPolicy {
        match self {
            IssuePolicy::Rr | IssuePolicy::RrAnomalyPersistent => ThreadPolicy::Rr,
            IssuePolicy::Event | IssuePolicy::EventAe => ThreadPolicy::Event,
            IssuePolicy::Coarse => ThreadPolicy::Coarse,
            IssuePolicy::Icount => ThreadPolicy::Icount,
        }
    }

    /// Parse a v1 name, in any letter case.
    pub fn parse(s: &str) -> SimResult<Self> {
        let up = s.trim().to_ascii_uppercase();
        if let Some(p) = Self::ALL.into_iter().find(|p| p.name() == up) {
            return Ok(p);
        }
        let names: Vec<&str> = Self::ALL.iter().map(|p| p.name()).collect();
        Err(SimError::Config(format!(
            "legacy parameter ISSUE_POLICY: unknown policy `{s}`{} (one of {})",
            suggestion(&up, names.iter().copied()),
            names.join(", ")
        )))
    }
}

/// The kind of value a v1 parameter takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// An integer in `min..=max`.
    Int { min: u32, max: u32 },
    /// A boolean (`true`/`false`, `1`/`0`, `yes`/`no`, `on`/`off`).
    Bool,
    /// An [`IssuePolicy`] name.
    Policy,
}

impl Kind {
    /// The accepted values, as text.
    pub fn values(self) -> String {
        match self {
            Kind::Int { min, max: u32::MAX } => format!("integer >= {min}"),
            Kind::Int { min, max } => format!("integer {min}..{max}"),
            Kind::Bool => "true | false".into(),
            Kind::Policy => IssuePolicy::ALL.iter().map(|p| p.name()).collect::<Vec<_>>().join(" | "),
        }
    }
}

/// One v1 parameter.
#[derive(Clone, Copy, Debug)]
pub struct ParamInfo {
    /// The name in `Definitions.py`.
    pub name: &'static str,
    /// Other accepted names.
    pub aliases: &'static [&'static str],
    pub kind: Kind,
    /// The configuration keys it sets.
    pub maps_to: &'static str,
    /// What it means.
    pub about: &'static str,
}

const ANY: u32 = u32::MAX;

/// The v1 parameters, in the order of `Definitions.py`.
pub const PARAMS: &[ParamInfo] = &[
    ParamInfo {
        name: "NUM_THREADS",
        aliases: &["NUM_THREAD"],
        kind: Kind::Int { min: 1, max: 256 },
        maps_to: "inorder.threads",
        about: "Hardware threads of the fine-grained multithreaded core",
    },
    ParamInfo {
        name: "NUM_STAGES",
        aliases: &[],
        kind: Kind::Int { min: 1, max: ANY },
        maps_to: "inorder.execute_stages",
        about: "Execute stages between issue and commit",
    },
    ParamInfo {
        name: "SPECULATIVE",
        aliases: &[],
        kind: Kind::Bool,
        maps_to: "inorder.branch_resolve_stage",
        about: "Keep issuing past unresolved branches; false resolves branches at the last execute stage \
                (NUM_STAGES - 1), true at stage 1",
    },
    ParamInfo {
        name: "ISSUE_POLICY",
        aliases: &[],
        kind: Kind::Policy,
        maps_to: "inorder.thread_policy",
        about: "Thread selection at issue: RR and RR_ANOMALY_PERSISTENT map to rr, EVENT and EVENT_AE to \
                event, COARSE to coarse, ICOUNT to icount",
    },
    ParamInfo {
        name: "PREFETCH_DELAY",
        aliases: &[],
        kind: Kind::Int { min: 0, max: ANY },
        maps_to: "inorder.fetch_delay",
        about: "Cycles from a granted fetch to the delivery of its instructions",
    },
    ParamInfo {
        name: "FETCH_SIZE",
        aliases: &[],
        kind: Kind::Int { min: 1, max: ANY },
        maps_to: "inorder.fetch_width",
        about: "Instructions per fetch",
    },
    ParamInfo {
        name: "IQ_SIZE",
        aliases: &[],
        kind: Kind::Int { min: 1, max: ANY },
        maps_to: "inorder.fetch_queue",
        about: "Instruction queue entries per thread (at least FETCH_SIZE)",
    },
    ParamInfo {
        name: "FORWARD_EN",
        aliases: &[],
        kind: Kind::Bool,
        maps_to: "inorder.forwarding",
        about: "Forward results to dependent instructions before writeback",
    },
    ParamInfo {
        name: "BP_EN",
        aliases: &[],
        kind: Kind::Bool,
        maps_to: "inorder.branch_prediction, bpred.kind",
        about: "Predict branches with a bimodal predictor (otherwise every taken branch redirects fetch)",
    },
    ParamInfo {
        name: "BTB_TABLE_SIZE",
        aliases: &[],
        kind: Kind::Int { min: 1, max: 1 << 20 },
        maps_to: "bpred.btb_entries",
        about: "Branch target buffer entries (used with BP_EN)",
    },
];

/// The closest of `candidates` to `word` as `, did you mean ...?`, if any is close.
fn suggestion<'a>(word: &str, candidates: impl Iterator<Item = &'a str>) -> String {
    let word = word.to_ascii_uppercase();
    candidates
        .map(|c| (config::edit_distance(c, &word), c))
        .filter(|&(d, _)| d <= 3)
        .min_by_key(|&(d, _)| d)
        .map(|(_, c)| format!(", did you mean `{c}`?"))
        .unwrap_or_default()
}

/// The parameter called `name` (its v1 name or an alias, in any letter case).
pub fn lookup(name: &str) -> SimResult<&'static ParamInfo> {
    let up = name.trim().to_ascii_uppercase();
    if let Some(p) = PARAMS.iter().find(|p| p.name == up || p.aliases.contains(&up.as_str())) {
        return Ok(p);
    }
    let all = PARAMS.iter().flat_map(|p| std::iter::once(p.name).chain(p.aliases.iter().copied()));
    let names: Vec<&str> = PARAMS.iter().map(|p| p.name).collect();
    Err(SimError::Config(format!(
        "unknown legacy parameter `{name}`{} (known: {})",
        suggestion(&up, all),
        names.join(", ")
    )))
}

/// A set of v1 parameter values. [`Params::default`] holds the defaults of
/// `Definitions.py`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Params {
    pub num_threads: u32,
    pub num_stages: u32,
    pub speculative: bool,
    pub issue_policy: IssuePolicy,
    pub prefetch_delay: u32,
    pub fetch_size: u32,
    pub iq_size: u32,
    pub forward_en: bool,
    pub bp_en: bool,
    pub btb_table_size: u32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            num_threads: 4,
            num_stages: 4,
            speculative: true,
            issue_policy: IssuePolicy::Event,
            prefetch_delay: 2,
            fetch_size: 4,
            iq_size: 8,
            forward_en: false,
            bp_en: false,
            btb_table_size: 32,
        }
    }
}

/// `value` as an integer of parameter `p` (JSON numbers that are whole, or
/// decimal text).
fn int_value(p: &ParamInfo, min: u32, max: u32, value: &Value) -> SimResult<u32> {
    let n = match value {
        Value::Number(n) => {
            n.as_u64().or_else(|| n.as_f64().filter(|f| f.fract() == 0.0 && *f >= 0.0).map(|f| f as u64))
        }
        Value::String(s) => s.trim().parse::<u64>().ok(),
        _ => None,
    };
    match n {
        Some(n) if n >= u64::from(min) && n <= u64::from(max) => Ok(n as u32),
        _ => Err(SimError::Config(format!(
            "legacy parameter {}: expected an {}, got {}",
            p.name,
            p.kind.values(),
            show(value)
        ))),
    }
}

/// `value` as a boolean of parameter `p`.
fn bool_value(p: &ParamInfo, value: &Value) -> SimResult<bool> {
    let b = match value {
        Value::Bool(b) => Some(*b),
        Value::Number(n) => n.as_f64().filter(|f| *f == 0.0 || *f == 1.0).map(|f| f == 1.0),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Some(true),
            "false" | "0" | "no" | "off" => Some(false),
            _ => None,
        },
        _ => None,
    };
    b.ok_or_else(|| {
        SimError::Config(format!("legacy parameter {}: expected true or false, got {}", p.name, show(value)))
    })
}

/// A value for messages: strings without JSON quotes.
fn show(value: &Value) -> String {
    match value {
        Value::String(s) => format!("`{s}`"),
        v => format!("`{v}`"),
    }
}

/// Command-line text as a value: JSON where it parses (`4`, `true`), else a
/// string (`RR`).
pub fn parse_value(text: &str) -> Value {
    let t = text.trim();
    serde_json::from_str(t).unwrap_or_else(|_| Value::String(t.to_string()))
}

impl Params {
    /// Set parameter `name` (a v1 name or alias, any letter case) to `value`.
    pub fn set(&mut self, name: &str, value: &Value) -> SimResult<()> {
        let p = lookup(name)?;
        match (p.name, p.kind) {
            ("SPECULATIVE", _) => self.speculative = bool_value(p, value)?,
            ("FORWARD_EN", _) => self.forward_en = bool_value(p, value)?,
            ("BP_EN", _) => self.bp_en = bool_value(p, value)?,
            ("ISSUE_POLICY", _) => {
                self.issue_policy = match value {
                    Value::String(s) => IssuePolicy::parse(s)?,
                    v => {
                        return Err(SimError::Config(format!(
                            "legacy parameter ISSUE_POLICY: expected one of {}, got {}",
                            Kind::Policy.values(),
                            show(v)
                        )))
                    }
                }
            }
            (name, Kind::Int { min, max }) => {
                let n = int_value(p, min, max, value)?;
                *match name {
                    "NUM_THREADS" => &mut self.num_threads,
                    "NUM_STAGES" => &mut self.num_stages,
                    "PREFETCH_DELAY" => &mut self.prefetch_delay,
                    "FETCH_SIZE" => &mut self.fetch_size,
                    "IQ_SIZE" => &mut self.iq_size,
                    "BTB_TABLE_SIZE" => &mut self.btb_table_size,
                    _ => unreachable!("integer parameter {name}"),
                } = n;
            }
            (name, kind) => unreachable!("parameter {name} of kind {kind:?}"),
        }
        Ok(())
    }

    /// Set a parameter from `NAME=VALUE` text (as given to `simpipe legacy -P`).
    pub fn set_text(&mut self, assignment: &str) -> SimResult<()> {
        let (k, v) = assignment
            .split_once('=')
            .ok_or_else(|| SimError::Config(format!("expected NAME=VALUE, got `{assignment}`")))?;
        self.set(k, &parse_value(v))
    }

    /// Defaults with `pairs` applied in order.
    pub fn from_pairs<'a>(pairs: impl IntoIterator<Item = (&'a str, &'a Value)>) -> SimResult<Self> {
        let mut p = Params::default();
        for (k, v) in pairs {
            p.set(k, v)?;
        }
        Ok(p)
    }

    /// The value of parameter `name`, as JSON.
    pub fn get(&self, name: &str) -> SimResult<Value> {
        Ok(match lookup(name)?.name {
            "NUM_THREADS" => self.num_threads.into(),
            "NUM_STAGES" => self.num_stages.into(),
            "SPECULATIVE" => self.speculative.into(),
            "ISSUE_POLICY" => self.issue_policy.name().into(),
            "PREFETCH_DELAY" => self.prefetch_delay.into(),
            "FETCH_SIZE" => self.fetch_size.into(),
            "IQ_SIZE" => self.iq_size.into(),
            "FORWARD_EN" => self.forward_en.into(),
            "BP_EN" => self.bp_en.into(),
            "BTB_TABLE_SIZE" => self.btb_table_size.into(),
            n => unreachable!("parameter {n}"),
        })
    }

    /// Every parameter and its value, in [`PARAMS`] order.
    pub fn values(&self) -> Vec<(&'static str, Value)> {
        PARAMS.iter().map(|p| (p.name, self.get(p.name).expect("listed parameter"))).collect()
    }

    /// The engine configuration: the [`BASE_PRESET`] preset with these
    /// parameters applied, validated.
    pub fn to_config(&self) -> SimResult<SimConfig> {
        let mut c = config::preset(BASE_PRESET).expect("the simpipe-mt preset exists");
        let io = &mut c.inorder;
        io.threads = self.num_threads;
        io.execute_stages = self.num_stages;
        io.thread_policy = self.issue_policy.thread_policy();
        io.fetch_delay = self.prefetch_delay;
        io.fetch_width = self.fetch_size;
        io.fetch_queue = self.iq_size.max(self.fetch_size);
        io.forwarding = self.forward_en;
        io.branch_prediction = self.bp_en;
        // v1 without speculation stalled issue until a branch resolved:
        // modelled as resolving branches at the last execute stage.
        io.branch_resolve_stage = if self.speculative { 1 } else { self.num_stages - 1 };
        if self.bp_en {
            c.bpred.kind = DirKind::Bimodal;
            c.bpred.btb_entries = self.btb_table_size;
        }
        c.validate().map_err(|e| {
            SimError::Config(format!("legacy parameters give an invalid configuration: {}", message(e)))
        })?;
        Ok(c)
    }
}

/// The engine configuration for `params`; see [`Params::to_config`].
pub fn to_config(params: &Params) -> SimResult<SimConfig> {
    params.to_config()
}

/// Replay a gem5 trace (a CSV file, or a directory of `histtab_tid_*.csv`)
/// with v1 parameters. `max_insts` limits each thread's instructions (0: the
/// whole trace).
pub fn run(trace: &str, params: &Params, max_insts: usize) -> SimResult<SimStats> {
    Simulation::from_trace_path(params.to_config()?, trace, max_insts)?.run()
}

/// One regression axis: a parameter and the values it takes.
#[derive(Clone, Debug, PartialEq)]
pub struct Axis {
    /// The parameter, as given (a v1 name or alias).
    pub name: String,
    pub values: Vec<Value>,
}

impl Axis {
    pub fn new(name: impl Into<String>, values: Vec<Value>) -> Self {
        Axis { name: name.into(), values }
    }

    /// Parse `NAME=V1,V2,...` (values as in [`parse_value`]).
    pub fn parse(spec: &str) -> SimResult<Self> {
        let (k, vs) =
            spec.split_once('=').ok_or_else(|| SimError::Config(format!("expected NAME=V1,V2,..., got `{spec}`")))?;
        Ok(Axis::new(k.trim(), vs.split(',').map(parse_value).collect()))
    }
}

/// The regression permutations of the original model (`RGR` in
/// `Definitions.py`, without its single-valued prefetch settings, which
/// this engine does not model): 324 points.
pub fn default_rgr() -> Vec<Axis> {
    use serde_json::json;
    vec![
        Axis::new("NUM_THREADS", vec![json!(1), json!(2), json!(4)]),
        Axis::new("ISSUE_POLICY", vec![json!("RR"), json!("EVENT"), json!("COARSE")]),
        Axis::new("SPECULATIVE", vec![json!(false), json!(true)]),
        Axis::new("NUM_STAGES", vec![json!(3), json!(4), json!(5)]),
        Axis::new("PREFETCH_DELAY", vec![json!(2), json!(3), json!(4)]),
        Axis::new("FORWARD_EN", vec![json!(true), json!(false)]),
    ]
}

/// A regression point: each axis' name and one of its values.
pub type Point = Vec<(String, Value)>;

/// The cartesian product of the axes, the first axis varying slowest. No
/// axes give one point (the base parameters).
pub fn grid(axes: &[Axis]) -> Vec<Point> {
    let mut points: Vec<Point> = vec![Vec::new()];
    for a in axes {
        points = points
            .into_iter()
            .flat_map(|p| {
                a.values.iter().map(move |v| {
                    let mut q = p.clone();
                    q.push((a.name.clone(), v.clone()));
                    q
                })
            })
            .collect();
    }
    points
}

/// The result columns of a regression row, after the parameters.
pub const ROW_COLUMNS: [&str; 4] = ["IPC", "TICKS", "COMMITTED_INSTS", "MISPREDICTS"];

/// One regression result, as in the v1 regression CSV.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// The point's parameter values, as given.
    pub point: Point,
    /// Instructions per cycle, rounded to 3 decimals.
    pub ipc: f64,
    /// Cycles.
    pub ticks: u64,
    /// Committed instructions over all threads.
    pub committed_insts: u64,
    /// Branch mispredictions of core 0.
    pub mispredicts: u64,
}

impl Row {
    /// The row of a finished run.
    pub fn new(point: Point, stats: &SimStats) -> Self {
        Row {
            point,
            ipc: round3(stats.ipc),
            ticks: stats.cycles,
            committed_insts: stats.insts,
            mispredicts: stats.cores.first().map_or(0, |c| c.bpred.mispredicts),
        }
    }

    /// The result columns ([`ROW_COLUMNS`]) as JSON values.
    pub fn results(&self) -> [Value; 4] {
        [self.ipc.into(), self.ticks.into(), self.committed_insts.into(), self.mispredicts.into()]
    }
}

/// A flat JSON object: the parameters in order, then [`ROW_COLUMNS`].
impl Serialize for Row {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut m = s.serialize_map(Some(self.point.len() + ROW_COLUMNS.len()))?;
        for (k, v) in &self.point {
            m.serialize_entry(k, v)?;
        }
        for (k, v) in ROW_COLUMNS.iter().zip(self.results()) {
            m.serialize_entry(k, &v)?;
        }
        m.end()
    }
}

/// `x` rounded to 3 decimals, half to even on its exact binary value (as
/// Python's `round(x, 3)`).
fn round3(x: f64) -> f64 {
    format!("{x:.3}").parse().unwrap_or(x)
}

/// Run every point of `axes` (over `base`) on the trace, on up to `jobs`
/// host threads (0: all available). Rows come in [`grid`] order and do not
/// depend on `jobs`. Every point is checked before any runs; the first
/// failing point, in order, is the error.
pub fn regression(trace: &str, base: &Params, axes: &[Axis], max_insts: usize, jobs: usize) -> SimResult<Vec<Row>> {
    let mut seen: Vec<&str> = Vec::new();
    for a in axes {
        let p = lookup(&a.name)?;
        if seen.contains(&p.name) {
            return Err(SimError::Config(format!("legacy parameter {} is given by more than one axis", p.name)));
        }
        seen.push(p.name);
    }
    let points = grid(axes);
    let configs = points
        .iter()
        .map(|pt| {
            let mut p = base.clone();
            for (k, v) in pt {
                p.set(k, v).map_err(|e| SimError::Config(format!("{}: {}", describe(pt), message(e))))?;
            }
            p.to_config().map_err(|e| SimError::Config(format!("{}: {}", describe(pt), message(e))))
        })
        .collect::<SimResult<Vec<_>>>()?;
    let (parsed, meta) = crate::sim::load_trace(trace, max_insts)?;
    let jobs = if jobs == 0 { crate::par::available_threads() } else { jobs };
    let results = crate::par::map_indexed(points.len(), jobs, |i| {
        Simulation::from_gem5_trace(configs[i].clone(), &parsed, meta.clone())?.run()
    });
    points
        .into_iter()
        .zip(results)
        .map(|(pt, r)| match r {
            Ok(st) => Ok(Row::new(pt, &st)),
            Err(e) => Err(SimError::Other(format!("{}: {e}", describe(&pt)))),
        })
        .collect()
}

/// The text of a configuration error without its `config error:` prefix.
fn message(e: SimError) -> String {
    match e {
        SimError::Config(m) => m,
        e => e.to_string(),
    }
}

/// A point as `NAME=VALUE ...` text.
pub fn describe(point: &[(String, Value)]) -> String {
    if point.is_empty() {
        return "the base parameters".into();
    }
    point.iter().map(|(k, v)| format!("{k}={}", cell(v))).collect::<Vec<_>>().join(" ")
}

/// A value as a CSV cell or message text: strings without quotes.
pub fn cell(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        v => v.to_string(),
    }
}

/// Rows as CSV: the axis names as given, then [`ROW_COLUMNS`].
pub fn rows_csv(axes: &[Axis], rows: &[Row]) -> String {
    let field = |s: String| {
        if s.contains([',', '"', '\n', '\r']) {
            format!("\"{}\"", s.replace('"', "\"\""))
        } else {
            s
        }
    };
    let mut out: Vec<String> = axes.iter().map(|a| field(a.name.clone())).collect();
    out.extend(ROW_COLUMNS.iter().map(|c| c.to_string()));
    let mut text = out.join(",") + "\n";
    for r in rows {
        let mut cells: Vec<String> = r.point.iter().map(|(_, v)| field(cell(v))).collect();
        cells.extend(r.results().iter().map(cell));
        text.push_str(&cells.join(","));
        text.push('\n');
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn defaults_are_the_v1_definitions_and_map_to_the_preset() {
        let p = Params::default();
        let want = [
            ("NUM_THREADS", json!(4)),
            ("NUM_STAGES", json!(4)),
            ("SPECULATIVE", json!(true)),
            ("ISSUE_POLICY", json!("EVENT")),
            ("PREFETCH_DELAY", json!(2)),
            ("FETCH_SIZE", json!(4)),
            ("IQ_SIZE", json!(8)),
            ("FORWARD_EN", json!(false)),
            ("BP_EN", json!(false)),
            ("BTB_TABLE_SIZE", json!(32)),
        ];
        assert_eq!(p.values(), want);
        // The defaults only move branch resolution to stage 1 (speculative).
        let mut preset = config::preset(BASE_PRESET).unwrap();
        preset.inorder.branch_resolve_stage = 1;
        assert_eq!(p.to_config().unwrap(), preset);
    }

    #[test]
    fn mapping_follows_each_parameter() {
        let set = |pairs: &[(&str, Value)]| Params::from_pairs(pairs.iter().map(|(k, v)| (*k, v))).unwrap();
        let c = set(&[("NUM_THREAD", json!(2)), ("NUM_STAGES", json!(5)), ("SPECULATIVE", json!(false))])
            .to_config()
            .unwrap();
        assert_eq!((c.inorder.threads, c.inorder.execute_stages, c.inorder.branch_resolve_stage), (2, 5, 4));
        let c =
            set(&[("FETCH_SIZE", json!(8)), ("IQ_SIZE", json!(2)), ("PREFETCH_DELAY", json!(0))]).to_config().unwrap();
        assert_eq!((c.inorder.fetch_width, c.inorder.fetch_queue, c.inorder.fetch_delay), (8, 8, 0));
        let c = set(&[("BP_EN", json!(true)), ("BTB_TABLE_SIZE", json!(64)), ("FORWARD_EN", json!(1))])
            .to_config()
            .unwrap();
        assert!(c.inorder.branch_prediction && c.inorder.forwarding);
        assert_eq!((c.bpred.kind, c.bpred.btb_entries), (DirKind::Bimodal, 64));
        // Without BP_EN the BTB size changes nothing.
        let c = set(&[("BTB_TABLE_SIZE", json!(64))]).to_config().unwrap();
        assert_eq!(c, Params::default().to_config().unwrap());
        for (v1, engine) in [
            ("rr", ThreadPolicy::Rr),
            ("RR_ANOMALY_PERSISTENT", ThreadPolicy::Rr),
            ("EVENT_AE", ThreadPolicy::Event),
            ("Coarse", ThreadPolicy::Coarse),
            ("ICOUNT", ThreadPolicy::Icount),
        ] {
            assert_eq!(set(&[("issue_policy", json!(v1))]).to_config().unwrap().inorder.thread_policy, engine);
        }
    }

    #[test]
    fn values_parse_from_text_and_json() {
        let mut p = Params::default();
        for a in ["num_threads=2", "SPECULATIVE=off", "FORWARD_EN=1", "ISSUE_POLICY=coarse", "IQ_SIZE= 16 "] {
            p.set_text(a).unwrap();
        }
        assert_eq!((p.num_threads, p.speculative, p.forward_en, p.iq_size), (2, false, true, 16));
        assert_eq!(p.issue_policy, IssuePolicy::Coarse);
        p.set("NUM_STAGES", &json!(3.0)).unwrap();
        p.set("FETCH_SIZE", &json!("2")).unwrap();
        assert_eq!((p.num_stages, p.fetch_size), (3, 2));
    }

    #[test]
    fn errors_name_the_parameter_and_suggest() {
        let e = |a: &str| Params::default().set_text(a).unwrap_err().to_string();
        assert!(e("NUM_THREDS=2").contains("unknown legacy parameter `NUM_THREDS`, did you mean `NUM_THREADS`?"));
        assert!(e("BOGUS=1").contains("known: NUM_THREADS, NUM_STAGES"), "{}", e("BOGUS=1"));
        assert!(
            e("NUM_THREADS=0").contains("NUM_THREADS: expected an integer 1..256, got `0`"),
            "{}",
            e("NUM_THREADS=0")
        );
        assert!(e("NUM_THREADS=2.5").contains("got `2.5`"));
        assert!(e("NUM_STAGES=-1").contains("NUM_STAGES: expected an integer >= 1"));
        assert!(e("SPECULATIVE=maybe").contains("SPECULATIVE: expected true or false, got `maybe`"));
        assert!(e("ISSUE_POLICY=EVNT").contains("unknown policy `EVNT`, did you mean `EVENT`?"));
        assert!(e("ISSUE_POLICY=3").contains("ISSUE_POLICY: expected one of RR | EVENT"));
        assert!(e("NUM_THREADS").contains("expected NAME=VALUE"));
        // Engine limits surface from validation with context.
        let mut p = Params::default();
        p.set("FETCH_SIZE", &json!(100_000)).unwrap();
        let e = p.to_config().unwrap_err().to_string();
        assert_eq!(
            e,
            "config error: legacy parameters give an invalid configuration: inorder.fetch_queue must be <= 65536 \
             (got 100000)"
        );
    }

    #[test]
    fn every_name_and_alias_resolves() {
        for p in PARAMS {
            assert_eq!(lookup(p.name).unwrap().name, p.name);
            assert_eq!(lookup(&p.name.to_lowercase()).unwrap().name, p.name);
            for a in p.aliases {
                assert_eq!(lookup(a).unwrap().name, p.name);
            }
            // Every parameter can be read back.
            Params::default().get(p.name).unwrap();
        }
    }

    #[test]
    fn grid_varies_the_first_axis_slowest() {
        let axes = [Axis::parse("NUM_THREADS=1,2").unwrap(), Axis::parse("ISSUE_POLICY=RR,EVENT").unwrap()];
        let g: Vec<String> = grid(&axes).iter().map(|p| describe(p)).collect();
        assert_eq!(
            g,
            [
                "NUM_THREADS=1 ISSUE_POLICY=RR",
                "NUM_THREADS=1 ISSUE_POLICY=EVENT",
                "NUM_THREADS=2 ISSUE_POLICY=RR",
                "NUM_THREADS=2 ISSUE_POLICY=EVENT"
            ]
        );
        assert_eq!(grid(&[]), vec![Vec::new()]);
        assert_eq!(grid(&default_rgr()).len(), 3 * 3 * 2 * 3 * 3 * 2);
    }

    #[test]
    fn rounding_matches_python() {
        // Python: round(0.0625, 3) == 0.062, round(0.1235, 3) == 0.123
        // (0.1235 is slightly below in binary), round(2/3, 3) == 0.667.
        assert_eq!(round3(0.0625), 0.062);
        assert_eq!(round3(0.1235), 0.123);
        assert_eq!(round3(2.0 / 3.0), 0.667);
        assert_eq!(round3(1.0), 1.0);
    }

    #[test]
    fn rows_serialize_in_column_order() {
        let r = Row {
            point: vec![("NUM_THREAD".into(), json!(2)), ("ISSUE_POLICY".into(), json!("RR"))],
            ipc: 0.5,
            ticks: 10,
            committed_insts: 5,
            mispredicts: 0,
        };
        assert_eq!(
            serde_json::to_string(&r).unwrap(),
            r#"{"NUM_THREAD":2,"ISSUE_POLICY":"RR","IPC":0.5,"TICKS":10,"COMMITTED_INSTS":5,"MISPREDICTS":0}"#
        );
        let axes = [Axis::parse("NUM_THREAD=2").unwrap(), Axis::parse("ISSUE_POLICY=RR").unwrap()];
        assert_eq!(
            rows_csv(&axes, &[r]),
            "NUM_THREAD,ISSUE_POLICY,IPC,TICKS,COMMITTED_INSTS,MISPREDICTS\n2,RR,0.5,10,5,0\n"
        );
    }
}
