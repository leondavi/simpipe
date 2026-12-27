//! `simpipe legacy`: the original simpipe (v1) parameters and its
//! regression on gem5 traces (see `simpipe_core::legacy`).

use std::process::ExitCode;

use clap::Subcommand;
use simpipe_core::legacy::{self, Axis, Params};
use simpipe_core::sim::Simulation;
use simpipe_core::SimError;

use super::{describe, is_stdout, one_stdout, say};

#[derive(Subcommand)]
pub(crate) enum LegacyCmd {
    /// Replay a gem5 trace with v1 parameters (`simpipe legacy params` lists them).
    Run {
        /// gem5 CSV trace, or a directory of histtab_tid_*.csv files (one per thread).
        trace: String,
        /// Set a v1 parameter: NAME=VALUE, e.g. NUM_THREADS=2 or ISSUE_POLICY=RR
        /// (repeatable; names in any letter case).
        #[arg(short = 'P', long = "param", value_name = "NAME=VALUE")]
        params: Vec<String>,
        /// Stop each thread after N instructions [default: the whole trace].
        #[arg(long, value_name = "N")]
        max_insts: Option<u64>,
        /// Write full statistics as JSON to FILE, or to standard output with
        /// `-` (the report then goes to standard error).
        #[arg(long, value_name = "FILE")]
        json: Option<String>,
    },
    /// Run the v1 regression: every point of the cartesian product of the
    /// parameter axes, in parallel. Writes one CSV row per point (the
    /// parameters, IPC, TICKS, COMMITTED_INSTS, MISPREDICTS), in a fixed order.
    Regression {
        /// gem5 CSV trace, or a directory of histtab_tid_*.csv files (one per thread).
        trace: String,
        /// Parameter axis NAME=V1,V2,... (repeatable; one value fixes the
        /// parameter). Without any, the original permutations (324 points,
        /// listed by `simpipe legacy params`).
        #[arg(short = 'P', long = "param", value_name = "NAME=V1,V2")]
        params: Vec<String>,
        /// Start from the original permutations: a --param axis replaces the
        /// values of the same parameter, other axes are added after them.
        #[arg(long)]
        rgr: bool,
        /// Stop each thread after N instructions [default: the whole trace].
        #[arg(long, value_name = "N")]
        max_insts: Option<u64>,
        /// Output CSV path (`-` or omitted: standard output, unless --json
        /// writes there).
        #[arg(long, value_name = "FILE")]
        csv: Option<String>,
        /// Also write the rows as JSON to FILE (`-`: standard output): a list
        /// of objects with the same columns as the CSV, and `schema_version`.
        #[arg(long, value_name = "FILE")]
        json: Option<String>,
        /// Parallel jobs (default: number of CPUs). Results do not depend on it.
        #[arg(short, long, value_name = "N", value_parser = crate::jobs_arg)]
        jobs: Option<usize>,
    },
    /// Print the engine configuration that v1 parameters translate to (JSON
    /// by default).
    Config {
        /// Set a v1 parameter: NAME=VALUE (repeatable).
        #[arg(short = 'P', long = "param", value_name = "NAME=VALUE")]
        params: Vec<String>,
        /// Print TOML instead of JSON.
        #[arg(long)]
        toml: bool,
    },
    /// List the v1 parameters: defaults, accepted values, the configuration
    /// keys they set and their meaning, and the original regression permutations.
    Params,
}

/// v1 parameters from `NAME=VALUE` assignments over the defaults.
fn params_from(assignments: &[String]) -> Result<Params, SimError> {
    let mut p = Params::default();
    for a in assignments {
        p.set_text(a)?;
    }
    Ok(p)
}

/// The regression axes: the --param axes, alone or merged into the original
/// permutations (--rgr).
fn axes_from(specs: &[String], rgr: bool) -> Result<Vec<Axis>, SimError> {
    let given = specs.iter().map(|s| Axis::parse(s)).collect::<Result<Vec<_>, _>>()?;
    if given.is_empty() {
        return Ok(legacy::default_rgr());
    }
    if !rgr {
        return Ok(given);
    }
    let mut axes = legacy::default_rgr();
    for a in given {
        let name = legacy::lookup(&a.name)?.name;
        match axes.iter_mut().find(|x| x.name == name) {
            Some(x) => *x = a,
            None => axes.push(a),
        }
    }
    Ok(axes)
}

/// The rows of `legacy regression --json`: the CSV columns of each point and
/// the `schema_version` every JSON result of simpipe carries.
fn rows_json(rows: &[legacy::Row]) -> Vec<serde_json::Value> {
    rows.iter()
        .map(|r| {
            let mut v = serde_json::to_value(r).unwrap_or_default();
            if let Some(o) = v.as_object_mut() {
                o.insert("schema_version".into(), simpipe_core::stats::SCHEMA_VERSION.into());
            }
            v
        })
        .collect()
}

/// The parameter table of `simpipe legacy params`.
fn params_text() -> String {
    let mut s =
        format!("simpipe v1 parameters ({}), applied to the {} preset\n\n", legacy::REPOSITORY, legacy::BASE_PRESET);
    let defaults = Params::default();
    s.push_str(&format!("{:<16} {:<8} {:<38} {}\n", "NAME", "DEFAULT", "SETS", "VALUES"));
    for p in legacy::PARAMS {
        let default = legacy::cell(&defaults.get(p.name).expect("listed parameter"));
        s.push_str(&format!("{:<16} {:<8} {:<38} {}\n", p.name, default, p.maps_to, p.kind.values()));
        let alias = if p.aliases.is_empty() { String::new() } else { format!(" (alias {})", p.aliases.join(", ")) };
        s.push_str(&format!("{:<16} {}{alias}\n", "", p.about));
    }
    let rgr = legacy::default_rgr();
    s.push_str(&format!(
        "\nOriginal regression permutations (`simpipe legacy regression` without --param), {} points:\n",
        legacy::grid(&rgr).len()
    ));
    for a in &rgr {
        let vals: Vec<String> = a.values.iter().map(legacy::cell).collect();
        s.push_str(&format!("  {:<16} {}\n", a.name, vals.join(", ")));
    }
    s
}

pub(crate) fn run(cmd: LegacyCmd) -> Result<ExitCode, SimError> {
    match cmd {
        LegacyCmd::Run { trace, params, max_insts, json } => {
            crate::outputs::check_opt("--json", &json)?;
            let cfg = params_from(&params)?.to_config()?;
            let mut sim = Simulation::from_trace_path(cfg, &trace, max_insts.unwrap_or(0) as usize)?;
            describe(&mut sim, &[]);
            let stats = sim.run()?;
            say(is_stdout(&json), &stats.report());
            if let Some(p) = json {
                crate::write_output(&p, &stats.to_json())?;
            }
            Ok(ExitCode::SUCCESS)
        }
        LegacyCmd::Regression { trace, params, rgr, max_insts, csv, json, jobs } => {
            let json_stdout = one_stdout(&[("--csv", &csv), ("--json", &json)])? && is_stdout(&json);
            crate::outputs::check_opt("--csv", &csv)?;
            crate::outputs::check_opt("--json", &json)?;
            let axes = axes_from(&params, rgr)?;
            let points = legacy::grid(&axes).len();
            let jobs = jobs.unwrap_or_else(simpipe_core::par::available_threads);
            say(true, &format!("simulating {points} points on {} threads\n", jobs.min(points.max(1))));
            let rows = legacy::regression(&trace, &Params::default(), &axes, max_insts.unwrap_or(0) as usize, jobs)?;
            let text = legacy::rows_csv(&axes, &rows);
            let mut w = crate::outputs::Writes::default();
            match csv.as_deref() {
                Some(path) if path != "-" => {
                    if w.file(path, &text) {
                        say(true, &format!("results written to {path}\n"));
                    }
                }
                _ if json_stdout => {}
                _ => say(false, &text),
            }
            if let Some(path) = json {
                if w.file(&path, &serde_json::to_string_pretty(&rows_json(&rows)).unwrap()) && path != "-" {
                    say(true, &format!("results written to {path}\n"));
                }
            }
            w.finish()?;
            Ok(ExitCode::SUCCESS)
        }
        LegacyCmd::Config { params, toml } => {
            let c = params_from(&params)?.to_config()?;
            say(false, &format!("{}\n", if toml { c.to_toml() } else { c.to_json() }));
            Ok(ExitCode::SUCCESS)
        }
        LegacyCmd::Params => {
            say(false, &params_text());
            Ok(ExitCode::SUCCESS)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgr_axes_are_replaced_in_place_or_added() {
        let names =
            |a: &[Axis]| a.iter().map(|x| format!("{}={}", x.name, x.values.len())).collect::<Vec<_>>().join(" ");
        let a = axes_from(&["num_threads=8".into(), "BP_EN=true".into()], true).unwrap();
        assert_eq!(
            names(&a),
            "num_threads=1 ISSUE_POLICY=3 SPECULATIVE=2 NUM_STAGES=3 PREFETCH_DELAY=3 FORWARD_EN=2 BP_EN=1"
        );
        assert_eq!(names(&axes_from(&[], false).unwrap()), names(&legacy::default_rgr()));
        assert_eq!(names(&axes_from(&["BP_EN=true,false".into()], false).unwrap()), "BP_EN=2");
        assert!(axes_from(&["BOGUS=1".into()], true).is_err());
        assert!(axes_from(&["NUM_THREADS".into()], false).is_err());
    }

    #[test]
    fn the_parameter_table_lists_every_parameter() {
        let t = params_text();
        for p in legacy::PARAMS {
            assert!(t.contains(p.name) && t.contains(p.about), "{}", p.name);
        }
        assert!(t.contains("324 points") && t.contains(legacy::REPOSITORY));
        assert!(t.contains("(alias NUM_THREAD)"));
    }
}
