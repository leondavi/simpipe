//! `simpipe legacy`: the original simpipe (v1) parameters on the command
//! line give what `simpipe_core::legacy` (and the recorded Python mapper it
//! replaced) gives.

use std::path::PathBuf;
use std::process::{Command, Output};

use serde_json::Value;
use simpipe_core::legacy::{self, Axis, Params};

const TRACE_REL: &str = "examples/legacy/traces/histtab_tid_0_ctr_0.csv";

fn trace() -> String {
    format!("{}/../../{TRACE_REL}", env!("CARGO_MANIFEST_DIR"))
}

fn simpipe(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_simpipe")).args(args).output().expect("run simpipe")
}

fn ok(args: &[&str]) -> (String, String) {
    let out = simpipe(args);
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "simpipe {args:?} failed: {err}");
    (String::from_utf8(out.stdout).unwrap(), err)
}

fn fails(args: &[&str]) -> String {
    let out = simpipe(args);
    assert_eq!(out.status.code(), Some(2), "simpipe {args:?} should fail");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("simpipe-cli-legacy-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn run_matches_the_engine_and_writes_json_to_stdout() {
    let t = trace();
    let (out, err) = ok(&["legacy", "run", &t, "-P", "num_thread=2", "-P", "ISSUE_POLICY=rr", "--json", "-"]);
    let v: Value = serde_json::from_str(&out).expect("standard output is one JSON document");
    assert!(err.contains("simpipe report"), "the report moves to standard error");
    let mut p = Params::default();
    p.set_text("NUM_THREADS=2").unwrap();
    p.set_text("ISSUE_POLICY=RR").unwrap();
    let st = legacy::run(&t, &p, 0).unwrap();
    assert_eq!((v["cycles"].as_u64().unwrap(), v["insts"].as_u64().unwrap()), (st.cycles, st.insts));
    assert_eq!(v["meta"]["programs"][0]["name"], "histtab_tid_0_ctr_0.csv");
    // Without --json the report is the standard output.
    let (out, _) = ok(&["legacy", "run", &t, "--max-insts", "10"]);
    assert!(out.contains("simpipe report") && out.contains("instructions  : 40"), "{out}");
}

#[test]
fn bad_parameters_fail_with_a_suggestion() {
    let t = trace();
    let e = fails(&["legacy", "run", &t, "-P", "NUM_THRADS=2"]);
    assert!(e.contains("unknown legacy parameter `NUM_THRADS`, did you mean `NUM_THREADS`?"), "{e}");
    let e = fails(&["legacy", "run", &t, "-P", "SPECULATIVE=maybe"]);
    assert!(e.contains("SPECULATIVE: expected true or false"), "{e}");
    let e = fails(&["legacy", "regression", &t, "-P", "NUM_THREADS=1,500"]);
    assert!(e.contains("NUM_THREADS=500: legacy parameter NUM_THREADS: expected an integer 1..256"), "{e}");
    let e = fails(&["legacy", "regression", &t, "--csv", "-", "--json", "-"]);
    assert!(e.contains("cannot both write to standard output"), "{e}");
    let e = fails(&["legacy", "run", "/nonexistent/trace.csv"]);
    assert!(e.contains("/nonexistent/trace.csv"), "{e}");
}

#[test]
fn the_default_regression_reproduces_the_recorded_rows() {
    let reference: Value =
        serde_json::from_str(include_str!("../../simpipe-core/tests/data/legacy_v1_reference.json")).unwrap();
    let (csv, err) = ok(&["legacy", "regression", &trace(), "-j", "3"]);
    assert!(err.contains("simulating 324 points on 3 threads"), "{err}");
    let mut lines = csv.lines();
    let cols: Vec<Value> = lines.next().unwrap().split(',').map(|c| Value::String(c.into())).collect();
    assert_eq!(Value::Array(cols), reference["regression"]["columns"]);
    let want = reference["regression"]["rows"].as_array().unwrap();
    let rows: Vec<&str> = lines.collect();
    assert_eq!(rows.len(), want.len());
    for (line, w) in rows.iter().zip(want) {
        let cells: Vec<String> = w.as_array().unwrap().iter().map(legacy::cell).collect();
        assert_eq!(*line, cells.join(","));
    }
}

#[test]
fn regression_outputs_and_job_counts() {
    let t = trace();
    let dir = scratch("rgr");
    let csv_path = dir.join("r.csv").to_string_lossy().into_owned();
    let args = ["legacy", "regression", &t, "-P", "NUM_THREADS=1,2", "--param", "ISSUE_POLICY=RR,EVENT,COARSE"];
    let (one, _) = ok(&[&args[..], &["-j", "1"]].concat());
    let (four, _) = ok(&[&args[..], &["-j", "4"]].concat());
    assert_eq!(one, four, "rows do not depend on the job count");
    let axes = [Axis::parse("NUM_THREADS=1,2").unwrap(), Axis::parse("ISSUE_POLICY=RR,EVENT,COARSE").unwrap()];
    let rows = legacy::regression(&t, &Params::default(), &axes, 0, 1).unwrap();
    assert_eq!(one, legacy::rows_csv(&axes, &rows));
    // --json -: only JSON on standard output, the same rows.
    let (json, _) = ok(&[&args[..], &["--json", "-"]].concat());
    let mut v: Value = serde_json::from_str(&json).unwrap();
    // Every row carries the schema version of simpipe's JSON results.
    for r in v.as_array_mut().unwrap() {
        assert_eq!(r.as_object_mut().unwrap().remove("schema_version"), Some(Value::from(1)));
    }
    assert_eq!(v, serde_json::to_value(&rows).unwrap());
    assert_eq!(v[3]["NUM_THREADS"], 2);
    assert_eq!(v[3]["ISSUE_POLICY"], "RR");
    // --csv FILE: nothing on standard output.
    let (out, err) = ok(&[&args[..], &["--csv", &csv_path]].concat());
    assert!(out.is_empty() && err.contains("results written to"));
    assert_eq!(std::fs::read_to_string(&csv_path).unwrap(), one);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn rgr_starts_from_the_original_permutations() {
    let (csv, err) =
        ok(&["legacy", "regression", &trace(), "--rgr", "-P", "NUM_THREADS=2", "-P", "BP_EN=true", "--max-insts", "5"]);
    assert!(err.contains("simulating 108 points"), "{err}");
    let header = csv.lines().next().unwrap();
    assert_eq!(header, "NUM_THREADS,ISSUE_POLICY,SPECULATIVE,NUM_STAGES,PREFETCH_DELAY,FORWARD_EN,BP_EN,IPC,TICKS,COMMITTED_INSTS,MISPREDICTS");
    assert!(
        csv.lines()
            .skip(1)
            .all(|l| l.starts_with("2,") && l.split(',').nth(6) == Some("true") && l.split(',').nth(9) == Some("10")),
        "{csv}"
    );
}

#[test]
fn config_prints_the_translated_configuration() {
    let (json, _) = ok(&["legacy", "config", "-P", "NUM_THREADS=2", "-P", "SPECULATIVE=false", "-P", "BP_EN=1"]);
    let mut p = Params::default();
    for a in ["NUM_THREADS=2", "SPECULATIVE=false", "BP_EN=1"] {
        p.set_text(a).unwrap();
    }
    let want = p.to_config().unwrap();
    let got: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(got, serde_json::to_value(&want).unwrap());
    assert_eq!(got["inorder"]["branch_resolve_stage"], 3);
    let (toml, _) = ok(&["legacy", "config", "--toml"]);
    assert!(toml.contains("thread_policy = \"event\""), "{toml}");
}

#[test]
fn params_lists_the_table_and_the_permutations() {
    let (out, _) = ok(&["legacy", "params"]);
    for p in legacy::PARAMS {
        assert!(out.contains(p.name) && out.contains(p.maps_to), "{}", p.name);
    }
    assert!(out.contains("https://github.com/leondavi/legacy_simpipe"));
    assert!(out.contains("324 points") && out.contains("ISSUE_POLICY     RR, EVENT, COARSE"), "{out}");
}

#[test]
fn bundled_trace_paths_work_from_any_directory() {
    let dir = scratch("bundled");
    let out = Command::new(env!("CARGO_BIN_EXE_simpipe"))
        .args(["legacy", "run", TRACE_REL, "--json", "-"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(v["insts"], 4 * 49);
    // `simpipe trace` reads traces the same way.
    let out =
        Command::new(env!("CARGO_BIN_EXE_simpipe")).args(["trace", TRACE_REL]).current_dir(&dir).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn manual_page_and_completions_cover_the_subcommands() {
    let (man, _) = ok(&["manpage"]);
    for sub in ["legacy", "legacy run", "legacy regression", "legacy config", "legacy params"] {
        assert!(man.contains(&format!(".SH \"COMMAND: {sub}\"")), "{sub}");
    }
    assert!(!man.contains("COMMAND: legacy help"));
    let (bash, _) = ok(&["completions", "bash"]);
    assert!(bash.contains("regression") && bash.contains("--rgr"));
}
