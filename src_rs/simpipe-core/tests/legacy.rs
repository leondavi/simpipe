//! simpipe v1 parameters (`simpipe_core::legacy`) against the outputs of the
//! Python mapper they replaced, recorded in `data/legacy_v1_reference.json`
//! on the sample trace: identical configurations, statistics and regression
//! rows.

use std::collections::BTreeMap;

use serde_json::{json, Value};
use simpipe_core::config;
use simpipe_core::legacy::{self, Axis, Params};

const TRACE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/legacy/traces/histtab_tid_0_ctr_0.csv");

fn reference() -> Value {
    serde_json::from_str(include_str!("data/legacy_v1_reference.json")).unwrap()
}

/// Dotted keys of the leaves of a configuration tree (arrays are leaves).
fn flat(v: &Value, prefix: &str, out: &mut BTreeMap<String, Value>) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                flat(x, &format!("{prefix}{k}."), out);
            }
        }
        _ => {
            out.insert(prefix.trim_end_matches('.').to_string(), v.clone());
        }
    }
}

fn flat_config(c: &config::SimConfig) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    flat(&serde_json::to_value(c).unwrap(), "", &mut out);
    out
}

fn params_of(obj: &Value) -> Params {
    Params::from_pairs(obj.as_object().unwrap().iter().map(|(k, v)| (k.as_str(), v))).unwrap()
}

#[test]
fn configurations_and_statistics_match_the_python_mapper() {
    let r = reference();
    let preset = flat_config(&config::preset(legacy::BASE_PRESET).unwrap());
    let cases = r["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 30);
    for case in cases {
        let params = params_of(&case["params"]);
        let cfg = flat_config(&params.to_config().unwrap());
        assert_eq!(cfg.keys().collect::<Vec<_>>(), preset.keys().collect::<Vec<_>>());
        let changes: BTreeMap<String, Value> = cfg.into_iter().filter(|(k, v)| preset[k] != *v).collect();
        let want: BTreeMap<String, Value> =
            case["config_changes"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        assert_eq!(changes, want, "{}", case["params"]);
        for run in case["runs"].as_array().unwrap() {
            let max = run["max_insts"].as_u64().unwrap() as usize;
            let st = legacy::run(TRACE, &params, max).unwrap();
            let got = json!({
                "max_insts": max,
                "cycles": st.cycles,
                "insts": st.insts,
                "mispredicts": st.cores[0].bpred.mispredicts,
            });
            let mut want = run.clone();
            let ipc = want.as_object_mut().unwrap().remove("ipc").unwrap().as_f64().unwrap();
            assert_eq!(got, want, "{}", case["params"]);
            // IPC is insts / cycles, both identical; serde_json reads the
            // recorded decimal to within an ulp only.
            assert_eq!(st.ipc, st.insts as f64 / st.cycles as f64);
            assert!((st.ipc - ipc).abs() <= f64::EPSILON * ipc, "{}: ipc {} vs {ipc}", case["params"], st.ipc);
        }
    }
}

#[test]
fn defaults_and_permutations_match_the_python_mapper() {
    let r = reference();
    let defaults: Vec<(String, Value)> =
        Params::default().values().into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    let want: Vec<(String, Value)> =
        r["defaults"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    // serde_json maps are sorted: compare as sets of pairs, and the order
    // against the parameter table.
    let (mut a, mut b) = (defaults.clone(), want);
    a.sort_by(|x, y| x.0.cmp(&y.0));
    b.sort_by(|x, y| x.0.cmp(&y.0));
    assert_eq!(a, b);
    let names: Vec<&str> = legacy::PARAMS.iter().map(|p| p.name).collect();
    assert_eq!(defaults.iter().map(|d| d.0.as_str()).collect::<Vec<_>>(), names);
    let rgr: Vec<Value> = legacy::default_rgr().into_iter().map(|a| json!([a.name, a.values])).collect();
    assert_eq!(Value::Array(rgr), r["rgr"]);
}

#[test]
fn the_default_regression_matches_the_python_mapper_for_any_job_count() {
    let r = reference();
    let want = r["regression"]["rows"].as_array().unwrap();
    let rows = legacy::regression(TRACE, &Params::default(), &legacy::default_rgr(), 0, 4).unwrap();
    assert_eq!(rows.len(), want.len());
    for (row, w) in rows.iter().zip(want) {
        let mut got: Vec<Value> = row.point.iter().map(|(_, v)| v.clone()).collect();
        got.extend(row.results());
        assert_eq!(&Value::Array(got), w);
    }
    let serial = legacy::regression(TRACE, &Params::default(), &legacy::default_rgr(), 0, 1).unwrap();
    assert_eq!(rows, serial);
}

#[test]
fn regression_points_apply_over_the_base_parameters() {
    let mut base = Params::default();
    base.set_text("BP_EN=true").unwrap();
    let axes = [Axis::parse("NUM_THREAD=1,2").unwrap()];
    let rows = legacy::regression(TRACE, &base, &axes, 10, 0).unwrap();
    assert_eq!(rows.len(), 2);
    for (row, threads) in rows.iter().zip([1u32, 2]) {
        let mut p = base.clone();
        p.num_threads = threads;
        let st = legacy::run(TRACE, &p, 10).unwrap();
        assert_eq!(*row, legacy::Row::new(vec![("NUM_THREAD".into(), json!(threads))], &st));
        // max_insts is per thread.
        assert_eq!(row.committed_insts, 10 * u64::from(threads));
    }
    // No axes: one row, the base parameters.
    let one = legacy::regression(TRACE, &base, &[], 0, 0).unwrap();
    assert_eq!(one.len(), 1);
    assert_eq!(one[0].ticks, legacy::run(TRACE, &base, 0).unwrap().cycles);
    // An axis without values: no points.
    assert!(legacy::regression(TRACE, &base, &[Axis::new("NUM_STAGES", vec![])], 0, 0).unwrap().is_empty());
}

#[test]
fn regression_rejects_bad_points_before_running() {
    let base = Params::default();
    let bad = |axes: &[Axis], trace: &str| legacy::regression(trace, &base, axes, 0, 2).unwrap_err().to_string();
    // Checked before the trace is read.
    let e = bad(&[Axis::parse("NUM_THREADS=1,0").unwrap()], "/nonexistent.csv");
    assert!(e.contains("NUM_THREADS: expected an integer 1..256, got `0`"), "{e}");
    let e = bad(&[Axis::parse("NUM_THREAD=1").unwrap(), Axis::parse("num_threads=2").unwrap()], TRACE);
    assert!(e.contains("NUM_THREADS is given by more than one axis"), "{e}");
    let e = bad(&[Axis::parse("FETCH_SISE=1").unwrap()], TRACE);
    assert!(e.contains("did you mean `FETCH_SIZE`?"), "{e}");
    let e = bad(&[Axis::parse("NUM_THREADS=1").unwrap()], "/nonexistent.csv");
    assert!(e.contains("/nonexistent.csv"), "{e}");
}

#[test]
fn a_trace_directory_replays_its_files() {
    let dir = std::env::temp_dir().join(format!("simpipe-legacy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(TRACE, dir.join("histtab_tid_0_ctr_0.csv")).unwrap();
    let p = Params::default();
    let a = legacy::run(dir.to_str().unwrap(), &p, 0).unwrap();
    let b = legacy::run(TRACE, &p, 0).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!((a.cycles, a.insts), (b.cycles, b.insts));
}
