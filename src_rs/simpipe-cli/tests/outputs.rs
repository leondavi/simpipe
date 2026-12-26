//! Output destinations of the `simpipe` command line: `-` for standard
//! output, sweep JSON, GPU configuration files, shell completions and the
//! manual page.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn simpipe(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_simpipe")).args(args).output().expect("run simpipe")
}

fn ok(args: &[&str]) -> (String, String) {
    let out = simpipe(args);
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "simpipe {args:?} failed: {err}");
    (String::from_utf8(out.stdout).unwrap(), err)
}

fn repo(rel: &str) -> String {
    format!("{}/../../{rel}", env!("CARGO_MANIFEST_DIR"))
}

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("simpipe-cli-out-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(dir: &Path, name: &str, text: &str) -> String {
    let p = dir.join(name);
    std::fs::write(&p, text).unwrap();
    p.to_string_lossy().into_owned()
}

#[test]
fn run_json_to_stdout_is_pure_json_and_program_output_moves_to_stderr() {
    let hello = repo("examples/riscv/hello.s");
    let (out, err) = ok(&["run", &hello, "-p", "ooo-small", "--json", "-"]);
    let v: serde_json::Value = serde_json::from_str(&out).expect("standard output is one JSON document");
    assert_eq!(v["exit_code"], 0);
    assert!(err.contains("Hello from simpipe!"), "program output on stderr: {err}");
    // The same statistics as a file.
    let dir = scratch("run-json");
    let file = dir.join("st.json").to_string_lossy().into_owned();
    ok(&["run", &hello, "-p", "ooo-small", "--json", &file]);
    let f: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert_eq!(v["cycles"], f["cycles"]);
    assert_eq!(v["insts"], f["insts"]);
    // --quiet's summary line also leaves standard output to the JSON.
    let (out, err) = ok(&["run", &hello, "-q", "--json", "-"]);
    assert!(serde_json::from_str::<serde_json::Value>(&out).is_ok());
    assert!(err.contains("cycles="), "{err}");
}

#[test]
fn only_one_output_may_take_stdout() {
    let hello = repo("examples/riscv/hello.s");
    for args in [
        vec!["run", &hello, "--json", "-", "--kanata", "-"],
        vec!["run", &hello, "--json", "-", "--echo"],
        vec!["sweep", &hello, "--csv", "-", "--json", "-"],
    ] {
        let out = simpipe(&args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains("standard output"), "{args:?}");
    }
}

#[test]
fn kanata_and_trace_json_to_stdout() {
    let (out, _) = ok(&["run", &repo("examples/riscv/dep_chain.s"), "-q", "--max-insts", "500", "--kanata", "-"]);
    assert!(out.starts_with("Kanata"), "{}", &out[..out.len().min(80)]);
}

#[test]
fn sweep_writes_json_with_parameters_and_statistics() {
    let prog = repo("examples/riscv/dep_chain.s");
    let dir = scratch("sweep");
    let json = dir.join("s.json").to_string_lossy().into_owned();
    let (csv, _) =
        ok(&["sweep", &prog, "-p", "ooo-small", "--param", "ooo.rob_size=16,64", "--json", &json, "-j", "2"]);
    assert_eq!(csv.lines().count(), 3, "CSV still on standard output: {csv}");
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    let runs = v.as_array().unwrap();
    assert_eq!(runs.len(), 2);
    assert_eq!(runs[0]["params"]["ooo.rob_size"], 16);
    assert_eq!(runs[1]["params"]["ooo.rob_size"], 64);
    assert_eq!(runs[0]["program"], prog.as_str());
    for (r, row) in runs.iter().zip(csv.lines().skip(1)) {
        let cycles = row.split(',').nth(1).unwrap();
        assert_eq!(r["stats"]["cycles"].to_string(), cycles, "JSON and CSV agree");
    }
    // A bigger window helps the independent adds.
    assert!(runs[1]["stats"]["ipc"].as_f64() > runs[0]["stats"]["ipc"].as_f64());

    // --json - takes standard output; the CSV goes to its file.
    let csvf = dir.join("s.csv").to_string_lossy().into_owned();
    let (out, _) =
        ok(&["sweep", &prog, "-p", "ooo-small", "--param", "ooo.rob_size=16", "--json", "-", "--csv", &csvf]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v.as_array().unwrap().len(), 1);
    assert_eq!(std::fs::read_to_string(&csvf).unwrap().lines().count(), 2);

    // Errors are recorded per run (and fail the command once written).
    let failed = simpipe(&["sweep", &prog, "--param", "ooo.rob_size=0", "--json", "-"]);
    assert_eq!(failed.status.code(), Some(2));
    let v: serde_json::Value = serde_json::from_slice(&failed.stdout).unwrap();
    assert!(v[0]["error"].as_str().is_some_and(|e| !e.is_empty()), "{v}");
    assert!(v[0].get("stats").is_none());
}

#[test]
fn gpu_reads_a_configuration_file() {
    let dir = scratch("gpu-config");
    let toml = write(&dir, "g.toml", "num_sms = 3\n[l1]\nhit_latency = 7\n");
    let (cfg, _) = ok(&["config", "--gpu", "-c", &toml]);
    let v: serde_json::Value = serde_json::from_str(&cfg).unwrap();
    assert_eq!(v["num_sms"], 3);
    assert_eq!(v["l1"]["hit_latency"], 7);
    assert_eq!(v["name"], "edu-small", "merged over the default GPU preset");
    // The file may name its preset; -s still applies on top.
    let json = write(&dir, "g.json", r#"{"preset": "edu-tiny", "num_sms": 2}"#);
    let (cfg, _) = ok(&["config", "--gpu", "-c", &json, "-s", "warp_size=16"]);
    let v: serde_json::Value = serde_json::from_str(&cfg).unwrap();
    assert_eq!(
        (v["name"].as_str(), v["num_sms"].as_u64(), v["warp_size"].as_u64()),
        (Some("edu-tiny"), Some(2), Some(16))
    );

    let kernel = repo("examples/gpu/vector_add.simt");
    let args = |c: &str| {
        vec![
            "gpu".to_string(),
            kernel.clone(),
            "--grid".into(),
            "4".into(),
            "--block".into(),
            "64".into(),
            "--buffer".into(),
            "f32:256:iota".into(),
            "--buffer".into(),
            "f32:256:ones".into(),
            "--buffer".into(),
            "f32:256:zero".into(),
            "--scalar".into(),
            "256".into(),
            "--json".into(),
            "-".into(),
            "-c".into(),
            c.to_string(),
        ]
    };
    let one = write(&dir, "one.toml", "num_sms = 1\n");
    let four = write(&dir, "four.toml", "num_sms = 4\n");
    let run = |c: &str| {
        let a = args(c);
        let a: Vec<&str> = a.iter().map(String::as_str).collect();
        let (out, err) = ok(&a);
        assert!(err.contains("buffer 2"), "summary on stderr with --json -: {err}");
        serde_json::from_str::<serde_json::Value>(&out).unwrap()
    };
    let (s1, s4) = (run(&one), run(&four));
    assert!(s4["cycles"].as_u64() < s1["cycles"].as_u64(), "four CUs finish sooner");

    let bad = write(&dir, "bad.toml", "num_cus = 4\n");
    let out = simpipe(&["config", "--gpu", "-c", &bad]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown GPU config key(s): num_cus"));
}

#[test]
fn completions_and_manual_page() {
    for (shell, marker) in [
        ("bash", "complete -F"),
        ("zsh", "#compdef simpipe"),
        ("fish", "complete -c simpipe"),
        ("powershell", "Register-ArgumentCompleter"),
        ("elvish", "edit:completion"),
    ] {
        let (out, _) = ok(&["completions", shell]);
        assert!(out.contains(marker), "{shell}");
        assert!(out.contains("sweep"), "{shell}: subcommands are completed");
    }
    let (man, _) = ok(&["manpage"]);
    assert!(man.starts_with(".ie") || man.contains(".TH simpipe 1"), "{}", &man[..man.len().min(200)]);
    assert!(man.contains(".TH simpipe 1"));
    for sub in ["run", "sweep", "gpu", "completions"] {
        assert!(man.contains(sub), "{sub} in the manual page");
    }
    assert!(!simpipe(&["completions", "tcsh"]).status.success());
}

#[test]
fn manual_page_names_the_program_once() {
    let (man, _) = ok(&["manpage"]);
    let name = man.lines().skip_while(|l| !l.starts_with(".SH NAME")).nth(1).unwrap();
    assert!(name.starts_with("simpipe \\- fast, flexible"), "{name}");
    assert_eq!(name.matches("simpipe").count(), 1, "{name}");
}

#[test]
fn sweep_never_echoes_program_output_into_its_results() {
    let hello = repo("examples/riscv/hello.s");
    for args in [
        vec!["sweep", &hello, "-s", "sim.echo_stdout=true", "--json", "-"],
        vec!["sweep", &hello, "--param", "sim.echo_stdout=true,false", "--json", "-"],
    ] {
        let (out, _) = ok(&args);
        assert!(!out.contains("Hello"), "{args:?}: {out}");
        assert!(serde_json::from_str::<serde_json::Value>(&out).is_ok(), "{args:?}");
    }
}

#[test]
fn options_that_would_be_ignored_are_errors() {
    let kernel = repo("examples/gpu/vector_add.simt");
    let plan_dir = scratch("plan-flags");
    let plan = write(&plan_dir, "p.toml", "");
    for (args, needle) in [
        (vec!["gpu", "--plan", plan.as_str(), "--profile"], "--profile"),
        (vec!["gpu", "--plan", plan.as_str(), "--energy"], "--energy"),
        (vec!["gpu", kernel.as_str(), "-m", "all", "--copy-timing"], "--copy-timing"),
    ] {
        let out = simpipe(&args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains(needle), "{args:?}");
    }
    let hello = repo("examples/riscv/hello.s");
    let out = simpipe(&["run", &hello, "-q", "--gpu-set", "num_sms=2"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("--gpu-preset"));
    // With a GPU attached the override applies.
    ok(&["run", &hello, "-q", "--gpu-preset", "edu-tiny", "--gpu-set", "num_sms=2"]);
}

#[test]
fn a_plan_runs_under_the_execution_model_of_model() {
    let plan = repo("examples/gpu/plans/tp-md.toml");
    let cycles = |extra: &[&str]| -> u64 {
        let mut args = vec!["gpu", "--plan", plan.as_str(), "-p", "edu-small", "--json", "-"];
        args.extend_from_slice(extra);
        let (out, _) = ok(&args);
        let v: serde_json::Value = serde_json::from_str(&out).expect("standard output is one JSON document");
        v["cycles"].as_u64().expect("plan cycles")
    };
    let mimd = cycles(&["-m", "mimd"]);
    assert_eq!(mimd, cycles(&["-s", "exec_model=mimd"]), "-m sets the model of every launch");
    assert_ne!(mimd, cycles(&["-m", "simt"]));
    let out = simpipe(&["gpu", "--plan", plan.as_str(), "-m", "all"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("--model all"));
}
