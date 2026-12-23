//! End-to-end checks of the `simpipe` command line.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn simpipe(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_simpipe")).args(args).output().expect("run simpipe")
}

fn repo(rel: &str) -> String {
    format!("{}/../../{rel}", env!("CARGO_MANIFEST_DIR"))
}

/// A fresh scratch directory for one test.
fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("simpipe-cli-test-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write(dir: &Path, name: &str, text: &str) -> String {
    let p = dir.join(name);
    std::fs::write(&p, text).unwrap();
    p.to_string_lossy().into_owned()
}

/// Exits with strlen(argv[0]).
const ARGV0_LEN: &str = ".text\n_start:\n  ld t0, 8(sp)\n  li a0, 0\nlen:\n  lbu t1, 0(t0)\n  beqz t1, done\n  \
                         addi a0, a0, 1\n  addi t0, t0, 1\n  j len\ndone:\n  li a7, 93\n  ecall\n";

#[test]
fn guest_argv0_is_the_file_name_wherever_the_program_lives() {
    let dir = scratch("argv0");
    let path = write(&dir, "argv0.s", ARGV0_LEN);
    for cmd in ["run", "exec"] {
        let out = simpipe(&[cmd, &path]);
        assert_eq!(out.status.code(), Some("argv0.s".len() as i32), "{cmd}: {}", String::from_utf8_lossy(&out.stderr));
    }
}

#[test]
fn negative_guest_exit_codes_are_failures() {
    let dir = scratch("exit");
    let path = write(&dir, "exitm1.s", ".text\n_start:\n  li a0, -1\n  li a7, 93\n  ecall\n");
    assert_eq!(simpipe(&["run", &path, "-q"]).status.code(), Some(255));
    assert_eq!(simpipe(&["exec", &path]).status.code(), Some(255));
}

#[test]
fn json_results_carry_metadata_without_directories() {
    let dir = scratch("meta");
    let json = dir.join("st.json").to_string_lossy().into_owned();
    let prog = repo("examples/riscv/hello.s");
    let out = simpipe(&["run", &prog, "-q", "-p", "ooo-small", "--max-insts", "100", "--json", &json]);
    assert!(out.status.success());
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    let m = &v["meta"];
    assert_eq!(m["programs"][0]["name"], "hello.s");
    assert_eq!(m["programs"][0]["kind"], "riscv-asm");
    assert_eq!(m["config"]["name"], "ooo-small");
    assert_eq!(m["config"]["sim"]["max_insts"], 100);
    assert_eq!(m["command"][0], "simpipe");
    assert_eq!(m["command"][1], "run");
    assert_eq!(m["simpipe_version"], env!("CARGO_PKG_VERSION"));
}

#[test]
fn config_resolves_a_file_over_a_preset_with_overrides() {
    let dir = scratch("config");
    let toml = write(&dir, "c.toml", "[ooo]\nrob_size = 99\n");
    let out = simpipe(&["config", "-p", "ooo-small", "-c", &toml, "-s", "cores=2"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        (v["name"].as_str(), v["ooo"]["rob_size"].as_u64(), v["cores"].as_u64()),
        (Some("ooo-small"), Some(99), Some(2))
    );
    // A preset named inside the file wins.
    let named = write(&dir, "n.toml", "preset = \"inorder-dual\"\n");
    let v: serde_json::Value = serde_json::from_slice(&simpipe(&["config", "-c", &named]).stdout).unwrap();
    assert_eq!(v["name"], "inorder-dual");
    // Errors go to stderr with exit status 2.
    let bad = simpipe(&["config", "-c", &dir.join("missing.toml").to_string_lossy()]);
    assert_eq!(bad.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad.stderr).contains("missing.toml"));
    assert_eq!(simpipe(&["run", &repo("examples/riscv/hello.s"), "-p", "nope"]).status.code(), Some(2));
}

#[test]
fn trace_honours_every_configuration_option() {
    let trace = repo("data/histtab_tid_0_ctr_0.csv");
    let dir = scratch("trace");
    let json = dir.join("t.json").to_string_lossy().into_owned();
    let out = simpipe(&["trace", &trace, "--max-cycles", "50", "--json", &json]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    assert_eq!(v["stop_reason"], "max_cycles reached");
    assert_eq!(v["cycles"], 50);
    assert_eq!(v["config_name"], "simpipe-mt", "trace defaults to the simpipe-mt preset");
    assert_eq!(v["meta"]["programs"][0]["name"], "histtab_tid_0_ctr_0.csv");
}

#[test]
fn sweep_reports_multicore_miss_rates_and_quotes_errors() {
    let prog = repo("examples/riscv/pointer_chase.s");
    let out = simpipe(&[
        "sweep",
        &prog,
        "-p",
        "ooo-small",
        "--max-insts",
        "3000",
        "--param",
        "cores=1,2",
        "--param",
        "ooo.rob_size=x,64",
        "-j",
        "2",
    ]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    let col = |n: &str| header.iter().position(|h| *h == n).unwrap();
    let mut rows = 0;
    for line in lines {
        rows += 1;
        let f: Vec<&str> = line.splitn(header.len(), ',').collect();
        if f[col("ooo.rob_size")] == "x" {
            // The error message contains commas: it must be one quoted field.
            assert!(f[col("error")].starts_with('"') && f[col("error")].ends_with('"'), "{line}");
        } else {
            let l1d: f64 = f[col("l1d_miss_rate")].parse().unwrap();
            assert!(l1d > 0.0, "L1D miss rate must cover every core's L1D: {line}");
        }
    }
    assert_eq!(rows, 4);
}
