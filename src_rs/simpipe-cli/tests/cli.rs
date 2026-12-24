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

#[test]
fn roi_only_keeps_the_output_and_exit_code_after_the_region() {
    let dir = scratch("roi");
    let prog = write(
        &dir,
        "roi.s",
        ".data\npre: .ascii \"before\\n\"\npost: .ascii \"after\\n\"\n.text\n_start:\n  li a0, 1\n  la a1, pre\n  \
         li a2, 7\n  li a7, 64\n  ecall\n  li a0, 1\n  li a7, 0x5150\n  ecall\n  li t0, 100\nloop:\n  addi t0, t0, -1\n  \
         bnez t0, loop\n  li a0, 0\n  li a7, 0x5150\n  ecall\n  li a0, 1\n  la a1, post\n  li a2, 6\n  li a7, 64\n  \
         ecall\n  li a0, 3\n  li a7, 93\n  ecall\n",
    );
    let out = simpipe(&["run", &prog, "-s", "sim.roi_only=true"]);
    assert_eq!(out.status.code(), Some(3), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "before\nafter\n");
    let report = String::from_utf8_lossy(&out.stderr);
    assert!(report.contains("stop reason   : program exited") && report.contains("exit code     : 3"), "{report}");
    // `exec` prints the exit code as a number.
    let out = simpipe(&["exec", &prog]);
    let msg = String::from_utf8_lossy(&out.stderr);
    assert!(msg.trim_end().ends_with("exit code 3"), "{msg}");
}

/// Writes `n` lines of 50 bytes and exits with 0.
fn many_lines(n: u32) -> String {
    format!(
        ".data\nmsg: .ascii \"line line line line line line line line line line\\n\"\n.text\n_start:\n  li s0, {n}\n\
         1:\n  li a0, 1\n  la a1, msg\n  li a2, 50\n  li a7, 64\n  ecall\n  addi s0, s0, -1\n  bnez s0, 1b\n  li a0, 0\n  \
         li a7, 93\n  ecall\n"
    )
}

#[test]
fn a_closed_output_pipe_is_not_an_error() {
    use std::io::Read;
    use std::process::Stdio;
    let dir = scratch("pipe");
    let prog = write(&dir, "many.s", &many_lines(40_000));
    let json = dir.join("st.json");
    let coremark = repo("examples/bin/x86/coremark");
    let runs: [Vec<&str>; 3] = [
        vec!["exec", &prog],
        vec!["run", &prog, "-p", "ooo-small", "--json", json.to_str().unwrap()],
        vec!["disasm", &coremark, "-n", "200000"],
    ];
    for args in runs {
        let mut child = Command::new(env!("CARGO_BIN_EXE_simpipe"))
            .args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        // Read a little, then close the pipe like `| head -1`.
        let mut first = [0u8; 16];
        child.stdout.take().unwrap().read_exact(&mut first).unwrap();
        let out = child.wait_with_output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!err.contains("panicked") && !err.contains("Broken pipe"), "{args:?}: {err}");
        assert_eq!(out.status.code(), Some(0), "{args:?}: {err}");
    }
    // The run still finished and wrote its statistics.
    assert!(std::fs::read_to_string(&json).unwrap().contains("\"stop_reason\": \"program exited\""));
}

#[test]
fn program_output_comes_before_the_report_through_a_pipe() {
    let dir = scratch("order");
    let prog = write(&dir, "many.s", &many_lines(3000));
    let out = Command::new("sh")
        .arg("-c")
        .arg(format!("'{}' run '{prog}' -p ooo-small 2>&1 | cat", env!("CARGO_BIN_EXE_simpipe")))
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let report = text.find("simpipe report").expect("report");
    assert_eq!(text[..report].lines().filter(|l| l.starts_with("line")).count(), 3000, "all output before the report");
}

#[test]
fn sweep_values_may_be_json_and_programs_get_arguments() {
    let dir = scratch("sweep-json");
    // Exits with 0 when given exactly one argument, else hits an illegal
    // instruction (an error in the CSV).
    let prog = write(&dir, "argc.s", ".text\n_start:\n  ld t0, 0(sp)\n  li t1, 2\n  bne t0, t1, bad\n  li a0, 0\n  li a7, 93\n  ecall\nbad:\n  .word 0\n");
    let pf = r#"mem.l1d.prefetcher={"kind":"none"},{"kind":"stride","degree":2,"table":16}"#;
    let run = |extra: &[&str]| {
        let mut args = vec!["sweep", prog.as_str(), "-p", "ooo-small", "--param", pf, "-j", "2"];
        args.extend_from_slice(extra);
        let out = simpipe(&args);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    let csv = run(&["--", "one"]);
    let rows: Vec<&str> = csv.lines().skip(1).collect();
    assert_eq!(rows.len(), 2, "{csv}");
    assert!(rows[0].starts_with(r#""{""kind"":""none""}","#), "{csv}");
    assert!(rows.iter().all(|r| r.ends_with(',')), "no errors: {csv}");
    let csv = run(&[]);
    assert!(csv.lines().skip(1).all(|r| r.contains("illegal instruction")), "{csv}");
}

#[test]
fn version_names_the_revision_unless_it_is_a_release() {
    let out = simpipe(&["--version"]);
    let v = String::from_utf8(out.stdout).unwrap();
    let v = v.trim_end();
    assert_eq!(v, format!("simpipe {}", simpipe_core::meta::LONG_VERSION));
    let rest = v.strip_prefix(&format!("simpipe {}", env!("CARGO_PKG_VERSION"))).unwrap();
    assert!(rest.is_empty() || (rest.starts_with(" (") && rest.ends_with(')') && rest.len() >= 10), "{v}");
}
