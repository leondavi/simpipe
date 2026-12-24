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

/// Uses `sh` for the pipe, so it runs on Unix hosts only.
#[cfg(unix)]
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

#[test]
fn checkpoints_restore_under_any_configuration_with_identical_results() {
    let dir = scratch("ckpt");
    let prog = repo("examples/bin/riscv/embench-crc32");
    let whole = simpipe(&["exec", &prog]);
    assert!(whole.status.success());
    let pattern = dir.join("crc-{at}.ckpt").to_string_lossy().into_owned();
    let out = simpipe(&["checkpoint", &prog, "--at", "1000,2000000", "-o", &pattern]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let ckpt = dir.join("crc-2000000.ckpt").to_string_lossy().into_owned();
    assert!(String::from_utf8_lossy(&out.stderr).contains("checkpoint at instruction 2000000 written to"));
    // Run to the end from the checkpoint, given as the program or with --restore.
    let a = simpipe(&["run", &ckpt, "-p", "inorder-scalar", "-q"]);
    let b = simpipe(&["run", "--restore", &ckpt, "-p", "ooo-large", "-q"]);
    for r in [&a, &b] {
        assert_eq!(r.status.code(), whole.status.code(), "{}", String::from_utf8_lossy(&r.stderr));
    }
    // Several positions need {at} in the output name; inputs cannot be
    // given to a restored program.
    let out = simpipe(&["checkpoint", &prog, "--at", "1,2", "-o", "x.ckpt"]);
    assert!(String::from_utf8_lossy(&out.stderr).contains("must contain `{at}`"));
    let out = simpipe(&["run", &ckpt, "--env", "A=1"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("carries its own"));
    let out = simpipe(&["run", &ckpt, "--", "foo", "bar"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("keeps the arguments"));
    let out = simpipe(&["checkpoint", &prog, "--at", "10", "-o", &pattern, "--out-dir", "x"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("--out-dir"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn simpoint_flow_from_vectors_to_weighted_cpi() {
    let dir = scratch("simpoint");
    let prog = repo("examples/bin/riscv/coremark");
    let bb = dir.join("cm.bb").to_string_lossy().into_owned();
    let out = simpipe(&["exec", &prog, "--bbv", &bb, "--bbv-interval", "500000"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = std::fs::read_to_string(&bb).unwrap();
    // 3.56 million instructions: 7 full intervals and a partial one.
    assert_eq!(text.lines().count(), 8);
    assert!(text.lines().all(|l| l.starts_with("T:")));
    // Hand-made SimPoint output: intervals 1 and 4, weights 0.7 and 0.3.
    let sp = write(&dir, "cm.simpoints", "1 0\n4 1\n");
    let w = write(&dir, "cm.weights", "0.7 0\n0.3 1\n");
    let points = dir.join("points").to_string_lossy().into_owned();
    let out = simpipe(&[
        "checkpoint",
        &prog,
        "--simpoints",
        &sp,
        "--weights",
        &w,
        "--interval",
        "500000",
        "--warmup",
        "100000",
        "-o",
        &points,
    ]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let json = dir.join("r.json").to_string_lossy().into_owned();
    let out = simpipe(&["simpoint", &points, "-p", "ooo-small", "--json", &json, "-j", "2"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stdout).contains("weighted CPI"));
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    let cpi = |i: usize| v["points"][i]["cpi"].as_f64().unwrap();
    let want = 0.7 * cpi(0) + 0.3 * cpi(1);
    assert!((v["weighted_cpi"].as_f64().unwrap() - want).abs() < 1e-9);
    assert_eq!(v["points"][1]["insts"], 500000);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `--out-dir`: the files a program created or changed are written under
/// the directory at their guest paths after `run`, `exec` and `sweep` (one
/// subdirectory per CSV row); the host input files are never written.
#[test]
fn out_dir_receives_the_files_the_program_wrote() {
    let dir = scratch("out-dir");
    let input = write(&dir, "data.txt", "original input\n");
    let prog = repo("src_rs/simpipe-core/tests/data/files_rw.riscv64");
    let file = format!("/in/data.txt={input}");
    let check = |out_dir: &Path| {
        let read = |p: &str| std::fs::read_to_string(out_dir.join(p)).unwrap();
        assert_eq!(read("out/report.txt"), "line 1\nline 2\nline 3\nappended\n");
        assert_eq!(read("out/sub/deep.txt"), "deep\n");
        assert_eq!(read("in/data.txt"), "CHANGEDl input\n");
        assert!(!out_dir.join("out/tmp.txt").exists(), "deleted files are not written");
    };
    for cmd in ["run", "exec"] {
        let out_dir = dir.join(cmd);
        let mut args = vec![cmd, &prog, "--file", &file, "--out-dir", out_dir.to_str().unwrap()];
        if cmd == "run" {
            args.extend(["-p", "inorder-scalar"]);
        }
        let out = simpipe(&args);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{cmd}: {err}");
        assert!(err.contains(&format!("3 guest files written to {}", out_dir.display())), "{cmd}: {err}");
        check(&out_dir);
    }
    let sweep = dir.join("sweep");
    let out = simpipe(&[
        "sweep",
        &prog,
        "-p",
        "inorder-scalar",
        "--param",
        "bpred.kind=bimodal,gshare",
        "--file",
        &file,
        "--out-dir",
        sweep.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    check(&sweep.join("0"));
    check(&sweep.join("1"));
    assert_eq!(std::fs::read_to_string(&input).unwrap(), "original input\n", "the host input is unchanged");
    std::fs::remove_dir_all(&dir).unwrap();
}
