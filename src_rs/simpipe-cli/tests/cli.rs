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
    let trace = repo("examples/legacy/traces/histtab_tid_0_ctr_0.csv");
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
fn trace_rejects_program_only_options() {
    let dir = scratch("trace-opts");
    let trace = write(&dir, "t.csv", "pc,m_inst\n4096,19\n4100,19\n");
    for (args, needle) in [
        (&["--multithreaded"][..], "--multithreaded"),
        (&["-s", "sim.multithreaded=true"][..], "--multithreaded"),
        (&["--gpu-preset", "edu-tiny"][..], "--gpu-preset"),
    ] {
        let mut a = vec!["trace", trace.as_str()];
        a.extend_from_slice(args);
        let out = simpipe(&a);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {err}");
        assert!(err.contains(needle), "{args:?}: {err}");
    }
    assert!(simpipe(&["trace", &trace]).status.success());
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
        "sim.strict_memory=true,false",
        "-j",
        "2",
    ]);
    // Every row is written; the failed runs make the command fail.
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(err.contains("simpipe: 2 of 4 runs failed (see the error column)"), "{err}");
    let text = String::from_utf8(out.stdout).unwrap();
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    let col = |n: &str| header.iter().position(|h| *h == n).unwrap();
    let mut rows = 0;
    for line in lines {
        rows += 1;
        let f: Vec<&str> = line.splitn(header.len(), ',').collect();
        if f[col("sim.strict_memory")] == "true" {
            // The error message contains commas: it must be one quoted field.
            assert!(f[col("error")].starts_with('"') && f[col("error")].ends_with('"'), "{line}");
        } else {
            let l1d: f64 = f[col("l1d_miss_rate")].parse().unwrap();
            assert!(l1d > 0.0, "L1D miss rate must cover every core's L1D: {line}");
        }
    }
    assert_eq!(rows, 4);
}

/// A prefetcher's kind in a list of overrides applies before its other
/// keys, wherever it is: `-s ...degree=8 --param ...kind=next_line` runs a
/// next-line prefetcher of degree 8, as a direct run with both keys does.
#[test]
fn sweep_applies_a_prefetcher_kind_before_its_parameters() {
    let prog = repo("examples/bin/riscv/mem-stream");
    let cycles = |out: &Output| -> u64 {
        let text = String::from_utf8_lossy(&out.stderr);
        let line = text.lines().find(|l| l.starts_with("cycles ")).unwrap_or_else(|| panic!("{text}"));
        line.split(':').nth(1).unwrap().trim().parse().unwrap()
    };
    let direct = |sets: &[&str]| {
        let mut a = vec!["run", &prog, "--max-insts", "30000"];
        for s in sets {
            a.extend(["-s", s]);
        }
        let out = simpipe(&a);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        cycles(&out)
    };
    let (deg, kind) = ("mem.l1d.prefetcher.degree=8", "mem.l1d.prefetcher.kind=next_line");
    let want = direct(&[kind, deg]);
    assert_eq!(direct(&[deg, kind]), want, "the order of -s does not matter");
    assert_ne!(direct(&[kind]), want, "degree 8 must change the timing");
    let out = simpipe(&[
        "sweep",
        &prog,
        "--max-insts",
        "30000",
        "-s",
        deg,
        "--param",
        "mem.l1d.prefetcher.kind=next_line,stride",
        "-j",
        "1",
    ]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let row = text.lines().find(|l| l.starts_with("next_line,")).unwrap_or_else(|| panic!("{text}"));
    assert_eq!(row.split(',').nth(1).unwrap().parse::<u64>().unwrap(), want, "{text}");
    // `simpipe config` resolves both orders the same way; a key the new kind
    // does not have is an error that names the kind's parameters.
    for sets in [[deg, kind], [kind, deg]] {
        let out = simpipe(&["config", "-s", sets[0], "-s", sets[1]]);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(v["mem"]["l1d"]["prefetcher"], serde_json::json!({"kind": "next_line", "degree": 8}), "{sets:?}");
    }
    let out = simpipe(&["config", "-s", "mem.l1d.prefetcher.table=128", "-s", kind]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(err.contains("the `next_line` prefetcher has no parameter `table` (its parameters: degree)"), "{err}");
}

/// Bad `--param` axes fail before anything runs, with exit code 2.
#[test]
fn sweep_rejects_bad_parameters_up_front() {
    let prog = repo("examples/riscv/dep_chain.s");
    for (param, why) in [
        ("nope=1", "--param nope=1: unknown config key `nope`"),
        ("ooo.rob_size=", "--param `ooo.rob_size=`: empty value"),
        ("ooo.rob_size=32,,64", "empty value"),
        ("=1,2", "no parameter name before `=`"),
        ("ooo.rob_size=32,abc", "--param ooo.rob_size=abc: "),
        ("ooo.rob_size", "--param expects KEY=V1,V2"),
    ] {
        let out = simpipe(&["sweep", &prog, "--param", param]);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{param}: {err}");
        assert!(err.contains(why) && !err.contains("simulating"), "{param}: {err}");
        assert!(out.stdout.is_empty(), "{param}: no rows");
    }
    let out = simpipe(&["sweep", &prog, "--param", "ooo.rob_size=32", "--param", "ooo.rob_size=64"]);
    assert!(String::from_utf8_lossy(&out.stderr).contains("--param ooo.rob_size is given twice"));
    assert_eq!(out.status.code(), Some(2));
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

/// A write to standard output that fails for another reason than a closed
/// pipe (here a file size limit: `EFBIG`; on Linux also `/dev/full`:
/// `ENOSPC`) leaves the output incomplete: exit status 2 with a message,
/// not a silent success. Uses `sh` for `ulimit`, so Unix hosts only.
#[cfg(unix)]
#[test]
fn a_failed_write_to_standard_output_is_an_error() {
    let dir = scratch("efbig");
    let prog = write(&dir, "many.s", &many_lines(3000));
    let out_file = dir.join("out.json");
    let bin = env!("CARGO_BIN_EXE_simpipe");
    let mut cases = vec![format!(
        "ulimit -f 4; trap '' XFSZ; exec '{bin}' run '{prog}' -p ooo-small -q --json - > '{}'",
        out_file.display()
    )];
    if Path::new("/dev/full").exists() {
        cases.push(format!("exec '{bin}' run '{prog}' -p ooo-small -q --json - > /dev/full"));
    }
    for sh in cases {
        let out = Command::new("sh").arg("-c").arg(&sh).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{sh}: {err}");
        assert!(err.contains("simpipe: error writing standard output"), "{sh}: {err}");
        assert_eq!(err.matches("error writing").count(), 1, "reported once: {err}");
        assert!(!err.contains("panicked"), "{err}");
    }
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
    let run = |extra: &[&str], code: i32| {
        let mut args = vec!["sweep", prog.as_str(), "-p", "ooo-small", "--param", pf, "-j", "2"];
        args.extend_from_slice(extra);
        let out = simpipe(&args);
        assert_eq!(out.status.code(), Some(code), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    let csv = run(&["--", "one"], 0);
    let rows: Vec<&str> = csv.lines().skip(1).collect();
    assert_eq!(rows.len(), 2, "{csv}");
    assert!(rows[0].starts_with(r#""{""kind"":""none""}","#), "{csv}");
    assert!(rows.iter().all(|r| r.ends_with(',')), "no errors: {csv}");
    // Failed runs keep their rows, and fail the command.
    let csv = run(&[], 2);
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
    // ... and not offered in its help (the other subcommands keep it).
    let help = simpipe(&["checkpoint", "--help"]);
    assert!(!String::from_utf8_lossy(&help.stdout).contains("--out-dir"));
    let help = simpipe(&["run", "--help"]);
    assert!(String::from_utf8_lossy(&help.stdout).contains("--out-dir"));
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

/// Multithreaded runs: the report's multicore section lists the busiest
/// cores and threads above eight of them; `--cores-report` lists every one
/// and adds the state of each core and thread (with `-q`, after the summary
/// line alone).
#[test]
fn cores_report_expands_the_multicore_section() {
    let run = |extra: &[&str]| {
        let mut args = vec!["run", "par-matmul", "-p", "ooo-small", "-s", "cores=10", "--multithreaded"];
        args.extend_from_slice(extra);
        args.extend_from_slice(&["--", "10", "20"]);
        let out = simpipe(&args);
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        (String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let (stdout, report) = run(&[]);
    assert!(stdout.starts_with("matmul threads 10 n 20 checksum ") && stdout.ends_with(" ok\n"), "{stdout}");
    assert!(
        report.contains("--- multicore: 10 cores x 1 hardware thread, 11 software threads (10 created)"),
        "{report}"
    );
    assert!(report.contains("region of interest: ") && report.contains("8 of 10 cores shown"), "{report}");
    assert!(!report.contains("--- core 9 [") && !report.contains("Cores at cycle"), "{report}");
    let (_, full) = run(&["--cores-report"]);
    assert!(!full.contains("shown") && full.contains("--- core 9 [") && full.contains("Cores at cycle"), "{full}");
    let rows = |s: &str| {
        s.lines()
            .filter(|l| l.trim_start().starts_with(|c: char| c.is_ascii_digit()) && !l.contains("busy cores"))
            .count()
    };
    let (_, quiet) = run(&["-q", "--cores-report"]);
    assert!(quiet.starts_with("--- multicore:") && !quiet.contains("simpipe report"), "{quiet}");
    let (section, table) = quiet.split_once("\nCores at cycle ").expect("the state table follows the section");
    let table = table.split_once('\n').map_or("", |t| t.1);
    assert_eq!(rows(section), 10 + 11, "{quiet}");
    assert_eq!(rows(table), 10, "one row per core:\n{quiet}");
    assert_eq!(table.lines().filter(|l| l.trim_start().starts_with("tid ")).count(), 11, "{quiet}");
    // The earlier name of the option is the same option.
    let (_, old) = run(&["-q", "--threads-report"]);
    assert_eq!(rows(&old), rows(&quiet), "{old}");
    // A run without threads has no section: the state table alone.
    let out = simpipe(&["run", &repo("examples/riscv/hello.s"), "-q", "--cores-report"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && err.contains("Cores at cycle") && !err.contains("--- multicore"), "{err}");
}

#[test]
fn cores_report_lists_every_core_and_thread() {
    let prog = repo("examples/bin/riscv/mt-counter");
    let out = simpipe(&[
        "run",
        &prog,
        "-p",
        "ooo-small",
        "-s",
        "cores=2",
        "--multithreaded",
        "--cores-report",
        "-q",
        "--",
        "2",
        "50",
    ]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    let (_, table) = err.split_once("\nCores at cycle ").unwrap_or_else(|| panic!("{err}"));
    let table = table.split_once('\n').map_or("", |t| t.1);
    let rows = table.lines().filter(|l| l.trim_start().starts_with(|c: char| c.is_ascii_digit())).count();
    assert_eq!(rows, 2, "one row per core:\n{err}");
    assert_eq!(table.lines().filter(|l| l.trim_start().starts_with("tid ")).count(), 3, "{err}");
    assert!(table.contains("mJ"), "energy per core:\n{err}");
}

/// `simpipe presets` names GPU counts in the singular when there is one,
/// and the scheduling policy as the configuration spells it.
#[test]
fn presets_use_singulars_and_policy_keys() {
    let out = simpipe(&["presets"]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    let tiny = text.lines().find(|l| l.trim_start().starts_with("edu-tiny")).expect("edu-tiny listed");
    assert!(tiny.contains(" 1 CU,") && tiny.contains("1 scheduler/CU"), "{tiny}");
    assert!(tiny.contains("(lrr scheduling)"), "{tiny}");
    assert!(!text.contains("1 CUs") && !text.contains("(Lrr)") && !text.contains("(Gto)"), "{text}");
    let small = text.lines().find(|l| l.trim_start().starts_with("edu-small")).expect("edu-small listed");
    assert!(small.contains("4 CUs") && small.contains("(gto scheduling)"), "{small}");
}

/// `sim.max_samples` bounds the time series of a long run (and is set like
/// any key).
#[test]
fn the_sample_cap_bounds_long_runs() {
    let dir = scratch("cap");
    let prog = write(
        &dir,
        "loop.s",
        ".text\n_start:\n  li t0, 20000\n1:\n  addi t0, t0, -1\n  bnez t0, 1b\n  li a7, 93\n  li a0, 0\n  ecall\n",
    );
    let json = dir.join("st.json");
    let out = simpipe(&[
        "run",
        &prog,
        "-q",
        "-s",
        "sim.sample_interval=1",
        "-s",
        "sim.max_samples=100",
        "--json",
        &json.to_string_lossy(),
    ]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let st: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    let n = st["samples"].as_array().unwrap().len();
    assert!((50..=100).contains(&n), "{n} samples");
    let bad = simpipe(&["run", &prog, "-q", "-s", "sim.max_samples=1"]);
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("sim.max_samples"));
}

/// `--buffer` and `--scalar` bind to a kernel's parameters by kind when the
/// kernel declares them (`.params`, as every translated OpenCL kernel
/// does), whatever their order; a count that does not match is an error
/// that lists the parameters.
#[test]
fn gpu_buffers_and_scalars_bind_by_parameter_kind() {
    let d = scratch("gpu-params");
    let k = write(
        &d,
        "scalar_first.simt",
        ".kernel scalar_first\n.params scalar, buffer\nld.arg r0, [0]\nld.arg r1, [1]\nst.global.u32 [r1], r0\n",
    );
    let out = simpipe(&["gpu", &k, "--grid", "1", "--block", "1", "--buffer", "u32:1:zero", "--scalar", "42"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(text.contains("buffer 0 (u32[1]): [42]"), "{text}");
    let out = simpipe(&["gpu", &k, "--grid", "1", "--block", "1", "--buffer", "u32:1:zero"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(err.contains("takes 1 buffer and 1 scalar (parameters: scalar, buffer)"), "{err}");
}

/// A corrupt ELF whose segment claims 270 TB of memory (found by fuzzing)
/// is a load error, not an abort on the allocation.
#[test]
fn corrupt_elfs_are_load_errors() {
    let out = simpipe(&["run", &repo("src_rs/simpipe-cli/tests/data/corrupt-elf-huge-segment.bin"), "-q"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(err.contains("more than the guest memory limit"), "{err}");
}

/// A GPU buffer larger than the device, one just over its 3.5 GiB, and
/// buffers that fit alone but not together are refused before any host
/// memory is filled.
#[test]
fn gpu_buffers_beyond_the_device_fail_fast() {
    let t0 = std::time::Instant::now();
    let k = repo("examples/gpu/vector_add.simt");
    let just_over = ((3584u64 << 20) / 4 - 63).to_string();
    for count in ["1000000000000", just_over.as_str()] {
        let buf = format!("f32:{count}:zero");
        let out = simpipe(&["gpu", &k, "--grid", "1", "--block", "1", "--buffer", &buf]);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{err}");
        assert!(err.contains("do not fit in the device's 3584 MiB of global memory"), "{err}");
    }
    let half = format!("u32:{}:zero", (2048u64 << 20) / 4);
    let out = simpipe(&[
        "gpu",
        &k,
        "--grid",
        "1",
        "--block",
        "1",
        "--buffer",
        "u32:1:zero",
        "--buffer",
        &half,
        "--buffer",
        &half,
    ]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("do not fit with the buffers before it"), "{err}");
    assert!(t0.elapsed().as_secs() < 20, "took {:?}", t0.elapsed());
}

/// A device never ends: refused before reading, with a clear error.
#[cfg(unix)]
#[test]
fn devices_are_refused_as_programs() {
    for dev in ["/dev/zero", "/dev/null"] {
        let out = simpipe(&["run", dev, "--max-insts", "10", "-q"]);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{err}");
        assert!(err.contains("not a regular file"), "{dev}: {err}");
    }
}

/// `--mount` of a tree with a symbolic link back to a parent is an error,
/// not an endless walk.
#[cfg(unix)]
#[test]
fn mounts_with_symbolic_link_loops_are_refused() {
    let dir = scratch("mount-loop");
    let tree = dir.join("tree");
    std::fs::create_dir_all(tree.join("sub")).unwrap();
    std::fs::write(tree.join("sub/in.txt"), "x").unwrap();
    let _ = std::fs::remove_file(tree.join("sub/up"));
    std::os::unix::fs::symlink("..", tree.join("sub/up")).unwrap();
    let prog = repo("examples/riscv/hello.s");
    let mount = format!("/data={}", tree.display());
    let out = simpipe(&["run", &prog, "-q", "--mount", &mount]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(err.contains("a symbolic link loop"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Peak host memory of `simpipe args...` in bytes, from `/usr/bin/time`
/// (macOS `-l`, GNU `-v`); None where it cannot be measured.
#[cfg(unix)]
fn peak_rss(args: &[&str]) -> Option<u64> {
    let flag = if cfg!(target_os = "macos") { "-l" } else { "-v" };
    let out = Command::new("/usr/bin/time").arg(flag).arg(env!("CARGO_BIN_EXE_simpipe")).args(args).output().ok()?;
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let err = String::from_utf8_lossy(&out.stderr);
    let line = err.lines().find(|l| l.to_lowercase().contains("maximum resident set size"))?;
    let num: u64 = line.split_whitespace().find_map(|w| w.trim_end_matches(':').parse().ok())?;
    Some(if cfg!(target_os = "macos") { num } else { num * 1024 })
}

/// `--buffer` values go to the device a chunk at a time: a large buffer
/// costs its device memory, not also a host copy of its values.
#[cfg(unix)]
#[test]
fn gpu_buffers_do_not_hold_a_host_copy_of_their_values() {
    let k = repo("examples/gpu/vector_add.simt");
    let n: u64 = 4 << 20;
    let big = format!("f32:{n}:rand");
    let run = |b: &str| {
        peak_rss(&[
            "gpu",
            &k,
            "--grid",
            "1",
            "--block",
            "32",
            "--buffer",
            b,
            "--buffer",
            "f32:32:ones",
            "--buffer",
            "f32:32:zero",
            "--scalar",
            "32",
        ])
    };
    let (Some(small), Some(large)) = (run("f32:32:rand"), run(&big)) else {
        return eprintln!("skipped: no /usr/bin/time with a peak RSS report");
    };
    // The device holds the 16 MiB; a whole host copy would add 16 MiB more.
    let grew = large.saturating_sub(small);
    assert!(grew < 4 * n * 3 / 2, "peak RSS grew by {grew} bytes for a {} MiB buffer", (4 * n) >> 20);
}

/// Copy the tree at `from` into `to` (GPU examples only: kernels, plans).
fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let p = e.unwrap().path();
        let dest = to.join(p.file_name().unwrap());
        if p.is_dir() {
            copy_tree(&p, &dest);
        } else {
            std::fs::copy(&p, &dest).unwrap();
        }
    }
}

/// GPU kernels and launch plans resolve from the installed examples by
/// short name, as programs do (`simpipe run coremark`), from any folder:
/// `gpu/plans/tp-md.toml`, `examples/gpu/...`, `overlap.toml`, and the
/// kernels a plan names.
#[test]
fn gpu_kernels_and_plans_resolve_from_the_installed_examples() {
    // An installed copy elsewhere: only examples/bin (the marker) and
    // examples/gpu.
    let dir = scratch("gpu-resolve");
    let inst = dir.join("installed");
    std::fs::create_dir_all(inst.join("examples/bin")).unwrap();
    copy_tree(Path::new(&repo("examples/gpu")), &inst.join("examples/gpu"));
    let away = dir.join("elsewhere");
    std::fs::create_dir_all(&away).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_simpipe"))
            .args(args)
            .current_dir(&away)
            .env("SIMPIPE_EXAMPLES", &inst)
            .output()
            .expect("run simpipe")
    };
    for plan in ["gpu/plans/tp-md.toml", "examples/gpu/plans/overlap.toml", "serial.toml", "plans/tp-spmv.toml"] {
        let out = run(&["gpu", "--plan", plan, "--show", "2"]);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{plan}: {err}");
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(text.contains("plan:") && text.contains("cycles"), "{plan}: {text}");
    }
    for kernel in ["gpu/vector_add.simt", "examples/gpu/saxpy.simt", "vector_add.simt"] {
        let out = run(&[
            "gpu",
            kernel,
            "--grid",
            "4",
            "--block",
            "64",
            "--buffer",
            "f32:256:iota",
            "--buffer",
            "f32:256:ones",
            "--buffer",
            "f32:256:zero",
            "--scalar",
            "256",
        ]);
        if kernel.contains("saxpy") {
            // saxpy takes x, y, n, a: three buffers are one too many.
            assert!(!out.status.success());
            continue;
        }
        assert!(out.status.success(), "{kernel}: {}", String::from_utf8_lossy(&out.stderr));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A kernel whose inputs only its launch plan holds, launched without the
/// plan, fails with the parameters it takes and the plan to run.
#[test]
fn kernels_of_plans_hint_at_their_plan() {
    let out = simpipe(&["gpu", &repo("examples/gpu/thirdparty/parboil/spmv.simt")]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{err}");
    assert!(err.contains("takes 7 buffers and 1 scalar"), "{err}");
    assert!(err.contains("hint:") && err.contains("simpipe gpu --plan gpu/plans/tp-spmv.toml"), "{err}");
    // The plan itself runs.
    let out = simpipe(&["gpu", "--plan", "gpu/plans/tp-spmv.toml", "--show", "0"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

/// A warm-up or fast-forward that runs the program to its exit is a warning
/// on stderr and in the JSON's `meta.warnings`, not a silent result of zero
/// instructions.
#[test]
fn warm_up_past_the_program_exit_warns() {
    let dir = scratch("warmup-exit");
    let prog = repo("examples/riscv/hello.s");
    for (flag, phase) in [("--warmup", "warm-up"), ("--fast-forward", "fast-forward")] {
        let json = dir.join(format!("{phase}.json")).to_string_lossy().into_owned();
        let out = simpipe(&["run", &prog, "-q", "-p", "ooo-small", flag, "1000000", "--json", &json]);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{err}");
        assert!(err.contains(&format!("warning: the program exited during the {phase}")), "{err}");
        assert!(err.contains(&format!("lower {flag}")), "{err}");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
        assert_eq!(v["insts"], 0);
        assert!(v["meta"]["warnings"][0].as_str().unwrap().contains(phase), "{v}");
    }
    // A warm-up shorter than the program warns of nothing.
    let out = simpipe(&["run", &prog, "-q", "-p", "ooo-small", "--warmup", "2"]);
    assert!(out.status.success());
    assert!(!String::from_utf8_lossy(&out.stderr).contains("warning"), "{}", String::from_utf8_lossy(&out.stderr));
}

/// `disasm` streams its listing and stops at the end of the code: a huge
/// `-n` lists the code once, in constant memory, instead of buffering
/// millions of lines past it.
#[test]
fn disasm_stops_at_the_end_of_the_code() {
    let dep = repo("examples/riscv/dep_chain.s");
    let out = simpipe(&["disasm", &dep, "-n", "100000000"]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    let err = String::from_utf8_lossy(&out.stderr);
    let lines = text.lines().filter(|l| l.trim_start().starts_with("0x")).count();
    assert!(err.contains(&format!("the code ends at 0x10064, after {lines} instructions")), "{err}");
    assert!(text.trim_end().ends_with("ecall"), "{text}");
    // Within the code nothing changes.
    let out = simpipe(&["disasm", &dep, "--addr", "indep", "-n", "4"]);
    assert_eq!(String::from_utf8_lossy(&out.stdout).lines().filter(|l| l.contains("addi")).count(), 4);
    assert!(out.stderr.is_empty(), "{}", String::from_utf8_lossy(&out.stderr));
    #[cfg(unix)]
    {
        let coremark = repo("examples/bin/riscv/coremark");
        if Path::new(&coremark).exists() {
            if let Some(rss) = peak_rss(&["disasm", &coremark, "-n", "100000000"]) {
                assert!(rss < 64 << 20, "peak RSS {rss} bytes for a listing of the whole code");
            }
        }
    }
}

/// Presets and architectures of the other kind, and configuration files of
/// the other kind, are named as such, with the command that takes them.
#[test]
fn names_and_files_of_the_other_kind_say_what_they_are() {
    let dep = repo("examples/riscv/dep_chain.s");
    let kernel = repo("examples/gpu/vector_add.simt");
    let dir = scratch("other-kind");
    let gpu_toml = String::from_utf8(simpipe(&["config", "--gpu", "-c", "tile-mma-gpu", "--toml"]).stdout).unwrap();
    let cpu_toml = String::from_utf8(simpipe(&["config", "inorder-scalar", "--toml"]).stdout).unwrap();
    let g = write(&dir, "g.toml", &gpu_toml);
    let c = write(&dir, "c.toml", &cpu_toml);
    let only_model = write(&dir, "its.toml", "exec_model = \"its\"\n");
    for (args, needle) in [
        (vec!["run", &dep, "-c", &g], "is a GPU configuration file: run kernels on it with `simpipe gpu KERNEL -c"),
        (
            vec!["gpu", &kernel, "-c", &c],
            "is a CPU configuration file: run programs on it with `simpipe run PROGRAM -c",
        ),
        (vec!["config", "edu-small"], "`edu-small` is a GPU preset (`simpipe gpu KERNEL -p edu-small`"),
        (vec!["run", &dep, "-p", "edge-dual"], "`edge-dual` is an architecture, selected with `-c edge-dual`"),
        (vec!["config", "--gpu", "ooo-medium"], "`ooo-medium` is a CPU preset"),
        (vec!["gpu", &kernel, "-p", "nope"], "GPU presets: edu-tiny, edu-small"),
        (vec!["run", &dep, "-p", "nope"], "CPU presets: inorder-scalar"),
    ] {
        let out = simpipe(&args);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(err.contains(needle), "{args:?}: {err}");
        assert!(err.len() < 600, "a short message: {err}");
    }
    // A GPU file that only changes values still runs kernels.
    let out = simpipe(&[
        "gpu",
        &kernel,
        "-c",
        &only_model,
        "--buffer",
        "f32:32:iota",
        "--buffer",
        "f32:32:ones",
        "--buffer",
        "f32:32:zero",
        "--scalar",
        "32",
    ]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Options a command would otherwise ignore are refused.
#[test]
fn conflicting_options_are_refused() {
    let plan = repo("examples/gpu/plans/tp-md.toml");
    let kernel = repo("examples/gpu/vector_add.simt");
    let dep = repo("examples/riscv/dep_chain.s");
    for args in [
        vec!["gpu", "--plan", &plan, "--grid", "4"],
        vec!["gpu", "--plan", &plan, "--block", "64"],
        vec!["gpu", "--plan", &plan, "--listing"],
        vec!["gpu", "--plan", &plan, "--kernel", "k"],
        vec!["gpu", "--plan", &plan, &kernel],
        vec!["config", "--energy-table", "--toml"],
        vec!["sweep", &dep, "-j", "0"],
        vec!["arch", "figure", "tile-mma-gpu", "-p", "ooo-small"],
    ] {
        let out = simpipe(&args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(!out.stderr.is_empty(), "{args:?}");
    }
}

/// Commands that simulate in simpipe's own process say that they do not run
/// Python components, and what does.
#[test]
fn commands_without_python_components_say_so() {
    let dep = repo("examples/riscv/dep_chain.s");
    let trace = repo("examples/legacy/traces/histtab_tid_0_ctr_0.csv");
    let dir = scratch("no-python");
    let d = dir.to_string_lossy().into_owned();
    for (cmd, args) in [
        ("sweep", vec!["sweep", &dep, "-c", "mac-soc-py"]),
        ("trace", vec!["trace", &trace, "-c", "mac-soc-py"]),
        ("simpoint", vec!["simpoint", &d, "-c", "mac-soc-py"]),
    ] {
        let out = simpipe(&args);
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(
            err.contains(&format!("`simpipe {cmd}` does not support architectures with Python components")),
            "{err}"
        );
        assert!(err.contains("simpipe run") && !err.contains("python enable"), "{err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_manual_page_has_no_empty_help_sections() {
    let man = String::from_utf8(simpipe(&["manpage"]).stdout).unwrap();
    assert!(!man.contains("COMMAND: help"), "help sections in the manual page");
    assert!(man.contains("COMMAND: legacy regression") && man.contains("COMMAND: disasm"));
}

#[test]
fn run_profile_zero_lists_every_pc() {
    let dep = repo("examples/riscv/dep_chain.s");
    let rows = |n: &str| {
        let out = simpipe(&["run", &dep, "-q", "--max-insts", "2000", "--profile", n]);
        assert!(out.status.success());
        String::from_utf8_lossy(&out.stderr).lines().filter(|l| l.trim_start().starts_with("0x")).count()
    };
    let all = rows("0");
    assert!(all > 3, "{all}");
    assert_eq!(rows("3"), 3);
    assert_eq!(rows("100000"), all);
}
