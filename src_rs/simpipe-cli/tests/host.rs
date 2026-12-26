//! The command line on every host system: files with Windows line endings,
//! paths with spaces and non-ASCII names, bundled programs named with
//! either separator, and guest files whose names the host cannot store.
//! These run on Linux, macOS and Windows alike.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn simpipe(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_simpipe")).args(args).output().expect("run simpipe")
}

fn ok(args: &[&str]) -> Output {
    let out = simpipe(args);
    assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    out
}

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel)
}

/// A fresh scratch directory for one test, with a space and non-ASCII
/// letters in its name like many home folders (`C:\Users\José Müller`).
fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("simpipe host {} {name} é ü 名", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// `text` with every line ending written as CR LF, as Git for Windows
/// checks text files out by default.
fn crlf(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\n', "\r\n")
}

#[test]
fn files_with_windows_line_endings_read_like_unix_ones() {
    let dir = scratch("crlf");
    let both = |name: &str, text: &str| {
        let (lf, cr) = (dir.join(format!("lf-{name}")), dir.join(format!("crlf-{name}")));
        std::fs::write(&lf, text.replace("\r\n", "\n")).unwrap();
        std::fs::write(&cr, crlf(text)).unwrap();
        assert!(std::fs::read(&cr).unwrap().windows(2).any(|w| w == b"\r\n"));
        (lf, cr)
    };

    // RISC-V assembly: the same output, exit code and instruction count.
    let asm = std::fs::read_to_string(repo("examples/riscv/hello.s")).unwrap();
    let (lf, cr) = both("hello.s", &asm);
    let (a, b) = (ok(&["exec", s(&lf)]), ok(&["exec", s(&cr)]));
    assert_eq!(a.stdout, b.stdout);
    assert_eq!(String::from_utf8_lossy(&a.stdout), "Hello from simpipe!\n");
    let insts = |o: &Output| String::from_utf8_lossy(&o.stderr).split(" instructions").next().unwrap().to_string();
    assert_eq!(insts(&a), insts(&b));

    // Configuration files, TOML and JSON.
    let (lf, cr) = both("c.toml", "# a comment\n[ooo]\nrob_size = 99 # trailing\n\n[mem.l1d]\nsize_kb = 16\n");
    for c in [&lf, &cr] {
        let v: serde_json::Value = serde_json::from_slice(&ok(&["config", "-c", s(c)]).stdout).unwrap();
        assert_eq!((v["ooo"]["rob_size"].as_u64(), v["mem"]["l1d"]["size_kb"].as_u64()), (Some(99), Some(16)));
    }
    // The format follows the extension in any case (`.TOML` from Windows tools).
    let upper = dir.join("MACHINE.TOML");
    std::fs::write(&upper, crlf("[ooo]\nrob_size = 88\n")).unwrap();
    let v: serde_json::Value = serde_json::from_slice(&ok(&["config", "-c", s(&upper)]).stdout).unwrap();
    assert_eq!(v["ooo"]["rob_size"], 88);
    let (_, cr) = both("c.json", "{\n  \"preset\": \"ooo-small\",\n  \"cores\": 2\n}\n");
    let v: serde_json::Value = serde_json::from_slice(&ok(&["config", "-c", s(&cr)]).stdout).unwrap();
    assert_eq!((v["name"].as_str(), v["cores"].as_u64()), (Some("ooo-small"), Some(2)));

    // A gem5 trace: the same cycles.
    let trace = std::fs::read_to_string(repo("examples/legacy/traces/histtab_tid_0_ctr_0.csv")).unwrap();
    let head: String = trace.lines().take(400).map(|l| format!("{l}\n")).collect();
    let (lf, cr) = both("t.csv", &head);
    let cycles = |p: &Path| {
        let out = ok(&["trace", s(p), "--json", "-"]);
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        (v["cycles"].as_u64().unwrap(), v["insts"].clone())
    };
    assert_eq!(cycles(&lf), cycles(&cr));

    // A GPU kernel.
    let kernel = std::fs::read_to_string(repo("examples/gpu/vector_add.simt")).unwrap();
    let (lf, cr) = both("k.simt", &kernel);
    let run = |p: &Path| {
        let out = ok(&[
            "gpu",
            s(p),
            "--grid",
            "4",
            "--block",
            "64",
            "--buffer",
            "f32:256:iota",
            "--buffer",
            "f32:256:iota",
            "--buffer",
            "f32:256:zero",
            "--scalar",
            "256",
            "--json",
            "-",
        ]);
        let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        v["cycles"].as_u64().unwrap()
    };
    assert_eq!(run(&lf), run(&cr));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn paths_with_spaces_and_non_ascii_names_work_everywhere() {
    let dir = scratch("paths");
    let prog = dir.join("my program.s");
    std::fs::copy(repo("examples/riscv/hello.s"), &prog).unwrap();
    let json = dir.join("résultats.json");
    let input = dir.join("entrée données.txt");
    std::fs::write(&input, "x").unwrap();
    let out_dir = dir.join("sortie dir");
    let file = format!("/in/x.txt={}", s(&input));
    let out =
        ok(&["run", s(&prog), "-q", "-p", "ooo-small", "--json", s(&json), "--file", &file, "--out-dir", s(&out_dir)]);
    assert!(String::from_utf8_lossy(&out.stdout).contains("cycles="));
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    assert_eq!(v["meta"]["programs"][0]["name"], "my program.s", "the file name without its folder");
    assert!(out_dir.is_dir());
    // A configuration in such a folder, and a mounted folder.
    let cfg = dir.join("配置.toml");
    std::fs::write(&cfg, "[ooo]\nrob_size = 77\n").unwrap();
    let v: serde_json::Value = serde_json::from_slice(&ok(&["config", "-c", s(&cfg)]).stdout).unwrap();
    assert_eq!(v["ooo"]["rob_size"], 77);
    let mount = format!("/data={}", s(&dir));
    ok(&["exec", s(&prog), "--mount", &mount]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// JSON results written to standard output are byte-for-byte the same as the
/// file, with Unix line endings on every system.
#[test]
fn results_on_standard_output_match_the_file() {
    let dir = scratch("stdout");
    let prog = repo("examples/riscv/dep_chain.s");
    let json = dir.join("r.json");
    let args = ["run", s(&prog), "-q", "-p", "inorder-scalar", "--max-insts", "500"];
    let to_file = ok(&[&args[..], &["--json", s(&json)]].concat());
    assert!(to_file.status.success());
    let file = std::fs::read(&json).unwrap();
    let piped = ok(&[&args[..], &["--json", "-"]].concat()).stdout;
    // Host timing (simulation speed) differs between two runs; the
    // simulated results do not.
    let sim = |b: &[u8]| {
        let v: serde_json::Value = serde_json::from_slice(b).unwrap();
        (v["cycles"].clone(), v["insts"].clone(), v["caches"].clone(), v["meta"]["programs"].clone())
    };
    assert_eq!(sim(&file), sim(&piped));
    assert!(!file.contains(&b'\r') && !piped.contains(&b'\r'), "no CR in the results");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bundled_programs_are_found_by_name_with_either_separator() {
    // From a folder with no examples of its own, the lookup starts at the
    // executable, which reaches the checkout from target/release.
    let dir = scratch("bundled");
    let run = |name: &str| {
        Command::new(env!("CARGO_BIN_EXE_simpipe"))
            .args(["exec", name])
            .current_dir(&dir)
            .env_remove("SIMPIPE_HOME")
            .env_remove("SIMPIPE_EXAMPLES")
            .output()
            .unwrap()
    };
    let a = run("dep_chain.s");
    assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));
    for name in ["riscv/dep_chain.s", r"riscv\dep_chain.s", r"examples\riscv\dep_chain.s"] {
        let b = run(name);
        assert!(b.status.success(), "{name}: {}", String::from_utf8_lossy(&b.stderr));
        assert_eq!(a.stdout, b.stdout, "{name}");
    }
    // SIMPIPE_HOME points at a copy anywhere, such as an unpacked zip.
    let home = dir.join("unpacked simpipe");
    std::fs::create_dir_all(home.join("examples/bin/riscv")).unwrap();
    std::fs::create_dir_all(home.join("examples/riscv")).unwrap();
    std::fs::write(
        home.join("examples/riscv/only_here.s"),
        crlf("    .text\n_start:\n    li a0, 7\n    li a7, 93\n    ecall\n"),
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_simpipe"))
        .args(["exec", "only_here.s"])
        .current_dir(&dir)
        .env("SIMPIPE_HOME", &home)
        .env_remove("SIMPIPE_EXAMPLES")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(7), "{}", String::from_utf8_lossy(&out.stderr));
    // SIMPIPE_EXAMPLES names the examples' folder, with SIMPIPE_HOME left
    // for user data (a folder without examples).
    let out = Command::new(env!("CARGO_BIN_EXE_simpipe"))
        .args(["exec", "only_here.s"])
        .current_dir(&dir)
        .env("SIMPIPE_EXAMPLES", &home)
        .env("SIMPIPE_HOME", dir.join("data"))
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(7), "{}", String::from_utf8_lossy(&out.stderr));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A guest program writes files named as only POSIX allows: on Windows they
/// get valid names and a note says so; elsewhere they keep their names.
#[test]
fn out_dir_stores_guest_files_the_host_cannot_name() {
    let dir = scratch("names");
    // Create and write each file in turn (openat, write, close).
    let names = ["/out/CON", "/out/a:b", "/out/what?.txt", "/out/Same.txt", "/out/same.txt"];
    // mkdirat(AT_FDCWD, "/out", 0755) first.
    let mut asm =
        String::from("    .text\n_start:\n    li a0, -100\n    la a1, d\n    li a2, 0x1ed\n    li a7, 34\n    ecall\n");
    for (i, _) in names.iter().enumerate() {
        asm += &format!(
            "    li a0, -100\n    la a1, p{i}\n    li a2, 0x241\n    li a3, 0x1a4\n    li a7, 56\n    ecall\n\
             \x20   mv s0, a0\n    la a1, p{i}\n    li a2, 4\n    li a7, 64\n    ecall\n\
             \x20   mv a0, s0\n    li a7, 57\n    ecall\n"
        );
    }
    asm += "    li a0, 0\n    li a7, 93\n    ecall\n    .data\nd:\n    .string \"/out\"\n";
    for (i, n) in names.iter().enumerate() {
        asm += &format!("p{i}:\n    .string \"{n}\"\n");
    }
    let prog = dir.join("names.s");
    std::fs::write(&prog, asm).unwrap();
    let out_dir = dir.join("out dir");
    let out = ok(&["exec", s(&prog), "--out-dir", s(&out_dir)]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("5 guest files written to"), "{err}");
    let read = |p: &str| std::fs::read_to_string(out_dir.join(p)).unwrap();
    if cfg!(windows) {
        assert_eq!(read("out/CON_"), "/out");
        assert_eq!(read("out/a%3Ab"), "/out");
        assert_eq!(read("out/what%3F.txt"), "/out");
        assert!(err.contains("note: guest file /out/CON written as"), "{err}");
        assert!(err.contains("note: guest file /out/a:b written as"), "{err}");
    } else {
        assert_eq!(read("out/CON"), "/out");
        assert_eq!(read("out/a:b"), "/out");
        assert_eq!(read("out/what?.txt"), "/out");
    }
    // Same.txt and same.txt: both kept, where case matters or not.
    let files: Vec<String> = std::fs::read_dir(out_dir.join("out"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.to_lowercase().starts_with("same"))
        .collect();
    assert_eq!(files.len(), 2, "{files:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn powershell_completions_are_offered() {
    let out = ok(&["completions", "powershell"]);
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("Register-ArgumentCompleter"), "{text}");
    assert!(text.contains("'run'"));
    let help = String::from_utf8_lossy(&ok(&["completions", "--help"]).stdout).into_owned();
    assert!(help.contains("Invoke-Expression"), "{help}");
}
