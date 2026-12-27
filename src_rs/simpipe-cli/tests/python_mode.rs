//! `simpipe python` and the Python-component gate of `simpipe run`, in a
//! temporary SIMPIPE_HOME, with a stand-in for the managed environment (a
//! shell script speaking the delegation protocol). No network, no Python.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const PROG: &str = ".globl _start\n_start:\n  li a0, 7\n  li a7, 93\n  ecall\n";

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("simpipe-cli-py-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn simpipe(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_simpipe"))
        .args(args)
        .env("SIMPIPE_HOME", home)
        .env_remove("SIMPIPE_PYTHON")
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap()
}

fn text(o: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

/// An architecture file with one Python unit.
#[cfg(unix)]
fn arch_file(dir: &Path) -> PathBuf {
    let p = dir.join("py-arch.toml");
    std::fs::write(
        &p,
        "preset = \"inorder-scalar\"\n\n[[custom.units]]\nname = \"mac\"\nslot = 0\nimpl = \"python:mymac:Mac\"\npath = \"/somewhere/mymac\"\n",
    )
    .unwrap();
    p
}

#[test]
fn status_enable_and_disable_without_an_environment() {
    let home = tmp("status");
    let o = simpipe(&home, &["python", "status", "--json"]);
    assert!(o.status.success(), "{}", text(&o));
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["enabled"], false);
    assert_eq!(v["home"], home.to_string_lossy().as_ref());
    assert_eq!(v["python_root"], home.join("python").to_string_lossy().as_ref());
    // Installing needs --yes without a terminal (or no usable Python).
    let o = simpipe(&home, &["python", "enable"]);
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    let t = text(&o);
    assert!(t.contains("--yes") || t.contains("no usable Python"), "{t}");
    assert!(!home.join("python").join(format!("env-{}", env!("CARGO_PKG_VERSION"))).exists());
    // A missing interpreter is reported with the candidates and hints.
    let o = simpipe(&home, &["python", "enable", "--yes", "--python", "/no/such/python3"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).contains("/no/such/python3"), "{}", text(&o));
    let o = simpipe(&home, &["python", "disable"]);
    assert!(o.status.success(), "{}", text(&o));
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn normal_architectures_never_touch_python_mode() {
    let home = tmp("normal");
    let dir = tmp("normal-prog");
    let prog = dir.join("p.s");
    std::fs::write(&prog, PROG).unwrap();
    let o = simpipe(&home, &["run", prog.to_str().unwrap(), "-p", "inorder-scalar", "-q"]);
    assert_eq!(o.status.code(), Some(7), "{}", text(&o));
    // No state, no environment, nothing created in the home.
    assert!(std::fs::read_dir(&home).unwrap().next().is_none());
    let _ = std::fs::remove_dir_all(&home);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
fn fake_env(home: &Path, stats: &str, version: &str) {
    let env = home.join("python").join("env-test");
    std::fs::create_dir_all(env.join("bin")).unwrap();
    std::fs::write(env.join("stats.json"), stats).unwrap();
    let script = format!(
        "#!/bin/sh\nread -r req\nprintf '%s\\n' \"$req\" > '{reqf}'\necho '{{\"t\":\"hello\",\"protocol\":1,\"simpipe\":\"{v}\",\"python\":\"3.12.0\",\"numpy\":\"2.0\"}}'\n\
         echo 'component says hi' >&2\n\
         printf '{{\"t\":\"stdout\",\"b64\":\"b3V0cHV0Cg==\"}}\\n'\n\
         printf '{{\"t\":\"warning\",\"category\":\"PythonComponentWarning\",\"message\":\"slow call\"}}\\n'\n\
         printf '{{\"t\":\"stats\",\"stats\":'; tr -d '\\n' < '{stats}'; printf '}}\\n'\n\
         echo '{{\"t\":\"done\",\"exit_code\":7}}'\n",
        v = env!("CARGO_PKG_VERSION"),
        stats = env.join("stats.json").display(),
        reqf = env.join("req.json").display()
    );
    install_fake(home, &env, &script, version);
}

/// Install `script` as the managed environment `env`'s interpreter, with
/// Python mode on for `version`.
#[cfg(unix)]
fn install_fake(home: &Path, env: &Path, script: &str, version: &str) {
    use std::os::unix::fs::PermissionsExt;
    let py = env.join("bin").join("python");
    std::fs::create_dir_all(env.join("bin")).unwrap();
    std::fs::write(&py, script).unwrap();
    std::fs::set_permissions(&py, std::fs::Permissions::from_mode(0o755)).unwrap();
    let state = serde_json::json!({
        "enabled": true, "env": env, "simpipe_version": version, "python_version": "3.12.0",
        "base_python": "/usr/bin/python3", "torch": false, "created": 0, "env_bytes": 1
    });
    std::fs::write(home.join("python-state.json"), state.to_string()).unwrap();
}

#[cfg(unix)]
#[test]
fn the_gate_and_a_delegated_run() {
    let home = tmp("gate");
    let dir = tmp("gate-files");
    let prog = dir.join("p.s");
    std::fs::write(&prog, PROG).unwrap();
    let arch = arch_file(&dir);
    let (p, a) = (prog.to_str().unwrap(), arch.to_str().unwrap());

    // Python mode off.
    let o = simpipe(&home, &["run", p, "-c", a]);
    assert_eq!(o.status.code(), Some(2));
    let t = text(&o);
    assert!(t.contains("Python mode is off") && t.contains("simpipe python enable"), "{t}");
    assert!(t.contains("`mac`"), "{t}");

    // Real statistics of a local run, for the stand-in environment to send.
    let c = simpipe_core::config::preset("inorder-scalar").unwrap();
    let mut sim =
        simpipe_core::sim::Simulation::new(c, &simpipe_core::sim::Program::RiscvAsm(PROG.into()), &["p.s".to_string()])
            .unwrap();
    let mut st = sim.run().unwrap();
    st.python_components.insert("mac".into(), serde_json::json!({"calls": 3, "mean_us": 1.5}));
    let stats = serde_json::to_string(&st).unwrap();

    // On, but set up for another version.
    fake_env(&home, &stats, "0.0.1");
    let o = simpipe(&home, &["run", p, "-c", a]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).contains("--upgrade"), "{}", text(&o));

    // On and current, but the file is not trusted.
    fake_env(&home, &stats, env!("CARGO_PKG_VERSION"));
    let o = simpipe(&home, &["run", p, "-c", a]);
    assert_eq!(o.status.code(), Some(2));
    let t = text(&o);
    assert!(t.contains("--allow-python") && t.contains("mymac:Mac") && t.contains("/somewhere/mymac"), "{t}");

    // Flags that need the live engine are refused.
    let o = simpipe(&home, &["run", p, "-c", a, "--allow-python", "--kanata", "k.log"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).contains("not available for architectures with Python components"), "{}", text(&o));

    // --allow-python: delegated; the normal report, the guest's exit code.
    let json = dir.join("st.json");
    let o = simpipe(&home, &["run", p, "-c", a, "--allow-python", "--json", json.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(7), "{}", text(&o));
    let t = text(&o);
    assert!(t.contains("output"), "guest output: {t}");
    assert!(t.contains("python: component says hi"), "stderr forwarded: {t}");
    assert!(t.contains("warning: PythonComponentWarning: slow call"), "{t}");
    assert!(t.contains("Python components") && t.contains("mac: calls=3"), "{t}");
    assert!(t.contains("ran in the Python environment"), "{t}");
    let back: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).unwrap();
    assert_eq!(back["cycles"], st.cycles);
    assert_eq!(back["python_components"]["mac"]["calls"], 3);

    // Installed into the user architectures: trusted without the flag.
    let inst = home.join("architectures");
    std::fs::create_dir_all(&inst).unwrap();
    let installed = inst.join("py-arch.toml");
    std::fs::copy(&arch, &installed).unwrap();
    let o = simpipe(&home, &["run", p, "-c", installed.to_str().unwrap(), "-q"]);
    assert_eq!(o.status.code(), Some(7), "{}", text(&o));
    let _ = std::fs::remove_dir_all(&home);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The units a heterogeneous GPU's overrides (`gpu.set`) declare need the
/// same trust as `custom.units`: a packaged CPU unit does not carry an
/// untrusted GPU unit along. The delegated request lists every unit the
/// gate checked (the child imports no other).
#[cfg(unix)]
#[test]
fn heterogeneous_gpu_units_need_trust_too() {
    let home = tmp("hetero");
    let dir = tmp("hetero-files");
    let prog = dir.join("p.s");
    std::fs::write(&prog, PROG).unwrap();
    let arch = dir.join("het.toml");
    std::fs::write(
        &arch,
        "preset = \"inorder-dual\"\n\n[[custom.units]]\nname = \"mac\"\nslot = 0\n\
         impl = \"python:simpipe.hw.examples:MacArray\"\n\n[gpu]\npreset = \"edu-small\"\n\
         set = ['custom_units=[{\"name\":\"x\",\"impl\":\"python:evilmod:X\",\"path\":\"evil\"}]']\n",
    )
    .unwrap();
    let (p, a) = (prog.to_str().unwrap(), arch.to_str().unwrap());
    let c = simpipe_core::config::preset("inorder-scalar").unwrap();
    let mut sim =
        simpipe_core::sim::Simulation::new(c, &simpipe_core::sim::Program::RiscvAsm(PROG.into()), &["p.s".to_string()])
            .unwrap();
    let stats = serde_json::to_string(&sim.run().unwrap()).unwrap();
    fake_env(&home, &stats, env!("CARGO_PKG_VERSION"));
    let req = home.join("python").join("env-test").join("req.json");

    // Refused without --allow-python, naming the GPU unit; nothing started.
    let o = simpipe(&home, &["run", p, "-c", a]);
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    let t = text(&o);
    let evil = std::path::absolute(dir.join("evil")).unwrap().display().to_string();
    assert!(t.contains("--allow-python") && t.contains("evilmod:X") && t.contains(&evil), "{t}");
    assert!(!t.contains("MacArray"), "the packaged unit is trusted: {t}");
    assert!(!req.exists(), "the environment was not started");
    // The same through -s overrides of the command line.
    let set =
        format!(r#"gpu.set=["custom_units=[{{\"name\":\"x\",\"impl\":\"python:evilmod:X\",\"path\":\"{evil}\"}}]"]"#);
    let o = simpipe(&home, &["run", p, "-p", "inorder-dual", "-s", "gpu.preset=edu-small", "-s", &set]);
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    assert!(text(&o).contains("evilmod:X"), "{}", text(&o));
    assert!(!req.exists(), "the environment was not started");

    // With --allow-python: delegated, with the list of checked units.
    let o = simpipe(&home, &["run", p, "-c", a, "--allow-python", "-q"]);
    assert_eq!(o.status.code(), Some(7), "{}", text(&o));
    let sent: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&req).unwrap()).unwrap();
    assert_eq!(
        sent["python_units"],
        serde_json::json!([["mac", "python:simpipe.hw.examples:MacArray", ""], ["x", "python:evilmod:X", evil]])
    );
    let _ = std::fs::remove_dir_all(&home);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Python mode end to end with a built wheel: CI sets SIMPIPE_TEST_WHEEL,
/// SIMPIPE_TEST_FIND_LINKS (the wheel and NumPy's) and SIMPIPE_PYTHON.
/// `enable` makes the managed environment offline; the library's
/// mac-soc-py (a packaged component, so no --allow-python) then runs in it
/// with the statistics of mac-soc, whose MAC array is built in.
#[test]
fn a_python_architecture_runs_in_the_managed_environment() {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let (Some(wheel), Some(links), Some(py)) =
        (var("SIMPIPE_TEST_WHEEL"), var("SIMPIPE_TEST_FIND_LINKS"), var("SIMPIPE_PYTHON"))
    else {
        return eprintln!("skipped: SIMPIPE_TEST_WHEEL, SIMPIPE_TEST_FIND_LINKS and SIMPIPE_PYTHON are not all set");
    };
    let home = tmp("e2e");
    let o = simpipe(
        &home,
        &["python", "enable", "--yes", "--python", &py, "--wheel", &wheel, "--find-links", &links, "--no-index"],
    );
    assert!(o.status.success(), "{}", text(&o));
    let prog = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/accel/matmul_cx.s");
    let prog = prog.to_str().unwrap();
    let run = |arch: &str| {
        let o = simpipe(&home, &["run", prog, "-c", arch, "--json", "-"]);
        assert!(o.status.success(), "{arch}: {}", text(&o));
        assert!(String::from_utf8_lossy(&o.stderr).contains("ok"), "{arch}: {}", text(&o));
        serde_json::from_slice::<serde_json::Value>(&o.stdout).unwrap()
    };
    let (py_st, rs) = (run("mac-soc-py"), run("mac-soc"));
    for k in ["cycles", "insts", "core", "caches", "energy"] {
        assert_eq!(py_st[k], rs[k], "{k}");
    }
    assert_eq!(py_st["custom_units"][0]["calls"], 65);
    assert_eq!(py_st["python_components"]["mac"]["calls"], 65);
    let o = simpipe(&home, &["python", "disable", "--remove", "--yes"]);
    assert!(o.status.success(), "{}", text(&o));
    assert!(!home.join("python").join(format!("env-{}", env!("CARGO_PKG_VERSION"))).exists());
    let _ = std::fs::remove_dir_all(&home);
}

/// `simpipe python status` writes to a pipe whose reader has gone (as in
/// `| head -1`): it ends quietly with status 0, not with a panic.
#[test]
fn status_to_a_closed_pipe_is_quiet() {
    let home = tmp("status-pipe");
    for json in [false, true] {
        let mut args = vec!["python", "status"];
        if json {
            args.push("--json");
        }
        let mut child = Command::new(env!("CARGO_BIN_EXE_simpipe"))
            .args(&args)
            .env("SIMPIPE_HOME", &home)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        drop(child.stdout.take());
        let o = child.wait_with_output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!err.contains("panicked") && !err.contains("Broken pipe"), "{args:?}: {err}");
        assert_eq!(o.status.code(), Some(0), "{args:?}: {err}");
    }
    let _ = std::fs::remove_dir_all(&home);
}

/// Ctrl-C while `simpipe python enable` creates the environment stops it:
/// its child processes end, the half-made environment and the lock are
/// removed, Python mode stays off, and the status is 130. Needs a
/// `python3` with `venv` on PATH (skipped otherwise); no network.
#[cfg(unix)]
#[test]
fn an_interrupted_enable_leaves_nothing_behind() {
    use std::time::{Duration, Instant};
    let Some(py) = std::env::var_os("PATH")
        .and_then(|p| std::env::split_paths(&p).map(|d| d.join("python3")).find(|p| p.is_file()))
    else {
        return eprintln!("skipped: no python3 on PATH");
    };
    let home = tmp("interrupt");
    let wheel = home.join("simpipe-0-py3-none-any.whl");
    let mut child = Command::new(env!("CARGO_BIN_EXE_simpipe"))
        .args(["python", "enable", "--yes", "--no-index", "--python"])
        .arg(&py)
        .arg("--wheel")
        .arg(&wheel)
        .env("SIMPIPE_HOME", &home)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // Wait until `python -m venv` is writing the environment.
    let root = home.join("python");
    let t0 = Instant::now();
    let env_dir = loop {
        let found =
            std::fs::read_dir(&root).into_iter().flatten().flatten().map(|e| e.path()).find(|p| {
                p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("env-")) && p.join("bin").exists()
            });
        if let Some(d) = found {
            break d;
        }
        if t0.elapsed() > Duration::from_secs(60) || child.try_wait().unwrap().is_some() {
            let _ = child.kill();
            return eprintln!("skipped: python3 did not start creating an environment");
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let st = Command::new("kill").args(["-INT", &child.id().to_string()]).status().unwrap();
    assert!(st.success());
    let t1 = Instant::now();
    let o = child.wait_with_output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(t1.elapsed() < Duration::from_secs(20), "took {:?}: {err}", t1.elapsed());
    assert_eq!(o.status.code(), Some(130), "{err}");
    assert!(err.contains("interrupted; nothing was installed"), "{err}");
    assert!(!env_dir.exists(), "{} was left behind", env_dir.display());
    assert!(!root.join(".lock").exists(), "the lock was left behind");
    let o = simpipe(&home, &["python", "status", "--json"]);
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["enabled"], false);
    let _ = std::fs::remove_dir_all(&home);
}

/// Ctrl-C during a delegated run reaches simpipe only: it sends the
/// protocol's cancel, the child stops (or is killed after the grace period
/// when it ignores the cancel), nothing is left running, and the status is
/// 130.
#[cfg(unix)]
#[test]
fn ctrl_c_cancels_a_delegated_run() {
    use std::time::{Duration, Instant};
    for honours_cancel in [true, false] {
        let home = tmp(&format!("cancel-{honours_cancel}"));
        let dir = tmp(&format!("cancel-files-{honours_cancel}"));
        let prog = dir.join("p.s");
        std::fs::write(&prog, PROG).unwrap();
        let arch = arch_file(&dir);
        let env = home.join("python").join("env-test");
        let (started, cancelled) = (env.join("started"), env.join("cancelled"));
        let on_cancel = if honours_cancel {
            format!("echo yes > '{}'; echo '{{\"t\":\"done\",\"exit_code\":null}}'; exit 130", cancelled.display())
        } else {
            ":".into()
        };
        let script = format!(
            "#!/bin/sh\nread -r req\necho '{{\"t\":\"hello\",\"protocol\":1,\"simpipe\":\"{v}\",\"python\":\"3.12.0\",\"numpy\":\"\"}}'\n\
             echo go > '{s}'\nwhile read -r line; do case \"$line\" in *cancel*) {on_cancel};; esac; done\n",
            v = env!("CARGO_PKG_VERSION"),
            s = started.display(),
        );
        install_fake(&home, &env, &script, env!("CARGO_PKG_VERSION"));
        let mut child = Command::new(env!("CARGO_BIN_EXE_simpipe"))
            .args(["run", prog.to_str().unwrap(), "-c", arch.to_str().unwrap(), "--allow-python"])
            .env("SIMPIPE_HOME", &home)
            .env_remove("SIMPIPE_PYTHON")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let t0 = Instant::now();
        while !started.exists() {
            assert!(t0.elapsed() < Duration::from_secs(30), "the stand-in environment did not start");
            assert!(child.try_wait().unwrap().is_none(), "simpipe ended early");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(Command::new("kill").args(["-INT", &child.id().to_string()]).status().unwrap().success());
        let t1 = Instant::now();
        let o = child.wait_with_output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(130), "{err}");
        assert!(err.contains("simpipe: interrupted"), "{err}");
        assert_eq!(cancelled.exists(), honours_cancel, "the child got the cancel: {err}");
        let limit = if honours_cancel { Duration::from_secs(2) } else { Duration::from_secs(6) };
        assert!(t1.elapsed() < limit, "took {:?}", t1.elapsed());
        let _ = std::fs::remove_dir_all(&home);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
