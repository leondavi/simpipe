//! Every program of the desktop app's catalog (`simpipe-ui/src/catalog.toml`)
//! through the command line, as its table describes it: `simpipe run` with
//! its arguments and machine overrides, `simpipe gpu` with its launch,
//! `simpipe gpu --plan` for plans and for the kernels that run from one, and
//! `simpipe trace` for traces. What the catalog shows must work as written.

use std::path::PathBuf;
use std::process::{Command, Output};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn simpipe(args: &[String]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_simpipe")).args(args).output().expect("run simpipe")
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

fn dims(v: &toml::Value) -> String {
    v.as_array().map(|a| a.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).unwrap_or_default()
}

/// The command lines of one catalog table (empty for a built-in demo).
fn commands(t: &toml::Table) -> Vec<Vec<String>> {
    let key = t["key"].as_str().unwrap();
    let ex = root().join("examples");
    let strs = |k: &str| -> Vec<String> {
        t.get(k)
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default()
    };
    let mut sets = vec![];
    for kv in strs("config") {
        sets.extend(s(&["-s", &kv]));
    }
    if let Some(name) = key.strip_prefix("bin/") {
        let mut out = vec![];
        for isa in ["riscv", "x86"] {
            let p = ex.join("bin").join(isa).join(name);
            if p.is_file() {
                let mut c = s(&["run", "-q", "--max-insts", "300000"]);
                c.extend(sets.clone());
                c.push(p.to_string_lossy().into_owned());
                if !strs("args").is_empty() {
                    c.push("--".into());
                    c.extend(strs("args"));
                }
                out.push(c);
            }
        }
        return out;
    }
    if key.starts_with("demo/") {
        return vec![];
    }
    let p = ex.join(key).to_string_lossy().into_owned();
    if key.starts_with("legacy/traces/") {
        return vec![s(&["trace", &p])];
    }
    if key.starts_with("gpu/plans/") {
        return vec![s(&["gpu", "--plan", &p, "--show", "0"])];
    }
    if let Some(plan) = t.get("plan").and_then(|v| v.as_str()) {
        return vec![s(&["gpu", "--plan", &ex.join(plan).to_string_lossy(), "--show", "0"])];
    }
    if key.starts_with("gpu/") {
        let mut c = s(&["gpu", &p, "--show", "0"]);
        if let Some(k) = t.get("kernel").and_then(|v| v.as_str()) {
            c.extend(s(&["--kernel", k]));
        }
        if let Some(l) = t.get("launch").and_then(|v| v.as_table()) {
            c.extend(s(&["--grid", &dims(&l["grid"]), "--block", &dims(&l["block"])]));
            for b in l.get("buffers").and_then(|v| v.as_array()).into_iter().flatten() {
                c.extend(s(&["--buffer", b.as_str().unwrap()]));
            }
            for sc in
                l.get("scalars").and_then(|v| v.as_str()).unwrap_or("").split([' ', ',']).filter(|x| !x.is_empty())
            {
                c.extend(s(&["--scalar", sc]));
            }
        }
        if std::fs::read_to_string(&p).is_ok_and(|t| t.contains("grid.sync")) {
            c.push("--cooperative".into());
        }
        return vec![c];
    }
    // Assembly examples.
    let mut c = s(&["run", "-q", "--max-insts", "300000"]);
    c.extend(sets);
    c.push(p);
    if !strs("args").is_empty() {
        c.push("--".into());
        c.extend(strs("args"));
    }
    vec![c]
}

#[test]
fn every_catalog_program_runs_from_the_command_line() {
    let text = std::fs::read_to_string(root().join("src_rs/simpipe-ui/src/catalog.toml")).unwrap();
    let doc: toml::Table = text.parse().unwrap();
    let clang = simpipe_core::gpu::opencl::compiler_available();
    let mut failed = vec![];
    let mut ran = 0;
    for t in doc["program"].as_array().unwrap().iter().filter_map(|v| v.as_table()) {
        let key = t["key"].as_str().unwrap();
        let needs_clang = key.ends_with(".cl")
            || t.get("plan").and_then(|p| p.as_str()).is_some_and(|p| p.contains("suite-"))
            || key.contains("plans/suite-");
        if needs_clang && !clang {
            continue;
        }
        for c in commands(t) {
            ran += 1;
            let out = simpipe(&c);
            let err = String::from_utf8_lossy(&out.stderr);
            // Benchmarks check their results and exit 0; an assembly example
            // may exit with its result (vadd.s: a checksum), but simpipe
            // itself must not fail.
            let simpipe_failed = err.contains("simpipe:") || err.contains("Usage:") || err.contains("panicked");
            if simpipe_failed || (!out.status.success() && key.starts_with("bin/")) {
                failed.push(format!(
                    "{key}: simpipe {}\n  {}",
                    c.join(" "),
                    String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("")
                ));
            }
        }
    }
    assert!(ran > 80, "{ran} commands");
    assert!(failed.is_empty(), "{} failed:\n{}", failed.len(), failed.join("\n"));
}
