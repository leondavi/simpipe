//! `simpipe opencl status|enable|disable` and the error for an OpenCL C
//! kernel without a compiler, in a temporary SIMPIPE_HOME with no compiler
//! reachable (an empty PATH, no SIMPIPE_CLANG). No network.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("simpipe-cli-ocl-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// simpipe with no compiler in reach: an empty PATH and no SIMPIPE_CLANG.
fn simpipe(home: &Path, args: &[&str]) -> Output {
    let empty = home.join("empty-path");
    std::fs::create_dir_all(&empty).unwrap();
    Command::new(env!("CARGO_BIN_EXE_simpipe"))
        .args(args)
        .env("SIMPIPE_HOME", home)
        .env("PATH", &empty)
        .env_remove("SIMPIPE_CLANG")
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap()
}

fn text(o: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
}

fn kernel() -> String {
    format!("{}/../../examples/gpu/opencl/vector_add.cl", env!("CARGO_MANIFEST_DIR"))
}

/// The two ways out, as every surface states them.
fn offers_both_ways(t: &str) {
    assert!(t.contains("no compiler for OpenCL C to SPIR-V was found"), "{t}");
    assert!(t.contains("simpipe opencl enable"), "{t}");
    assert!(t.contains("pip install ziglang==0.17.1") || t.contains("pip.exe install ziglang==0.17.1"), "{t}");
    assert!(t.contains("--use") && t.contains("SIMPIPE_CLANG"), "{t}");
}

#[test]
fn a_kernel_without_a_compiler_explains_both_ways() {
    let home = tmp("missing");
    let o = simpipe(&home, &["opencl", &kernel()]);
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    offers_both_ways(&text(&o));
    let o = simpipe(&home, &["gpu", &kernel()]);
    assert!(!o.status.success());
    offers_both_ways(&text(&o));
    // SPIR-V needs no compiler.
    let spv = kernel().replace("vector_add.cl", "vector_add.spv");
    let o = simpipe(&home, &["opencl", &spv]);
    assert!(o.status.success(), "{}", text(&o));
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn status_enable_and_disable() {
    let home = tmp("status");
    let o = simpipe(&home, &["opencl", "status"]);
    assert!(o.status.success(), "{}", text(&o));
    let t = text(&o);
    assert!(t.contains("OpenCL support: off") && t.contains("Compiler:       none"), "{t}");
    offers_both_ways(&t);
    let o = simpipe(&home, &["opencl", "status", "--json"]);
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["enabled"], false);
    assert!(v["compiler"].is_null() && v["error"].is_string());
    assert_eq!(v["root"], home.join("opencl").to_string_lossy().as_ref());
    // Installing asks first (no terminal here: --yes is needed), unless no
    // Python is found at all; nothing is installed either way.
    let o = simpipe(&home, &["opencl", "enable"]);
    assert_ne!(o.status.code(), Some(0), "{}", text(&o));
    let t = text(&o);
    assert!(t.contains("--yes") || t.contains("no usable Python"), "{t}");
    assert!(!home.join("opencl").join("env-0.17.1").exists());
    // A compiler that is not there is refused.
    let o = simpipe(&home, &["opencl", "enable", "--use", "/no/such/clang"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(text(&o).contains("no such file"), "{}", text(&o));
    let o = simpipe(&home, &["opencl", "disable"]);
    assert!(o.status.success(), "{}", text(&o));
    assert!(text(&o).contains("OpenCL support is off"));
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn the_output_is_checked_before_the_kernel_compiles() {
    let home = tmp("output");
    // A folder that does not exist: refused at once, before any compile
    // (so before the missing-compiler error).
    let bad = home.join("no-such-dir").join("k.simt");
    let o = simpipe(&home, &["opencl", &kernel(), "-o", bad.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(2), "{}", text(&o));
    let t = text(&o);
    assert!(t.contains("--output") && t.contains("does not exist"), "{t}");
    assert!(!t.contains("no compiler"), "{t}");
    // SPIR-V needs no compiler: written where asked.
    let good = home.join("k.simt");
    let spv = kernel().replace("vector_add.cl", "vector_add.spv");
    let o = simpipe(&home, &["opencl", &spv, "-o", good.to_str().unwrap()]);
    assert!(o.status.success(), "{}", text(&o));
    assert!(std::fs::read_to_string(&good).unwrap().contains("vector_add"));
    let _ = std::fs::remove_dir_all(&home);
}
