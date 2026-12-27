//! OpenCL support against a local stand-in `ziglang` wheel in a temporary
//! home (no network): enable, the quick re-enable, failure and cancel
//! cleanup, the compiler search using the environment, a chosen compiler,
//! and disable/remove. Skipped when the host has no usable Python.
//!
//! One test function: it sets `SIMPIPE_HOME` and clears `SIMPIPE_CLANG` for
//! its process.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use simpipe_core::gpu::opencl::{self, CompilerSource};
use simpipe_core::opencl_env::{self, EnableOpts, Paths, ZIGLANG_VERSION};
use simpipe_core::pymode::{self, Step};

/// A pure-Python `ziglang` wheel whose `python -m ziglang clang ... -o F`
/// writes a SPIR-V header to `F` (enough for the compiler checks).
fn make_wheel(py: &Path, dir: &Path) {
    let script = r#"
import sys, zipfile, hashlib, base64, os
d, ver = sys.argv[1], sys.argv[2]
tag = f"ziglang-{ver}"
main = (
    "import sys\n"
    "a = sys.argv[1:]\n"
    "if a[:1] != ['clang']:\n    sys.exit(2)\n"
    "if '--version' in a:\n    print('clang version 99 (stand-in)')\n    sys.exit(0)\n"
    "o = a[a.index('-o') + 1]\n"
    "open(o, 'wb').write(bytes([3, 2, 35, 7]))\n"
)
files = {"ziglang/__init__.py": "", "ziglang/__main__.py": main}
files[f"{tag}.dist-info/METADATA"] = f"Metadata-Version: 2.1\nName: ziglang\nVersion: {ver}\n"
files[f"{tag}.dist-info/WHEEL"] = "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
rec = []
for p, text in files.items():
    h = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=").decode()
    rec.append(f"{p},sha256={h},{len(text.encode())}")
rec.append(f"{tag}.dist-info/RECORD,,")
files[f"{tag}.dist-info/RECORD"] = "\n".join(rec) + "\n"
with zipfile.ZipFile(os.path.join(d, f"{tag}-py3-none-any.whl"), "w") as z:
    for p, text in files.items():
        z.writestr(p, text)
"#;
    std::fs::create_dir_all(dir).unwrap();
    let st = std::process::Command::new(py).args(["-I", "-c", script]).arg(dir).arg(ZIGLANG_VERSION).status().unwrap();
    assert!(st.success());
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("simpipe-oclenable-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn env_dirs(p: &Paths) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(&p.root)
        .map(|rd| rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect())
        .unwrap_or_default();
    v.retain(|n| n.starts_with("env-"));
    v.sort();
    v
}

#[test]
fn enable_use_and_disable_with_a_local_wheel() {
    let sys = match pymode::find_system_python(None) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("skipped: {e}");
            return;
        }
    };
    let root = tmp("root");
    let wheels = root.join("wheels");
    make_wheel(&sys.path, &wheels);
    let home = root.join("home");
    std::env::set_var("SIMPIPE_HOME", &home);
    std::env::remove_var("SIMPIPE_CLANG");
    let p = Paths::from_env();
    assert_eq!(p, Paths::under(&home));
    let never = AtomicBool::new(false);
    let offline = |dir: &Path| EnableOpts {
        python: Some(sys.path.clone()),
        find_links: vec![dir.to_string_lossy().into_owned()],
        no_index: true,
        ..Default::default()
    };

    // A failing pip (no wheel where it looks): nothing left behind.
    let empty = root.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let e = opencl_env::enable_in(&p, &offline(&empty), &mut |_| {}, &never).unwrap_err();
    assert!(e.contains("ziglang"), "{e}");
    assert!(env_dirs(&p).is_empty());
    assert!(!p.state_file().exists());
    assert!(!p.root.join(".lock").exists());

    // Cancel while pip runs: nothing left behind.
    let cancel = AtomicBool::new(false);
    let e = opencl_env::enable_in(
        &p,
        &offline(&wheels),
        &mut |s| {
            if matches!(s, Step::Install { .. }) {
                cancel.store(true, Ordering::Relaxed);
            }
        },
        &cancel,
    )
    .unwrap_err();
    assert_eq!(e, opencl_env::CANCELLED);
    assert!(env_dirs(&p).is_empty());
    assert!(!p.state_file().exists());

    // Enable: every step, then the state names the environment.
    let mut steps = Vec::new();
    let s = opencl_env::enable_in(&p, &offline(&wheels), &mut |s| steps.push(s), &never).unwrap();
    assert!(s.enabled && s.custom.is_empty());
    assert_eq!(s.ziglang_version, ZIGLANG_VERSION);
    assert!(s.env_bytes > 0 && s.python().is_some());
    assert_eq!(opencl_env::state_in(&p), s);
    assert_eq!(env_dirs(&p), vec![format!("env-{ZIGLANG_VERSION}")]);
    assert!(matches!(steps.first(), Some(Step::FindPython)));
    assert!(steps.contains(&Step::CreateVenv) && steps.contains(&Step::Verify));
    assert_eq!(steps.last(), Some(&Step::Done));

    // The compiler search uses it, and a kernel compiles through it.
    let c = opencl::locate().unwrap();
    assert_eq!(c.source, CompilerSource::Managed);
    assert_eq!(c.command, opencl_env::ziglang_command(&s.python().unwrap()));
    assert_eq!(opencl::compile_to_spirv("__kernel void k() {}").unwrap(), [3, 2, 35, 7]);
    let d = opencl_env::detect().unwrap();
    assert_eq!(d.version.as_deref(), Some(ZIGLANG_VERSION));
    assert!(d.bytes > 0 && d.location.is_some());

    // Enabling again is a quick switch.
    let mut steps = Vec::new();
    opencl_env::enable_in(&p, &offline(&wheels), &mut |s| steps.push(s), &never).unwrap();
    assert_eq!(steps, [Step::Done]);

    // Repair rebuilds beside the live environment, then removes the old one.
    let mut o = offline(&wheels);
    o.upgrade = true;
    let s2 = opencl_env::enable_in(&p, &o, &mut |_| {}, &never).unwrap();
    assert_ne!(s2.env, s.env);
    assert_eq!(env_dirs(&p).len(), 1);

    // A compiler the user has: the environment's Python, picked by hand.
    let s3 = opencl_env::use_existing_in(&p, &s2.python().unwrap()).unwrap();
    assert!(!s3.custom.is_empty());
    assert_eq!(opencl::locate().unwrap().source, CompilerSource::Chosen);

    // Off (kept): the search no longer uses it.
    opencl_env::disable_in(&p, false).unwrap();
    assert!(opencl_env::configured_compiler().is_none());
    assert!(opencl::locate().map_or(true, |c| c.source == CompilerSource::Found));
    // Remove: everything goes.
    opencl_env::disable_in(&p, true).unwrap();
    assert_eq!(opencl_env::state_in(&p), Default::default());
    assert!(env_dirs(&p).is_empty());
    std::env::remove_var("SIMPIPE_HOME");
    let _ = std::fs::remove_dir_all(&root);
}
