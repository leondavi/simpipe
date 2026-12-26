//! Python mode against local wheels in a temporary home (no network):
//! enable, the no-op re-enable, failure and cancel cleanup, the
//! release-assets URL override, PyTorch failure, version mismatch and
//! disable/remove. Skipped when the host has no usable Python.
//!
//! One test function: it sets `SIMPIPE_RELEASES_URL` for part of the run.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use simpipe_core::pymode::{self, EnableOpts, Paths, Step};

/// Build two pure-Python wheels: `simpipe` (this version, with a
/// `components` extra needing numpy) and a stand-in `numpy`.
fn make_wheels(py: &Path, dir: &Path) {
    let script = r#"
import sys, zipfile, hashlib, base64, os
def wheel(dir, name, ver, files, requires=()):
    tag = f"{name}-{ver}"
    path = os.path.join(dir, f"{tag}-py3-none-any.whl")
    meta = [f"Metadata-Version: 2.1", f"Name: {name}", f"Version: {ver}"]
    if requires:
        meta.append("Provides-Extra: components")
        meta += [f'Requires-Dist: {r}; extra == "components"' for r in requires]
    files = dict(files)
    files[f"{tag}.dist-info/METADATA"] = "\n".join(meta) + "\n"
    files[f"{tag}.dist-info/WHEEL"] = "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    rec = []
    for p, text in files.items():
        d = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=").decode()
        rec.append(f"{p},sha256={d},{len(text.encode())}")
    rec.append(f"{tag}.dist-info/RECORD,,")
    files[f"{tag}.dist-info/RECORD"] = "\n".join(rec) + "\n"
    with zipfile.ZipFile(path, "w") as z:
        for p, text in files.items():
            z.writestr(p, text)
d, ver = sys.argv[1], sys.argv[2]
wheel(d, "simpipe", ver, {"simpipe/__init__.py": f"__version__ = {ver!r}\n"}, ["numpy"])
wheel(d, "numpy", "99.0", {"numpy/__init__.py": "__version__ = '99.0'\n"})
"#;
    std::fs::create_dir_all(dir).unwrap();
    let st = std::process::Command::new(py).args(["-I", "-c", script]).arg(dir).arg(pymode::VERSION).status().unwrap();
    assert!(st.success());
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("simpipe-pyenable-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn env_dirs(p: &Paths) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(&p.python_root)
        .map(|rd| rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect())
        .unwrap_or_default();
    v.retain(|n| n.starts_with("env-"));
    v.sort();
    v
}

#[test]
fn enable_status_disable_with_local_wheels() {
    let sys = match pymode::find_system_python(None) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("skipped: {e}");
            return;
        }
    };
    let root = tmp("root");
    let wheels = root.join("wheels");
    make_wheels(&sys.path, &wheels);
    let p = Paths::under(root.join("home"));
    let never = AtomicBool::new(false);
    let offline = |extra: &[&str]| EnableOpts {
        python: Some(sys.path.clone()),
        find_links: extra.iter().map(|s| s.to_string()).collect(),
        no_index: true,
        ..Default::default()
    };

    // A failing pip (no wheels where it looks): nothing left behind.
    let empty = root.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    let e = pymode::enable_in(&p, &offline(&[empty.to_str().unwrap()]), &mut |_| {}, &never).unwrap_err();
    assert!(e.contains("no simpipe") && e.contains("--wheel FILE"), "{e}");
    assert!(env_dirs(&p).is_empty());
    assert!(!p.state_file().exists());
    assert!(!p.python_root.join(".lock").exists());

    // Cancel while pip runs: nothing left behind.
    let cancel = AtomicBool::new(false);
    let e = pymode::enable_in(
        &p,
        &offline(&[wheels.to_str().unwrap()]),
        &mut |s| {
            if matches!(s, Step::Install { .. }) {
                cancel.store(true, Ordering::Relaxed);
            }
        },
        &cancel,
    )
    .unwrap_err();
    assert_eq!(e, pymode::CANCELLED);
    assert!(env_dirs(&p).is_empty());
    assert!(!p.state_file().exists());

    // Enable from the release-assets URL override, a file URL
    // (`file:///C:/dir` on Windows, `file:///dir` elsewhere).
    let path = wheels.display().to_string().replace('\\', "/");
    let url = format!("file://{}{}", if path.starts_with('/') { "" } else { "/" }, path);
    std::env::set_var("SIMPIPE_RELEASES_URL", &url);
    assert_eq!(pymode::release_assets_url(pymode::VERSION), url);
    let mut steps = Vec::new();
    let o = EnableOpts { python: Some(sys.path.clone()), no_index: true, ..Default::default() };
    let s = pymode::enable_in(&p, &o, &mut |s| steps.push(s), &never).unwrap();
    std::env::remove_var("SIMPIPE_RELEASES_URL");
    assert!(s.enabled && !s.torch);
    assert_eq!(s.simpipe_version, pymode::VERSION);
    assert!(s.env_bytes > 0);
    assert_eq!(pymode::state_in(&p), s);
    assert!(s.python().is_some());
    assert_eq!(env_dirs(&p), vec![format!("env-{}", pymode::VERSION)]);
    assert!(matches!(steps.first(), Some(Step::FindPython)));
    assert!(steps.contains(&Step::CreateVenv) && steps.contains(&Step::Verify));
    assert_eq!(steps.last(), Some(&Step::Done));

    // Enabling again is a quick switch; PyTorch can't install offline and
    // does not fail it.
    let mut steps = Vec::new();
    let mut o = offline(&[wheels.to_str().unwrap()]);
    o.find_links.clear();
    o.torch = true;
    let s2 = pymode::enable_in(&p, &o, &mut |s| steps.push(s), &never).unwrap();
    assert!(!steps.contains(&Step::CreateVenv));
    assert!(!s2.torch);
    assert!(steps.iter().any(|s| matches!(s, Step::InstallTorch { line } if line.starts_with("error: "))));

    // --upgrade rebuilds beside the live environment, then removes the old one.
    let mut o = offline(&[wheels.to_str().unwrap()]);
    o.upgrade = true;
    let s3 = pymode::enable_in(&p, &o, &mut |_| {}, &never).unwrap();
    assert_ne!(s3.env, s.env);
    assert_eq!(env_dirs(&p).len(), 1);

    // Another version in the environment: an upgrade is needed.
    let mut old = s3.clone();
    old.simpipe_version = "0.0.1".into();
    std::fs::write(p.state_file(), serde_json::to_string(&old).unwrap()).unwrap();
    assert_eq!(pymode::needs_upgrade_in(&p), Some(("0.0.1".into(), pymode::VERSION.into())));
    std::fs::write(p.state_file(), serde_json::to_string(&s3).unwrap()).unwrap();

    // Disable keeps the environment; --remove deletes it.
    pymode::disable_in(&p, false).unwrap();
    let off = pymode::state_in(&p);
    assert!(!off.enabled && off.python().is_some());
    pymode::disable_in(&p, true).unwrap();
    let gone = pymode::state_in(&p);
    assert!(!gone.enabled && gone.env.is_empty());
    assert!(env_dirs(&p).is_empty());
    let _ = std::fs::remove_dir_all(&root);
}
