//! Finding a system Python that can host the managed environment.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use super::util;

/// A usable system interpreter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SystemPython {
    /// The interpreter's own path (`sys.executable`).
    pub path: PathBuf,
    /// `3.12.1`.
    pub version: String,
}

/// A candidate interpreter: a program and the arguments that select Python
/// (`py -3` on Windows).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub program: PathBuf,
    pub args: Vec<String>,
}

impl Candidate {
    fn new(p: impl Into<PathBuf>) -> Candidate {
        Candidate { program: p.into(), args: Vec::new() }
    }

    fn label(&self) -> String {
        let mut s = self.program.display().to_string();
        for a in &self.args {
            s.push(' ');
            s.push_str(a);
        }
        s
    }
}

/// No usable Python: every candidate tried, why it failed, and what to do.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FindError {
    /// `(candidate, reason)`.
    pub candidates: Vec<(String, String)>,
    /// Per-OS hints, one per line.
    pub hints: Vec<String>,
}

impl fmt::Display for FindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "no usable Python 3.9 or newer (64-bit, with venv) was found")?;
        for (c, why) in &self.candidates {
            writeln!(f, "  {c}: {why}")?;
        }
        if self.candidates.is_empty() {
            writeln!(f, "  (no Python interpreter on this system)")?;
        }
        for h in &self.hints {
            writeln!(f, "{h}")?;
        }
        Ok(())
    }
}

/// The per-OS hints shown when no Python is found.
pub fn hints() -> Vec<String> {
    let mut h = Vec::new();
    if cfg!(target_os = "macos") {
        h.push("Install Python from https://www.python.org/downloads/ or with `brew install python`.".into());
    } else if cfg!(windows) {
        h.push(
            "Install Python from https://www.python.org/downloads/ or with `winget install Python.Python.3.12`.".into(),
        );
        h.push("Microsoft Store Python is not supported; install from python.org.".into());
    } else {
        h.push(
            "Install Python 3 with your package manager, for example `sudo apt install python3 python3-venv`.".into(),
        );
    }
    h.push("Or name an interpreter: `simpipe python enable --python PATH` (in the app: Choose interpreter).".into());
    h
}

/// The probe: version, pointer size, free-threading, venv and ensurepip.
const PROBE: &str = "import json, struct, sys, sysconfig\n\
r = {'version': '%d.%d.%d' % sys.version_info[:3], 'executable': sys.executable, \
'bits': struct.calcsize('P') * 8, 'ft': bool(sysconfig.get_config_var('Py_GIL_DISABLED'))}\n\
try:\n    import venv, ensurepip\n    ensurepip.version()\n    r['venv'] = True\nexcept Exception as e:\n    \
r['venv'] = False\n    r['venv_error'] = type(e).__name__ + ': ' + str(e)\n\
print(json.dumps(r))\n";

/// Whether a path is a Microsoft Store App Execution Alias (or Store
/// Python): those open the Store or redirect writes, so they are skipped.
pub(crate) fn is_store_path(p: &Path) -> bool {
    p.to_string_lossy().replace('/', "\\").to_ascii_lowercase().contains("\\windowsapps\\")
}

/// Judge a probe's JSON output: `Ok` with the interpreter, or the reason it
/// can't be used.
pub(crate) fn judge(json: &str) -> Result<SystemPython, String> {
    let v: serde_json::Value =
        serde_json::from_str(json.trim()).map_err(|_| format!("unexpected probe output `{}`", json.trim()))?;
    let version = v["version"].as_str().unwrap_or("").to_string();
    let mut parts = version.split('.').map(|x| x.parse::<u32>().unwrap_or(0));
    let (major, minor) = (parts.next().unwrap_or(0), parts.next().unwrap_or(0));
    if (major, minor) < (3, 9) {
        return Err(format!("Python {version} is too old (3.9 or newer is needed)"));
    }
    if v["bits"].as_u64() != Some(64) {
        return Err(format!("a {}-bit Python; a 64-bit Python is needed", v["bits"]));
    }
    if v["ft"].as_bool() == Some(true) {
        return Err(format!(
            "Python {version} is a free-threaded build, which the simpipe wheels do not support; use a standard build"
        ));
    }
    let exe = PathBuf::from(v["executable"].as_str().unwrap_or(""));
    if exe.as_os_str().is_empty() {
        return Err("the interpreter did not report its path".into());
    }
    if is_store_path(&exe) {
        return Err("Microsoft Store Python is not supported; install from python.org".into());
    }
    if v["venv"].as_bool() != Some(true) {
        let why = v["venv_error"].as_str().unwrap_or("");
        let hint = if cfg!(target_os = "linux") { " (install python3-venv)" } else { "" };
        return Err(format!("its venv/ensurepip modules are missing{hint}: {why}"));
    }
    Ok(SystemPython { path: exe, version })
}

/// Run the probe on one candidate (10 s at most).
fn probe(c: &Candidate) -> Result<SystemPython, String> {
    if is_store_path(&c.program) {
        return Err("a Microsoft Store alias; skipped".into());
    }
    let mut cmd = util::command(&c.program);
    cmd.args(&c.args).arg("-I").arg("-c").arg(PROBE);
    let mut out = String::new();
    let mut err = String::new();
    let never = AtomicBool::new(false);
    let r = util::run_lines(&mut cmd, Duration::from_secs(10), &never, &mut |l| match l {
        util::Line::Out(s) => out.push_str(s),
        util::Line::Err(s) => {
            if err.len() < 400 {
                err.push_str(s);
                err.push(' ');
            }
        }
    })
    .map_err(|e| e.replace("cannot start", "cannot run"))?;
    match r {
        Ok(st) if st.success() => judge(&out),
        Ok(st) => Err(format!("the probe failed ({st}) {}", err.trim())),
        Err(_) => Err("it did not answer within 10 s".into()),
    }
}

/// `name` on `$PATH` (with `.exe` on Windows), skipping Store aliases.
fn on_path(name: &str) -> Vec<PathBuf> {
    let Some(path) = std::env::var_os("PATH") else { return Vec::new() };
    let file = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
    std::env::split_paths(&path).map(|d| d.join(&file)).filter(|p| p.is_file() && !is_store_path(p)).collect()
}

/// The per-OS candidates after the hint and `$SIMPIPE_PYTHON`, in order.
pub fn os_candidates() -> Vec<Candidate> {
    let mut v = Vec::new();
    if cfg!(target_os = "macos") {
        // An app started from Finder has PATH=/usr/bin:/bin:/usr/sbin:/sbin,
        // so the usual install locations are listed explicitly.
        for p in ["/opt/homebrew/bin/python3", "/usr/local/bin/python3"] {
            v.push(Candidate::new(p));
        }
        let fw = Path::new("/Library/Frameworks/Python.framework/Versions");
        let mut vers: Vec<(u32, PathBuf)> = std::fs::read_dir(fw)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let minor = name.strip_prefix("3.")?.trim_end_matches('t').parse::<u32>().ok()?;
                // `3.13t` is the free-threaded build: the probe rejects it,
                // but there is no need to list it.
                (!name.ends_with('t')).then(|| (minor, e.path().join("bin").join("python3")))
            })
            .collect();
        vers.sort_by_key(|v| std::cmp::Reverse(v.0));
        v.extend(vers.into_iter().map(|(_, p)| Candidate::new(p)));
        v.extend(on_path("python3").into_iter().map(Candidate::new));
        // Probing /usr/bin/python3 without the Command Line Tools opens
        // Apple's installation dialog.
        let clt = std::process::Command::new("/usr/bin/xcode-select")
            .arg("-p")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if clt {
            v.push(Candidate::new("/usr/bin/python3"));
        }
    } else if cfg!(windows) {
        for py in on_path("py") {
            v.push(Candidate { program: py, args: vec!["-3".into()] });
        }
        v.extend(on_path("python").into_iter().map(Candidate::new));
        v.extend(on_path("python3").into_iter().map(Candidate::new));
    } else {
        v.extend(on_path("python3").into_iter().map(Candidate::new));
        v.push(Candidate::new("/usr/bin/python3"));
    }
    // Each interpreter once.
    let mut seen = Vec::new();
    v.retain(|c| {
        let key = (std::fs::canonicalize(&c.program).unwrap_or_else(|_| c.program.clone()), c.args.clone());
        if seen.contains(&key) {
            false
        } else {
            seen.push(key);
            true
        }
    });
    v
}

/// Find a system Python for the managed environment.
///
/// An explicit interpreter (`hint`: `--python` or the app's setting, else
/// `$SIMPIPE_PYTHON`) is the only candidate when given, so a wrong choice is
/// reported rather than silently replaced. Otherwise the per-OS list
/// ([`os_candidates`]) is probed in order and the first usable one wins.
pub fn find_system_python(hint: Option<&Path>) -> Result<SystemPython, FindError> {
    let explicit = hint
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("SIMPIPE_PYTHON").filter(|s| !s.is_empty()).map(PathBuf::from));
    match explicit {
        Some(p) => find_system_python_in(&[Candidate::new(p)]),
        None => find_system_python_in(&os_candidates()),
    }
}

/// Probe `candidates` in order; the first usable one wins.
pub fn find_system_python_in(candidates: &[Candidate]) -> Result<SystemPython, FindError> {
    let mut tried = Vec::new();
    for c in candidates {
        match probe(c) {
            Ok(sp) => return Ok(sp),
            Err(why) => tried.push((c.label(), why)),
        }
    }
    Err(FindError { candidates: tried, hints: hints() })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe_json(version: &str, bits: u32, ft: bool, venv: bool, exe: &str) -> String {
        serde_json::json!({"version": version, "bits": bits, "ft": ft, "venv": venv, "executable": exe,
                           "venv_error": "ModuleNotFoundError: No module named 'ensurepip'"})
        .to_string()
    }

    #[test]
    fn judge_filters_unusable_interpreters() {
        assert!(judge(&probe_json("3.12.1", 64, false, true, "/usr/bin/python3")).is_ok());
        assert!(judge(&probe_json("3.8.10", 64, false, true, "/p")).unwrap_err().contains("too old"));
        assert!(judge(&probe_json("3.13.0", 64, true, true, "/p")).unwrap_err().contains("free-threaded"));
        assert!(judge(&probe_json("3.12.0", 32, false, true, "/p")).unwrap_err().contains("64-bit"));
        assert!(judge(&probe_json("3.12.0", 64, false, false, "/p")).unwrap_err().contains("ensurepip"));
        let store = r"C:\Users\u\AppData\Local\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.3.12\python.exe";
        assert!(judge(&probe_json("3.12.0", 64, false, true, store)).unwrap_err().contains("Store"));
        assert!(judge("garbage").is_err());
    }

    #[test]
    fn store_aliases_are_recognized() {
        assert!(is_store_path(Path::new(r"C:\Users\u\AppData\Local\Microsoft\WindowsApps\python.exe")));
        assert!(is_store_path(Path::new("/c/Users/u/AppData/Local/Microsoft/WindowsApps/python3.exe")));
        assert!(!is_store_path(Path::new(r"C:\Python312\python.exe")));
    }

    #[cfg(unix)]
    fn fake_python(dir: &Path, name: &str, json: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let p = dir.join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, format!("#!/bin/sh\necho '{json}'\n")).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        p
    }

    #[cfg(unix)]
    #[test]
    fn candidates_are_probed_in_order_and_every_failure_is_reported() {
        let d = std::env::temp_dir().join(format!("simpipe-find-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let store = fake_python(&d, "WindowsApps/python3", &probe_json("3.12.0", 64, false, true, "/x"));
        let old = fake_python(&d, "old/python3", &probe_json("3.8.1", 64, false, true, "/old"));
        let ft = fake_python(&d, "ft/python3", &probe_json("3.13.0", 64, true, true, "/ft"));
        let good = fake_python(&d, "good/python3", &probe_json("3.11.4", 64, false, true, "/good/python3"));
        let cands: Vec<Candidate> = [&store, &old, &ft, &good].iter().map(|p| Candidate::new(p.as_path())).collect();
        let sp = find_system_python_in(&cands).unwrap();
        assert_eq!(sp, SystemPython { path: PathBuf::from("/good/python3"), version: "3.11.4".into() });
        let err = find_system_python_in(&cands[..3]).unwrap_err();
        assert_eq!(err.candidates.len(), 3);
        assert!(err.candidates[0].1.contains("Store"));
        assert!(err.candidates[1].1.contains("too old"));
        assert!(err.candidates[2].1.contains("free-threaded"));
        assert!(!err.hints.is_empty());
        let text = err.to_string();
        assert!(text.contains("no usable Python") && text.contains("--python"));
        // A missing program is reported, not fatal.
        let err = find_system_python_in(&[Candidate::new(d.join("nope"))]).unwrap_err();
        assert!(err.candidates[0].1.contains("cannot run"));
        let _ = std::fs::remove_dir_all(&d);
    }
}
