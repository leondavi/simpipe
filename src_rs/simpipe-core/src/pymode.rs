//! Python mode: an on-demand, private Python environment for architectures
//! with Python components.
//!
//! Nothing here runs unless the user turns Python mode on (`simpipe python
//! enable`, the app's Settings, or an install-script flag). Then [`enable`]
//! finds a system Python, creates a versioned virtual environment under
//! [`python_root`], and installs the simpipe Python package of exactly this
//! version (with NumPy, optionally PyTorch) from the GitHub release assets.
//! The CLI and the app then run such architectures through
//! `python -m simpipe delegate` in that environment ([`delegate`]).
//!
//! Locations ([`home`], [`python_root`]):
//!
//! | OS | `home()` | `python_root()` |
//! |---|---|---|
//! | macOS | `~/Library/Application Support/simpipe` | `home()/python` |
//! | Linux | `${XDG_DATA_HOME:-~/.local/share}/simpipe` | `home()/python` |
//! | Windows | `%APPDATA%\simpipe` | `%LOCALAPPDATA%\simpipe-python` |
//!
//! `$SIMPIPE_HOME` overrides both (`python_root() = $SIMPIPE_HOME/python`).
//!
//! Everything is std only: no new dependencies.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use serde::{Deserialize, Serialize};

mod delegate;
mod find;
pub mod util;

pub use delegate::{
    delegate, delegate_with, BufferData, DelegateEvent, DelegateGpu, DelegateKernel, DelegateKind, DelegateMode,
    DelegateProgram, DelegateRequest, DelegateResult, GpuPlan, PlanBuffer, PlanParam, HELLO_TIMEOUT, PROTOCOL,
};
pub use find::{find_system_python, find_system_python_in, hints as find_hints, Candidate, FindError, SystemPython};
pub use util::set_no_console_window;

/// The simpipe version this binary was built as; the managed environment
/// must hold exactly this version of the Python package.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// About how much the base environment takes on disk (MB), for consent text.
pub const BASE_SIZE_MB: u32 = 60;
/// The extra a CPU PyTorch install takes (MB, a range), for consent text.
pub const TORCH_SIZE_MB: (u32, u32) = (250, 800);

// ---------------------------------------------------------------- locations

/// The two roots of Python mode: user data (`home`) and environments
/// (`python_root`). Every function has a `*_in(&Paths, ..)` twin so tests
/// can use temporary folders without touching the process environment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Paths {
    pub home: PathBuf,
    pub python_root: PathBuf,
}

impl Paths {
    /// The locations for this user, honouring `$SIMPIPE_HOME`.
    pub fn from_env() -> Paths {
        if let Some(h) = std::env::var_os("SIMPIPE_HOME").filter(|h| !h.is_empty()) {
            let home = PathBuf::from(h);
            return Paths { python_root: home.join("python"), home };
        }
        let home = os_home();
        #[cfg(windows)]
        let python_root = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.parent().map(Path::to_path_buf).unwrap_or_else(|| home.clone()))
            .join("simpipe-python");
        #[cfg(not(windows))]
        let python_root = home.join("python");
        Paths { home, python_root }
    }

    /// Both roots below one folder (tests): `dir` and `dir/python`.
    pub fn under(dir: impl Into<PathBuf>) -> Paths {
        let home = dir.into();
        Paths { python_root: home.join("python"), home }
    }

    /// `home()/python-state.json`.
    pub fn state_file(&self) -> PathBuf {
        self.home.join("python-state.json")
    }

    /// `home()/python-trust.json`.
    pub fn trust_file(&self) -> PathBuf {
        self.home.join("python-trust.json")
    }

    /// `home()/architectures`.
    pub fn architectures(&self) -> PathBuf {
        self.home.join("architectures")
    }

    fn lock_file(&self) -> PathBuf {
        self.python_root.join(".lock")
    }
}

fn user_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

pub(crate) fn os_home() -> PathBuf {
    #[cfg(windows)]
    {
        std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| user_dir().join("AppData").join("Roaming"))
            .join("simpipe")
    }
    #[cfg(target_os = "macos")]
    {
        user_dir().join("Library").join("Application Support").join("simpipe")
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        std::env::var_os("XDG_DATA_HOME")
            .filter(|x| !x.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| user_dir().join(".local").join("share"))
            .join("simpipe")
    }
}

/// User architectures and Python-mode state live here.
pub fn home() -> PathBuf {
    Paths::from_env().home
}

/// The managed Python environments live here.
pub fn python_root() -> PathBuf {
    Paths::from_env().python_root
}

/// The interpreter inside a virtual environment.
pub fn venv_python(env: &Path) -> PathBuf {
    if cfg!(windows) {
        env.join("Scripts").join("python.exe")
    } else {
        env.join("bin").join("python")
    }
}

// -------------------------------------------------------------------- state

/// `home()/python-state.json`: whether Python mode is on and which
/// environment it uses. It is the only pointer to the active environment.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PyModeState {
    pub enabled: bool,
    /// The environment folder (absolute), empty when none.
    pub env: String,
    /// The simpipe version installed in `env`.
    pub simpipe_version: String,
    /// The environment's Python version (`3.12.1`).
    pub python_version: String,
    /// The system interpreter the environment was created from.
    pub base_python: String,
    /// Whether PyTorch is installed in `env`.
    pub torch: bool,
    /// When `env` was created (seconds since the Unix epoch).
    pub created: u64,
    /// Size of `env` on disk.
    pub env_bytes: u64,
}

impl PyModeState {
    /// The environment's interpreter, if `env` is set and present.
    pub fn python(&self) -> Option<PathBuf> {
        if self.env.is_empty() {
            return None;
        }
        let p = venv_python(Path::new(&self.env));
        p.exists().then_some(p)
    }
}

/// The state (a missing or unreadable file means disabled).
pub fn state() -> PyModeState {
    state_in(&Paths::from_env())
}

/// [`state`] for explicit locations.
pub fn state_in(p: &Paths) -> PyModeState {
    std::fs::read_to_string(p.state_file()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

fn write_state(p: &Paths, s: &PyModeState) -> Result<(), String> {
    write_atomic(&p.state_file(), serde_json::to_string_pretty(s).unwrap().as_bytes())
}

/// Write a file through a temporary sibling and a rename, so readers never
/// see half a file.
pub(crate) fn write_atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    let dir = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let tmp = dir.join(format!(".{}.tmp-{}", path.file_name().unwrap().to_string_lossy(), std::process::id()));
    std::fs::write(&tmp, data).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("{}: {e}", path.display())
    })
}

/// The managed interpreter, when Python mode is on and its environment
/// exists. Cheap: one small file read and one `stat`; it starts nothing.
pub fn python_exe() -> Option<PathBuf> {
    let s = state();
    if s.enabled {
        s.python()
    } else {
        None
    }
}

/// `Some((environment version, binary version))` when Python mode is on but
/// its environment holds another simpipe version than this binary.
pub fn needs_upgrade() -> Option<(String, String)> {
    needs_upgrade_in(&Paths::from_env())
}

/// [`needs_upgrade`] for explicit locations.
pub fn needs_upgrade_in(p: &Paths) -> Option<(String, String)> {
    let s = state_in(p);
    (s.enabled && s.simpipe_version != VERSION).then(|| (s.simpipe_version, VERSION.to_string()))
}

/// Where pip finds this version's wheels: `$SIMPIPE_RELEASES_URL` if set
/// (tests, mirrors), else the GitHub release's asset list.
pub fn release_assets_url(version: &str) -> String {
    match std::env::var("SIMPIPE_RELEASES_URL") {
        Ok(u) if !u.is_empty() => u,
        _ => format!("https://github.com/leondavi/simpipe/releases/expanded_assets/v{version}"),
    }
}

// --------------------------------------------------------------------- lock

/// `python_root()/.lock`, holding the PID of the `enable`/`disable` that
/// owns it. A lock whose process is gone is stale and taken over.
#[derive(Debug)]
pub(crate) struct Lock(PathBuf);

impl Lock {
    fn acquire(p: &Paths) -> Result<Lock, String> {
        Lock::acquire_at(&p.python_root, &p.lock_file(), "Python mode")
    }

    /// Take the lock file `path` (in `dir`, created first) for changing
    /// `what` ("Python mode", "OpenCL support").
    pub(crate) fn acquire_at(dir: &Path, path: &Path, what: &str) -> Result<Lock, String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = path.to_path_buf();
        for _ in 0..2 {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(mut f) => {
                    use std::io::Write;
                    let _ = write!(f, "{}", std::process::id());
                    return Ok(Lock(path));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let pid = std::fs::read_to_string(&path).ok().and_then(|t| t.trim().parse::<u32>().ok());
                    match pid {
                        Some(pid) if util::pid_alive(pid) => {
                            return Err(format!(
                                "another simpipe is changing {what} (process {pid}); try again when it has finished"
                            ))
                        }
                        // Stale (its process is gone) or unreadable: take it over.
                        _ => {
                            let _ = std::fs::remove_file(&path);
                        }
                    }
                }
                Err(e) => return Err(format!("{}: {e}", path.display())),
            }
        }
        Err(format!("cannot take the lock {}", path.display()))
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

// ------------------------------------------------------------------ enable

/// What [`enable`] installs and from where.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EnableOpts {
    /// The system interpreter to use (`--python`, or the app's setting).
    pub python: Option<PathBuf>,
    /// Also install PyTorch (CPU).
    pub torch: bool,
    /// Install this simpipe wheel file instead of the release's.
    pub wheel: Option<PathBuf>,
    /// Extra pip `--find-links` (folders or URLs); given, they replace the
    /// release assets URL.
    pub find_links: Vec<String>,
    /// pip `--no-index` (offline: only `wheel` and `find_links`).
    pub no_index: bool,
    /// Rebuild the environment even if one for this version exists.
    pub upgrade: bool,
}

/// Progress of [`enable`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    FindPython,
    CreateVenv,
    Install { line: String },
    InstallTorch { line: String },
    Verify,
    Done,
}

/// The message for a cancelled enable.
pub const CANCELLED: &str = "cancelled; nothing was installed";

/// Turn Python mode on: find Python, create the environment, install
/// simpipe (and PyTorch if asked), verify, then record it. On failure or
/// cancel nothing is left half-installed and the state file is unchanged.
pub fn enable(o: &EnableOpts, progress: &mut dyn FnMut(Step), cancel: &AtomicBool) -> Result<PyModeState, String> {
    enable_in(&Paths::from_env(), o, progress, cancel)
}

/// [`enable`] for explicit locations.
pub fn enable_in(
    p: &Paths,
    o: &EnableOpts,
    progress: &mut dyn FnMut(Step),
    cancel: &AtomicBool,
) -> Result<PyModeState, String> {
    let _lock = Lock::acquire(p)?;
    let old = state_in(p);
    let fresh = o.upgrade || o.wheel.is_some() || !o.find_links.is_empty();
    // The environment for this version is there already: switch it on, and
    // add PyTorch to it if asked.
    if !fresh && old.simpipe_version == VERSION && old.python().is_some() {
        let mut s = old.clone();
        s.enabled = true;
        if o.torch && !s.torch {
            let py = s.python().unwrap();
            s.torch = install_torch(&py, o, progress, cancel)?;
            s.env_bytes = util::dir_bytes(Path::new(&s.env));
        }
        write_state(p, &s)?;
        progress(Step::Done);
        return Ok(s);
    }

    progress(Step::FindPython);
    let sys = find_system_python(o.python.as_deref()).map_err(|e| e.to_string())?;
    check_cancel(cancel)?;

    progress(Step::CreateVenv);
    let mut env = p.python_root.join(format!("env-{VERSION}"));
    if !old.env.is_empty() && Path::new(&old.env) == env {
        // Never rebuild the live environment in place: a failure would
        // leave Python mode without one.
        env = p.python_root.join(format!("env-{VERSION}-{}", util::unix_now()));
    }
    let result = build_env(p, &sys, &env, o, progress, cancel);
    match result {
        Ok(s) => {
            write_state(p, &s).inspect_err(|_| {
                let _ = std::fs::remove_dir_all(&env);
            })?;
            remove_other_envs(p, &env);
            progress(Step::Done);
            Ok(s)
        }
        Err(e) => {
            let _ = std::fs::remove_dir_all(&env);
            Err(e)
        }
    }
}

pub(crate) fn check_cancel(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
        Err(CANCELLED.into())
    } else {
        Ok(())
    }
}

/// Run a step's child; a cancel or timeout becomes an error.
pub(crate) fn run_step(
    cmd: &mut std::process::Command,
    timeout: Duration,
    cancel: &AtomicBool,
    on_line: &mut dyn FnMut(&util::Line),
    what: &str,
) -> Result<(std::process::ExitStatus, Vec<String>), String> {
    let mut tail = Vec::new();
    let r = util::run_lines(cmd, timeout, cancel, &mut |l| {
        let s = match l {
            util::Line::Out(s) | util::Line::Err(s) => s,
        };
        if tail.len() == 40 {
            tail.remove(0);
        }
        tail.push(s.clone());
        on_line(l);
    })?;
    match r {
        Ok(st) => Ok((st, tail)),
        Err(util::Stopped::Cancelled) => Err(CANCELLED.into()),
        Err(util::Stopped::TimedOut) => Err(format!("{what} took too long and was stopped; nothing was installed")),
    }
}

pub(crate) fn pip_env(cmd: &mut std::process::Command) {
    cmd.env("PIP_NO_INPUT", "1")
        .env("PYTHONUTF8", "1")
        .env("PIP_DISABLE_PIP_VERSION_CHECK", "1")
        .env("PYTHONIOENCODING", "utf-8");
}

fn source_args(o: &EnableOpts) -> Vec<String> {
    let mut a = Vec::new();
    if o.find_links.is_empty() && o.wheel.is_none() {
        a.push("--find-links".to_string());
        a.push(release_assets_url(VERSION));
    }
    for f in &o.find_links {
        a.push("--find-links".to_string());
        a.push(f.clone());
    }
    if o.no_index {
        a.push("--no-index".to_string());
    }
    a
}

fn build_env(
    p: &Paths,
    sys: &SystemPython,
    env: &Path,
    o: &EnableOpts,
    progress: &mut dyn FnMut(Step),
    cancel: &AtomicBool,
) -> Result<PyModeState, String> {
    if env.exists() {
        std::fs::remove_dir_all(env).map_err(|e| format!("cannot remove the leftover {}: {e}", env.display()))?;
    }
    std::fs::create_dir_all(&p.python_root).map_err(|e| format!("{}: {e}", p.python_root.display()))?;
    let mut cmd = util::command(&sys.path);
    cmd.arg("-I").arg("-m").arg("venv").arg(env);
    let (st, tail) = run_step(&mut cmd, Duration::from_secs(300), cancel, &mut |_| {}, "creating the environment")?;
    let py = venv_python(env);
    if !st.success() {
        return Err(format!(
            "could not create the Python environment with {} ({st}):\n{}",
            sys.path.display(),
            tail.join("\n")
        ));
    }
    if !py.exists() {
        return Err(format!(
            "the Python environment was not created at {} (a redirected or sandboxed Python, such as the Microsoft \
             Store's, is not supported; install Python from python.org)",
            env.display()
        ));
    }
    check_cancel(cancel)?;

    // simpipe with its `components` extra (NumPy), wheels only.
    let target = match &o.wheel {
        Some(w) => {
            let abs = std::fs::canonicalize(w).map_err(|e| format!("{}: {e}", w.display()))?;
            format!("{}[components]", abs.display())
        }
        None => format!("simpipe[components]=={VERSION}"),
    };
    progress(Step::Install { line: format!("installing {target}") });
    let mut cmd = util::command(&py);
    cmd.args(["-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off", "--only-binary=:all:"])
        .args(source_args(o))
        .arg(&target);
    pip_env(&mut cmd);
    let (st, tail) = run_step(
        &mut cmd,
        Duration::from_secs(1800),
        cancel,
        &mut |l| {
            let (util::Line::Out(s) | util::Line::Err(s)) = l;
            if !s.trim().is_empty() {
                progress(Step::Install { line: s.clone() });
            }
        },
        "installing simpipe",
    )?;
    if !st.success() {
        let text = tail.join("\n");
        let missing = o.wheel.is_none()
            && (text.contains("No matching distribution found for simpipe")
                || text.contains("satisfies the requirement simpipe"));
        return Err(if missing {
            format!(
                "no simpipe {VERSION} wheels are published yet for this Python; use `simpipe python enable --wheel FILE` \
                 (pip said:\n{text})"
            )
        } else {
            format!("pip could not install simpipe ({st}):\n{text}")
        });
    }
    check_cancel(cancel)?;

    let torch = if o.torch { install_torch(&py, o, progress, cancel)? } else { false };

    progress(Step::Verify);
    let mut cmd = util::command(&py);
    cmd.args([
        "-I",
        "-c",
        "import sys, simpipe, numpy; print(simpipe.__version__); print('%d.%d.%d' % sys.version_info[:3])",
    ]);
    let mut out = Vec::new();
    let (st, tail) = run_step(
        &mut cmd,
        Duration::from_secs(120),
        cancel,
        &mut |l| {
            if let util::Line::Out(s) = l {
                out.push(s.trim().to_string());
            }
        },
        "verifying the environment",
    )?;
    if !st.success() {
        return Err(format!("the new environment does not import simpipe and NumPy:\n{}", tail.join("\n")));
    }
    let got = out.first().cloned().unwrap_or_default();
    if got != VERSION {
        return Err(format!(
            "the environment holds simpipe {got}, but this simpipe is {VERSION}; nothing was installed"
        ));
    }
    Ok(PyModeState {
        enabled: true,
        env: env.to_string_lossy().into_owned(),
        simpipe_version: VERSION.to_string(),
        python_version: out.get(1).cloned().unwrap_or_else(|| sys.version.clone()),
        base_python: sys.path.to_string_lossy().into_owned(),
        torch,
        created: util::unix_now(),
        env_bytes: util::dir_bytes(env),
    })
}

/// Install PyTorch (CPU) into an environment. A failure is reported through
/// `progress` and returns `Ok(false)`: the base install stands.
fn install_torch(
    py: &Path,
    o: &EnableOpts,
    progress: &mut dyn FnMut(Step),
    cancel: &AtomicBool,
) -> Result<bool, String> {
    progress(Step::InstallTorch { line: "installing PyTorch (CPU)".into() });
    let mut cmd = util::command(py);
    cmd.args(["-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off", "--only-binary=:all:"]);
    if o.no_index {
        cmd.arg("--no-index");
        for f in &o.find_links {
            cmd.args(["--find-links", f]);
        }
    } else if cfg!(target_os = "linux") {
        cmd.args([
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
            "--extra-index-url",
            "https://pypi.org/simple",
        ]);
    }
    cmd.arg("torch>=2.1");
    pip_env(&mut cmd);
    let (st, tail) = run_step(
        &mut cmd,
        Duration::from_secs(3600),
        cancel,
        &mut |l| {
            let (util::Line::Out(s) | util::Line::Err(s)) = l;
            if !s.trim().is_empty() {
                progress(Step::InstallTorch { line: s.clone() });
            }
        },
        "installing PyTorch",
    )?;
    if !st.success() {
        let why = tail.iter().rev().find(|l| l.contains("ERROR")).cloned().unwrap_or_else(|| st.to_string());
        progress(Step::InstallTorch { line: format!("error: PyTorch was not installed: {why}") });
        return Ok(false);
    }
    Ok(true)
}

/// Delete every `env-*` folder except `keep` (errors ignored: on Windows a
/// running delegate keeps files open; the next enable retries).
fn remove_other_envs(p: &Paths, keep: &Path) {
    let Ok(rd) = std::fs::read_dir(&p.python_root) else { return };
    for e in rd.flatten() {
        let path = e.path();
        if path != keep && path.is_dir() && e.file_name().to_string_lossy().starts_with("env-") {
            let _ = std::fs::remove_dir_all(&path);
        }
    }
}

// ----------------------------------------------------------------- disable

/// Turn Python mode off. With `remove`, also delete the environments.
pub fn disable(remove: bool) -> Result<(), String> {
    disable_in(&Paths::from_env(), remove)
}

/// [`disable`] for explicit locations.
pub fn disable_in(p: &Paths, remove: bool) -> Result<(), String> {
    let lock = Lock::acquire(p)?;
    let mut s = state_in(p);
    s.enabled = false;
    if remove {
        let mut failed = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&p.python_root) {
            for e in rd.flatten() {
                let path = e.path();
                if path.is_dir() && e.file_name().to_string_lossy().starts_with("env-") {
                    if let Err(err) = std::fs::remove_dir_all(&path) {
                        failed.push(format!("{}: {err}", path.display()));
                    }
                }
            }
        }
        s.env.clear();
        s.torch = false;
        s.env_bytes = 0;
        s.simpipe_version.clear();
        s.python_version.clear();
        write_state(p, &s)?;
        drop(lock);
        // An empty root goes too (best effort).
        let _ = std::fs::remove_dir(&p.python_root);
        if !failed.is_empty() {
            return Err(format!(
                "Python mode is off, but some files could not be removed (in use?):\n{}",
                failed.join("\n")
            ));
        }
        return Ok(());
    }
    write_state(p, &s)
}

// ------------------------------------------------------------------- trust

/// Whether the Python code of an architecture may run (§4.5 of the design).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Trust {
    /// Every Python unit is trusted.
    Trusted,
    /// These units `(name, impl, path)` are not.
    Untrusted(Vec<(String, String, String)>),
}

/// Rule (a): a unit whose module lives inside the simpipe package.
fn packaged(impl_: &str, path: &str) -> bool {
    let module = impl_.strip_prefix("python:").unwrap_or(impl_);
    path.is_empty() && module.starts_with("simpipe.")
}

/// Whether the Python units `(name, impl, path)` of a configuration loaded
/// from `arch_file` may run without asking: (a) every unit's module is in
/// the simpipe package; or (b) the file lies in `home()/architectures`
/// (installed with consent); or (c, the app) the user confirmed this exact
/// file (by its SHA-256) before. `--allow-python` is checked by the CLI.
pub fn is_trusted(units: &[(String, String, String)], arch_file: Option<&Path>) -> Trust {
    is_trusted_in(&Paths::from_env(), units, arch_file)
}

/// [`is_trusted`] for explicit locations.
pub fn is_trusted_in(p: &Paths, units: &[(String, String, String)], arch_file: Option<&Path>) -> Trust {
    let open: Vec<_> = units.iter().filter(|(_, i, path)| !packaged(i, path)).cloned().collect();
    if open.is_empty() {
        return Trust::Trusted;
    }
    if let Some(f) = arch_file {
        if in_architectures(p, f) || confirmed(p, f) {
            return Trust::Trusted;
        }
    }
    Trust::Untrusted(open)
}

fn in_architectures(p: &Paths, f: &Path) -> bool {
    match (std::fs::canonicalize(f), std::fs::canonicalize(p.architectures())) {
        (Ok(f), Ok(dir)) => f.starts_with(dir),
        _ => false,
    }
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct TrustFile {
    files: Vec<TrustEntry>,
}

#[derive(Clone, Serialize, Deserialize, PartialEq)]
struct TrustEntry {
    path: String,
    sha256: String,
}

fn file_key(f: &Path) -> Option<(String, String)> {
    let abs = std::fs::canonicalize(f).ok()?;
    let data = std::fs::read(&abs).ok()?;
    Some((abs.to_string_lossy().into_owned(), crate::meta::sha256_hex(&data)))
}

fn confirmed(p: &Paths, f: &Path) -> bool {
    let Some((path, sha)) = file_key(f) else { return false };
    let t: TrustFile =
        std::fs::read_to_string(p.trust_file()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    t.files.iter().any(|e| e.path == path && e.sha256 == sha)
}

/// Record that the user confirmed running the Python code of `arch_file`
/// as it is now (the app's per-file sheet). An edited file asks again.
pub fn trust_file(arch_file: &Path) -> Result<(), String> {
    trust_file_in(&Paths::from_env(), arch_file)
}

/// [`trust_file`] for explicit locations.
pub fn trust_file_in(p: &Paths, arch_file: &Path) -> Result<(), String> {
    let (path, sha) = file_key(arch_file).ok_or_else(|| format!("{}: cannot read", arch_file.display()))?;
    let mut t: TrustFile =
        std::fs::read_to_string(p.trust_file()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    t.files.retain(|e| e.path != path);
    t.files.push(TrustEntry { path, sha256: sha });
    write_atomic(&p.trust_file(), serde_json::to_string_pretty(&t).unwrap().as_bytes())
}

// --------------------------------------------------------------- messages

/// The refusal for a configuration with Python units while Python mode is
/// off (`units`: `(name, impl, path)`).
pub fn off_message(units: &[(String, String, String)]) -> String {
    let (name, impl_, path) = &units[0];
    let from = if path.is_empty() { String::new() } else { format!(" from {path}") };
    format!(
        "this architecture uses Python component `{name}` ({impl_}{from}). Python mode is off; turn it on with \
         `simpipe python enable` (or Settings > Python components in the app). It slows simulation down."
    )
}

/// The refusal for untrusted Python units (CLI).
pub fn untrusted_message(units: &[(String, String, String)]) -> String {
    let list: Vec<String> = units
        .iter()
        .map(|(_, i, path)| {
            let m = i.strip_prefix("python:").unwrap_or(i);
            if path.is_empty() {
                format!("`{m}`")
            } else {
                format!("`{m}` ({path})")
            }
        })
        .collect();
    format!(
        "this architecture would run Python code from: {}. Run it with `--allow-python`, or install it with \
         `simpipe arch install FILE` (which asks once).",
        list.join(", ")
    )
}

/// The message when the environment holds another simpipe version.
pub fn upgrade_message(env: &str, bin: &str) -> String {
    format!(
        "Python mode was set up for simpipe {env}, but this is simpipe {bin}: update it with \
         `simpipe python enable --upgrade`"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("simpipe-pymode-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn missing_state_is_disabled() {
        let p = Paths::under(tmp("state"));
        assert_eq!(state_in(&p), PyModeState::default());
        assert!(needs_upgrade_in(&p).is_none());
        let s = PyModeState { enabled: true, simpipe_version: "0.0.1".into(), ..Default::default() };
        write_state(&p, &s).unwrap();
        assert_eq!(state_in(&p), s);
        assert_eq!(needs_upgrade_in(&p), Some(("0.0.1".into(), VERSION.into())));
        // An unreadable file reads as disabled.
        std::fs::write(p.state_file(), "{not json").unwrap();
        assert!(!state_in(&p).enabled);
    }

    #[test]
    fn lock_is_exclusive_and_stale_locks_are_taken_over() {
        let p = Paths::under(tmp("lock"));
        let l = Lock::acquire(&p).unwrap();
        // Held by this (live) process.
        assert!(Lock::acquire(&p).unwrap_err().contains("another simpipe"));
        drop(l);
        assert!(!p.lock_file().exists());
        // A dead PID is stale.
        std::fs::write(p.lock_file(), "999999999").unwrap();
        let l = Lock::acquire(&p).unwrap();
        drop(l);
        // Disable runs under the lock too.
        let _l = Lock::acquire(&p).unwrap();
        assert!(disable_in(&p, false).is_err());
    }

    #[test]
    fn trust_rule() {
        let d = tmp("trust");
        let p = Paths::under(&d);
        let packaged_unit = ("mac".to_string(), "python:simpipe.hw.examples:MacArray".to_string(), String::new());
        let user_unit = ("u".to_string(), "python:mymod:Unit".to_string(), "/x/comp".to_string());
        // (a) packaged module.
        assert_eq!(is_trusted_in(&p, std::slice::from_ref(&packaged_unit), None), Trust::Trusted);
        // A `simpipe.` module loaded from a path is not the package.
        let spoof = ("s".to_string(), "python:simpipe.evil:X".to_string(), "/tmp/x".to_string());
        assert!(matches!(is_trusted_in(&p, &[spoof], None), Trust::Untrusted(_)));
        // Refused without a file or consent.
        let units = vec![packaged_unit.clone(), user_unit.clone()];
        assert_eq!(is_trusted_in(&p, &units, None), Trust::Untrusted(vec![user_unit.clone()]));
        let outside = d.join("downloads").join("x.toml");
        std::fs::create_dir_all(outside.parent().unwrap()).unwrap();
        std::fs::write(&outside, "preset = \"inorder-dual\"\n").unwrap();
        assert!(matches!(is_trusted_in(&p, &units, Some(&outside)), Trust::Untrusted(_)));
        // (b) installed into home()/architectures.
        let inside = p.architectures().join("x.toml");
        std::fs::create_dir_all(p.architectures()).unwrap();
        std::fs::write(&inside, "preset = \"inorder-dual\"\n").unwrap();
        assert_eq!(is_trusted_in(&p, &units, Some(&inside)), Trust::Trusted);
        // (c) confirmed by SHA-256; an edit asks again.
        trust_file_in(&p, &outside).unwrap();
        assert_eq!(is_trusted_in(&p, &units, Some(&outside)), Trust::Trusted);
        std::fs::write(&outside, "preset = \"inorder-scalar\"\n").unwrap();
        assert!(matches!(is_trusted_in(&p, &units, Some(&outside)), Trust::Untrusted(_)));
    }

    #[test]
    fn messages_name_the_remedies() {
        let u = vec![("mac".to_string(), "python:m:C".to_string(), "/p".to_string())];
        assert!(off_message(&u).contains("simpipe python enable"));
        assert!(off_message(&u).contains("`mac` (python:m:C from /p)"));
        assert!(untrusted_message(&u).contains("--allow-python"));
        assert!(untrusted_message(&u).contains("`m:C` (/p)"));
        assert!(upgrade_message("0.1.6", "0.1.7").contains("--upgrade"));
    }

    #[test]
    fn release_url_points_at_the_tag() {
        if std::env::var_os("SIMPIPE_RELEASES_URL").is_none() {
            assert_eq!(
                release_assets_url("0.1.7"),
                "https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.7"
            );
        }
    }

    #[test]
    fn simpipe_home_overrides_both_roots() {
        let p = Paths::under("/h");
        assert_eq!(p.python_root, PathBuf::from("/h/python"));
        assert_eq!(p.state_file(), PathBuf::from("/h/python-state.json"));
    }
}
