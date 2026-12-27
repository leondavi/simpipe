//! OpenCL support: an on-demand, private Python environment that holds the
//! `ziglang` package, whose clang compiles OpenCL C kernels to SPIR-V.
//!
//! Nothing here runs unless the user turns OpenCL support on (`simpipe
//! opencl enable`, the app's Settings, the sheet the app shows for a `.cl`
//! kernel without a compiler, or an install-script flag) and confirms. Then
//! [`enable`] finds a system Python, creates a virtual environment under
//! [`Paths::root`], installs `ziglang` of exactly [`ZIGLANG_VERSION`] from
//! the package index, checks that it compiles a test kernel, and records it
//! in the state file. [`crate::gpu::opencl`] then uses it (after
//! `SIMPIPE_CLANG`, before the compilers found on `PATH`).
//!
//! A compiler the user already has can be recorded instead ([`use_existing`]:
//! a clang with the SPIR-V target, a Python with ziglang, or a virtual
//! environment folder).
//!
//! Locations:
//!
//! | OS | state file | environments |
//! |---|---|---|
//! | macOS | `~/Library/Application Support/simpipe/opencl-state.json` | `.../simpipe/opencl` |
//! | Linux | `${XDG_DATA_HOME:-~/.local/share}/simpipe/opencl-state.json` | `.../simpipe/opencl` |
//! | Windows | `%APPDATA%\simpipe\opencl-state.json` | `%LOCALAPPDATA%\simpipe-opencl` |
//!
//! `$SIMPIPE_HOME` overrides both (`$SIMPIPE_HOME/opencl`).

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::pymode::{self, util, Lock, Step, SystemPython};

/// The ziglang release installed (the one the repository's builds use, see
/// `examples/requirements-build.txt`).
pub const ZIGLANG_VERSION: &str = "0.17.1";

/// About how much the environment takes on disk (MB), for consent text
/// (measured: ziglang 0.17.1 with its clang, libc headers and pip).
pub const SIZE_MB: u32 = 400;

/// About how much is downloaded (MB).
pub const DOWNLOAD_MB: u32 = 100;

/// The message for a cancelled enable.
pub const CANCELLED: &str = pymode::CANCELLED;

/// The folder the "install it yourself" commands use.
pub const SELF_DIR: &str = ".simpipe-opencl";

// ---------------------------------------------------------------- locations

/// The state file's folder (`home`) and the environments' (`root`). Every
/// function has a `*_in(&Paths, ..)` twin for tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Paths {
    pub home: PathBuf,
    pub root: PathBuf,
}

impl Paths {
    /// The locations for this user, honouring `$SIMPIPE_HOME`.
    pub fn from_env() -> Paths {
        if let Some(h) = std::env::var_os("SIMPIPE_HOME").filter(|h| !h.is_empty()) {
            return Paths::under(PathBuf::from(h));
        }
        let home = pymode::os_home();
        #[cfg(windows)]
        let root = std::env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.parent().map(Path::to_path_buf).unwrap_or_else(|| home.clone()))
            .join("simpipe-opencl");
        #[cfg(not(windows))]
        let root = home.join("opencl");
        Paths { home, root }
    }

    /// Both below one folder (tests, `$SIMPIPE_HOME`): `dir` and `dir/opencl`.
    pub fn under(dir: impl Into<PathBuf>) -> Paths {
        let home = dir.into();
        Paths { root: home.join("opencl"), home }
    }

    /// `home/opencl-state.json`.
    pub fn state_file(&self) -> PathBuf {
        self.home.join("opencl-state.json")
    }

    /// Where [`enable`] creates the environment.
    pub fn env_dir(&self) -> PathBuf {
        self.root.join(format!("env-{ZIGLANG_VERSION}"))
    }

    fn lock_file(&self) -> PathBuf {
        self.root.join(".lock")
    }
}

// -------------------------------------------------------------------- state

/// `home/opencl-state.json`: whether OpenCL support is on and which
/// compiler it uses.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OclState {
    pub enabled: bool,
    /// The environment folder (absolute), empty when none.
    pub env: String,
    /// The ziglang version installed in `env`.
    pub ziglang_version: String,
    /// The environment's Python version.
    pub python_version: String,
    /// The system interpreter the environment was created from.
    pub base_python: String,
    /// When `env` was created (seconds since the Unix epoch).
    pub created: u64,
    /// Size of `env` on disk.
    pub env_bytes: u64,
    /// A compiler the user chose instead (program and leading arguments);
    /// it comes before `env`.
    pub custom: Vec<String>,
}

impl OclState {
    /// The environment's interpreter, if `env` is set and present.
    pub fn python(&self) -> Option<PathBuf> {
        if self.env.is_empty() {
            return None;
        }
        let p = pymode::venv_python(Path::new(&self.env));
        p.exists().then_some(p)
    }

    /// The compiler command this state names (`chosen`: the user's own), if
    /// its program is present.
    pub fn command(&self) -> Option<(Vec<String>, bool)> {
        if let Some(prog) = self.custom.first() {
            // A bare name (`clang`) is looked up on PATH when it runs.
            let p = Path::new(prog);
            let present = p.components().count() <= 1 || p.exists();
            return present.then(|| (self.custom.clone(), true));
        }
        self.python().map(|py| (ziglang_command(&py), false))
    }
}

/// `python -m ziglang clang`.
pub fn ziglang_command(python: &Path) -> Vec<String> {
    vec![python.to_string_lossy().into_owned(), "-m".into(), "ziglang".into(), "clang".into()]
}

/// The state (a missing or unreadable file means off).
pub fn state() -> OclState {
    state_in(&Paths::from_env())
}

/// [`state`] for explicit locations.
pub fn state_in(p: &Paths) -> OclState {
    std::fs::read_to_string(p.state_file()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

fn write_state(p: &Paths, s: &OclState) -> Result<(), String> {
    pymode::write_atomic(&p.state_file(), serde_json::to_string_pretty(s).unwrap().as_bytes())
}

/// The state file's modification time and size (`None` when missing): the
/// compiler search is cached until it changes. One `stat`.
pub fn state_stamp() -> Option<(std::time::SystemTime, u64)> {
    let m = std::fs::metadata(Paths::from_env().state_file()).ok()?;
    Some((m.modified().ok()?, m.len()))
}

/// The compiler OpenCL support provides, when it is on (`true`: chosen by
/// the user). Cheap: one small file read and one `stat`.
pub fn configured_compiler() -> Option<(Vec<String>, bool)> {
    let s = state();
    if s.enabled {
        s.command()
    } else {
        None
    }
}

// ----------------------------------------------------------------- messages

/// The commands that install ziglang without simpipe's help, for this OS:
/// (create the environment and install, point simpipe at it).
pub fn self_install_commands() -> (String, String) {
    if cfg!(windows) {
        (
            format!(
                "py -3 -m venv $HOME\\{SELF_DIR}; & $HOME\\{SELF_DIR}\\Scripts\\pip.exe install ziglang=={ZIGLANG_VERSION}"
            ),
            format!("simpipe opencl enable --use $HOME\\{SELF_DIR}"),
        )
    } else {
        (
            format!("python3 -m venv ~/{SELF_DIR} && ~/{SELF_DIR}/bin/pip install ziglang=={ZIGLANG_VERSION}"),
            format!("simpipe opencl enable --use ~/{SELF_DIR}"),
        )
    }
}

/// The `SIMPIPE_CLANG` value for the "install it yourself" environment.
pub fn self_install_clang_var() -> String {
    if cfg!(windows) {
        format!("$env:SIMPIPE_CLANG = \"$HOME\\{SELF_DIR}\\Scripts\\python.exe -m ziglang clang\"")
    } else {
        format!("export SIMPIPE_CLANG=\"$HOME/{SELF_DIR}/bin/python -m ziglang clang\"")
    }
}

/// The error for an OpenCL C kernel without a compiler: why one is needed,
/// and the two ways to get it.
pub fn missing_message() -> String {
    let (install, point) = self_install_commands();
    format!(
        "{}. OpenCL C kernels are compiled to SPIR-V by clang; simpipe uses the open-source ziglang package (a clang \
         with the SPIR-V backend, about {DOWNLOAD_MB} MB to download, {SIZE_MB} MB on disk). Two ways to get it:\n  \
         1. let simpipe set it up in a private environment (it asks first):\n       simpipe opencl enable\n     \
         (in the app: Settings > OpenCL support)\n  \
         2. or install it yourself:\n       {install}\n     then point simpipe at it:\n       {point}\n     \
         or set SIMPIPE_CLANG:\n       {}\n\
         Precompiled .spv kernels need no compiler.",
        crate::gpu::opencl::NO_COMPILER,
        self_install_clang_var(),
    )
}

// ------------------------------------------------------------------ enable

/// What [`enable`] installs and from where.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EnableOpts {
    /// The system interpreter to use (`--python`, or the app's setting).
    pub python: Option<PathBuf>,
    /// Extra pip `--find-links` (folders or URLs).
    pub find_links: Vec<String>,
    /// pip `--no-index` (offline: only `find_links`).
    pub no_index: bool,
    /// Rebuild the environment even if one is there (Repair).
    pub upgrade: bool,
}

/// Turn OpenCL support on: find Python, create the environment, install
/// ziglang, compile a test kernel, then record it. On failure or cancel
/// nothing is left half-installed and the state file is unchanged.
pub fn enable(o: &EnableOpts, progress: &mut dyn FnMut(Step), cancel: &AtomicBool) -> Result<OclState, String> {
    enable_in(&Paths::from_env(), o, progress, cancel)
}

/// [`enable`] for explicit locations.
pub fn enable_in(
    p: &Paths,
    o: &EnableOpts,
    progress: &mut dyn FnMut(Step),
    cancel: &AtomicBool,
) -> Result<OclState, String> {
    let _lock = Lock::acquire_at(&p.root, &p.lock_file(), "OpenCL support")?;
    let old = state_in(p);
    // The environment is there already: switch it on.
    if !o.upgrade && old.ziglang_version == ZIGLANG_VERSION && old.python().is_some() {
        let mut s = old;
        s.enabled = true;
        s.custom.clear();
        write_state(p, &s)?;
        progress(Step::Done);
        return Ok(s);
    }

    progress(Step::FindPython);
    let sys = pymode::find_system_python(o.python.as_deref()).map_err(|e| e.to_string())?;
    pymode::check_cancel(cancel)?;

    progress(Step::CreateVenv);
    let mut env = p.env_dir();
    if !old.env.is_empty() && Path::new(&old.env) == env {
        // Never rebuild the live environment in place.
        env = p.root.join(format!("env-{ZIGLANG_VERSION}-{}", util::unix_now()));
    }
    match build_env(p, &sys, &env, o, progress, cancel) {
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

fn build_env(
    p: &Paths,
    sys: &SystemPython,
    env: &Path,
    o: &EnableOpts,
    progress: &mut dyn FnMut(Step),
    cancel: &AtomicBool,
) -> Result<OclState, String> {
    if env.exists() {
        std::fs::remove_dir_all(env).map_err(|e| format!("cannot remove the leftover {}: {e}", env.display()))?;
    }
    std::fs::create_dir_all(&p.root).map_err(|e| format!("{}: {e}", p.root.display()))?;
    let mut cmd = util::command(&sys.path);
    cmd.arg("-I").arg("-m").arg("venv").arg(env);
    let (st, tail) =
        pymode::run_step(&mut cmd, Duration::from_secs(300), cancel, &mut |_| {}, "creating the environment")?;
    let py = pymode::venv_python(env);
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
    pymode::check_cancel(cancel)?;

    let target = format!("ziglang=={ZIGLANG_VERSION}");
    progress(Step::Install { line: format!("installing {target}") });
    let mut cmd = util::command(&py);
    cmd.args(["-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off", "--only-binary=:all:"]);
    for f in &o.find_links {
        cmd.args(["--find-links", f]);
    }
    if o.no_index {
        cmd.arg("--no-index");
    }
    cmd.arg(&target);
    pymode::pip_env(&mut cmd);
    let (st, tail) = pymode::run_step(
        &mut cmd,
        Duration::from_secs(1800),
        cancel,
        &mut |l| {
            let (util::Line::Out(s) | util::Line::Err(s)) = l;
            if !s.trim().is_empty() {
                progress(Step::Install { line: s.clone() });
            }
        },
        "installing ziglang",
    )?;
    if !st.success() {
        let text = tail.join("\n");
        let missing = text.contains("No matching distribution found for ziglang")
            || text.contains("satisfies the requirement ziglang");
        return Err(if missing && !text.to_lowercase().contains("connection") {
            format!("no ziglang {ZIGLANG_VERSION} package is published for this platform (pip said:\n{text})")
        } else {
            format!("pip could not install ziglang ({st}):\n{text}")
        });
    }
    pymode::check_cancel(cancel)?;

    progress(Step::Verify);
    let mut cmd = util::command(&py);
    cmd.args([
        "-I",
        "-c",
        "import importlib.metadata as m, sys; print(m.version('ziglang')); print('%d.%d.%d' % sys.version_info[:3])",
    ]);
    let mut out = Vec::new();
    let (st, tail) = pymode::run_step(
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
        return Err(format!("the new environment does not hold ziglang:\n{}", tail.join("\n")));
    }
    let version = out.first().cloned().unwrap_or_default();
    if version != ZIGLANG_VERSION {
        return Err(format!("the environment holds ziglang {version}, not {ZIGLANG_VERSION}; nothing was installed"));
    }
    crate::gpu::opencl::probe(&ziglang_command(&py))
        .map_err(|e| format!("ziglang's clang did not compile a test kernel:\n{e}"))?;
    pymode::check_cancel(cancel)?;
    Ok(OclState {
        enabled: true,
        env: env.to_string_lossy().into_owned(),
        ziglang_version: version,
        python_version: out.get(1).cloned().unwrap_or_else(|| sys.version.clone()),
        base_python: sys.path.to_string_lossy().into_owned(),
        created: util::unix_now(),
        env_bytes: util::dir_bytes(env),
        custom: Vec::new(),
    })
}

/// Delete every `env-*` folder except `keep` (errors ignored).
fn remove_other_envs(p: &Paths, keep: &Path) {
    let Ok(rd) = std::fs::read_dir(&p.root) else { return };
    for e in rd.flatten() {
        let path = e.path();
        if path != keep && path.is_dir() && e.file_name().to_string_lossy().starts_with("env-") {
            let _ = std::fs::remove_dir_all(&path);
        }
    }
}

// ------------------------------------------------------------ use existing

/// The compiler command for a path the user picked: a virtual environment
/// folder (its Python's ziglang), a Python interpreter (its ziglang), or a
/// clang executable.
pub fn command_for(path: &Path) -> Result<Vec<String>, String> {
    let path = expand_home(path);
    if path.is_dir() {
        let py = pymode::venv_python(&path);
        if py.exists() {
            return Ok(ziglang_command(&py));
        }
        for c in ["clang", "clang.exe"] {
            for d in [path.join("bin"), path.clone()] {
                if d.join(c).is_file() {
                    return Ok(vec![d.join(c).to_string_lossy().into_owned()]);
                }
            }
        }
        return Err(format!(
            "{} holds neither a Python environment nor a clang: choose a virtual environment with ziglang, a \
             Python with ziglang, or a clang with the SPIR-V target",
            path.display()
        ));
    }
    if !path.is_file() {
        return Err(format!("{}: no such file or folder", path.display()));
    }
    let name = path.file_name().map(|f| f.to_string_lossy().to_lowercase()).unwrap_or_default();
    // Absolute, but not resolved: a virtual environment's Python is a link.
    let abs = std::path::absolute(&path).unwrap_or(path.clone());
    if name.starts_with("python") || name == "py.exe" {
        Ok(ziglang_command(&abs))
    } else {
        Ok(vec![abs.to_string_lossy().into_owned()])
    }
}

/// `~/x` to the user's home (a path typed or pasted from the docs).
fn expand_home(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix("~/").or_else(|| s.strip_prefix("~\\")) {
        if let Some(h) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return PathBuf::from(h).join(rest);
        }
    }
    p.to_path_buf()
}

/// Use a compiler the user already has (see [`command_for`]): it must
/// compile a test kernel, then OpenCL support is on with it.
pub fn use_existing(path: &Path) -> Result<OclState, String> {
    use_existing_in(&Paths::from_env(), path)
}

/// [`use_existing`] for explicit locations.
pub fn use_existing_in(p: &Paths, path: &Path) -> Result<OclState, String> {
    let cmd = command_for(path)?;
    crate::gpu::opencl::probe(&cmd).map_err(|e| {
        let first = e.lines().next().unwrap_or("").to_string();
        let hint = if cmd.len() > 1 { " (is ziglang installed in it?)" } else { " (does it have the SPIR-V target?)" };
        format!("`{}` cannot compile OpenCL C to SPIR-V{hint}: {first}", cmd.join(" "))
    })?;
    let _lock = Lock::acquire_at(&p.root, &p.lock_file(), "OpenCL support")?;
    let mut s = state_in(p);
    s.enabled = true;
    s.custom = cmd;
    write_state(p, &s)?;
    Ok(s)
}

/// Stop using the compiler chosen with [`use_existing`]; OpenCL support
/// stays on with its environment, if there is one.
pub fn forget_chosen() -> Result<OclState, String> {
    forget_chosen_in(&Paths::from_env())
}

/// [`forget_chosen`] for explicit locations.
pub fn forget_chosen_in(p: &Paths) -> Result<OclState, String> {
    let _lock = Lock::acquire_at(&p.root, &p.lock_file(), "OpenCL support")?;
    let mut s = state_in(p);
    s.custom.clear();
    s.enabled = s.enabled && s.python().is_some();
    write_state(p, &s)?;
    Ok(s)
}

// ----------------------------------------------------------------- disable

/// Turn OpenCL support off. With `remove`, also delete the environments and
/// forget a chosen compiler.
pub fn disable(remove: bool) -> Result<(), String> {
    disable_in(&Paths::from_env(), remove)
}

/// [`disable`] for explicit locations.
pub fn disable_in(p: &Paths, remove: bool) -> Result<(), String> {
    let lock = Lock::acquire_at(&p.root, &p.lock_file(), "OpenCL support")?;
    let mut s = state_in(p);
    s.enabled = false;
    if !remove {
        return write_state(p, &s);
    }
    let mut failed = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&p.root) {
        for e in rd.flatten() {
            let path = e.path();
            if path.is_dir() && e.file_name().to_string_lossy().starts_with("env-") {
                if let Err(err) = std::fs::remove_dir_all(&path) {
                    failed.push(format!("{}: {err}", path.display()));
                }
            }
        }
    }
    let s = OclState::default();
    write_state(p, &s)?;
    drop(lock);
    let _ = std::fs::remove_dir(&p.root);
    if !failed.is_empty() {
        return Err(format!(
            "OpenCL support is off, but some files could not be removed (in use?):\n{}",
            failed.join("\n")
        ));
    }
    Ok(())
}

// ------------------------------------------------------------------ status

/// The compiler in use, described for a status view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Detected {
    pub command: Vec<String>,
    pub source: crate::gpu::opencl::CompilerSource,
    /// ziglang's version (for `python -m ziglang`), or clang's first
    /// `--version` line.
    pub version: Option<String>,
    /// The ziglang package's folder, or the clang executable.
    pub location: Option<String>,
    /// The size of `location` on disk (0 when unknown).
    pub bytes: u64,
}

/// Describe the compiler simpipe would use (a few short child processes:
/// call it off the UI thread).
pub fn detect() -> Result<Detected, String> {
    let c = crate::gpu::opencl::locate()?;
    let (version, location, bytes) = describe(&c.command);
    Ok(Detected { command: c.command, source: c.source, version, location, bytes })
}

/// The version, location and size of a compiler command.
pub fn describe(cmd: &[String]) -> (Option<String>, Option<String>, u64) {
    let never = AtomicBool::new(false);
    let mut out = Vec::new();
    let mut collect = |c: &mut std::process::Command| {
        let r = util::run_lines(c, Duration::from_secs(20), &never, &mut |l| {
            if let util::Line::Out(s) = l {
                out.push(s.trim().to_string());
            }
        });
        matches!(r, Ok(Ok(st)) if st.success())
    };
    if cmd.len() >= 3 && cmd[1] == "-m" && cmd[2] == "ziglang" {
        let mut c = util::command(Path::new(&cmd[0]));
        c.args([
            "-I",
            "-c",
            "import importlib.metadata as m, os, importlib.util as u\n\
             print(m.version('ziglang'))\nprint(os.path.dirname(u.find_spec('ziglang').origin))",
        ]);
        if collect(&mut c) {
            let loc = out.get(1).cloned();
            let bytes = loc.as_deref().map(|l| util::dir_bytes(Path::new(l))).unwrap_or(0);
            return (out.first().cloned(), loc, bytes);
        }
        return (None, None, 0);
    }
    let mut c = util::command(Path::new(&cmd[0]));
    c.args(&cmd[1..]).arg("--version");
    let ok = collect(&mut c);
    let version = if ok { out.first().cloned() } else { None };
    let loc = Some(cmd[0].clone());
    let bytes = std::fs::metadata(&cmd[0]).map(|m| m.len()).unwrap_or(0);
    (version, loc, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("simpipe-oclenv-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn missing_state_is_off_and_round_trips() {
        let p = Paths::under(tmp("state"));
        assert_eq!(state_in(&p), OclState::default());
        let s = OclState { enabled: true, custom: vec!["clang".into()], ..Default::default() };
        write_state(&p, &s).unwrap();
        assert_eq!(state_in(&p), s);
        // A bare name is looked up on PATH: it counts as present.
        assert_eq!(s.command(), Some((vec!["clang".to_string()], true)));
        std::fs::write(p.state_file(), "{oops").unwrap();
        assert!(!state_in(&p).enabled);
    }

    #[test]
    fn locations_follow_simpipe_home() {
        let p = Paths::under("/h");
        assert_eq!(p.root, PathBuf::from("/h/opencl"));
        assert_eq!(p.state_file(), PathBuf::from("/h/opencl-state.json"));
        assert_eq!(p.env_dir(), PathBuf::from(format!("/h/opencl/env-{ZIGLANG_VERSION}")));
    }

    #[test]
    fn picked_paths_become_commands() {
        let d = tmp("pick");
        // A virtual environment folder: its Python's ziglang.
        let venv = d.join("venv");
        let py = pymode::venv_python(&venv);
        std::fs::create_dir_all(py.parent().unwrap()).unwrap();
        std::fs::write(&py, "").unwrap();
        let c = command_for(&venv).unwrap();
        assert_eq!(c[1..], ["-m", "ziglang", "clang"]);
        assert_eq!(PathBuf::from(&c[0]), py);
        // A Python interpreter: its ziglang.
        assert_eq!(command_for(&py).unwrap()[1..], ["-m", "ziglang", "clang"]);
        // A clang: as is; a folder with bin/clang: that clang.
        let llvm = d.join("llvm");
        std::fs::create_dir_all(llvm.join("bin")).unwrap();
        std::fs::write(llvm.join("bin").join("clang"), "").unwrap();
        assert_eq!(command_for(&llvm).unwrap(), [llvm.join("bin").join("clang").to_string_lossy()]);
        assert_eq!(command_for(&llvm.join("bin").join("clang")).unwrap().len(), 1);
        // Nothing usable.
        assert!(command_for(&d.join("missing")).unwrap_err().contains("no such file"));
        let empty = d.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(command_for(&empty).unwrap_err().contains("neither"));
    }

    #[test]
    fn a_compiler_that_does_not_work_is_refused() {
        let d = tmp("refuse");
        let p = Paths::under(d.join("home"));
        let fake = d.join("notclang");
        std::fs::write(&fake, "").unwrap();
        let e = use_existing_in(&p, &fake).unwrap_err();
        assert!(e.contains("cannot compile OpenCL C"), "{e}");
        assert!(!p.state_file().exists(), "nothing recorded");
    }

    #[test]
    fn the_missing_message_offers_both_ways() {
        let m = missing_message();
        assert!(m.starts_with(crate::gpu::opencl::NO_COMPILER));
        assert!(m.contains("simpipe opencl enable"));
        assert!(m.contains(&format!("ziglang=={ZIGLANG_VERSION}")));
        assert!(m.contains("--use") && m.contains("SIMPIPE_CLANG"));
        assert!(m.contains(".spv kernels need no compiler"));
    }

    #[test]
    fn disable_keeps_or_removes() {
        let p = Paths::under(tmp("disable"));
        let env = p.env_dir();
        std::fs::create_dir_all(&env).unwrap();
        let s = OclState {
            enabled: true,
            env: env.to_string_lossy().into_owned(),
            ziglang_version: ZIGLANG_VERSION.into(),
            ..Default::default()
        };
        write_state(&p, &s).unwrap();
        disable_in(&p, false).unwrap();
        let off = state_in(&p);
        assert!(!off.enabled && off.env == s.env && env.exists());
        disable_in(&p, true).unwrap();
        assert_eq!(state_in(&p), OclState::default());
        assert!(!env.exists());
        assert!(!p.lock_file().exists());
    }
}
