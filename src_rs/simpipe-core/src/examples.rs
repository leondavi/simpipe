//! Locating the bundled examples (prebuilt benchmarks, assembly programs,
//! GPU kernels) in a checkout or an installed copy, and resolving a bundled
//! program by name, so that `simpipe run coremark` works after installing.

use std::path::{Path, PathBuf};

/// The directory that contains `examples/`: `SIMPIPE_EXAMPLES` if set (or,
/// as before it existed, `SIMPIPE_HOME` when that folder holds the
/// examples), else searched upward from the executable and then from the
/// current directory, and last the locations the installers use.
/// `SIMPIPE_HOME` is otherwise the user's data folder (Python environments,
/// saved architectures and programs; see [`crate::pymode::Paths`]), so a
/// checkout is better named by `SIMPIPE_EXAMPLES`.
/// The executable comes first so that an installed copy is not misled by an
/// unrelated `examples` folder where it was started (such as `~/examples`);
/// its ancestors also reach the root of a checkout (`target/release/..`), the
/// macOS app bundle's `Contents/Resources` and `<prefix>/share/simpipe`.
pub fn root() -> Option<PathBuf> {
    for var in ["SIMPIPE_EXAMPLES", "SIMPIPE_HOME"] {
        if let Some(h) = std::env::var_os(var).filter(|h| !h.is_empty()).map(PathBuf::from) {
            if is_root(&h) {
                return Some(h);
            }
        }
    }
    // The search below touches the file system a few dozen times: its
    // result is kept for the process (per current directory, which it
    // depends on).
    static FOUND: std::sync::Mutex<Option<(Option<PathBuf>, Option<PathBuf>)>> = std::sync::Mutex::new(None);
    let cwd = std::env::current_dir().ok();
    let mut found = FOUND.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((dir, root)) = found.as_ref() {
        if *dir == cwd && root.as_ref().is_none_or(|r| is_root(r)) {
            return root.clone();
        }
    }
    let root = search();
    *found = Some((cwd, root.clone()));
    root
}

/// [`root`]'s search, from the executable, the current directory and the
/// installers' locations.
fn search() -> Option<PathBuf> {
    let mut starts = vec![];
    if let Ok(e) = std::env::current_exe() {
        // Resolved, so that a symbolic link in a bin folder leads to the
        // installed tree; without Windows' `\\?\` prefix, so the paths
        // shown and joined from it work everywhere.
        starts.push(crate::hostpath::canonicalize(&e).unwrap_or(e));
    }
    if let Ok(c) = std::env::current_dir() {
        starts.push(c);
    }
    find_root(&starts).or_else(|| installed().into_iter().find_map(|d| candidates(&d).find(|r| is_root(r))))
}

/// Where the installers put the examples, for programs that do not live next
/// to them (the Python package, a copied binary), on this host.
fn installed() -> Vec<PathBuf> {
    let os = if cfg!(windows) {
        Os::Windows
    } else if cfg!(target_os = "macos") {
        Os::Mac
    } else {
        Os::Unix
    };
    installed_for(os, &|k| std::env::var_os(k))
}

/// The host systems whose installers [`installed_for`] knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Os {
    Windows,
    Mac,
    /// Linux and the other Unix systems.
    Unix,
}

/// Where the installers of `os` put the examples, with the environment
/// variables read through `env` (so every system is tested on any host).
fn installed_for(os: Os, env: &dyn Fn(&str) -> Option<std::ffi::OsString>) -> Vec<PathBuf> {
    let var = |k: &str| env(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let mut v = vec![];
    if os == Os::Windows {
        // install.ps1 unpacks the release zip into %LOCALAPPDATA%\simpipe;
        // the setup program installs per user into %LOCALAPPDATA%\Programs\simpipe,
        // or for all users into %ProgramFiles%\simpipe.
        if let Some(local) = var("LOCALAPPDATA") {
            v.push(local.join("simpipe"));
            v.push(local.join("Programs").join("simpipe"));
        }
        if let Some(pf) = var("ProgramFiles").or_else(|| var("ProgramW6432")) {
            v.push(pf.join("simpipe"));
        }
        return v;
    }
    let home = var("HOME");
    // install.sh's tarball prefix without root: `$XDG_DATA_HOME` or
    // `~/.local`.
    if let Some(data) = var("XDG_DATA_HOME") {
        v.push(data.join("simpipe"));
    }
    if let Some(h) = &home {
        v.push(h.join(".local/share/simpipe"));
    }
    // The .deb, the tarball as root, Homebrew (Apple silicon and Linux).
    v.extend(["/usr/share/simpipe", "/usr/local/share/simpipe", "/opt/homebrew/share/simpipe"].map(PathBuf::from));
    // Linuxbrew lives on Linux only: on macOS `/home` is an automount, and
    // looking there costs milliseconds.
    if os == Os::Unix {
        v.push(PathBuf::from("/home/linuxbrew/.linuxbrew/share/simpipe"));
    }
    if os == Os::Mac {
        v.push(PathBuf::from("/Applications/simpipe.app/Contents/Resources"));
        if let Some(h) = &home {
            v.push(h.join("Applications/simpipe.app/Contents/Resources"));
        }
    }
    v
}

/// The directories at `a` that may hold the examples: `a` itself (a
/// checkout, the Windows folder), `a/Resources` (the macOS app bundle) and
/// `a/share/simpipe` (a Unix prefix).
fn candidates(a: &Path) -> impl Iterator<Item = PathBuf> {
    [a.to_path_buf(), a.join("Resources"), a.join("share").join("simpipe")].into_iter()
}

/// A directory holds simpipe's examples if it has `examples/bin`, the
/// bundled benchmarks (a bare `examples` folder could be anything).
pub fn is_root(dir: &Path) -> bool {
    dir.join("examples").join("bin").is_dir()
}

/// The first examples root at or above any of `starts`, in order.
pub fn find_root(starts: &[PathBuf]) -> Option<PathBuf> {
    for s in starts {
        for a in s.ancestors().take(8) {
            if let Some(root) = candidates(a).find(|r| is_root(r)) {
                return Some(root);
            }
        }
    }
    None
}

/// A bundled program named `name` under `root`: a prebuilt benchmark
/// (`coremark`, RISC-V first; `x86/coremark` for the x86-64 build), a
/// bundled assembly program (`dep_chain.s`), or a path as it is written from
/// the root of a checkout (`examples/bin/riscv/coremark`), so commands from
/// the documentation work from any directory.
pub fn resolve_in(root: &Path, name: &str) -> Option<PathBuf> {
    // `/` separates the parts on every system, and `\` too (no bundled name
    // has one), so `x86\coremark` works in a Windows shell. Each part is
    // joined on its own: a Windows root may be a verbatim path, where a `/`
    // inside a part would be taken literally.
    let name = name.replace('\\', "/");
    let name = name.strip_prefix("./").unwrap_or(&name);
    let name = name.strip_prefix("examples/").unwrap_or(name);
    let parts: Vec<&str> = name.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    // Names stay inside the examples: no absolute paths, drive letters
    // (`C:`) or parent directories.
    if name.starts_with('/') || parts.is_empty() || parts.iter().any(|p| *p == ".." || p.contains(':')) {
        return None;
    }
    let under = |base: PathBuf| parts.iter().fold(base, |p, c| p.join(c));
    let ex = root.join("examples");
    [ex.join("bin").join("riscv"), ex.join("bin"), ex.join("riscv"), ex.clone()]
        .into_iter()
        .map(under)
        .find(|p| p.is_file())
}

/// [`resolve_in`] the examples [`root`].
pub fn resolve(name: &str) -> Option<PathBuf> {
    resolve_in(&root()?, name)
}

/// A GPU kernel or launch plan given as `name` that is not a file here:
/// the bundled example of that name, under `examples/`, `examples/gpu/` or
/// `examples/gpu/plans/` (`gpu/plans/tp-md.toml`, `opencl/saxpy.cl`,
/// `overlap.toml`, `examples/gpu/saxpy.simt` all work from any folder).
/// None when `name` is a file here or no example has that name.
pub fn resolve_gpu(name: &str) -> Option<PathBuf> {
    if name.is_empty() || Path::new(name).exists() {
        return None;
    }
    let root = root()?;
    resolve_in(&root, name)
        .or_else(|| resolve_in(&root, &format!("gpu/{name}")))
        .or_else(|| resolve_in(&root, &format!("gpu/plans/{name}")))
}

/// The names of the bundled benchmarks under `root` (RISC-V builds).
pub fn benchmarks_in(root: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(root.join("examples").join("bin").join("riscv"))
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| e.path().is_file())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_where_every_installer_puts_the_examples() {
        let dirs = installed();
        if cfg!(windows) {
            if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
                assert!(dirs.contains(&PathBuf::from(local).join("simpipe")));
            }
            return;
        }
        for d in ["/usr/share/simpipe", "/usr/local/share/simpipe", "/opt/homebrew/share/simpipe"] {
            assert!(dirs.contains(&PathBuf::from(d)), "{d}");
        }
        if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
            // install.sh without root: the tarball under ~/.local.
            assert!(dirs.contains(&PathBuf::from(home).join(".local/share/simpipe")));
        }
    }

    /// An environment with the variables `vars`, for [`installed_for`].
    fn env_of(vars: &[(&str, &str)]) -> impl Fn(&str) -> Option<std::ffi::OsString> {
        let vars: Vec<(String, String)> = vars.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        move |k| vars.iter().find(|(n, _)| n == k).map(|(_, v)| v.into())
    }

    #[test]
    fn windows_installers_are_found_from_the_environment() {
        let env = env_of(&[
            ("LOCALAPPDATA", r"C:\Users\José Müller\AppData\Local"),
            ("ProgramFiles", r"C:\Program Files"),
            ("HOME", "/should/not/matter"),
        ]);
        let local = PathBuf::from(r"C:\Users\José Müller\AppData\Local");
        assert_eq!(
            installed_for(Os::Windows, &env),
            vec![
                local.join("simpipe"),
                local.join("Programs").join("simpipe"),
                PathBuf::from(r"C:\Program Files").join("simpipe")
            ]
        );
        // An empty or missing variable adds nothing.
        assert!(installed_for(Os::Windows, &env_of(&[("LOCALAPPDATA", "")])).is_empty());
        assert_eq!(
            installed_for(Os::Windows, &env_of(&[("ProgramW6432", r"D:\Apps")])),
            vec![PathBuf::from(r"D:\Apps").join("simpipe")]
        );
    }

    #[test]
    fn unix_installers_are_found_from_the_environment() {
        let env = env_of(&[("HOME", "/home/dana"), ("XDG_DATA_HOME", "/data")]);
        let linux = installed_for(Os::Unix, &env);
        assert_eq!(linux[0], PathBuf::from("/data/simpipe"));
        assert_eq!(linux[1], PathBuf::from("/home/dana/.local/share/simpipe"));
        assert!(linux.contains(&PathBuf::from("/usr/share/simpipe")));
        assert!(!linux.iter().any(|d| d.to_string_lossy().contains(".app")));
        let mac = installed_for(Os::Mac, &env);
        assert!(mac.contains(&PathBuf::from("/Applications/simpipe.app/Contents/Resources")));
        assert!(mac.contains(&PathBuf::from("/home/dana/Applications/simpipe.app/Contents/Resources")));
        // Linuxbrew on Linux only (macOS's /home is an automount).
        assert!(linux.iter().any(|d| d.starts_with("/home/linuxbrew")));
        assert!(!mac.iter().any(|d| d.starts_with("/home/linuxbrew")));
    }

    /// The examples are found once per process: later lookups (every
    /// `Simulator(path)`, `simpipe run NAME`) cost next to nothing.
    #[test]
    fn the_examples_root_is_found_once() {
        let first = root();
        let t0 = std::time::Instant::now();
        for _ in 0..100 {
            assert_eq!(root(), first);
        }
        let each = t0.elapsed() / 100;
        // A search touches the file system dozens of times (milliseconds
        // on an automounted /home); a cached lookup takes microseconds.
        assert!(each < std::time::Duration::from_millis(2), "{each:?} per lookup");
    }

    #[test]
    fn names_resolve_with_either_separator_and_stay_inside() {
        let t = std::env::temp_dir().join(format!("simpipe-examples-sep-{} é", std::process::id()));
        let _ = std::fs::remove_dir_all(&t);
        let ex = t.join("examples");
        for d in ["bin/riscv", "bin/x86", "riscv", "gpu"] {
            std::fs::create_dir_all(ex.join(d)).unwrap();
        }
        std::fs::write(ex.join("bin/riscv/coremark"), b"").unwrap();
        std::fs::write(ex.join("bin/x86/coremark"), b"").unwrap();
        std::fs::write(ex.join("gpu/saxpy.simt"), b"").unwrap();
        let x86 = ex.join("bin").join("x86").join("coremark");
        assert_eq!(resolve_in(&t, "x86/coremark"), Some(x86.clone()));
        assert_eq!(resolve_in(&t, r"x86\coremark"), Some(x86.clone()));
        assert_eq!(resolve_in(&t, r".\examples\bin\x86\coremark"), Some(x86.clone()));
        assert_eq!(resolve_in(&t, "gpu//saxpy.simt"), Some(ex.join("gpu").join("saxpy.simt")));
        for bad in [r"C:\Windows\notepad.exe", "C:/x", r"\\server\share\x", "/etc/passwd", r"..\..\x", "", "/", "."] {
            assert_eq!(resolve_in(&t, bad), None, "{bad}");
        }
        // The canonical root, as `root()` makes it from the executable.
        let canon = crate::hostpath::canonicalize(&t).unwrap();
        assert_eq!(resolve_in(&canon, "x86/coremark").map(|p| p.is_file()), Some(true));
        let _ = std::fs::remove_dir_all(&t);
    }

    /// Windows' own `canonicalize` gives a verbatim root (`\\?\C:\...`),
    /// where a `/` joined in would be taken literally.
    #[cfg(windows)]
    #[test]
    fn names_resolve_under_a_verbatim_root() {
        let t = std::env::temp_dir().join(format!("simpipe-examples-verbatim-{}", std::process::id()));
        std::fs::create_dir_all(t.join("examples/bin/x86")).unwrap();
        std::fs::write(t.join("examples/bin/x86/coremark"), b"").unwrap();
        let verbatim = std::fs::canonicalize(&t).unwrap();
        assert!(verbatim.to_string_lossy().starts_with(r"\\?\"));
        assert!(is_root(&verbatim));
        assert!(resolve_in(&verbatim, "x86/coremark").is_some());
        assert!(resolve_in(&verbatim, "examples/bin/x86/coremark").is_some());
        let _ = std::fs::remove_dir_all(&t);
    }

    #[test]
    fn finds_the_installed_copy_first_and_needs_the_benchmarks() {
        let t = std::env::temp_dir().join(format!("simpipe-examples-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&t);
        let mk = |p: &str| std::fs::create_dir_all(t.join(p)).unwrap();
        // An app bundle, a /usr-style prefix, and a home folder that has an
        // unrelated `examples` folder.
        mk("simpipe.app/Contents/MacOS");
        mk("simpipe.app/Contents/Resources/examples/bin/riscv");
        mk("usr/bin");
        mk("usr/share/simpipe/examples/bin/riscv");
        mk("usr/share/simpipe/examples/bin/x86");
        mk("usr/share/simpipe/examples/riscv");
        mk("home/examples");
        let exe_mac = t.join("simpipe.app/Contents/MacOS/simpipe-ui");
        let exe_deb = t.join("usr/bin/simpipe");
        let home = t.join("home");
        assert_eq!(find_root(&[exe_mac, home.clone()]), Some(t.join("simpipe.app/Contents/Resources")));
        let root = find_root(&[exe_deb, home.clone()]).unwrap();
        assert_eq!(root, t.join("usr/share/simpipe"));
        assert!(!is_root(&home));

        let ex = root.join("examples");
        std::fs::write(ex.join("bin/riscv/coremark"), b"").unwrap();
        std::fs::write(ex.join("bin/x86/coremark"), b"").unwrap();
        std::fs::write(ex.join("riscv/dep_chain.s"), b"").unwrap();
        assert_eq!(resolve_in(&root, "coremark"), Some(ex.join("bin/riscv/coremark")));
        assert_eq!(resolve_in(&root, "x86/coremark"), Some(ex.join("bin/x86/coremark")));
        assert_eq!(resolve_in(&root, "dep_chain.s"), Some(ex.join("riscv/dep_chain.s")));
        assert_eq!(resolve_in(&root, "examples/bin/riscv/coremark"), Some(ex.join("bin/riscv/coremark")));
        assert_eq!(resolve_in(&root, "examples/riscv/dep_chain.s"), Some(ex.join("riscv/dep_chain.s")));
        assert_eq!(resolve_in(&root, "nope"), None);
        assert_eq!(resolve_in(&root, "../../etc/passwd"), None);
        assert_eq!(benchmarks_in(&root), vec!["coremark".to_string()]);
        let _ = std::fs::remove_dir_all(&t);
    }
}
