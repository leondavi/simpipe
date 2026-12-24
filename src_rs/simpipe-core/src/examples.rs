//! Locating the bundled examples (prebuilt benchmarks, assembly programs,
//! GPU kernels) in a checkout or an installed copy, and resolving a bundled
//! program by name, so that `simpipe run coremark` works after installing.

use std::path::{Path, PathBuf};

/// The directory that contains `examples/`: `SIMPIPE_HOME` if set, else
/// searched upward from the executable and then from the current directory,
/// and last the locations the installers use.
/// The executable comes first so that an installed copy is not misled by an
/// unrelated `examples` folder where it was started (such as `~/examples`);
/// its ancestors also reach the root of a checkout (`target/release/..`), the
/// macOS app bundle's `Contents/Resources` and `<prefix>/share/simpipe`.
pub fn root() -> Option<PathBuf> {
    if let Some(h) = std::env::var_os("SIMPIPE_HOME").map(PathBuf::from) {
        if is_root(&h) {
            return Some(h);
        }
    }
    let mut starts = vec![];
    if let Ok(e) = std::env::current_exe() {
        starts.push(e.canonicalize().unwrap_or(e));
    }
    if let Ok(c) = std::env::current_dir() {
        starts.push(c);
    }
    find_root(&starts).or_else(|| installed().into_iter().find(|d| is_root(d)))
}

/// Where the installers put the examples, for programs that do not live next
/// to them (the Python package, a copied binary).
fn installed() -> Vec<PathBuf> {
    let home = std::env::var_os("HOME").filter(|h| !h.is_empty()).map(PathBuf::from);
    let mut v = vec![];
    // install.sh's tarball prefix without root: `$XDG_DATA_HOME` or
    // `~/.local`.
    if let Some(data) = std::env::var_os("XDG_DATA_HOME").filter(|d| !d.is_empty()) {
        v.push(PathBuf::from(data).join("simpipe"));
    }
    if let Some(h) = &home {
        v.push(h.join(".local/share/simpipe"));
    }
    // The .deb, the tarball as root, Homebrew (Apple silicon and Linux).
    v.extend(
        [
            "/usr/share/simpipe",
            "/usr/local/share/simpipe",
            "/opt/homebrew/share/simpipe",
            "/home/linuxbrew/.linuxbrew/share/simpipe",
        ]
        .map(PathBuf::from),
    );
    if cfg!(target_os = "macos") {
        v.push(PathBuf::from("/Applications/simpipe.app/Contents/Resources"));
        if let Some(h) = &home {
            v.push(h.join("Applications/simpipe.app/Contents/Resources"));
        }
    }
    // The Windows installer (install.ps1) unpacks the release zip here.
    if cfg!(windows) {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            v.push(PathBuf::from(local).join("simpipe"));
        }
    }
    v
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
            for root in [a.to_path_buf(), a.join("Resources"), a.join("share").join("simpipe")] {
                if is_root(&root) {
                    return Some(root);
                }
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
    if name.is_empty() || name.starts_with('/') || name.contains("..") {
        return None;
    }
    let name = name.strip_prefix("./").unwrap_or(name);
    let name = name.strip_prefix("examples/").unwrap_or(name);
    let ex = root.join("examples");
    [ex.join("bin").join("riscv").join(name), ex.join("bin").join(name), ex.join("riscv").join(name), ex.join(name)]
        .into_iter()
        .find(|p| p.is_file())
}

/// [`resolve_in`] the examples [`root`].
pub fn resolve(name: &str) -> Option<PathBuf> {
    resolve_in(&root()?, name)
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
        for d in ["/usr/share/simpipe", "/usr/local/share/simpipe", "/opt/homebrew/share/simpipe"] {
            assert!(dirs.contains(&PathBuf::from(d)), "{d}");
        }
        if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
            // install.sh without root: the tarball under ~/.local.
            assert!(dirs.contains(&PathBuf::from(home).join(".local/share/simpipe")));
        }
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
