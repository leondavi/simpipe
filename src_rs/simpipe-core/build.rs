//! Records the source revision for the result metadata and the version
//! string:
//! - `SIMPIPE_GIT_HASH`: `git rev-parse --short=12 HEAD`, empty when
//!   building outside a git checkout;
//! - `SIMPIPE_LONG_VERSION`: the package version, followed by the short hash
//!   (and `-dirty` with uncommitted changes) unless HEAD is exactly the
//!   release tag `v<version>`: `0.1.1` for a release, `0.1.1 (414d517)` for
//!   other revisions.

use std::path::{Path, PathBuf};
use std::process::Command;

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").current_dir(dir).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".into()));
    let version = std::env::var("CARGO_PKG_VERSION").unwrap_or_default();
    let hash = git(&dir, &["rev-parse", "--short=12", "HEAD"]).unwrap_or_default();
    // Rebuild when HEAD moves (HEAD itself, the branch it points to, the
    // packed refs), when tags or the index change, and when the sources
    // change (for `-dirty`).
    let mut watch = vec!["HEAD".to_string(), "packed-refs".to_string(), "index".to_string(), "refs/tags".to_string()];
    if let Some(r) = git(&dir, &["symbolic-ref", "-q", "HEAD"]) {
        watch.push(r);
    }
    for w in watch {
        if let Some(p) = git(&dir, &["rev-parse", "--git-path", &w]) {
            let p = if Path::new(&p).is_absolute() { PathBuf::from(p) } else { dir.join(p) };
            if p.exists() {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
    }
    let mut long = version.clone();
    if !hash.is_empty() {
        let tagged = git(&dir, &["tag", "--points-at", "HEAD"])
            .is_some_and(|tags| tags.lines().any(|t| t.trim() == format!("v{version}")));
        let dirty = git(&dir, &["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
        // This crate's sources (it is rebuilt when they change anyway) and,
        // once dirty, those of the other crates of the workspace, so that
        // `-dirty` follows the edits (watching them always would rebuild this
        // crate for every edit of the CLI or the GUI).
        let others = ["../simpipe-cli/src", "../simpipe-py/src", "../simpipe-ui/src"];
        for d in std::iter::once("src").chain(others.into_iter().filter(|_| dirty)) {
            if dir.join(d).exists() {
                println!("cargo:rerun-if-changed={d}");
            }
        }
        if !tagged || dirty {
            let short =
                git(&dir, &["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| hash[..7.min(hash.len())].into());
            long = format!("{version} ({short}{})", if dirty { "-dirty" } else { "" });
        }
    }
    println!("cargo:rustc-env=SIMPIPE_GIT_HASH={hash}");
    println!("cargo:rustc-env=SIMPIPE_LONG_VERSION={long}");
}
