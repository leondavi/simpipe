//! Records the source revision (`git rev-parse --short=12 HEAD`) as
//! `SIMPIPE_GIT_HASH`, empty when building outside a git checkout.

use std::path::{Path, PathBuf};
use std::process::Command;

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").current_dir(dir).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".into()));
    let hash = git(&dir, &["rev-parse", "--short=12", "HEAD"]).unwrap_or_default();
    // Rebuild when HEAD moves: HEAD itself, the branch it points to and the packed refs.
    let mut watch = vec!["HEAD".to_string(), "packed-refs".to_string()];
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
    println!("cargo:rustc-env=SIMPIPE_GIT_HASH={hash}");
}
