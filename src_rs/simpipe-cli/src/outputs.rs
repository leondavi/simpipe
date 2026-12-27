//! Output files and directories of the command line. Every output a command
//! names is checked before anything is simulated, so a mistyped folder or a
//! read-only location fails at once instead of after a long run; after the
//! run, every output is written even when one of them fails, and the error
//! names each output that could not be written.

use std::path::{Path, PathBuf};

use simpipe_core::SimError;

fn refuse(flag: &str, path: &str, why: impl std::fmt::Display) -> SimError {
    SimError::Other(format!("cannot write {flag} {path}: {why}"))
}

/// The folder a file `p` would be created in (`.` for a bare file name).
fn parent_dir(p: &Path) -> PathBuf {
    match p.parent() {
        Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

/// Whether files can be created in the existing directory `dir`: a probe
/// file is created and removed again (the only check that holds for
/// permissions, read-only file systems and access-control lists alike).
fn creatable_in(dir: &Path) -> std::io::Result<()> {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0);
    for _ in 0..16 {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let probe = dir.join(format!(".simpipe-write-check-{}-{n}", std::process::id()));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&probe) {
            Ok(f) => {
                drop(f);
                let _ = std::fs::remove_file(&probe);
                return Ok(());
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Whether a path is missing: it does not exist, or a folder on its way is
/// a file (then the walk up to its parent says which).
fn missing(e: &std::io::Error) -> bool {
    matches!(e.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory)
}

/// Whether `path` ends in a path separator (`out/`): it names a directory.
fn names_dir(path: &str) -> bool {
    path.ends_with('/') || (cfg!(windows) && path.ends_with('\\'))
}

/// Check that the output file `path` of option `flag` can be written: `-`
/// (standard output) always can; otherwise the path must not be a
/// directory, an existing file must be writable (it is not changed here),
/// and the folder of a new file must exist and accept new files.
pub fn check_file(flag: &str, path: &str) -> Result<(), SimError> {
    if path == "-" {
        return Ok(());
    }
    if path.is_empty() {
        return Err(SimError::Config(format!("{flag} needs a file name (or `-` for standard output)")));
    }
    if names_dir(path) {
        return Err(refuse(flag, path, "it names a directory; give a file name"));
    }
    let p = Path::new(path);
    match std::fs::metadata(p) {
        Ok(m) if m.is_dir() => Err(refuse(flag, path, "it is a directory; give a file name")),
        // Appending opens the file for writing without truncating it.
        Ok(_) => std::fs::OpenOptions::new().append(true).open(p).map(drop).map_err(|e| refuse(flag, path, e)),
        Err(e) if missing(&e) => {
            let dir = parent_dir(p);
            match std::fs::metadata(&dir) {
                Ok(m) if m.is_dir() => creatable_in(&dir)
                    .map_err(|e| refuse(flag, path, format!("cannot create files in {}: {e}", dir.display()))),
                Ok(_) => Err(refuse(flag, path, format!("{} is not a directory", dir.display()))),
                Err(_) => Err(refuse(flag, path, format!("the folder {} does not exist", dir.display()))),
            }
        }
        Err(e) => Err(refuse(flag, path, e)),
    }
}

/// [`check_file`] for an optional output.
pub fn check_opt(flag: &str, path: &Option<String>) -> Result<(), SimError> {
    match path {
        Some(p) => check_file(flag, p),
        None => Ok(()),
    }
}

/// Check that the output directory `dir` of option `flag` can be written:
/// an existing one must be a directory that accepts new files; a new one is
/// created with its missing parents, so the nearest folder that exists must
/// accept new files.
pub fn check_dir(flag: &str, dir: &str) -> Result<(), SimError> {
    if dir.is_empty() || dir == "-" {
        return Err(SimError::Config(format!("{flag} needs a directory")));
    }
    let mut p = Path::new(dir).to_path_buf();
    loop {
        match std::fs::metadata(&p) {
            Ok(m) if m.is_dir() => {
                return creatable_in(&p)
                    .map_err(|e| refuse(flag, dir, format!("cannot create files in {}: {e}", p.display())));
            }
            Ok(_) => return Err(refuse(flag, dir, format!("{} is not a directory", p.display()))),
            Err(e) if missing(&e) => {}
            Err(e) => return Err(refuse(flag, dir, e)),
        }
        let up = match p.parent() {
            Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
            _ => PathBuf::from("."),
        };
        if up == p {
            return Err(refuse(flag, dir, format!("{} does not exist", p.display())));
        }
        p = up;
    }
}

/// [`check_dir`] for an optional output directory.
pub fn check_dir_opt(flag: &str, dir: &Option<String>) -> Result<(), SimError> {
    match dir {
        Some(d) => check_dir(flag, d),
        None => Ok(()),
    }
}

/// The outputs of a finished run: each is written even when an earlier one
/// failed; [`Writes::finish`] then reports every failure.
#[derive(Default)]
pub struct Writes {
    failed: Vec<String>,
}

impl Writes {
    /// Write `text` to `path` (`-`: standard output); true when it worked.
    pub fn file(&mut self, path: &str, text: &str) -> bool {
        self.keep(crate::write_output(path, text)).is_some()
    }

    /// Keep the result of another output (an `--out-dir` tree, a binary
    /// file): its value, or `None` with the error recorded.
    pub fn keep<T>(&mut self, r: Result<T, SimError>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e) => {
                self.failed.push(e.to_string());
                None
            }
        }
    }

    /// The error naming every output that could not be written.
    pub fn error(&self) -> Option<SimError> {
        match self.failed.as_slice() {
            [] => None,
            [one] => Some(SimError::Other(one.clone())),
            many => Some(SimError::Other(format!(
                "{} outputs could not be written (the others were):\n  {}",
                many.len(),
                many.join("\n  ")
            ))),
        }
    }

    /// `Ok` when every output was written, else [`Writes::error`].
    pub fn finish(self) -> Result<(), SimError> {
        self.error().map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("simpipe-outputs-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn files_are_checked_without_leaving_anything_behind() {
        let d = scratch("files");
        let s = |p: &Path| p.to_string_lossy().into_owned();
        check_file("--json", "-").unwrap();
        check_file("--json", &s(&d.join("new.json"))).unwrap();
        assert!(std::fs::read_dir(&d).unwrap().next().is_none(), "the check leaves no file");
        std::fs::write(d.join("old.json"), "keep").unwrap();
        check_file("--json", &s(&d.join("old.json"))).unwrap();
        assert_eq!(std::fs::read_to_string(d.join("old.json")).unwrap(), "keep", "an existing file is unchanged");
        let e = check_file("--json", &s(&d.join("nodir/x.json"))).unwrap_err().to_string();
        assert!(e.contains("--json") && e.contains("does not exist"), "{e}");
        let e = check_file("--csv", &s(&d)).unwrap_err().to_string();
        assert!(e.contains("is a directory"), "{e}");
        let e = check_file("--csv", &format!("{}/", s(&d.join("sub")))).unwrap_err().to_string();
        assert!(e.contains("names a directory"), "{e}");
        let e = check_file("--json", &s(&d.join("old.json/x"))).unwrap_err().to_string();
        assert!(e.contains("not a directory"), "{e}");
        assert!(check_file("--json", "").is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn directories_may_be_new_below_a_folder_that_exists() {
        let d = scratch("dirs");
        let s = |p: &Path| p.to_string_lossy().into_owned();
        check_dir("--out-dir", &s(&d)).unwrap();
        check_dir("--out-dir", &s(&d.join("a/b/c"))).unwrap();
        assert!(!d.join("a").exists(), "the check creates nothing");
        std::fs::write(d.join("f"), "").unwrap();
        let e = check_dir("--out-dir", &s(&d.join("f/sub"))).unwrap_err().to_string();
        assert!(e.contains("not a directory"), "{e}");
        assert!(check_dir("--out-dir", "-").is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(unix)]
    #[test]
    fn read_only_folders_are_refused() {
        use std::os::unix::fs::PermissionsExt;
        let d = scratch("ro");
        let ro = d.join("ro");
        std::fs::create_dir(&ro).unwrap();
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555)).unwrap();
        let file = ro.join("x.json").to_string_lossy().into_owned();
        // Root may write anywhere: then there is nothing to refuse.
        if std::fs::write(ro.join("probe"), "").is_err() {
            let e = check_file("--json", &file).unwrap_err().to_string();
            assert!(e.contains("cannot create files"), "{e}");
            assert!(check_dir("--out-dir", &ro.join("sub").to_string_lossy()).is_err());
        }
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755)).unwrap();
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn every_failed_output_is_named() {
        let d = scratch("writes");
        let good = d.join("good.txt").to_string_lossy().into_owned();
        let bad1 = d.join("no/a.txt").to_string_lossy().into_owned();
        let bad2 = d.join("no/b.txt").to_string_lossy().into_owned();
        let mut w = Writes::default();
        assert!(!w.file(&bad1, "a"));
        assert!(w.file(&good, "g"));
        assert!(!w.file(&bad2, "b"));
        let e = w.finish().unwrap_err().to_string();
        assert!(e.starts_with("2 outputs could not be written"), "{e}");
        assert!(e.contains(&bad1) && e.contains(&bad2), "{e}");
        assert_eq!(std::fs::read_to_string(&good).unwrap(), "g", "the output after a failed one is written");
        assert!(Writes::default().finish().is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }
}
