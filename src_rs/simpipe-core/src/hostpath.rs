//! Host file paths on Windows, macOS and Linux.
//!
//! Most of simpipe uses `std::path` and needs nothing more. This module
//! holds the few places where the host systems differ in ways that matter:
//!
//! * Windows' `canonicalize` returns verbatim paths (`\\?\C:\...`), which
//!   are awkward to show, and which take every `/` literally when joined
//!   with a relative path such as `examples/bin`. [`simplify`] removes the
//!   prefix whenever the path means the same without it, and
//!   [`canonicalize`] combines both.
//! * Windows reserves device names (`CON`, `NUL`, `COM1`, ...) in every
//!   directory and forbids some characters in file names
//!   ([`windows_reserved`], [`windows_file_name`]), which matters when guest
//!   files with POSIX names are written to the host (`--out-dir`).
//!
//! The functions that inspect text take the rules of the system as an
//! argument where possible, so the Windows rules are tested on every host.

use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// Whether the file name of `path` ends in the extension `ext` (given
/// without the dot), ignoring ASCII case: `Machine.TOML` is a TOML file, as
/// Windows and macOS see it.
pub fn has_extension(path: impl AsRef<Path>, ext: &str) -> bool {
    path.as_ref().extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

/// The longest path that every Windows API accepts without the verbatim
/// prefix (`MAX_PATH` less the terminating NUL).
const WINDOWS_MAX_PATH: usize = 259;

/// `path` without the verbatim prefix (`\\?\C:\...` becomes `C:\...` and
/// `\\?\UNC\server\share\...` becomes `\\server\share\...`) when the result
/// names the same file; anything else unchanged. Only Windows paths have the
/// prefix, so on other systems this returns `path` as it is.
pub fn simplify(path: PathBuf) -> PathBuf {
    if !cfg!(windows) {
        return path;
    }
    match path.to_str().and_then(simplify_verbatim) {
        Some(s) => PathBuf::from(s),
        None => path,
    }
}

/// `std::fs::canonicalize`, [`simplify`]d: an absolute path with symbolic
/// links resolved, written the way people and other programs expect it.
pub fn canonicalize(path: &Path) -> std::io::Result<PathBuf> {
    std::fs::canonicalize(path).map(simplify)
}

/// The text of a Windows verbatim path without its prefix, if the path
/// means the same without it: every component is a valid ordinary name (not
/// `.` or `..`, no reserved device name, no character Windows forbids, no
/// trailing dot or space), no `/` (literal in a verbatim path) and short
/// enough for every API. `None` when the prefix must stay or is absent.
pub fn simplify_verbatim(s: &str) -> Option<String> {
    let (head, rest) = if let Some(r) = s.strip_prefix(r"\\?\UNC\") {
        // \\?\UNC\server\share\rest: the server and share are components too.
        ("\\\\".to_string(), r)
    } else {
        let r = s.strip_prefix(r"\\?\")?;
        let b = r.as_bytes();
        if b.len() < 3 || !b[0].is_ascii_alphabetic() || b[1] != b':' || b[2] != b'\\' {
            return None;
        }
        (r[..3].to_string(), &r[3..])
    };
    if rest.contains('/') {
        return None;
    }
    let parts: Vec<&str> = rest.split('\\').collect();
    let unc = head == "\\\\";
    // A UNC path needs at least its server and share.
    if unc && (parts.len() < 2 || parts[0].is_empty() || parts[1].is_empty()) {
        return None;
    }
    for (i, p) in parts.iter().enumerate() {
        // `C:\` itself ends in an empty component, and so does a trailing
        // separator; an empty component elsewhere is a doubled separator.
        if p.is_empty() && i + 1 == parts.len() {
            continue;
        }
        if windows_file_name(p).is_err() {
            return None;
        }
    }
    let out = format!("{head}{rest}");
    (out.encode_utf16().count() <= WINDOWS_MAX_PATH).then_some(out)
}

/// Whether `name` is one of the device names Windows reserves in every
/// directory, alone or with an extension (`NUL`, `con.txt`, `COM1.log`),
/// in any case and ignoring trailing spaces before the extension.
pub fn windows_reserved(name: &str) -> bool {
    let base = name.split('.').next().unwrap_or("").trim_end_matches(' ');
    let up = base.to_ascii_uppercase();
    match up.as_str() {
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$" => true,
        _ => {
            let (stem, digit) = match up.char_indices().last() {
                Some((i, c)) => (&up[..i], c),
                None => return false,
            };
            matches!(stem, "COM" | "LPT") && matches!(digit, '0'..='9' | '¹' | '²' | '³')
        }
    }
}

/// Why `name` cannot be a file or directory name on Windows, if it cannot.
pub fn windows_file_name(name: &str) -> Result<(), &'static str> {
    if name.is_empty() {
        return Err("an empty name");
    }
    if matches!(name, "." | "..") {
        return Err("a relative name");
    }
    if let Some(c) = name.chars().find(|&c| windows_forbidden(c)) {
        return Err(if c < ' ' { "a control character" } else { "a character Windows does not allow (<>:\"/\\|?*)" });
    }
    if name.ends_with(['.', ' ']) {
        return Err("a trailing dot or space");
    }
    if windows_reserved(name) {
        return Err("a reserved device name");
    }
    Ok(())
}

/// A character Windows does not allow in a file name.
pub fn windows_forbidden(c: char) -> bool {
    c < ' ' || matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')
}

/// A file name that Windows accepts for the POSIX file name `name` (which
/// must not be empty, `.` or `..`, nor contain `/` or NUL): `name` itself
/// when it is valid, else with each forbidden character and a trailing dot
/// or space written as `%XX` (its code in hex) and `_` added after the base
/// of a reserved device name (`con.txt` becomes `con_.txt`). Distinct names
/// may map to the same result (`a:` and `a%3A`); callers that write several
/// files check for that.
pub fn windows_file_name_for(name: &str) -> Cow<'_, str> {
    if windows_file_name(name).is_ok() {
        return Cow::Borrowed(name);
    }
    let mut out = String::with_capacity(name.len() + 4);
    let n = name.chars().count();
    for (i, c) in name.chars().enumerate() {
        if windows_forbidden(c) || (i + 1 == n && matches!(c, '.' | ' ')) {
            out.push_str(&format!("%{:02X}", c as u32));
        } else {
            out.push(c);
        }
    }
    if windows_reserved(&out) {
        let cut = out.find('.').unwrap_or(out.len());
        out.insert(cut, '_');
    }
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verbatim_paths_lose_their_prefix_when_it_changes_nothing() {
        let s = |p: &str| simplify_verbatim(p);
        assert_eq!(s(r"\\?\C:\Users\Dana\simpipe\simpipe.exe").as_deref(), Some(r"C:\Users\Dana\simpipe\simpipe.exe"));
        assert_eq!(s(r"\\?\d:\").as_deref(), Some(r"d:\"));
        assert_eq!(s(r"\\?\C:\Users\José Müller\AppData").as_deref(), Some(r"C:\Users\José Müller\AppData"));
        assert_eq!(s(r"\\?\C:\Program Files\simpipe").as_deref(), Some(r"C:\Program Files\simpipe"));
        assert_eq!(s(r"\\?\UNC\server\share\dir\f.txt").as_deref(), Some(r"\\server\share\dir\f.txt"));
        // The prefix is needed, or there is none.
        for keep in [
            r"\\?\C:\a\con",
            r"\\?\C:\a\nul.txt",
            r"\\?\C:\a\b.",
            r"\\?\C:\a\b ",
            r"\\?\C:\a\..\b",
            r"\\?\C:\a\.\b",
            r"\\?\C:\a/b",
            r"\\?\C:\a\\b",
            r"\\?\C:\a\b?c",
            r"\\?\Volume{0b2f6a6e-0000-0000-0000-100000000000}\x",
            r"\\?\UNC\server",
            r"\\?\C:",
            r"\\.\COM1",
            r"C:\Users\x",
            "/usr/local/share/simpipe",
            "",
        ] {
            assert_eq!(s(keep), None, "{keep}");
        }
        let long = format!(r"\\?\C:\{}", "d\\".repeat(200));
        assert_eq!(s(&long), None, "longer than MAX_PATH");
    }

    #[test]
    fn simplify_only_touches_windows_paths() {
        let p = PathBuf::from("/opt/simpipe/examples");
        assert_eq!(simplify(p.clone()), p);
        let v = PathBuf::from(r"\\?\C:\simpipe");
        assert_eq!(simplify(v.clone()), if cfg!(windows) { PathBuf::from(r"C:\simpipe") } else { v });
    }

    #[test]
    fn canonicalize_gives_a_path_that_joins_with_forward_slashes() {
        let dir = std::env::temp_dir().join(format!("simpipe-hostpath-{} dir é", std::process::id()));
        std::fs::create_dir_all(dir.join("examples").join("bin")).unwrap();
        let c = canonicalize(&dir).unwrap();
        assert!(!c.to_string_lossy().starts_with(r"\\?\"), "{}", c.display());
        // A verbatim path would take the slash literally and miss the folder.
        assert!(c.join("examples/bin").is_dir());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn extensions_ignore_case() {
        assert!(has_extension("cfg/Machine.TOML", "toml"));
        assert!(has_extension(r"C:\Users\x\a.Toml", "toml"));
        assert!(has_extension("a.json", "json"));
        assert!(!has_extension("a.json", "toml"));
        assert!(!has_extension("toml", "toml"));
        assert!(!has_extension("a.toml.bak", "toml"));
    }

    #[test]
    fn reserved_device_names() {
        for r in
            ["CON", "con", "Prn", "aux", "NUL", "nul.txt", "COM1", "com9.log", "LPT0", "lpt¹", "CON .txt", "conin$"]
        {
            assert!(windows_reserved(r), "{r}");
        }
        for ok in ["CONSOLE", "con_", "COM", "COM10", "LPT", "xnul", "nul_.txt", "file.con", ""] {
            assert!(!windows_reserved(ok), "{ok}");
        }
    }

    #[test]
    fn posix_names_map_onto_valid_windows_names() {
        let m = |n: &str| windows_file_name_for(n).into_owned();
        assert_eq!(m("result.txt"), "result.txt");
        assert_eq!(m("naïve résumé.txt"), "naïve résumé.txt");
        assert_eq!(m("a:b"), "a%3Ab");
        assert_eq!(m(r#"<>:"\|?*"#), "%3C%3E%3A%22%5C%7C%3F%2A");
        assert_eq!(m("tab\there"), "tab%09here");
        assert_eq!(m("trailing."), "trailing%2E");
        assert_eq!(m("trailing "), "trailing%20");
        assert_eq!(m("CON"), "CON_");
        assert_eq!(m("nul.txt"), "nul_.txt");
        assert_eq!(m("com1.tar.gz"), "com1_.tar.gz");
        assert_eq!(m("aux:1"), "aux%3A1", "no longer reserved once encoded");
        for n in ["result.txt", "a:b", "CON", "nul.txt", "x.", "<>", "lpt3 .c", "\u{1}"] {
            assert!(windows_file_name(&m(n)).is_ok(), "{n} -> {}", m(n));
        }
    }
}
