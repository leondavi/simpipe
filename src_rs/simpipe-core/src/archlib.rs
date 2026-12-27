//! Architecture files: the built-in library and user architectures.
//!
//! An architecture file is an ordinary (usually partial) configuration file
//! with an optional `[arch]` metadata table ([`crate::config::ArchMeta`]).
//! The library is embedded in the crate; user architectures live in
//! `<simpipe home>/architectures` and in the directories of
//! `$SIMPIPE_ARCH_PATH`. The CLI (`-c NAME`), the desktop app and Python
//! discover them alike.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::config::{self, ArchMeta, SimConfig};
use crate::gpu::config::GpuConfig;

/// One embedded library file.
#[derive(Clone, Copy, Debug)]
pub struct LibEntry {
    pub name: &'static str,
    pub toml: &'static str,
}

macro_rules! lib {
    ($($name:literal),* $(,)?) => {
        &[$(LibEntry { name: $name, toml: include_str!(concat!("../architectures/", $name, ".toml")) }),*]
    };
}

/// The built-in library (embedded TOML files).
pub const LIBRARY: &[LibEntry] = lib![
    "teaching-5stage",
    "edge-dual",
    "smt4-barrel",
    "mobile-octa",
    "server-16c-mesh",
    "mac-soc",
    "mac-soc-py",
    "edu-matrix-gpu",
    "wide-cu-gpu",
    "tile-mma-gpu",
    "tile-mma-gpu-py",
];

/// CPU or GPU architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ArchKind {
    Cpu,
    Gpu,
}

impl ArchKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ArchKind::Cpu => "cpu",
            ArchKind::Gpu => "gpu",
        }
    }
}

/// Where an architecture comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ArchSource {
    Library,
    User,
}

/// A discovered architecture.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ArchEntry {
    /// `[arch].name`, else the file stem.
    pub name: String,
    /// The file (user architectures).
    pub path: Option<PathBuf>,
    pub meta: ArchMeta,
    pub kind: ArchKind,
    pub source: ArchSource,
    /// Python modules the architecture imports (`python:` units).
    pub needs_python: Vec<String>,
    /// Why the file does not load (it is still listed).
    pub error: Option<String>,
}

/// A `-c` argument resolved to a configuration tree.
#[derive(Clone, Debug)]
pub struct Resolved {
    pub kind: ArchKind,
    /// Partial tree, `[arch]` stripped.
    pub value: serde_json::Value,
    pub meta: Option<ArchMeta>,
    /// The file it came from (none for library entries).
    pub file: Option<PathBuf>,
}

// ------------------------------------------------------------------ parsing

/// A JSON or TOML document as a tree. TOML has no null: a removed CPU cache
/// level written `l2 = false` / `l3 = false` becomes null.
pub fn parse_text(text: &str, toml: bool) -> Result<Value, String> {
    let mut v: Value = if toml {
        let t: toml::Value = toml::from_str(text).map_err(|e| e.to_string().trim().to_string())?;
        serde_json::to_value(t).map_err(|e| e.to_string())?
    } else {
        serde_json::from_str(text).map_err(|e| e.to_string())?
    };
    if let Some(mem) = v.get_mut("mem").and_then(Value::as_object_mut) {
        for level in ["l2", "l3"] {
            if mem.get(level) == Some(&Value::Bool(false)) {
                mem.insert(level.into(), Value::Null);
            }
        }
    }
    if !v.is_object() {
        return Err("expected a table of configuration keys".into());
    }
    Ok(v)
}

/// A file as a tree (`.toml` read as TOML, anything else as JSON).
fn read_tree(path: &Path) -> Result<Value, String> {
    let text = crate::hostpath::read_input_string(path, crate::hostpath::MAX_TEXT_BYTES).map_err(|e| e.to_string())?;
    parse_text(&text, crate::hostpath::has_extension(path, "toml"))
}

/// Whether a tree without `[arch].kind` is a GPU configuration.
fn looks_gpu(v: &Value) -> bool {
    const GPU_ONLY: &[&str] =
        &["num_sms", "warp_size", "max_warps_per_sm", "shared_mem_per_sm", "clock_ghz", "l1", "sfu", "custom_units"];
    if let Some(p) = v.get("preset").and_then(Value::as_str) {
        if crate::gpu::preset(p).is_some() {
            return true;
        }
        if config::preset(p).is_some() {
            return false;
        }
    }
    v.as_object().is_some_and(|o| GPU_ONLY.iter().any(|k| o.contains_key(*k)))
}

/// Split the `[arch]` table off a tree and decide its kind.
fn split(v: Value) -> (Option<ArchMeta>, Value, ArchKind) {
    let gpu = looks_gpu(&v);
    let (meta, v) = config::split_arch_meta(v);
    let kind = match meta.as_ref().map(|m| m.kind.as_str()) {
        Some("gpu") => ArchKind::Gpu,
        Some("cpu") => ArchKind::Cpu,
        _ if gpu => ArchKind::Gpu,
        _ => ArchKind::Cpu,
    };
    (meta, v, kind)
}

fn path_str(p: &Path) -> Result<&str, String> {
    p.to_str().ok_or_else(|| format!("{}: the path is not valid UTF-8", p.display()))
}

/// Load a CPU architecture: from its file (relative custom-unit paths are
/// resolved against it) or from a library tree.
pub fn cpu_config(r: &Resolved, base: &str) -> crate::SimResult<SimConfig> {
    match &r.file {
        Some(f) => SimConfig::from_file_over(path_str(f).map_err(crate::SimError::Config)?, base),
        None => SimConfig::from_partial_over(r.value.clone(), base),
    }
}

/// Why `arg`, an architecture or configuration file of kind `kind`, does
/// not fit a command for the other kind, with the command that runs it.
pub fn wrong_kind_message(arg: &str, kind: ArchKind) -> String {
    let what = if is_file_arg(arg) { "configuration file" } else { "architecture" };
    match kind {
        ArchKind::Gpu => format!(
            "`{arg}` is a GPU {what}: run kernels on it with `simpipe gpu KERNEL -c {arg}` \
             (`simpipe config --gpu -c {arg}` prints it)"
        ),
        ArchKind::Cpu => format!(
            "`{arg}` is a CPU {what}: run programs on it with `simpipe run PROGRAM -c {arg}` \
             (`simpipe config -c {arg}` prints it)"
        ),
    }
}

/// Whether `-c ARG` names a file (an existing path, or one written like a
/// path) rather than an architecture.
pub fn is_file_arg(arg: &str) -> bool {
    Path::new(arg).exists() || is_path_like(arg)
}

/// The kind of the configuration file `path` when it is plainly one: its
/// `[arch].kind`, the kind of the preset it names, or keys only that kind
/// has. `None` when it does not say (most files that change a few values),
/// or does not read; the loader then reports what is wrong with it.
fn file_kind(path: &str) -> Option<ArchKind> {
    const CPU_ONLY: &[&str] = &["ooo", "inorder", "mem", "bpred", "cores", "model", "freq_ghz", "vector", "custom"];
    let p = Path::new(path);
    if !p.is_file() {
        return None;
    }
    let v = read_tree(p).ok()?;
    let declared = v.get("arch").and_then(|a| a.get("kind")).and_then(Value::as_str);
    match declared {
        Some("gpu") => return Some(ArchKind::Gpu),
        Some("cpu") => return Some(ArchKind::Cpu),
        _ => {}
    }
    if let Some(preset) = v.get("preset").and_then(Value::as_str) {
        if crate::gpu::preset(preset).is_some() {
            return Some(ArchKind::Gpu);
        }
        if config::preset(preset).is_some() {
            return Some(ArchKind::Cpu);
        }
    }
    let o = v.as_object()?;
    if looks_gpu(&v) {
        Some(ArchKind::Gpu)
    } else if CPU_ONLY.iter().any(|k| o.contains_key(*k)) {
        Some(ArchKind::Cpu)
    } else {
        None
    }
}

/// The CPU configuration of `-c ARG`, as every front end reads it: a file
/// (merged over `base` unless it names a preset), else a library or user
/// architecture by name. A GPU file or architecture is refused with the
/// command that runs it.
pub fn cpu_config_arg(arg: &str, base: &str) -> crate::SimResult<SimConfig> {
    if is_file_arg(arg) {
        if file_kind(arg) == Some(ArchKind::Gpu) {
            return Err(crate::SimError::Config(wrong_kind_message(arg, ArchKind::Gpu)));
        }
        return SimConfig::from_file_over(arg, base);
    }
    let r = resolve(arg).map_err(crate::SimError::Config)?;
    if r.kind != ArchKind::Cpu {
        return Err(crate::SimError::Config(wrong_kind_message(arg, r.kind)));
    }
    cpu_config(&r, base)
}

/// The GPU configuration of `-c ARG` (see [`cpu_config_arg`]).
pub fn gpu_config_arg(arg: &str, base: &str) -> crate::SimResult<GpuConfig> {
    if is_file_arg(arg) {
        if file_kind(arg) == Some(ArchKind::Cpu) {
            return Err(crate::SimError::Config(wrong_kind_message(arg, ArchKind::Cpu)));
        }
        return GpuConfig::from_file_over(arg, base);
    }
    let r = resolve(arg).map_err(crate::SimError::Config)?;
    if r.kind != ArchKind::Gpu {
        return Err(crate::SimError::Config(wrong_kind_message(arg, r.kind)));
    }
    gpu_config(&r, base)
}

/// Load a GPU architecture (see [`cpu_config`]).
pub fn gpu_config(r: &Resolved, base: &str) -> crate::SimResult<GpuConfig> {
    match &r.file {
        Some(f) => GpuConfig::from_file_over(path_str(f).map_err(crate::SimError::Config)?, base),
        None => GpuConfig::from_partial_over(r.value.clone(), base),
    }
}

/// The Python units of a resolved architecture as `(unit, impl, path)`, the
/// path absolute (relative paths are relative to the file): every unit
/// [`crate::ext::python_units`] finds, the heterogeneous GPU's included.
pub fn python_imports(r: &Resolved) -> Result<Vec<(String, String, String)>, String> {
    let units = match r.kind {
        ArchKind::Cpu => crate::ext::python_units(&cpu_config(r, "ooo-medium").map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?,
        ArchKind::Gpu => crate::ext::python_gpu_units(&gpu_config(r, "edu-small").map_err(|e| e.to_string())?),
    };
    let dir = r.file.as_deref().and_then(Path::parent);
    Ok(units
        .into_iter()
        .map(|(n, i, p)| {
            let abs = match (p.is_empty(), dir) {
                (false, Some(d)) if Path::new(&p).is_relative() => d.join(&p).display().to_string(),
                _ => p,
            };
            (n, i, abs)
        })
        .collect())
}

/// Validate a resolved architecture; its Python units as `name (impl)` /
/// `name (impl) from path`.
fn check(r: &Resolved) -> Result<Vec<String>, String> {
    match r.kind {
        ArchKind::Cpu => cpu_config(r, "ooo-medium").and_then(|c| c.validate()).map_err(|e| e.to_string())?,
        ArchKind::Gpu => gpu_config(r, "edu-small").and_then(|c| c.validate()).map_err(|e| e.to_string())?,
    }
    Ok(python_imports(r)?
        .into_iter()
        .map(|(n, i, p)| if p.is_empty() { format!("{n} ({i})") } else { format!("{n} ({i}) from {p}") })
        .collect())
}

fn clean(e: String) -> String {
    e.trim_start_matches("config error: ").to_string()
}

fn entry(name: String, r: &Resolved, source: ArchSource) -> ArchEntry {
    let (needs_python, error) = match check(r) {
        Ok(p) => (p, None),
        Err(e) => (Vec::new(), Some(clean(e))),
    };
    ArchEntry {
        name,
        path: r.file.clone(),
        meta: r.meta.clone().unwrap_or_default(),
        kind: r.kind,
        source,
        needs_python,
        error,
    }
}

// ----------------------------------------------------------------- library

fn library_resolved(e: &LibEntry) -> Result<(String, Resolved), String> {
    let (meta, value, kind) = split(parse_text(e.toml, true)?);
    let name = meta.as_ref().map(|m| m.name.clone()).filter(|n| !n.is_empty()).unwrap_or_else(|| e.name.to_string());
    Ok((name, Resolved { kind, value, meta, file: None }))
}

/// The parsed library entries.
pub fn library() -> Vec<ArchEntry> {
    LIBRARY
        .iter()
        .map(|e| match library_resolved(e) {
            Ok((name, r)) => entry(name, &r, ArchSource::Library),
            Err(err) => ArchEntry {
                name: e.name.to_string(),
                path: None,
                meta: ArchMeta::default(),
                kind: ArchKind::Cpu,
                source: ArchSource::Library,
                needs_python: Vec::new(),
                error: Some(err),
            },
        })
        .collect()
}

// -------------------------------------------------------------------- user

/// The user architecture directories, in search order:
/// `<simpipe home>/architectures`, then the entries of `$SIMPIPE_ARCH_PATH`.
pub fn user_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![user_dir()];
    if let Some(extra) = std::env::var_os("SIMPIPE_ARCH_PATH") {
        dirs.extend(std::env::split_paths(&extra).filter(|p| !p.as_os_str().is_empty()));
    }
    dirs
}

/// The directory `simpipe arch install` copies architectures into.
pub fn user_dir() -> PathBuf {
    crate::pymode::home().join("architectures")
}

/// Architecture files of a directory (`.toml` and `.json`), sorted.
fn arch_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut files: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && !p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.'))
                && (crate::hostpath::has_extension(p, "toml") || crate::hostpath::has_extension(p, "json"))
        })
        .collect();
    files.sort();
    files
}

fn stem(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// A file as a resolved architecture (name from `[arch].name`, else the stem).
fn file_resolved(p: &Path) -> Result<(String, Resolved), String> {
    let (meta, value, kind) = split(read_tree(p)?);
    let name = meta.as_ref().map(|m| m.name.clone()).filter(|n| !n.is_empty()).unwrap_or_else(|| stem(p));
    let file = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    Ok((name, Resolved { kind, value, meta, file: Some(file) }))
}

fn user_entries() -> Vec<ArchEntry> {
    let mut out: Vec<ArchEntry> = Vec::new();
    for dir in user_dirs() {
        for p in arch_files(&dir) {
            let mut e = match file_resolved(&p) {
                Ok((name, r)) => entry(name, &r, ArchSource::User),
                Err(err) => ArchEntry {
                    name: stem(&p),
                    path: Some(p.clone()),
                    meta: ArchMeta::default(),
                    kind: ArchKind::Cpu,
                    source: ArchSource::User,
                    needs_python: Vec::new(),
                    error: Some(format!("{}: {err}", p.display())),
                },
            };
            if let Some(first) = out.iter().find(|o| o.name == e.name) {
                let first = first.path.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
                e.error = Some(format!("the name `{}` is taken by {first}, which is used", e.name));
            }
            out.push(e);
        }
    }
    out
}

/// Every architecture: user entries (shadowing library entries of the same
/// name), then the library.
pub fn discover() -> Vec<ArchEntry> {
    let mut all = user_entries();
    all.extend(library());
    all
}

// ----------------------------------------------------------------- resolve

/// Whether `-c ARG` is a path rather than a name: it has a path separator or
/// a `.toml`/`.json` extension.
pub fn is_path_like(arg: &str) -> bool {
    arg.contains('/')
        || arg.contains(std::path::MAIN_SEPARATOR)
        || crate::hostpath::has_extension(arg, "toml")
        || crate::hostpath::has_extension(arg, "json")
}

/// Resolve a path or a discovered name. An existing path wins; an argument
/// with a path separator or a `.toml`/`.json` extension is always a path.
pub fn resolve(arg: &str) -> Result<Resolved, String> {
    let p = Path::new(arg);
    if p.is_file() {
        return file_resolved(p).map(|(_, r)| r).map_err(|e| format!("{arg}: {e}"));
    }
    if is_path_like(arg) || p.exists() {
        return Err(format!("{arg}: no such file"));
    }
    // A name is found without parsing every architecture: a file or library
    // entry can only be named `arg` by its stem or by a `name` that spells
    // it out (valid names have no characters a TOML or JSON string would
    // escape), so only those are parsed. The full pass below runs for the
    // error message only.
    let mentions = |stem: &str, text: &str| stem == arg || text.contains(arg);
    for dir in user_dirs() {
        for f in arch_files(&dir) {
            let text = crate::hostpath::read_input_string(&f, crate::hostpath::MAX_TEXT_BYTES).unwrap_or_default();
            if !mentions(&stem(&f), &text) {
                continue;
            }
            match file_resolved(&f) {
                Ok((name, r)) if name == arg => return Ok(r),
                Ok(_) => {}
                Err(e) if stem(&f) == arg => return Err(format!("architecture `{arg}` ({}): {e}", f.display())),
                Err(_) => {}
            }
        }
    }
    // The library is built in: an entry found once is kept for the process
    // (a command resolves its `-c` argument several times).
    static FOUND: std::sync::Mutex<Vec<(String, Resolved)>> = std::sync::Mutex::new(Vec::new());
    if let Some((_, r)) = FOUND.lock().unwrap_or_else(std::sync::PoisonError::into_inner).iter().find(|(n, _)| n == arg)
    {
        return Ok(r.clone());
    }
    for e in LIBRARY.iter().filter(|e| mentions(e.name, e.toml)) {
        let (name, r) = library_resolved(e)?;
        if name == arg {
            FOUND.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push((name, r.clone()));
            return Ok(r);
        }
    }
    let mut names = BTreeSet::new();
    for dir in user_dirs() {
        for f in arch_files(&dir) {
            // A user file that does not parse is named by its stem.
            match file_resolved(&f) {
                Ok((name, r)) if name == arg => return Ok(r),
                Ok((name, _)) => {
                    names.insert(name);
                }
                Err(e) if stem(&f) == arg => return Err(format!("architecture `{arg}` ({}): {e}", f.display())),
                Err(_) => {
                    names.insert(stem(&f));
                }
            }
        }
    }
    for e in LIBRARY {
        let (name, r) = library_resolved(e)?;
        if name == arg {
            return Ok(r);
        }
        names.insert(name);
    }
    let close = names
        .iter()
        .map(|n| (config::edit_distance(arg, n), n))
        .filter(|(d, n)| *d <= 3.max(n.len() / 3))
        .min()
        .map(|(_, n)| format!("; did you mean `{n}`?"))
        .unwrap_or_default();
    Err(format!("unknown architecture `{arg}`{close} (not a file either; `simpipe arch list` shows the architectures)"))
}

// ----------------------------------------------------------------- install

/// Most files and bytes of a component directory `install` copies.
pub const MAX_COMPONENT_FILES: usize = 200;
pub const MAX_COMPONENT_BYTES: u64 = 10 * 1024 * 1024;

/// Whether `name` is a valid architecture name: a letter or digit, then up
/// to 63 letters, digits, `.`, `_` or `-`, and not a device name Windows
/// reserves (`CON`, `nul`, `COM1`, ...), so that the installed file can be
/// created on every system.
pub fn valid_name(name: &str) -> bool {
    let mut c = name.chars();
    c.next().is_some_and(|f| f.is_ascii_alphanumeric())
        && name.len() <= 64
        && c.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
        && !crate::hostpath::windows_reserved(name)
}

fn skip_entry(name: &str) -> bool {
    matches!(name, "__pycache__" | ".git" | ".venv" | "venv" | ".mypy_cache" | ".pytest_cache")
        || name.ends_with(".pyc")
}

/// The files of a component directory to copy, with their total size;
/// refused above the limits.
fn component_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let mut bytes = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let mut rd: Vec<_> =
            std::fs::read_dir(&d).map_err(|e| format!("{}: {e}", d.display()))?.filter_map(|e| e.ok()).collect();
        rd.sort_by_key(|e| e.file_name());
        for e in rd {
            let name = e.file_name().to_string_lossy().into_owned();
            if skip_entry(&name) {
                continue;
            }
            let p = e.path();
            let ft = e.file_type().map_err(|e| e.to_string())?;
            if ft.is_dir() {
                stack.push(p);
            } else if ft.is_file() {
                bytes += e.metadata().map(|m| m.len()).unwrap_or(0);
                files.push(p);
            }
            if files.len() > MAX_COMPONENT_FILES || bytes > MAX_COMPONENT_BYTES {
                return Err(format!(
                    "the component directory {} has more than {MAX_COMPONENT_FILES} files or {} MB; \
                     package the component instead (pip install it into the Python environment)",
                    dir.display(),
                    MAX_COMPONENT_BYTES / (1024 * 1024)
                ));
            }
        }
    }
    Ok(files)
}

/// What `install` will do: the destination and the Python imports.
#[derive(Clone, Debug)]
pub struct InstallPlan {
    pub name: String,
    pub kind: ArchKind,
    pub dest: PathBuf,
    /// `(unit, impl, absolute path)` of the Python units.
    pub python: Vec<(String, String, String)>,
    /// Component directories to copy: (source, destination).
    pub copies: Vec<(PathBuf, PathBuf)>,
    pub exists: bool,
    resolved: Resolved,
}

/// Plan the installation of architecture file `src` as `name` (default:
/// its `[arch].name`, else the file stem). Fails if the file does not load.
pub fn plan_install(src: &Path, name: Option<&str>) -> Result<InstallPlan, String> {
    if !src.is_file() {
        return Err(format!("{}: no such file", src.display()));
    }
    let (default_name, r) = file_resolved(src).map_err(|e| format!("{}: {e}", src.display()))?;
    let name = name.map(str::to_string).unwrap_or(default_name);
    if !valid_name(&name) {
        return Err(format!(
            "`{name}` is not a valid architecture name (a letter or digit, then letters, digits, '.', '_' or '-'; \
             at most 64)"
        ));
    }
    check(&r).map_err(|e| format!("{} does not load: {}", src.display(), clean(e)))?;
    let python = python_imports(&r)?;
    let dir = user_dir();
    let ext = if crate::hostpath::has_extension(src, "json") { "json" } else { "toml" };
    let dest = dir.join(format!("{name}.{ext}"));
    let exists = ["toml", "json"].iter().any(|e| dir.join(format!("{name}.{e}")).exists());
    let mut copies: Vec<(PathBuf, PathBuf)> = Vec::new();
    for (_, _, p) in &python {
        if p.is_empty() {
            continue;
        }
        let from = PathBuf::from(p);
        if copies.iter().any(|(f, _)| *f == from) {
            continue;
        }
        if !from.is_dir() {
            return Err(format!("the component directory {} does not exist", from.display()));
        }
        let base = from.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "component".into());
        let mut to = dir.join("components").join(&name).join(&base);
        let mut k = 2;
        while copies.iter().any(|(_, t)| *t == to) {
            to = dir.join("components").join(&name).join(format!("{base}-{k}"));
            k += 1;
        }
        copies.push((from, to));
    }
    Ok(InstallPlan { name, kind: r.kind, dest, python, copies, exists, resolved: r })
}

/// Carry out a plan: copy the component directories, rewrite the units'
/// `path` to the copies, and write the architecture file. Refuses to
/// overwrite an installed architecture unless `force`.
///
/// The components are copied into a staging directory first and swapped in
/// only once everything is ready, so reinstalling an installed architecture
/// (whose components are the copy sources) works, and a failed install
/// leaves the installed version as it was.
pub fn install(plan: &InstallPlan, force: bool) -> Result<PathBuf, String> {
    if plan.exists && !force {
        return Err(format!(
            "architecture `{}` is already installed ({}); use --force to replace it",
            plan.name,
            plan.dest.display()
        ));
    }
    let dir = user_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    // Check every component before copying any.
    let mut lists = Vec::new();
    for (from, _) in &plan.copies {
        lists.push(component_files(from)?);
    }
    // Read everything from the sources (which may be the installed
    // architecture itself) before changing anything.
    let text = install_text(plan)?;
    let components = dir.join("components");
    let comp_root = components.join(&plan.name);
    // Names start with a letter or digit: these never collide with one.
    let tag = std::process::id();
    let staging = components.join(format!(".{}.new-{tag}", plan.name));
    let backup = components.join(format!(".{}.old-{tag}", plan.name));
    let tmp = dir.join(format!(".{}.{tag}.tmp-install", plan.name));
    let rm_dir = |d: &Path| {
        if d.exists() {
            let _ = std::fs::remove_dir_all(d);
        }
    };
    rm_dir(&staging);
    rm_dir(&backup);
    let staged = (|| -> Result<(), String> {
        for ((from, to), files) in plan.copies.iter().zip(&lists) {
            let to = staging.join(to.strip_prefix(&comp_root).map_err(|e| e.to_string())?);
            for f in files {
                let rel = f.strip_prefix(from).map_err(|e| e.to_string())?;
                let dst = to.join(rel);
                if let Some(parent) = dst.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
                }
                std::fs::copy(f, &dst).map_err(|e| format!("{}: {e}", f.display()))?;
            }
        }
        std::fs::write(&tmp, &text).map_err(|e| format!("{}: {e}", tmp.display()))
    })();
    if let Err(e) = staged {
        rm_dir(&staging);
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    // The swap: the old components aside, the new ones in, the file last.
    let (mut old_aside, mut new_in) = (false, false);
    let swapped = (|| -> Result<(), String> {
        if comp_root.exists() {
            std::fs::rename(&comp_root, &backup).map_err(|e| format!("{}: {e}", comp_root.display()))?;
            old_aside = true;
        }
        if staging.exists() {
            std::fs::rename(&staging, &comp_root).map_err(|e| format!("{}: {e}", comp_root.display()))?;
            new_in = true;
        }
        std::fs::rename(&tmp, &plan.dest).map_err(|e| format!("{}: {e}", plan.dest.display()))
    })();
    if let Err(e) = swapped {
        // Put the installed version back.
        if new_in {
            rm_dir(&comp_root);
        }
        if old_aside {
            let _ = std::fs::rename(&backup, &comp_root);
        }
        rm_dir(&staging);
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    rm_dir(&backup);
    // A replaced architecture may change format: remove the other
    // extension's file of the same name.
    for e in ["toml", "json"] {
        let other = dir.join(format!("{}.{e}", plan.name));
        if other != plan.dest && other.exists() {
            std::fs::remove_file(&other).map_err(|e| format!("{}: {e}", other.display()))?;
        }
    }
    Ok(plan.dest.clone())
}

/// The installed file's text: the source verbatim when nothing changes,
/// else the tree with the new name and the copied component paths.
fn install_text(plan: &InstallPlan) -> Result<String, String> {
    let src = plan.resolved.file.as_ref().ok_or("no source file")?;
    let same_name = plan.resolved.meta.as_ref().is_some_and(|m| m.name == plan.name)
        || (plan.resolved.meta.as_ref().is_none_or(|m| m.name.is_empty()) && stem(src) == plan.name);
    if plan.copies.is_empty() && same_name {
        return std::fs::read_to_string(src).map_err(|e| format!("{}: {e}", src.display()));
    }
    let mut v = plan.resolved.value.clone();
    let dir = src.parent().unwrap_or(Path::new("."));
    // The installed path (relative to the user directory) of the copy of
    // component directory `p` (relative paths are relative to the source).
    let copy_of = |p: &Path| -> Option<String> {
        let abs = if p.is_relative() { dir.join(p) } else { p.to_path_buf() };
        let (_, to) = plan.copies.iter().find(|(f, _)| *f == abs)?;
        let rel = to.strip_prefix(user_dir()).unwrap_or(to);
        let rel: Vec<String> = rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
        Some(rel.join("/"))
    };
    let rewrite = |units: Option<&mut Value>| {
        let Some(Value::Array(units)) = units else { return };
        for u in units {
            let Some(p) = u.get("path").and_then(Value::as_str).filter(|p| !p.is_empty()) else { continue };
            if let Some(rel) = copy_of(Path::new(p)) {
                u["path"] = Value::String(rel);
            }
        }
    };
    match plan.kind {
        ArchKind::Cpu => {
            rewrite(v.get_mut("custom").and_then(|c| c.get_mut("units")));
            // The units the heterogeneous GPU's overrides declare.
            if let Some(Value::Array(set)) = v.get_mut("gpu").and_then(|g| g.get_mut("set")) {
                for kv in set {
                    let Some(s) = kv.as_str() else { continue };
                    if let Some(new) = crate::hetero::map_setting_unit_paths(s, &mut |p| copy_of(Path::new(p))) {
                        *kv = Value::String(new);
                    }
                }
            }
        }
        ArchKind::Gpu => rewrite(v.get_mut("custom_units")),
    }
    let mut meta = plan.resolved.meta.clone().unwrap_or_default();
    meta.name = plan.name.clone();
    if meta.kind.is_empty() {
        meta.kind = plan.kind.as_str().into();
    }
    let mut out = serde_json::Map::new();
    let mut obj = match v {
        Value::Object(o) => o,
        _ => return Err("expected a table".into()),
    };
    // `preset` and the other top-level keys first, then [arch].
    if let Some(p) = obj.remove("preset") {
        out.insert("preset".into(), p);
    }
    out.insert("arch".into(), serde_json::to_value(&meta).map_err(|e| e.to_string())?);
    out.append(&mut obj);
    let tree = Value::Object(out);
    if plan.dest.extension().is_some_and(|e| e == "json") {
        return serde_json::to_string_pretty(&tree).map(|s| s + "\n").map_err(|e| e.to_string());
    }
    let header = format!("# Installed by `simpipe arch install` from {}\n", src.display());
    Ok(header + &tree_to_toml(&tree)?)
}

/// A configuration tree as TOML (null cache levels written `false`).
pub fn tree_to_toml(v: &Value) -> Result<String, String> {
    let mut v = v.clone();
    if let Some(mem) = v.get_mut("mem").and_then(Value::as_object_mut) {
        for level in ["l2", "l3"] {
            if mem.get(level) == Some(&Value::Null) {
                mem.insert(level.into(), Value::Bool(false));
            }
        }
    }
    let t = toml::Value::try_from(&v).map_err(|e| e.to_string())?;
    toml::to_string_pretty(&t).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_entries_parse_and_are_named_after_their_file() {
        for e in LIBRARY {
            let (name, r) = library_resolved(e).unwrap();
            assert_eq!(name, e.name);
            assert!(r.meta.is_some(), "{name}: [arch] table");
            assert!(r.value.get("arch").is_none(), "{name}: [arch] stripped");
            assert!(config::preset(&name).is_none() && crate::gpu::preset(&name).is_none(), "{name} is a preset name");
        }
    }

    /// A library name resolves to its entry, and costs about what its file
    /// does: only the entries that can carry the name are parsed (it parsed
    /// every architecture before).
    #[test]
    fn names_resolve_without_parsing_everything() {
        let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("architectures/server-16c-mesh.toml");
        let by_path = resolve(&file.to_string_lossy()).unwrap();
        let by_name = resolve("server-16c-mesh").unwrap();
        assert_eq!(by_path.value, by_name.value);
        let time = |arg: &str| {
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                resolve(arg).unwrap();
            }
            t0.elapsed()
        };
        let (path, name) = (time(&file.to_string_lossy()), time("server-16c-mesh"));
        assert!(name < path * 4 + std::time::Duration::from_millis(5), "by name {name:?}, by path {path:?}");
        assert!(resolve("server-16c-mesj").unwrap_err().contains("did you mean `server-16c-mesh`"));
    }

    #[test]
    fn path_like_arguments() {
        assert!(is_path_like("a/b"));
        assert!(is_path_like("x.toml") && is_path_like("x.JSON"));
        assert!(!is_path_like("mac-soc") && !is_path_like("edge.v2"));
    }

    #[test]
    fn names() {
        assert!(valid_name("edge-quad") && valid_name("a.b_c-1"));
        assert!(!valid_name("") && !valid_name("-x") && !valid_name("a b") && !valid_name("a/b"));
        for reserved in ["CON", "con", "PRN", "aux", "NUL", "nul.x", "COM1", "com9", "LPT1", "lpt9"] {
            assert!(!valid_name(reserved), "{reserved}");
        }
        assert!(valid_name("console") && valid_name("com10") && valid_name("nullable") && valid_name("lpt"));
    }

    #[test]
    fn toml_false_levels_are_null_and_back() {
        let v = parse_text("preset = \"ooo-small\"\n[mem]\nl3 = false\n", true).unwrap();
        assert_eq!(v["mem"]["l3"], Value::Null);
        assert!(tree_to_toml(&v).unwrap().contains("l3 = false"));
    }

    #[test]
    fn kind_detection() {
        assert!(looks_gpu(&serde_json::json!({"preset": "edu-small"})));
        assert!(looks_gpu(&serde_json::json!({"num_sms": 8})));
        assert!(!looks_gpu(&serde_json::json!({"preset": "ooo-small", "cores": 2})));
    }
}
