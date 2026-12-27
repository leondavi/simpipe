//! Program files the app opens: GPU kernels in any of their forms (SIMT
//! assembly, OpenCL C, SPIR-V, the first launch of a launch plan) turned into
//! the Kernel tab's SIMT source and launch.

use std::path::{Path, PathBuf};

use eframe::egui::RichText;
use serde_json::Value;
use simpipe_core::gpu;
use simpipe_core::gpu::plan::{PlanBuffer, PlanFile, PlanLaunch};

use crate::theme;

use crate::worker::BufSpec;

/// A grid, block, buffers and scalars for the Launch tab.
#[derive(Clone, Debug, PartialEq)]
pub struct LaunchSetup {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub buffers: Vec<BufSpec>,
    /// Space-separated scalars (after the buffers' addresses).
    pub scalars: String,
}

/// A GPU kernel read from a file, as the Kernel tab shows it.
#[derive(Clone, Debug)]
pub struct GpuProgram {
    /// Shown name ("saxpy.cl").
    pub name: String,
    /// SIMT assembly (translated from OpenCL C or SPIR-V).
    pub simt: String,
    /// The launch a plan gives its kernel.
    pub launch: Option<LaunchSetup>,
    /// The GPU preset a plan names.
    pub preset: Option<String>,
    /// What the user should know.
    pub note: Option<String>,
    /// The launch plan the program runs (a plan file, or a kernel whose
    /// inputs come from a plan).
    pub plan: Option<Box<PlanSetup>>,
    /// The kernel file and the kernel picked in it.
    pub file: Option<(PathBuf, Option<String>)>,
}

/// A launch plan opened in the app. It runs whole: every copy, launch and
/// event on its streams, with the buffers, scalars and grids it gives.
#[derive(Clone, Debug)]
pub struct PlanSetup {
    pub path: PathBuf,
    /// The plan as the engine reads it.
    pub file: PlanFile,
    /// The buffers with their host data (not allocated: `addr` is 0).
    pub buffers: Vec<PlanBuffer>,
    pub launches: Vec<PlanLaunch>,
    /// Every command: (stream, kind, the buffer, kernel or event it names).
    pub steps: Vec<(u32, &'static str, String)>,
    pub commands: usize,
    pub streams: usize,
    /// The kernel the Kernel tab shows (its key in `[kernels]`), and its
    /// SIMT as loaded: an edit of it runs in the plan in its place.
    pub kernel_key: String,
    pub kernel_simt: String,
}

impl PlanSetup {
    /// The plan's file name.
    pub fn name(&self) -> String {
        file_name(&self.path)
    }

    /// The plan to run with the Kernel tab's `simt` (edited or not).
    pub fn file_with(&self, simt: &str) -> Result<PlanFile, String> {
        let mut f = self.file.clone();
        if simt != self.kernel_simt {
            f.set_kernel_source(&self.kernel_key, simt).map_err(|e| clean(&e.to_string()))?;
        }
        Ok(f)
    }
}

/// Whether a file name is a GPU kernel or plan the app opens in GPU mode.
pub fn is_gpu_file(path: &Path) -> bool {
    let h = |e| simpipe_core::hostpath::has_extension(path, e);
    h("simt") || h("cl") || h("spv") || (h("toml") && is_plan(path))
}

/// Whether a `.toml` file is a GPU launch plan (it has `[kernels]` or
/// `[[command]]` tables, which configuration files never have).
pub fn is_plan(path: &Path) -> bool {
    simpipe_core::hostpath::read_input_string(path, simpipe_core::hostpath::MAX_TEXT_BYTES)
        .ok()
        .and_then(|t| simpipe_core::archlib::parse_text(&t, true).ok())
        .is_some_and(|v| v.get("kernels").is_some() || v.get("command").is_some())
}

fn file_name(path: &Path) -> String {
    path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| path.display().to_string())
}

/// Read a `.simt`, `.cl` or `.spv` kernel (`kernel` picks one of several),
/// or a launch plan's first launch.
pub fn load_gpu_file(path: &Path, kernel: Option<&str>) -> Result<GpuProgram, String> {
    let shown = path.display().to_string();
    if simpipe_core::hostpath::has_extension(path, "toml") {
        return load_plan(path, None);
    }
    let name = file_name(path);
    if simpipe_core::hostpath::has_extension(path, "simt") {
        let simt = simpipe_core::hostpath::read_input_string(path, simpipe_core::hostpath::MAX_TEXT_BYTES)
            .map_err(|e| format!("{shown}: {e}"))?;
        let file = Some((path.to_path_buf(), kernel.map(String::from)));
        return Ok(GpuProgram { name, simt, launch: None, preset: None, note: None, plan: None, file });
    }
    let s = path.to_str().ok_or_else(|| format!("{shown}: the path is not valid UTF-8"))?;
    let (_, simt) = gpu::Kernel::from_file(s, kernel).map_err(|e| {
        let e = clean(&e.to_string());
        if e.contains(s) {
            e
        } else {
            format!("{shown}: {e}")
        }
    })?;
    let file = Some((path.to_path_buf(), kernel.map(String::from)));
    Ok(GpuProgram { name, simt, launch: None, preset: None, note: None, plan: None, file })
}

fn clean(e: &str) -> String {
    for p in ["load error: ", "config error: ", "assembler error: "] {
        if let Some(r) = e.strip_prefix(p) {
            return r.to_string();
        }
    }
    e.to_string()
}

/// A launch plan, read by the engine's plan parser (every buffer
/// initializer it accepts: lists, `iota`, `rand`, numbers, typed buffers).
/// The Kernel tab shows the kernel of `focus` (a kernel file and the kernel
/// picked in it), else the first kernel the plan launches.
pub fn load_plan(path: &Path, focus: Option<(&Path, Option<&str>)>) -> Result<GpuProgram, String> {
    let shown = path.display().to_string();
    let err = |m: &str| format!("{shown}: {}", clean(m).trim_start_matches("plan: "));
    let file = PlanFile::load(&path.to_string_lossy()).map_err(|e| err(&e.to_string()))?;
    let buffers = file.buffers().map_err(|e| err(&e.to_string()))?;
    let launches = file.launches();
    let kernels = file.kernels();
    let first = launches.first().ok_or_else(|| err("the plan launches no kernel"))?;
    let same = |a: &Path, b: &Path| match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    };
    let focused = focus.and_then(|(f, name)| {
        kernels.iter().find(|k| {
            k.file.as_deref().is_some_and(|kf| same(kf, f))
                && (name.is_none() || k.name.is_none() || k.name.as_deref() == name)
        })
    });
    let spec = match focused {
        Some(k) => k,
        None => kernels
            .iter()
            .find(|k| k.key == first.kernel)
            .ok_or_else(|| err(&format!("unknown kernel `{}`", first.kernel)))?,
    };
    let simt = match (&spec.file, &spec.source) {
        (Some(f), _) => load_gpu_file(f, spec.name.as_deref())?.simt,
        (None, Some(src)) => src.clone(),
        (None, None) => return Err(err(&format!("kernel `{}`: its file was not found", spec.key))),
    };
    let n = launches.len();
    let note = format!(
        "{} runs as a whole launch plan: {} command{}, {n} launch{} on {} stream{}.",
        file_name(path),
        file.commands(),
        if file.commands() == 1 { "" } else { "s" },
        if n == 1 { "" } else { "es" },
        file.streams().max(1),
        if file.streams() > 1 { "s" } else { "" },
    );
    let setup = PlanSetup {
        path: path.to_path_buf(),
        commands: file.commands(),
        streams: file.streams().max(1),
        steps: file.steps(),
        buffers,
        launches,
        kernel_key: spec.key.clone(),
        kernel_simt: simt.clone(),
        file,
    };
    Ok(GpuProgram {
        name: file_name(path),
        simt,
        launch: None,
        preset: setup.file.preset.clone(),
        note: Some(note),
        file: spec.file.clone().map(|f| (f, spec.name.clone())),
        plan: Some(Box::new(setup)),
    })
}

// ========================================================= saved programs

/// The format tag of a saved program's metadata (`<name>.simpipe.json`).
pub const FORMAT: &str = "simpipe-program/1";
/// Files up to this size are copied into the store when imported; larger
/// ones (long traces) and folders are referenced where they are.
pub const COPY_LIMIT: u64 = 64 * 1024 * 1024;
/// The metadata files' suffix.
pub const SUFFIX: &str = ".simpipe.json";
/// How a saved program's "inputs" starts when it lists the arguments (it
/// is then rewritten whenever they change).
const ARGS_INPUTS: &str = "arguments: ";

/// Where imported programs are kept: `<simpipe home>/programs` (the folder
/// that also holds `architectures` and the Python environments; set
/// `SIMPIPE_HOME` to move it).
pub fn store_dir() -> PathBuf {
    simpipe_core::pymode::home().join("programs")
}

/// The program file of a saved program.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ProgramFile {
    /// The file that runs: the copy in the store, or the original.
    pub path: PathBuf,
    /// Where it was imported from.
    pub original: PathBuf,
    /// Whether `path` is a copy kept in the store.
    pub copied: bool,
    /// Size in bytes and SHA-256 of the file when it was saved (files only).
    pub size: u64,
    pub sha256: String,
}

/// A host file or folder the program can open at `guest`.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FileMap {
    pub guest: String,
    pub host: PathBuf,
}

/// Run options of the import wizard (CPU programs).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RunOptions {
    pub watchable: bool,
    pub max_insts: u64,
    pub warmup_insts: u64,
    pub roi_only: bool,
    pub sampling: bool,
    pub sampling_unit: u64,
    pub sampling_interval: u64,
    pub pipeline_capture: u32,
}

impl Default for RunOptions {
    fn default() -> Self {
        RunOptions {
            watchable: true,
            max_insts: 0,
            warmup_insts: 0,
            roi_only: false,
            sampling: false,
            sampling_unit: 10_000,
            sampling_interval: 1_000_000,
            pipeline_capture: 4096,
        }
    }
}

/// The launch of a saved GPU kernel.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GpuLaunch {
    pub grid: Vec<u32>,
    pub block: Vec<u32>,
    #[serde(default)]
    pub buffers: Vec<String>,
    #[serde(default)]
    pub scalars: String,
    #[serde(default)]
    pub kernel: Option<String>,
}

/// An imported program with everything needed to run it again: the
/// metadata JSON kept in [`store_dir`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SavedProgram {
    pub format: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// elf, x86-object, riscv-asm, checkpoint, gem5-trace, simt, opencl,
    /// spirv or plan.
    pub kind: String,
    #[serde(default)]
    pub isa: String,
    pub program: ProgramFile,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub stdin: Option<PathBuf>,
    #[serde(default)]
    pub files: Vec<FileMap>,
    #[serde(default)]
    pub env: Vec<String>,
    /// The CPU preset or architecture, or the GPU preset.
    #[serde(default)]
    pub machine: String,
    #[serde(default)]
    pub run: RunOptions,
    #[serde(default)]
    pub gpu: Option<GpuLaunch>,
    #[serde(default)]
    pub created: String,
    #[serde(default)]
    pub simpipe_version: String,
    // The catalog's hover fields.
    #[serde(default)]
    pub about: String,
    #[serde(default)]
    pub stresses: Vec<String>,
    #[serde(default)]
    pub size: String,
    #[serde(default)]
    pub inputs: String,
    #[serde(default)]
    pub origin: String,
}

impl SavedProgram {
    pub fn is_gpu(&self) -> bool {
        matches!(self.kind.as_str(), "simt" | "opencl" | "spirv" | "plan")
    }

    /// The run inputs (standard input, environment, files).
    pub fn run_spec(&self) -> crate::worker::RunSpec {
        crate::worker::RunSpec {
            stdin: self.stdin.clone(),
            env: self.env.clone(),
            files: self.files.iter().map(|f| (f.guest.clone(), f.host.clone())).collect(),
        }
    }

    /// The menu entry ("Your programs").
    pub fn entry(&self, meta: &Path) -> crate::catalog::Entry {
        use crate::catalog::{Entry, EntrySource, Group};
        let isa: &'static str = match (self.kind.as_str(), self.isa.as_str()) {
            ("simt", _) | ("plan", _) => "SIMT",
            ("opencl", _) => "OpenCL",
            ("spirv", _) => "SPIR-V",
            ("gem5-trace", _) => "trace",
            (_, i) if i.contains("x86") => "x86-64",
            _ => "RISC-V",
        };
        let about = if self.description.trim().is_empty() {
            format!("{} imported from {}.", kind_title(&self.kind), self.program.original.display())
        } else {
            self.description.trim().to_string()
        };
        Entry {
            key: format!("mine/{}", meta.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default()),
            title: self.name.clone(),
            about,
            tags: vec![],
            group: Group::Mine,
            isa,
            source: EntrySource::File(self.program.path.clone()),
            speed: 0,
            stresses: self.stresses.clone(),
            size: self.size.clone(),
            inputs: if self.inputs.is_empty() && !self.args.is_empty() {
                self.args.join(" ")
            } else {
                self.inputs.clone()
            },
            modes: String::new(),
            origin: if self.origin.is_empty() { "Imported by you".into() } else { self.origin.clone() },
            args: self.args.clone(),
            config: vec![],
            launch: None,
            kernel: None,
            plan: None,
            saved: Some(meta.to_path_buf()),
            gpu: self.is_gpu(),
        }
    }
}

/// A saved program's kind in words.
pub fn kind_title(kind: &str) -> &'static str {
    crate::wizard::ImportKind::from_key(kind).title()
}

/// Whether a saved program's file is still as it was saved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileState {
    Ok,
    Missing,
    Changed,
}

/// Program files larger than this are hashed on a background thread (when
/// saved and when opened), so the window never waits for a large trace.
pub const HASH_INLINE_LIMIT: u64 = COPY_LIMIT;

/// What checking a saved program's file takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileCheck {
    /// Known from the file's presence and size alone.
    Done(FileState),
    /// The file has the stored size: its SHA-256 (of this many bytes)
    /// decides.
    Hash(u64),
}

/// Check the program file's presence and size against the stored ones.
pub fn check_file(p: &SavedProgram) -> FileCheck {
    let path = &p.program.path;
    if !path.exists() {
        return FileCheck::Done(FileState::Missing);
    }
    if path.is_dir() || p.program.sha256.is_empty() {
        return FileCheck::Done(FileState::Ok);
    }
    match std::fs::metadata(path) {
        Ok(m) if m.len() != p.program.size => FileCheck::Done(FileState::Changed),
        Ok(m) => FileCheck::Hash(m.len()),
        Err(_) => FileCheck::Done(FileState::Missing),
    }
}

/// The state of `p`'s file given the SHA-256 just computed from it.
pub fn state_from_hash(p: &SavedProgram, sha: &Result<String, String>) -> FileState {
    match sha {
        Ok(h) if *h == p.program.sha256 => FileState::Ok,
        Ok(_) => FileState::Changed,
        Err(_) => FileState::Missing,
    }
}

/// Check the program file against the stored size and SHA-256 (read in
/// chunks, on the calling thread).
pub fn file_state(p: &SavedProgram) -> FileState {
    match check_file(p) {
        FileCheck::Done(s) => s,
        FileCheck::Hash(_) => {
            state_from_hash(p, &simpipe_core::meta::sha256_file(&p.program.path, |_| true).map_err(|e| e.to_string()))
        }
    }
}

/// What to do once a [`HashJob`] has the file's SHA-256.
#[derive(Clone, Debug)]
pub enum AfterHash {
    /// Run the saved program `meta` if its file is unchanged, else show
    /// the missing-or-changed sheet.
    Open { meta: PathBuf, prog: Box<SavedProgram>, autorun: bool },
    /// Store the hash in the saved program `meta` (just saved with a large
    /// referenced file).
    Store { meta: PathBuf },
}

/// The SHA-256 of a large program file, computed on a background thread in
/// chunks of 1 MiB: the window stays responsive and memory stays small.
pub struct HashJob {
    pub path: PathBuf,
    /// The file's size when the job started.
    pub total: u64,
    pub then: AfterHash,
    done: std::sync::Arc<std::sync::atomic::AtomicU64>,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    rx: std::sync::mpsc::Receiver<Result<String, String>>,
}

impl HashJob {
    pub fn start(path: &Path, total: u64, then: AfterHash) -> HashJob {
        use std::sync::atomic::Ordering;
        let done = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let (d, c, p) = (done.clone(), cancel.clone(), path.to_path_buf());
        let spawned = std::thread::Builder::new().name("simpipe-hash".into()).spawn(move || {
            let r = simpipe_core::meta::sha256_file(&p, |n| {
                d.store(n, Ordering::Relaxed);
                !c.load(Ordering::Relaxed)
            });
            let _ = tx.send(r.map_err(|e| format!("{}: {e}", p.display())));
        });
        if let Err(e) = spawned {
            let (tx, rx2) = std::sync::mpsc::channel();
            let _ = tx.send(Err(format!("cannot start the hash thread: {e}")));
            return HashJob { path: path.to_path_buf(), total, then, done, cancel, rx: rx2 };
        }
        HashJob { path: path.to_path_buf(), total, then, done, cancel, rx }
    }

    /// The share of the file hashed so far (0 to 1).
    pub fn fraction(&self) -> f32 {
        let d = self.done.load(std::sync::atomic::Ordering::Relaxed);
        if self.total == 0 {
            1.0
        } else {
            (d as f64 / self.total as f64).min(1.0) as f32
        }
    }

    /// The hash once the thread has it.
    pub fn result(&self) -> Option<Result<String, String>> {
        match self.rx.try_recv() {
            Ok(r) => Some(r),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(Err("the hash thread ended".into())),
        }
    }

    /// Stop the thread at its next chunk.
    pub fn cancel(&self) {
        self.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Record `sha` as the hash of the program file of the saved program `meta`,
/// if it still names `path` with `size` bytes.
pub fn store_hash(meta: &Path, path: &Path, size: u64, sha: &str) -> Result<bool, String> {
    let mut p = load_saved(meta)?;
    if p.program.path != path || p.program.size != size || p.program.copied {
        return Ok(false);
    }
    p.program.sha256 = sha.to_string();
    write_meta(meta, &p)?;
    Ok(true)
}

/// Write a saved program's metadata file, atomically.
fn write_meta(meta: &Path, p: &SavedProgram) -> Result<(), String> {
    let text = serde_json::to_string_pretty(p).map_err(|e| e.to_string())?;
    let tmp = meta.with_extension("json.tmp");
    std::fs::write(&tmp, text + "\n").map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, meta).map_err(|e| format!("{}: {e}", meta.display()))
}

/// Read a saved program; an unreadable, foreign or newer file says why.
/// Files written before the format was versioned (no `format` key) are
/// read with defaults for what they lack.
pub fn load_saved(meta: &Path) -> Result<SavedProgram, String> {
    let shown = meta.display().to_string();
    let text = simpipe_core::hostpath::read_input_string(meta, simpipe_core::hostpath::MAX_TEXT_BYTES)
        .map_err(|e| format!("{shown}: {e}"))?;
    let mut v: Value = serde_json::from_str(&text).map_err(|e| format!("{shown}: not valid JSON ({e})"))?;
    let o = v.as_object_mut().ok_or_else(|| format!("{shown}: not a saved program"))?;
    match o.get("format").and_then(Value::as_str) {
        Some(FORMAT) => {}
        Some(f) if f.starts_with("simpipe-program/") => {
            let n: u32 = f["simpipe-program/".len()..].parse().unwrap_or(u32::MAX);
            if n > 1 {
                return Err(format!("{shown}: saved by a newer simpipe ({f}); update simpipe to open it"));
            }
            o.insert("format".into(), FORMAT.into());
        }
        Some(f) => return Err(format!("{shown}: not a saved program (format `{f}`)")),
        None => {
            o.insert("format".into(), FORMAT.into());
            // The first, unversioned files named the program file `path`.
            if let Some(p) = o.remove("path") {
                o.entry("program").or_insert_with(|| serde_json::json!({ "path": p, "original": p }));
            }
        }
    }
    let p: SavedProgram = serde_json::from_value(v).map_err(|e| format!("{shown}: {e}"))?;
    if p.name.trim().is_empty() || p.program.path.as_os_str().is_empty() {
        return Err(format!("{shown}: the program has no name or file"));
    }
    Ok(p)
}

/// The saved programs of `dir`, by name; files that do not read are
/// returned with their error.
pub fn list_saved(dir: &Path) -> Vec<(PathBuf, Result<SavedProgram, String>)> {
    let mut v: Vec<(PathBuf, Result<SavedProgram, String>)> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_file() && p.to_string_lossy().ends_with(SUFFIX))
                .map(|p| {
                    let r = load_saved(&p);
                    (p, r)
                })
                .collect()
        })
        .unwrap_or_default();
    v.sort_by_key(|(p, r)| (r.as_ref().map(|s| s.name.to_lowercase()).unwrap_or_default(), p.clone()));
    v
}

/// A file-name stem of plain characters ("My Sort (v2)" -> "my-sort-v2").
fn slug(name: &str) -> String {
    let s = crate::export::file_stem(&[name]);
    s.chars().take(60).collect()
}

/// Save `p` into `dir`: the program file is copied into `dir/files/<slug>`
/// when it is a file of at most [`COPY_LIMIT`] bytes (the copy stays when
/// the original moves or changes); larger files and folders are referenced
/// by their absolute path, with the size and hash to notice a change. The
/// hash of a referenced file larger than [`HASH_INLINE_LIMIT`] is left
/// empty here: [`needs_hash`] tells, and a [`HashJob`] with
/// [`AfterHash::Store`] fills it in without holding up the caller.
/// `pasted` is assembly typed into the wizard (always stored). `replace`
/// names the metadata file to overwrite (an edit). Returns the metadata
/// file.
pub fn save_program(
    dir: &Path,
    p: &mut SavedProgram,
    source: Option<&Path>,
    pasted: Option<&str>,
    replace: Option<&Path>,
) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let meta = match replace {
        Some(m) => m.to_path_buf(),
        None => {
            let base = slug(&p.name);
            let mut k = 1;
            loop {
                let stem = if k == 1 { base.clone() } else { format!("{base}-{k}") };
                let m = dir.join(format!("{stem}{SUFFIX}"));
                if !m.exists() && !dir.join("files").join(&stem).exists() {
                    break m;
                }
                k += 1;
            }
        }
    };
    let stem = meta.file_name().map(|f| f.to_string_lossy().trim_end_matches(SUFFIX).to_string()).unwrap_or_default();
    let files = dir.join("files").join(&stem);
    if let Some(text) = pasted {
        std::fs::create_dir_all(&files).map_err(|e| format!("{}: {e}", files.display()))?;
        let f = files.join("pasted.s");
        std::fs::write(&f, text).map_err(|e| format!("{}: {e}", f.display()))?;
        p.program = ProgramFile {
            path: f.clone(),
            original: PathBuf::from("pasted.s"),
            copied: true,
            size: text.len() as u64,
            sha256: simpipe_core::meta::sha256_hex(text.as_bytes()),
        };
    } else if let Some(src) = source {
        let abs = std::path::absolute(src).unwrap_or_else(|_| src.to_path_buf());
        let abs = simpipe_core::hostpath::canonicalize(&abs).unwrap_or(abs);
        // Saving from the stored copy itself (an edit) keeps it, with its
        // size and hash as it is now; any other file ("Import again..." from
        // the original, say) is taken again.
        let stored = p.program.copied
            && p.program.path.starts_with(&files)
            && p.program.path.exists()
            && simpipe_core::hostpath::canonicalize(&p.program.path).is_ok_and(|c| c == abs);
        if stored {
            let d = std::fs::read(&abs).map_err(|e| format!("{}: {e}", abs.display()))?;
            p.program.size = d.len() as u64;
            p.program.sha256 = simpipe_core::meta::sha256_hex(&d);
        } else if abs.is_file() {
            let len = std::fs::metadata(&abs).map(|m| m.len()).map_err(|e| format!("{}: {e}", abs.display()))?;
            let data = if len <= COPY_LIMIT {
                Some(std::fs::read(&abs).map_err(|e| format!("{}: {e}", abs.display()))?)
            } else {
                None
            };
            let sha = match &data {
                Some(d) => simpipe_core::meta::sha256_hex(d),
                None if len > HASH_INLINE_LIMIT => String::new(),
                None => {
                    simpipe_core::meta::sha256_file(&abs, |_| true).map_err(|e| format!("{}: {e}", abs.display()))?
                }
            };
            let path = match &data {
                Some(d) => {
                    std::fs::create_dir_all(&files).map_err(|e| format!("{}: {e}", files.display()))?;
                    let name = abs.file_name().map(|f| f.to_os_string()).unwrap_or_else(|| "program".into());
                    let f = files.join(name);
                    std::fs::write(&f, d).map_err(|e| format!("{}: {e}", f.display()))?;
                    // An executable stays executable.
                    #[cfg(unix)]
                    if let Ok(m) = std::fs::metadata(&abs) {
                        let _ = std::fs::set_permissions(&f, m.permissions());
                    }
                    f
                }
                None => abs.clone(),
            };
            p.program = ProgramFile { path, original: abs, copied: data.is_some(), size: len, sha256: sha };
        } else {
            p.program = ProgramFile { path: abs.clone(), original: abs, copied: false, size: 0, sha256: String::new() };
        }
    }
    p.format = FORMAT.into();
    p.about = p.description.trim().to_string();
    if p.origin.is_empty() {
        p.origin = "Imported by you".into();
    }
    if p.created.is_empty() {
        p.created = iso_now();
    }
    p.simpipe_version = simpipe_core::VERSION.to_string();
    write_meta(&meta, p)?;
    Ok(meta)
}

/// Whether the saved program `p` references a file whose hash is still to
/// be computed (see [`save_program`]).
pub fn needs_hash(p: &SavedProgram) -> bool {
    !p.program.copied && p.program.sha256.is_empty() && p.program.size > 0 && p.program.path.is_file()
}

/// Remove a saved program: its metadata and the copy kept in the store.
/// The original file is never touched.
pub fn remove_program(meta: &Path) -> Result<(), String> {
    let dir = meta.parent().unwrap_or(Path::new("."));
    let stem = meta.file_name().map(|f| f.to_string_lossy().trim_end_matches(SUFFIX).to_string()).unwrap_or_default();
    if let Ok(p) = load_saved(meta) {
        let files = dir.join("files").join(&stem);
        if p.program.copied && p.program.path.starts_with(&files) && !stem.is_empty() {
            let _ = std::fs::remove_dir_all(&files);
        }
    }
    std::fs::remove_file(meta).map_err(|e| format!("{}: {e}", meta.display()))
}

/// Now as an ISO 8601 UTC time ("2026-12-25T10:30:00Z").
pub fn iso_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    iso_time(secs)
}

fn iso_time(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Civil date from days since 1970-01-01 (H. Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

// ============================================================== in the app

/// The sheets of "Your programs": edit a description, remove an entry, a
/// program file that is missing or changed.
#[derive(Default)]
pub struct ProgramsUi {
    /// (metadata file, description being edited).
    pub edit: Option<(PathBuf, String)>,
    /// (metadata file, name) waiting for confirmation.
    pub remove: Option<(PathBuf, String)>,
    pub issue: Option<Issue>,
}

/// A saved program whose file is missing or changed.
#[derive(Clone, Debug)]
pub struct Issue {
    pub meta: PathBuf,
    pub prog: SavedProgram,
    pub state: FileState,
    pub autorun: bool,
}

impl crate::app::App {
    /// List the saved programs again (after a save, an edit or a removal).
    pub(crate) fn refresh_programs(&mut self) {
        self.catalog.retain(|e| e.group != crate::catalog::Group::Mine);
        let mine: Vec<crate::catalog::Entry> =
            list_saved(&self.programs_dir).into_iter().filter_map(|(m, r)| r.ok().map(|p| p.entry(&m))).collect();
        self.catalog.splice(0..0, mine);
    }

    /// Run a saved program with all its settings, after checking its file.
    pub(crate) fn open_saved_program(&mut self, meta: &Path, autorun: bool) {
        let prog = match load_saved(meta) {
            Ok(p) => p,
            Err(e) => return self.log(crate::app::Level::Error, e),
        };
        let state = match check_file(&prog) {
            FileCheck::Hash(len) if len > HASH_INLINE_LIMIT => {
                // A large file: hashed off the UI thread, then run.
                if let Some(old) = self.prog_hash.take() {
                    old.cancel();
                }
                self.log(
                    crate::app::Level::Info,
                    format!("checking {} ({} MiB) before it runs", prog.program.path.display(), len >> 20),
                );
                let then = AfterHash::Open { meta: meta.to_path_buf(), prog: Box::new(prog.clone()), autorun };
                self.prog_hash = Some(HashJob::start(&prog.program.path, len, then));
                return;
            }
            FileCheck::Done(s) => s,
            FileCheck::Hash(_) => file_state(&prog),
        };
        self.after_file_check(meta, prog, state, autorun);
    }

    fn after_file_check(&mut self, meta: &Path, prog: SavedProgram, state: FileState, autorun: bool) {
        match state {
            FileState::Ok => self.run_saved(meta, &prog, autorun),
            state => {
                self.prog_ui.issue = Some(Issue { meta: meta.to_path_buf(), prog, state, autorun });
            }
        }
    }

    /// Hash the large file `meta` was just saved with, in the background.
    fn hash_after_save(&mut self, meta: &Path, p: &SavedProgram) {
        if needs_hash(p) {
            if let Some(old) = self.prog_hash.take() {
                old.cancel();
            }
            let then = AfterHash::Store { meta: meta.to_path_buf() };
            self.prog_hash = Some(HashJob::start(&p.program.path, p.program.size, then));
        }
    }

    /// Take the result of the background hash, once there is one.
    pub(crate) fn hash_poll(&mut self, ctx: &eframe::egui::Context) {
        let Some(job) = &self.prog_hash else { return };
        let Some(r) = job.result() else {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
            return;
        };
        let job = self.prog_hash.take().expect("a job");
        match job.then {
            AfterHash::Open { meta, prog, autorun } => {
                let state = state_from_hash(&prog, &r);
                self.after_file_check(&meta, *prog, state, autorun);
            }
            AfterHash::Store { meta } => match r.and_then(|sha| store_hash(&meta, &job.path, job.total, &sha)) {
                Ok(_) => {}
                Err(e) => self.log(crate::app::Level::Warn, format!("{}: hash not stored: {e}", meta.display())),
            },
        }
    }

    /// Fill the import wizard with a saved program's settings.
    fn wizard_from_saved(&mut self, prog: &SavedProgram) {
        let w = &mut self.wizard;
        w.set_file(&prog.program.path);
        w.name = prog.name.clone();
        w.description = prog.description.clone();
        w.args = prog.args.iter().map(|a| quote_arg(a)).collect::<Vec<_>>().join(" ");
        w.set_run_spec(&prog.run_spec());
        if prog.is_gpu() {
            if gpu::preset(&prog.machine).is_some() {
                w.gpu_preset = prog.machine.clone();
            }
        } else if simpipe_core::config::preset(&prog.machine).is_some() {
            w.preset = prog.machine.clone();
        }
        let r = &prog.run;
        w.watchable = r.watchable;
        w.max_insts = r.max_insts;
        w.warmup = r.warmup_insts;
        w.roi_only = r.roi_only;
        w.sampling = r.sampling;
        w.unit = r.sampling_unit;
        w.interval = r.sampling_interval;
        w.pipeview = r.pipeline_capture;
    }

    /// Load (and optionally start) a saved program as the wizard did.
    pub(crate) fn run_saved(&mut self, meta: &Path, prog: &SavedProgram, autorun: bool) {
        let open = self.wizard.open;
        self.wizard_from_saved(prog);
        self.wizard.save = false;
        self.wizard.editing = None;
        // A GPU kernel launches only once its saved launch is back (the
        // kernel file alone has none: it would take the current grid and
        // buffers).
        self.wizard_apply(autorun && !prog.is_gpu());
        self.wizard.open = open && self.wizard.open;
        if prog.is_gpu() {
            if let Some(l) = &prog.gpu {
                let info = crate::catalog::LaunchInfo {
                    grid: l.grid.clone(),
                    block: l.block.clone(),
                    buffers: l.buffers.clone(),
                    scalars: l.scalars.clone(),
                };
                match info.setup() {
                    Ok(s) => {
                        self.grid = s.grid;
                        self.block = s.block;
                        self.buffers = s.buffers;
                        self.scalars = s.scalars;
                    }
                    Err(e) => {
                        self.log(crate::app::Level::Warn, format!("{}: launch not restored: {e}", meta.display()))
                    }
                }
            }
            if autorun && self.kernel.is_ok() && !self.gpu_busy {
                self.launch_gpu();
                self.tab = crate::app::Tab::GpuDashboard;
            }
        }
    }

    /// Reopen the wizard on a saved program, to change its settings.
    pub(crate) fn edit_saved_in_wizard(&mut self, meta: &Path) {
        match load_saved(meta) {
            Ok(p) if check_file(&p) != FileCheck::Done(FileState::Missing) => {
                self.wizard_from_saved(&p);
                self.wizard.save = true;
                self.wizard.editing = Some(meta.to_path_buf());
                self.wizard.open = true;
                self.wizard.go(2, true);
            }
            Ok(p) => {
                self.prog_ui.issue =
                    Some(Issue { meta: meta.to_path_buf(), prog: p, state: FileState::Missing, autorun: false })
            }
            Err(e) => self.log(crate::app::Level::Error, e),
        }
    }

    /// Save the wizard's program into "Your programs" (or update the one
    /// being edited).
    pub(crate) fn save_from_wizard(&mut self) -> Option<PathBuf> {
        let w = &self.wizard;
        let (Some(src), Some(ins)) = (w.source.clone(), w.inspection.clone()) else { return None };
        let spec = w.run_spec().ok()?;
        let gpu_kind = ins.kind.is_gpu();
        let mut prog = match w.editing.as_deref().and_then(|m| load_saved(m).ok()) {
            Some(p) => p,
            None => SavedProgram {
                format: FORMAT.into(),
                name: String::new(),
                description: String::new(),
                kind: String::new(),
                isa: String::new(),
                program: ProgramFile::default(),
                args: vec![],
                stdin: None,
                files: vec![],
                env: vec![],
                machine: String::new(),
                run: RunOptions::default(),
                gpu: None,
                created: String::new(),
                simpipe_version: String::new(),
                about: String::new(),
                stresses: vec![],
                size: String::new(),
                inputs: String::new(),
                origin: String::new(),
            },
        };
        prog.name = if w.name.trim().is_empty() { src.name() } else { w.name.trim().to_string() };
        prog.description = w.description.trim().to_string();
        prog.kind = ins.kind.key().into();
        prog.isa = ins.isa.clone();
        prog.args = w.argv();
        prog.stdin = spec.stdin.clone();
        prog.env = spec.env.clone();
        prog.files = spec.files.iter().map(|(g, h)| FileMap { guest: g.clone(), host: h.clone() }).collect();
        prog.machine = if gpu_kind { w.gpu_preset.clone() } else { w.preset.clone() };
        prog.run = RunOptions {
            watchable: w.watchable,
            max_insts: w.max_insts,
            warmup_insts: w.warmup,
            roi_only: w.roi_only,
            sampling: w.sampling,
            sampling_unit: w.unit,
            sampling_interval: w.interval,
            pipeline_capture: w.pipeview,
        };
        prog.gpu = gpu_kind.then(|| GpuLaunch {
            grid: self.grid.to_vec(),
            block: self.block.to_vec(),
            buffers: self.buffers.iter().map(|b| format!("{}:{}:{}", b.ty.name(), b.count, b.init)).collect(),
            scalars: self.scalars.clone(),
            kernel: None,
        });
        // "inputs" follows the arguments unless it was written by hand.
        if prog.inputs.is_empty() || prog.inputs.starts_with(ARGS_INPUTS) {
            prog.inputs =
                if prog.args.is_empty() { String::new() } else { format!("{ARGS_INPUTS}{}", prog.args.join(" ")) };
        }
        let (source, pasted) = match &src {
            crate::wizard::ImportSource::File(p) => (Some(p.as_path()), None),
            crate::wizard::ImportSource::Pasted(t) => (None, Some(t.as_str())),
        };
        let editing = w.editing.clone();
        match save_program(&self.programs_dir.clone(), &mut prog, source, pasted, editing.as_deref()) {
            Ok(meta) => {
                self.hash_after_save(&meta, &prog);
                self.refresh_programs();
                self.log(crate::app::Level::Info, format!("saved {} to {}", prog.name, meta.display()));
                Some(meta)
            }
            Err(e) => {
                self.log(crate::app::Level::Error, format!("{} not saved to Your programs: {e}", prog.name));
                None
            }
        }
    }

    /// Change a saved program's description.
    pub(crate) fn set_saved_description(&mut self, meta: &Path, text: &str) -> Result<(), String> {
        let mut p = load_saved(meta)?;
        p.description = text.trim().to_string();
        save_program(&self.programs_dir.clone(), &mut p, None, None, Some(meta))?;
        self.refresh_programs();
        Ok(())
    }

    /// Point a saved program at another file (its file was missing or
    /// changed): stored again under the same entry.
    pub(crate) fn relocate_saved(&mut self, meta: &Path, file: &Path) -> Result<(), String> {
        let mut p = load_saved(meta)?;
        p.program.copied = false;
        let dir = self.programs_dir.clone();
        save_program(&dir, &mut p, Some(file), None, Some(meta))?;
        self.hash_after_save(meta, &p);
        self.refresh_programs();
        Ok(())
    }

    /// Remove a saved program (never its original file).
    pub(crate) fn remove_saved(&mut self, meta: &Path) -> Result<(), String> {
        remove_program(meta)?;
        self.refresh_programs();
        Ok(())
    }

    /// The context menu of a "Your programs" row.
    pub(crate) fn saved_row_menu(&mut self, resp: &eframe::egui::Response, e: &crate::catalog::Entry) {
        let Some(meta) = e.saved.clone() else { return };
        resp.context_menu(|ui| {
            if ui.button("Edit description...").clicked() {
                let d = load_saved(&meta).map(|p| p.description).unwrap_or_default();
                self.prog_ui.edit = Some((meta.clone(), d));
                ui.close();
            }
            if ui.button("Edit in the import wizard...").clicked() {
                self.edit_saved_in_wizard(&meta);
                ui.close();
            }
            if ui.button("Show the file").clicked() {
                if let Some(d) = meta.parent() {
                    crate::pymode_ui::open_in_file_manager(d);
                }
                ui.close();
            }
            ui.separator();
            if ui.button(RichText::new("Remove from Your programs...").color(theme::ERROR)).clicked() {
                self.prog_ui.remove = Some((meta.clone(), e.title.clone()));
                ui.close();
            }
        });
    }

    /// The sheets of "Your programs"; call once per frame.
    pub(crate) fn programs_sheets(&mut self, ctx: &eframe::egui::Context) {
        use crate::pymode_ui::{buttons_right, sheet_modal, warning_card};
        use crate::widgets::{self, Kind};
        let width = 480.0f32.min(ctx.content_rect().width() - 80.0).max(300.0);
        if let Some((meta, mut text)) = self.prog_ui.edit.clone() {
            let mut act = None;
            let resp = sheet_modal(ctx, "prog-edit", "Edit description", width, |ui| {
                ui.add(
                    eframe::egui::TextEdit::multiline(&mut text)
                        .desired_width(f32::INFINITY)
                        .desired_rows(4)
                        .margin(eframe::egui::Margin::symmetric(8, 6))
                        .hint_text("What does this program do? (optional)"),
                );
                ui.label(theme::hint("Shown when you hover the program in the PROGRAM menu."));
                ui.add_space(10.0);
                buttons_right(ui, |ui| {
                    if widgets::button(ui, None, "Save", Kind::Primary).clicked() {
                        act = Some(true);
                    }
                    if widgets::button(ui, None, "Cancel", Kind::Secondary).clicked() {
                        act = Some(false);
                    }
                });
            });
            if resp.should_close() && act.is_none() {
                act = Some(false);
            }
            match act {
                Some(true) => {
                    self.prog_ui.edit = None;
                    if let Err(e) = self.set_saved_description(&meta, &text) {
                        self.log(crate::app::Level::Error, e);
                    }
                }
                Some(false) => self.prog_ui.edit = None,
                None => self.prog_ui.edit = Some((meta, text)),
            }
        }
        if let Some((meta, name)) = self.prog_ui.remove.clone() {
            let mut act = None;
            let resp = sheet_modal(ctx, "prog-remove", "Remove from Your programs?", width, |ui| {
                ui.add(
                    eframe::egui::Label::new(theme::dim(format!(
                        "{name} leaves the PROGRAM menu, with its description and settings. The file you imported it \
                         from is not touched."
                    )))
                    .wrap(),
                );
                ui.add_space(10.0);
                buttons_right(ui, |ui| {
                    if widgets::button(ui, None, "Remove", Kind::Primary).clicked() {
                        act = Some(true);
                    }
                    if widgets::button(ui, None, "Cancel", Kind::Secondary).clicked() {
                        act = Some(false);
                    }
                });
            });
            if resp.should_close() && act.is_none() {
                act = Some(false);
            }
            if let Some(yes) = act {
                self.prog_ui.remove = None;
                if yes {
                    match self.remove_saved(&meta) {
                        Ok(()) => self.toast(crate::app::Level::Info, format!("Removed {name} from Your programs")),
                        Err(e) => self.log(crate::app::Level::Error, e),
                    }
                }
            }
        }
        if let Some(issue) = self.prog_ui.issue.clone() {
            #[derive(PartialEq)]
            enum A {
                Locate,
                Reimport,
                RunAnyway,
                Remove,
                Cancel,
            }
            let mut act = None;
            let missing = issue.state == FileState::Missing;
            let title = if missing { "Program file not found" } else { "Program file changed" };
            let resp = sheet_modal(ctx, "prog-issue", title, width, |ui| {
                let first = if missing {
                    format!("{} cannot run: its file is gone.", issue.prog.name)
                } else {
                    format!("The file of {} changed since you saved it.", issue.prog.name)
                };
                let path = issue.prog.program.path.display().to_string();
                warning_card(ui, &[first.as_str(), path.as_str()]);
                ui.add_space(8.0);
                ui.add(
                    eframe::egui::Label::new(theme::hint(if missing {
                        "Locate the file if it moved, or import it again; your description and settings are kept."
                    } else {
                        "Run it as it is now, locate the original, or import it again to keep this version."
                    }))
                    .wrap(),
                );
                ui.add_space(10.0);
                buttons_right(ui, |ui| {
                    if !missing && widgets::button(ui, None, "Run anyway", Kind::Primary).clicked() {
                        act = Some(A::RunAnyway);
                    }
                    if widgets::button(ui, None, "Locate...", if missing { Kind::Primary } else { Kind::Secondary })
                        .clicked()
                    {
                        act = Some(A::Locate);
                    }
                    if widgets::button(ui, None, "Import again...", Kind::Secondary).clicked() {
                        act = Some(A::Reimport);
                    }
                    if widgets::button(ui, None, "Remove", Kind::Ghost).clicked() {
                        act = Some(A::Remove);
                    }
                    if widgets::button(ui, None, "Cancel", Kind::Ghost).clicked() {
                        act = Some(A::Cancel);
                    }
                });
            });
            if resp.should_close() && act.is_none() {
                act = Some(A::Cancel);
            }
            if let Some(a) = act {
                self.prog_ui.issue = None;
                match a {
                    A::Cancel => {}
                    A::RunAnyway => self.run_saved(&issue.meta, &issue.prog, issue.autorun),
                    A::Remove => self.prog_ui.remove = Some((issue.meta.clone(), issue.prog.name.clone())),
                    A::Locate => {
                        if let Some(f) = crate::dialogs::FileDialog::new()
                            .set_title(format!("Locate {}", issue.prog.name))
                            .set_file_name(
                                issue
                                    .prog
                                    .program
                                    .original
                                    .file_name()
                                    .map(|f| f.to_string_lossy().into_owned())
                                    .unwrap_or_default(),
                            )
                            .pick_file()
                        {
                            match self.relocate_saved(&issue.meta, &f) {
                                Ok(()) => self.open_saved_program(&issue.meta, issue.autorun),
                                Err(e) => self.log(crate::app::Level::Error, e),
                            }
                        }
                    }
                    A::Reimport => {
                        let start = [&issue.prog.program.original, &issue.prog.program.path]
                            .into_iter()
                            .find(|p| p.exists())
                            .cloned();
                        self.wizard.open_fresh();
                        if let Some(p) = start {
                            self.wizard_from_saved(&SavedProgram {
                                program: ProgramFile { path: p, ..issue.prog.program.clone() },
                                ..issue.prog.clone()
                            });
                            self.wizard.go(1, true);
                        }
                        self.wizard.editing = Some(issue.meta.clone());
                        self.wizard.save = true;
                        self.wizard.name = issue.prog.name.clone();
                        self.wizard.description = issue.prog.description.clone();
                    }
                }
            }
        }
    }
}

/// An argument as the wizard's argument field takes it (quoted when it has
/// spaces or quotes).
fn quote_arg(a: &str) -> String {
    if !a.is_empty() && !a.chars().any(|c| c.is_whitespace() || c == '"' || c == '\'' || c == '\\') {
        return a.to_string();
    }
    format!("\"{}\"", a.replace('\\', "\\\\").replace('"', "\\\""))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ex(rel: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples").join(rel)
    }

    #[test]
    fn simt_and_spirv_kernels_load_as_simt() {
        let k = load_gpu_file(&ex("gpu/vector_add.simt"), None).unwrap();
        assert_eq!(k.name, "vector_add.simt");
        assert!(gpu::Gpu::assemble(&k.simt).is_ok());
        let k = load_gpu_file(&ex("gpu/opencl/vector_add.spv"), None).unwrap();
        assert!(k.simt.contains(".kernel"), "{}", k.simt);
        assert!(gpu::Gpu::assemble(&k.simt).is_ok());
        assert!(is_gpu_file(&ex("gpu/opencl/vector_add.spv")) && is_gpu_file(&ex("gpu/saxpy.simt")));
        assert!(is_gpu_file(&ex("gpu/plans/overlap.toml")));
        assert!(!is_gpu_file(&ex("configs/big_core.toml")) && !is_gpu_file(&ex("riscv/hello.s")));
    }

    #[test]
    fn plans_open_as_whole_plans() {
        let k = load_gpu_file(&ex("gpu/plans/serial.toml"), None).unwrap();
        assert_eq!(k.name, "serial.toml");
        assert_eq!(k.preset.as_deref(), Some("edu-small"));
        assert!(k.launch.is_none(), "a plan runs whole, not as one launch");
        let p = k.plan.expect("the plan");
        assert_eq!((p.commands, p.launches.len(), p.kernel_key.as_str()), (8, 2, "vadd"));
        assert_eq!((p.launches[0].grid, p.launches[0].block), ([16, 1, 1], [256, 1, 1]));
        let a = p.buffers.iter().find(|b| b.name == "a").unwrap();
        assert_eq!((a.count, f32::from_bits(a.host[3])), (4096, 3.0));
        assert!(k.note.unwrap().contains("runs as a whole launch plan"));
        // Inline lists of values (the SHOC MD positions) read through the
        // engine's parser.
        let md = load_gpu_file(&ex("gpu/plans/tp-md.toml"), None).unwrap().plan.unwrap();
        let pos = md.buffers.iter().find(|b| b.name == "position").unwrap();
        assert_eq!((pos.count, f32::from_bits(pos.host[0])), (2048, 1.46875));
        assert_eq!(pos.init.describe(pos.elem, pos.count), "2048 values");
        // A kernel of a plan, focused: lud's second kernel.
        let lud = ex("gpu/thirdparty/rodinia/lud.simt");
        let k = load_plan(&ex("gpu/plans/tp-lud.toml"), Some((&lud, Some("lud_perimeter")))).unwrap();
        assert!(k.simt.contains("lud_perimeter"), "{}", &k.simt[..80.min(k.simt.len())]);
        assert_eq!(k.plan.unwrap().kernel_key, "perimeter");
    }

    #[test]
    fn times_are_iso_8601() {
        assert_eq!(iso_time(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_time(1_798_201_800), "2026-12-25T12:30:00Z");
        assert_eq!(iso_time(951_782_400), "2000-02-29T00:00:00Z");
    }

    #[test]
    fn bad_gpu_files_say_why() {
        let dir = std::env::temp_dir().join(format!("simpipe-ui-gpufiles-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("broken.spv");
        std::fs::write(&p, b"not spir-v").unwrap();
        assert!(load_gpu_file(&p, None).is_err());
        let p = dir.join("empty plan.toml");
        std::fs::write(&p, "[kernels]\n").unwrap();
        assert!(load_gpu_file(&p, None).unwrap_err().contains("launches no kernel"));
        assert!(load_gpu_file(&dir.join("missing.simt"), None).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
