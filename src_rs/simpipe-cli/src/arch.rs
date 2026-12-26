//! `simpipe arch`: list, show, install and draw architectures, and the
//! resolution of `-c NAME` (a library or user architecture) for the other
//! commands.

use std::io::{BufRead, IsTerminal};
use std::path::Path;
use std::process::ExitCode;

use simpipe_core::archlib::{self, ArchEntry, ArchKind, ArchSource, Resolved};
use simpipe_core::config::{self, SimConfig};
use simpipe_core::figure::{Detail, FigureOptions, Theme};
use simpipe_core::gpu::{self, config::GpuConfig};
use simpipe_core::SimError;

#[derive(clap::Subcommand)]
pub enum ArchCmd {
    /// List the architectures: the built-in library and your own (in the
    /// user architectures directory and $SIMPIPE_ARCH_PATH).
    List {
        /// Print JSON instead of a table.
        #[arg(long)]
        json: bool,
        /// Only CPU or only GPU architectures.
        #[arg(long, value_parser = ["cpu", "gpu"])]
        kind: Option<String>,
    },
    /// Show an architecture: its metadata, the Python code it imports, a
    /// summary and its file.
    Show {
        /// Architecture name or file.
        arch: String,
    },
    /// Install an architecture file so that `-c NAME` and the desktop app
    /// find it. The directories of its Python units are copied with it;
    /// the Python code it imports is listed first and must be confirmed.
    Install {
        /// The architecture file (TOML or JSON).
        file: String,
        /// Install under this name [default: the file's `[arch].name`, else
        /// its file name].
        #[arg(long)]
        name: Option<String>,
        /// Replace an installed architecture of the same name.
        #[arg(long)]
        force: bool,
        /// Do not ask for confirmation (required without a terminal when
        /// the architecture imports Python code).
        #[arg(short, long)]
        yes: bool,
    },
    /// Print the user architectures directory.
    Path,
    /// Draw the architecture figure (SVG) of an architecture, a
    /// configuration file or a preset.
    Figure {
        /// Architecture name or file [default: the -c file, -p preset or
        /// --gpu-preset, else ooo-medium].
        arch: Option<String>,
        /// Configuration or architecture file (or name).
        #[arg(short, long, conflicts_with = "arch")]
        config: Option<String>,
        /// CPU preset.
        #[arg(short, long)]
        preset: Option<String>,
        /// GPU preset (draws the GPU alone).
        #[arg(long, conflicts_with = "preset")]
        gpu_preset: Option<String>,
        /// Override a value by dotted path, e.g. `cores=4`.
        #[arg(short = 's', long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
        /// Colour theme.
        #[arg(long, default_value = "light", value_parser = ["light", "dark"])]
        theme: String,
        /// How much of each core or CU is drawn.
        #[arg(long, default_value = "auto", value_parser = ["auto", "chip", "core"])]
        detail: String,
        /// Width in pixels.
        #[arg(long, default_value_t = 1200, value_parser = clap::value_parser!(u32).range(200..=10000))]
        width: u32,
        /// Write the SVG to this file instead of standard output.
        #[arg(short, long)]
        output: Option<String>,
    },
}

// ----------------------------------------------------------- -c resolution

fn wrong_kind(arg: &str, kind: ArchKind) -> SimError {
    SimError::Config(match kind {
        ArchKind::Gpu => format!(
            "`{arg}` is a GPU architecture: run kernels on it with `simpipe gpu KERNEL -c {arg}` \
             (`simpipe config --gpu -c {arg}` prints it)"
        ),
        ArchKind::Cpu => {
            format!("`{arg}` is a CPU architecture: run programs on it with `simpipe run PROGRAM -c {arg}`")
        }
    })
}

fn is_file_arg(arg: &str) -> bool {
    Path::new(arg).exists() || archlib::is_path_like(arg)
}

/// The file behind `-c ARG` (the trust rule of Python components): ARG
/// itself, or the file of the user architecture it names. `None` for a
/// library entry, which has no file.
pub fn arch_file(arg: Option<&str>) -> Option<std::path::PathBuf> {
    let arg = arg?;
    if is_file_arg(arg) {
        return Some(arg.into());
    }
    archlib::resolve(arg).ok().and_then(|r| r.file)
}

/// The CPU configuration of `-c ARG`: a file (merged over `base` unless it
/// names a preset), else a library or user architecture by name.
pub fn cpu_config(arg: &str, base: &str) -> Result<SimConfig, SimError> {
    if is_file_arg(arg) {
        return SimConfig::from_file_over(arg, base);
    }
    let r = archlib::resolve(arg).map_err(SimError::Config)?;
    if r.kind != ArchKind::Cpu {
        return Err(wrong_kind(arg, r.kind));
    }
    archlib::cpu_config(&r, base)
}

/// The GPU configuration of `-c ARG` when ARG names an architecture (not a
/// file); `None` for a file, which the GPU file loader reads.
pub fn gpu_named(arg: Option<&str>, base: &str) -> Result<Option<GpuConfig>, SimError> {
    let Some(arg) = arg else { return Ok(None) };
    if is_file_arg(arg) {
        return Ok(None);
    }
    let r = archlib::resolve(arg).map_err(SimError::Config)?;
    if r.kind != ArchKind::Gpu {
        return Err(wrong_kind(arg, r.kind));
    }
    archlib::gpu_config(&r, base).map(Some)
}

// ------------------------------------------------------------------ commands

pub fn run(cmd: ArchCmd) -> Result<ExitCode, SimError> {
    match cmd {
        ArchCmd::List { json, kind } => list(json, kind.as_deref()),
        ArchCmd::Show { arch } => show(&arch),
        ArchCmd::Install { file, name, force, yes } => install(&file, name.as_deref(), force, yes),
        ArchCmd::Path => {
            outln!("{}", archlib::user_dir().display());
            Ok(ExitCode::SUCCESS)
        }
        ArchCmd::Figure { arch, config, preset, gpu_preset, set, theme, detail, width, output } => {
            figure(arch.or(config), preset, gpu_preset, &set, &theme, &detail, width, output.as_deref())
        }
    }
}

fn source_name(s: ArchSource) -> &'static str {
    match s {
        ArchSource::Library => "library",
        ArchSource::User => "user",
    }
}

/// Library entries hidden by a user entry of the same name.
fn shadowed(all: &[ArchEntry], e: &ArchEntry) -> bool {
    e.source == ArchSource::Library
        && all.iter().any(|u| u.source == ArchSource::User && u.name == e.name && u.error.is_none())
}

fn list(json: bool, kind: Option<&str>) -> Result<ExitCode, SimError> {
    let all = archlib::discover();
    let shown: Vec<&ArchEntry> = all.iter().filter(|e| kind.is_none_or(|k| e.kind.as_str() == k)).collect();
    if json {
        let v: Vec<serde_json::Value> = shown
            .iter()
            .map(|e| {
                let mut v = serde_json::to_value(e).unwrap_or_default();
                v["shadowed"] = serde_json::Value::Bool(shadowed(&all, e));
                v
            })
            .collect();
        outln!("{}", serde_json::to_string_pretty(&v).unwrap());
        return Ok(ExitCode::SUCCESS);
    }
    if shown.is_empty() {
        outln!("No architectures.");
        return Ok(ExitCode::SUCCESS);
    }
    let w = shown.iter().map(|e| e.name.len()).max().unwrap_or(4).max(4);
    outln!("{:<w$}  KIND  SOURCE   DESCRIPTION", "NAME");
    for e in &shown {
        let mut notes = Vec::new();
        if !e.needs_python.is_empty() {
            notes.push("needs Python mode".to_string());
        }
        if shadowed(&all, e) {
            notes.push("hidden by a user architecture of the same name".to_string());
        }
        let desc = if let Some(err) = &e.error {
            format!("error: {err}")
        } else if notes.is_empty() {
            e.meta.description.clone()
        } else {
            format!("{} [{}]", e.meta.description, notes.join("; "))
        };
        outln!("{:<w$}  {:<4}  {:<7}  {}", e.name, e.kind.as_str(), source_name(e.source), desc.trim());
    }
    outln!("\nUser architectures directory: {}", archlib::user_dir().display());
    Ok(ExitCode::SUCCESS)
}

/// A one-paragraph summary of a configuration.
fn summary(r: &Resolved) -> Result<String, SimError> {
    Ok(match r.kind {
        ArchKind::Cpu => {
            let c = archlib::cpu_config(r, "ooo-medium")?;
            let core = match c.model {
                config::CoreModel::Ooo => format!(
                    "out-of-order, {}-wide fetch, {}-wide issue, ROB {}",
                    c.ooo.fetch_width, c.ooo.issue_width, c.ooo.rob_size
                ),
                config::CoreModel::InOrder => {
                    format!(
                        "in-order, {}-wide issue, {} execute stages",
                        c.inorder.issue_width, c.inorder.execute_stages
                    )
                }
            };
            let lvl = |n: &str, s: Option<u32>| s.map(|kb| format!("{n} {}", size(kb))).unwrap_or_default();
            let caches: Vec<String> = [
                lvl("L1I", Some(c.mem.l1i.size_kb)),
                lvl("L1D", Some(c.mem.l1d.size_kb)),
                lvl("L2", c.mem.l2.as_ref().map(|l| l.size_kb)),
                lvl("L3", c.mem.l3.as_ref().map(|l| l.size_kb)),
            ]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
            let mut s = format!(
                "{} x {core} at {} GHz; {}; DRAM {} x{}",
                c.cores,
                c.freq_ghz,
                caches.join(" / "),
                c.mem.dram.preset,
                c.mem.dram.channels
            );
            if !c.custom.units.is_empty() {
                let u: Vec<String> = c.custom.units.iter().map(|u| format!("{} ({})", u.name, u.impl_)).collect();
                s.push_str(&format!("; custom units: {}", u.join(", ")));
            }
            if c.gpu.enabled() {
                s.push_str(&format!("; GPU {}", c.gpu.preset));
            }
            s
        }
        ArchKind::Gpu => {
            let g = archlib::gpu_config(r, "edu-small")?;
            let mut s = format!(
                "{} CUs at {} GHz, {} schedulers per CU, SG size {}, ALU {} x {} lanes; L1 {} / L2 {}; local memory {} per CU",
                g.num_sms,
                g.clock_ghz,
                g.schedulers_per_sm,
                g.warp_size,
                g.alu.units,
                g.alu.lanes,
                size(g.l1.size_kb),
                size(g.l2.size_kb),
                size((g.shared_mem_per_sm / 1024) as u32)
            );
            if !g.custom_units.is_empty() {
                let u: Vec<String> = g.custom_units.iter().map(|u| format!("{} ({})", u.name, u.impl_)).collect();
                s.push_str(&format!("; custom units: {}", u.join(", ")));
            }
            s
        }
    })
}

fn size(kb: u32) -> String {
    if kb >= 1024 && kb.is_multiple_of(1024) {
        format!("{} MiB", kb / 1024)
    } else {
        format!("{kb} KiB")
    }
}

fn show(arg: &str) -> Result<ExitCode, SimError> {
    let r = archlib::resolve(arg).map_err(SimError::Config)?;
    let meta = r.meta.clone().unwrap_or_default();
    let name = if meta.name.is_empty() { arg.to_string() } else { meta.name.clone() };
    outln!("{name} ({} architecture)", r.kind.as_str().to_uppercase());
    if !meta.description.is_empty() {
        outln!("  {}", meta.description);
    }
    match &r.file {
        Some(f) => outln!("  file:     {}", f.display()),
        None => outln!("  source:   built-in library"),
    }
    if !meta.author.is_empty() {
        outln!("  author:   {}", meta.author);
    }
    if !meta.version.is_empty() {
        outln!("  version:  {}", meta.version);
    }
    if !meta.tags.is_empty() {
        outln!("  tags:     {}", meta.tags.join(", "));
    }
    match summary(&r) {
        Ok(s) => outln!("  summary:  {s}"),
        Err(e) => outln!("  error:    {e}"),
    }
    match archlib::python_imports(&r) {
        Ok(p) if !p.is_empty() => {
            outln!("  Python code it imports (needs Python mode from the CLI and app):");
            for (n, i, path) in p {
                if path.is_empty() {
                    outln!("    {n}: {i}");
                } else {
                    outln!("    {n}: {i} (from {path})");
                }
            }
        }
        _ => {}
    }
    let text = match &r.file {
        Some(f) => simpipe_core::hostpath::read_input_string(f, simpipe_core::hostpath::MAX_TEXT_BYTES)
            .map_err(|e| SimError::Config(format!("{}: {e}", f.display())))?,
        None => archlib::LIBRARY.iter().find(|e| e.name == name).map(|e| e.toml.to_string()).unwrap_or_default(),
    };
    outln!("\n{}", text.trim_end());
    Ok(ExitCode::SUCCESS)
}

fn confirm(question: &str) -> Result<bool, SimError> {
    if !std::io::stdin().is_terminal() {
        return Err(SimError::Config(
            "this architecture imports Python code; confirm with --yes (no terminal to ask on)".into(),
        ));
    }
    err!("{question} [y/N] ");
    let mut line = String::new();
    std::io::stdin().lock().read_line(&mut line).map_err(|e| SimError::Other(e.to_string()))?;
    Ok(matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes"))
}

fn install(file: &str, name: Option<&str>, force: bool, yes: bool) -> Result<ExitCode, SimError> {
    let plan = archlib::plan_install(Path::new(file), name).map_err(SimError::Config)?;
    if plan.exists && !force {
        return Err(SimError::Config(format!(
            "architecture `{}` is already installed ({}); use --force to replace it",
            plan.name,
            plan.dest.display()
        )));
    }
    outln!("Installing `{}` ({}) as {}", plan.name, plan.kind.as_str(), plan.dest.display());
    if !plan.python.is_empty() {
        outln!("It runs Python code from:");
        for (n, i, p) in &plan.python {
            let module = i.trim_start_matches("python:");
            if p.is_empty() {
                outln!("  {n}: {module} (from the Python environment)");
            } else {
                outln!("  {n}: {module} (from {p})");
            }
        }
        for (from, to) in &plan.copies {
            outln!("  copy {} -> {}", from.display(), to.display());
        }
        outln!("Installed architectures run this code without asking again when Python mode is on.");
        if !yes && !confirm("Install it?")? {
            errln!("simpipe: not installed");
            return Ok(ExitCode::from(1));
        }
    }
    let dest = archlib::install(&plan, force).map_err(SimError::Config)?;
    outln!("Installed {}", dest.display());
    match plan.kind {
        ArchKind::Cpu => outln!("Run it with `simpipe run PROGRAM -c {}`.", plan.name),
        ArchKind::Gpu => outln!("Run kernels on it with `simpipe gpu KERNEL -c {}`.", plan.name),
    }
    Ok(ExitCode::SUCCESS)
}

#[allow(clippy::too_many_arguments)]
fn figure(
    arch: Option<String>,
    preset: Option<String>,
    gpu_preset: Option<String>,
    set: &[String],
    theme: &str,
    detail: &str,
    width: u32,
    output: Option<&str>,
) -> Result<ExitCode, SimError> {
    let o = FigureOptions {
        theme: if theme == "dark" { Theme::Dark } else { Theme::Light },
        detail: match detail {
            "chip" => Detail::Chip,
            "core" => Detail::Core,
            _ => Detail::Auto,
        },
        width,
        title: None,
    };
    let gpu_kind = match (&arch, &gpu_preset) {
        (_, Some(_)) => true,
        (Some(a), None) => archlib::resolve(a).map_err(SimError::Config)?.kind == ArchKind::Gpu,
        (None, None) => false,
    };
    let svg = if gpu_kind {
        let base = gpu_preset.as_deref().unwrap_or("edu-small");
        if gpu::preset(base).is_none() {
            return Err(SimError::Config(format!("unknown GPU preset `{base}` (see `simpipe presets`)")));
        }
        let g = super::gpu_config_from(base, arch.as_deref(), set)?;
        simpipe_core::figure::gpu_figure(&g, &o)
    } else {
        let base = preset.as_deref().unwrap_or("ooo-medium");
        if config::preset(base).is_none() {
            return Err(SimError::Config(format!("unknown preset `{base}` (see `simpipe presets`)")));
        }
        let mut c = match &arch {
            Some(a) => cpu_config(a, base)?,
            None => config::preset(base).unwrap(),
        };
        let mut sets = Vec::with_capacity(set.len());
        for kv in set {
            let (k, v) =
                kv.split_once('=').ok_or_else(|| SimError::Config(format!("--set expects KEY=VALUE, got `{kv}`")))?;
            sets.push((k, v));
        }
        c.set_all(&sets)?;
        c.validate()?;
        simpipe_core::figure::cpu_figure(&c, &o)
    };
    match output {
        Some(path) => {
            std::fs::write(path, svg).map_err(|e| SimError::Other(format!("{path}: {e}")))?;
            errln!("wrote {path}");
        }
        None => out!("{svg}"),
    }
    Ok(ExitCode::SUCCESS)
}
