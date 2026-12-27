//! Screenshot and demo-video modes (for documentation and the website).
//!
//! * `SIMPIPE_UI_SHOTS=<dir>`: loads CoreMark, runs it, captures every tab
//!   (CPU and GPU) to `<dir>/<nn>-<mode>-<tab>.png`, then the import wizard
//!   at each step and a single-step pipeline view, and exits.
//! * `SIMPIPE_UI_VIDEO=<file.mp4>`: plays a scripted product tour with an
//!   animated cursor, pipes every frame into ffmpeg (30 fps, H.264) and exits.
//! * `SIMPIPE_UI_PRESET=<name>`, `SIMPIPE_UI_GPU_PRESET=<name>`: the CPU and
//!   GPU machines of the showcase; `SIMPIPE_UI_SPEED=<cycles/s>` slows its run.
//! * `SIMPIPE_UI_SET=key=value[,key=value]`: overrides CPU parameters before
//!   the showcase program loads (for example `cores=4`), for layout checks.
//! * `SIMPIPE_UI_PIPE_FILTER=<query>`: pre-fills the pipeline filter (prefix
//!   `dim:` to dim instead of hide).
//! * `SIMPIPE_UI_VIDEO_ARCH=<file.mp4>`: a 60 s tour of the Architecture tab
//!   (CPU core, in-order threads, multi-core chip, GPU device and compute
//!   unit, the execution models, then a pull-back to a wall of live heat
//!   maps), at 30 fps. The simulations advance by scripted steps and the
//!   animation follows the video clock, so the result does not depend on the
//!   host's speed.
//! * `SIMPIPE_UI_CORES_MT=<n>[,<n>]`: the core counts of the Cores shots
//!   that run a pthreads program (default 4 and 16).
//! * `SIMPIPE_UI_SHOTS_ONLY=<tab>[,<tab>]`: captures only these tabs (and
//!   `wizard` / `step` / `compare` / `settings`), for quick layout checks.
//!
//! Screenshot and video modes never read or write the saved session (see
//! `session.rs`), so every capture starts from the same defaults.
//! * `SIMPIPE_UI_CFG_OPEN=<path>[,<path>]` (`SIMPIPE_UI_GPU_CFG_OPEN` for the
//!   GPU): opens these sections of the configuration panel (`bpred`,
//!   `mem.l3`...) and scrolls the first into view; `SIMPIPE_UI_CFG_FILTER`
//!   pre-fills its search; `SIMPIPE_UI_CFG_ALL=1` shows every parameter.
//! * `SIMPIPE_UI_GPU_CUSTOM=<n>`: gives the GPU `n` sample custom units
//!   (built-in and Python), for layout checks of the Architecture tab.
//! * `SIMPIPE_UI_ARCH_VIEW=chip|core:N|device|cu:N[,whole][,noflow][,power]`:
//!   the Architecture tab's initial view (`power`: the Power colour mode).
//! * `SIMPIPE_UI_SCALE=<factor>`: the interface scale of the captures
//!   (0.75 to 2.0), for layout checks.
//! * `SIMPIPE_UI_GPU_KERNEL=<file.simt>` and `SIMPIPE_UI_GPU_LAUNCH=
//!   grid=X,Y,Z;block=X,Y,Z;scalars=..;buffers=type:count:init,..`: the GPU
//!   shots run this kernel and launch instead of the built-in vector add.
//! * `SIMPIPE_UI_GPU_PAUSE_AT=<cycles>`: the live Cores shot (`cores-live`)
//!   starts the GPU launch paused and steps it this far (default 3000)
//!   before the capture; `SIMPIPE_UI_CORES_CU=<n>` selects the CU it shows,
//!   and `SIMPIPE_UI_LIVE_TAB=dashboard` captures the GPU dashboard instead.
//!   The live GPU Dashboard shot (`dashboard-live`) pauses there too. With
//!   a launch plan as the kernel (`SIMPIPE_UI_GPU_KERNEL=plan.toml`) the
//!   cycles are the plan's.
//! * `SIMPIPE_UI_GPU_DASH_SCROLL=<card>`: the GPU Dashboard scrolls this card
//!   into view (`issue`, `occupancy`, `mix`, `barrier`, `timeline`, `exec`,
//!   `roofline`, `ipc`, `memory`, `profile`). In screenshot mode every GPU
//!   Dashboard card wider than its column is reported on standard error
//!   (`overflow: ...`), for layout checks, and so is every widget a shot
//!   shows cut at the right edge of its panel or container
//!   (`widgets::horizontal_overflows`), as is every pair of texts painted
//!   over each other (`overlap: ...`, `widgets::text_overlaps`).
//! * `SIMPIPE_UI_BUFFER_SHOW=<n>`: the Buffers tab shows the first `n`
//!   elements of each buffer; `SIMPIPE_UI_MEMORY_OPEN=<level>[,<level>]`
//!   opens these levels of the Memory tab's caches table (`l1d`, `l2`) and
//!   scrolls the table into view (an empty list only scrolls).
//! * `SIMPIPE_UI_COMPARE=running|stopped`: the Compare shot runs the whole
//!   program on both machines and captures the runs in progress, or stops
//!   them at once and captures the stopped state.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

use eframe::egui::{self, pos2, vec2, Color32, Pos2, Rect, Shape, Stroke};

use crate::app::{App, Mode, Tab};
use crate::arch::layout_cpu::CpuView;
use crate::arch::layout_gpu::GpuView;

type Slot = Arc<Mutex<Option<Arc<egui::ColorImage>>>>;

fn save_png(path: &std::path::Path, img: &egui::ColorImage) {
    let [w, h] = img.resolution();
    let rgba: Vec<u8> = img.pixels().iter().flat_map(|c| c.to_array()).collect();
    if let Err(e) = image::save_buffer(path, &rgba, w as u32, h as u32, image::ColorType::Rgba8) {
        eprintln!("screenshot {}: {e}", path.display());
    } else {
        eprintln!("saved {}", path.display());
    }
}

// ------------------------------------------------------------- screenshots
/// The Compare shot's runs (`SIMPIPE_UI_COMPARE`): in progress, or stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompareState {
    Running,
    Stopped,
}

fn compare_state() -> Option<CompareState> {
    match std::env::var("SIMPIPE_UI_COMPARE").ok()?.as_str() {
        "running" => Some(CompareState::Running),
        "stopped" => Some(CompareState::Stopped),
        _ => None,
    }
}

enum Phase {
    Start,
    Warm(u32),
    Settle(u32),
    Waiting,
}

/// One screenshot of the plan.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Shot {
    Tab(Mode, Tab),
    /// The import wizard at this step (0..4).
    Wizard(usize),
    /// The Pipeline view right after a single-cycle step.
    Step,
    /// The Compare tab after running the showcase program on two machines.
    Compare,
    /// The Settings window at a section (0: Appearance; see
    /// [`SETTINGS_SHOTS`]).
    Settings(usize),
    /// Extra Python components states (see [`PY_EXTRA_SHOTS`]).
    PyExtra(usize),
    /// The Cores tab with a pthreads program on this many cores
    /// (`sim.multithreaded`).
    CoresMt(u32),
    /// The GPU Cores tab in the middle of a paused launch.
    CoresLive,
    /// The GPU Dashboard in the middle of a paused launch.
    DashLive,
    /// Settings > Python components in each state (see [`PY_SHOTS`]).
    Python(usize),
    /// The file workflows (see [`FILE_SHOTS`]).
    Files(usize),
    /// OpenCL support's sheets and Settings states (see [`OCL_SHOTS`]).
    OpenCl(usize),
}

/// OpenCL support's states (`SIMPIPE_UI_SHOTS_ONLY=opencl`): the sheet for a
/// kernel without a compiler (over the GPU window), then Settings.
pub const OCL_SHOTS: [&str; 17] = [
    "needed",
    "myself",
    "myself-copied",
    "off",
    "consent",
    "installing",
    "details",
    "installed",
    "on",
    "found",
    "chosen",
    "turnoff",
    "network",
    "proxy",
    "disk",
    "nowheel",
    "nopython",
];

/// The file-workflow states captured by [`Shot::Files`] (`SIMPIPE_UI_SHOTS_ONLY=files`).
pub const FILE_SHOTS: [&str; 12] = [
    "home-cpu",
    "home-gpu",
    "menu-cpu",
    "menu-gpu",
    "wizard-gpu",
    "wizard-configure",
    "wizard-review",
    "mine-menu",
    "edit-description",
    "missing",
    "load-error",
    "export",
];

/// The Settings views captured by [`Shot::Settings`]: each section, a
/// search, and a reset waiting for its confirmation.
pub const SETTINGS_SHOTS: [&str; 11] = [
    "appearance",
    "simulation",
    "console",
    "files",
    "python",
    "opencl",
    "keyboard",
    "data",
    "about",
    "search",
    "confirm",
];

/// More Python components states (`SIMPIPE_UI_SHOTS_ONLY=python`), named
/// after the others so their numbers stay.
pub const PY_EXTRA_SHOTS: [&str; 7] = ["details", "turnoff", "cancelled", "network", "proxy", "disk", "status-update"];

/// The Python components states captured by [`Shot::Python`].
pub const PY_SHOTS: [&str; 14] = [
    "off",
    "consent",
    "installing",
    "installed",
    "on",
    "error",
    "nopython",
    "picker",
    "picker-long",
    "trust",
    "import",
    "run",
    "pipeline",
    "arch",
];

pub struct Shots {
    /// Frames the first CPU shot may still wait for the run to make progress.
    wait_budget: u32,
    slot: Slot,
    dir: PathBuf,
    plan: Vec<Shot>,
    /// File number of each shot of the plan.
    numbers: Vec<usize>,
    idx: usize,
    phase: Phase,
    step_ready: bool,
    step_sent: bool,
    /// When the current shot's view was entered (animations settle in
    /// real time too, such as the tab underline).
    entered: std::time::Instant,
    /// Cores of the multithreaded program loaded for a `CoresMt` shot.
    cores_loaded: u32,
}

impl Shots {
    pub fn from_env() -> Option<Shots> {
        let dir = PathBuf::from(std::env::var_os("SIMPIPE_UI_SHOTS")?);
        std::fs::create_dir_all(&dir).ok()?;
        let mut plan: Vec<Shot> = vec![Shot::Tab(Mode::Cpu, Tab::Home)];
        plan.extend(
            Tab::CPU
                .iter()
                .filter(|t| !matches!(t, Tab::Home | Tab::Compare | Tab::Cores))
                .map(|&t| Shot::Tab(Mode::Cpu, t)),
        );
        plan.extend(Tab::GPU.iter().filter(|t| !matches!(t, Tab::Home)).map(|&t| Shot::Tab(Mode::Gpu, t)));
        plan.extend((0..4).map(Shot::Wizard));
        plan.push(Shot::Step);
        plan.push(Shot::Compare);
        plan.extend((0..SETTINGS_SHOTS.len()).map(Shot::Settings));
        // The Cores shots run last: they pause, reload and reconfigure.
        plan.push(Shot::Tab(Mode::Cpu, Tab::Cores));
        // SIMPIPE_UI_CORES_MT="2,4" picks the core counts of these shots.
        let mt: Vec<u32> = std::env::var("SIMPIPE_UI_CORES_MT")
            .ok()
            .map(|v| v.split(',').filter_map(|n| n.trim().parse().ok()).filter(|&n| n >= 1).collect())
            .filter(|v: &Vec<u32>| !v.is_empty())
            .unwrap_or_else(|| vec![4, 16]);
        plan.extend(mt.into_iter().map(Shot::CoresMt));
        // The Cores tab after the launch, then in the middle of one.
        plan.retain(|s| *s != Shot::Tab(Mode::Gpu, Tab::GpuCores));
        plan.push(Shot::Tab(Mode::Gpu, Tab::GpuCores));
        plan.push(Shot::CoresLive);
        plan.extend((0..PY_SHOTS.len()).map(Shot::Python));
        plan.push(Shot::DashLive);
        plan.extend((0..FILE_SHOTS.len()).map(Shot::Files));
        plan.extend((0..PY_EXTRA_SHOTS.len()).map(Shot::PyExtra));
        plan.extend((0..OCL_SHOTS.len()).map(Shot::OpenCl));
        // File numbers follow the full plan, with the shots added later (the
        // Architecture tab, Compare, Settings) numbered after everything
        // else, so that adding them kept the names of the other screenshots.
        let late = |s: &Shot| {
            matches!(
                s,
                Shot::Tab(_, Tab::Architecture | Tab::Cores | Tab::GpuCores | Tab::Events)
                    | Shot::Tab(Mode::Gpu, Tab::Console)
                    | Shot::Compare
                    | Shot::Settings(_)
                    | Shot::PyExtra(_)
                    | Shot::CoresMt(_)
                    | Shot::CoresLive
                    | Shot::Python(_)
                    | Shot::DashLive
                    | Shot::Files(_)
                    | Shot::OpenCl(_)
            )
        };
        let regular = plan.iter().filter(|s| !late(s)).count();
        let mut k = 0;
        let mut numbers = Vec::new();
        for s in &plan {
            numbers.push(match s {
                Shot::Tab(Mode::Cpu, Tab::Architecture) => regular,
                Shot::Tab(Mode::Gpu, Tab::Architecture) => regular + 1,
                Shot::Compare => regular + 2,
                Shot::Settings(_) => regular + 3,
                Shot::Tab(Mode::Cpu, Tab::Cores) => regular + 4,
                Shot::CoresMt(n) if *n <= 4 => regular + 5,
                Shot::CoresMt(_) => regular + 6,
                Shot::Tab(Mode::Gpu, Tab::GpuCores) => regular + 7,
                Shot::CoresLive => regular + 8,
                Shot::Python(k) => regular + 9 + k,
                Shot::DashLive => regular + 9 + PY_SHOTS.len(),
                Shot::Files(k) => regular + 10 + PY_SHOTS.len() + k,
                Shot::Tab(Mode::Cpu, Tab::Events) => regular + 10 + PY_SHOTS.len() + FILE_SHOTS.len(),
                Shot::Tab(Mode::Gpu, Tab::Events) => regular + 11 + PY_SHOTS.len() + FILE_SHOTS.len(),
                Shot::Tab(Mode::Gpu, Tab::Console) => regular + 12 + PY_SHOTS.len() + FILE_SHOTS.len(),
                Shot::PyExtra(k) => regular + 13 + PY_SHOTS.len() + FILE_SHOTS.len() + k,
                Shot::OpenCl(k) => regular + 13 + PY_SHOTS.len() + FILE_SHOTS.len() + PY_EXTRA_SHOTS.len() + k,
                _ => {
                    k += 1;
                    k - 1
                }
            });
        }
        let mut numbered: Vec<(Shot, usize)> = plan.into_iter().zip(numbers).collect();
        // SIMPIPE_UI_SHOTS_ONLY=architecture,dashboard keeps only those tabs
        // (the home shot always runs first: it starts the showcase).
        if let Ok(only) = std::env::var("SIMPIPE_UI_SHOTS_ONLY") {
            let keep: Vec<String> = only.split(',').map(|t| t.trim().to_lowercase()).collect();
            numbered.retain(|(s, _)| match s {
                Shot::Tab(_, Tab::Home) => true,
                Shot::Tab(_, t) => keep.contains(&format!("{t:?}").to_lowercase()),
                Shot::Wizard(_) => keep.iter().any(|k| k == "wizard"),
                Shot::Step => keep.iter().any(|k| k == "step"),
                Shot::Compare => keep.iter().any(|k| k == "compare"),
                Shot::Settings(_) => keep.iter().any(|k| k == "settings"),
                Shot::PyExtra(_) => keep.iter().any(|k| k == "python"),
                Shot::CoresMt(_) => keep.iter().any(|k| k == "cores"),
                Shot::CoresLive => keep.iter().any(|k| k == "cores-live"),
                Shot::DashLive => keep.iter().any(|k| k == "dashboard-live"),
                Shot::Python(_) => keep.iter().any(|k| k == "python"),
                Shot::Files(_) => keep.iter().any(|k| k == "files"),
                Shot::OpenCl(_) => keep.iter().any(|k| k == "opencl"),
            });
        }
        let (plan, numbers) = numbered.into_iter().unzip();
        Some(Shots {
            numbers,
            wait_budget: 20_000,
            slot: Default::default(),
            dir,
            plan,
            idx: 0,
            phase: Phase::Start,
            step_ready: false,
            step_sent: false,
            entered: std::time::Instant::now(),
            cores_loaded: 0,
        })
    }
}

fn shot_name(i: usize, shot: Shot) -> String {
    match shot {
        Shot::Tab(_, Tab::Home) => "00-home.png".into(),
        Shot::Tab(mode, tab) => format!(
            "{:02}-{}-{}.png",
            i,
            if mode == Mode::Cpu { "cpu" } else { "gpu" },
            format!("{tab:?}").to_lowercase()
        ),
        Shot::Wizard(k) => format!("{:02}-wizard-{}.png", i, crate::wizard::STEPS[k].to_lowercase()),
        Shot::Step => format!("{i:02}-cpu-pipeline-step.png"),
        Shot::Compare => format!("{i:02}-cpu-compare.png"),
        Shot::Settings(0) => format!("{i:02}-settings.png"),
        Shot::Settings(k) => format!("{i:02}-settings-{}.png", SETTINGS_SHOTS[k]),
        Shot::PyExtra(k) => format!("{i:02}-settings-python-{}.png", PY_EXTRA_SHOTS[k]),
        Shot::CoresMt(n) => format!("{i:02}-cpu-cores-{n}core.png"),
        Shot::CoresLive => format!("{i:02}-gpu-cores-live.png"),
        Shot::DashLive => format!("{i:02}-gpu-dashboard-live.png"),
        Shot::Python(k) => format!("{i:02}-settings-python-{}.png", PY_SHOTS[k]),
        Shot::Files(k) => format!("{i:02}-files-{}.png", FILE_SHOTS[k]),
        Shot::OpenCl(k) => format!("{i:02}-opencl-{}.png", OCL_SHOTS[k]),
    }
}

/// Custom GPU unit `i` of the layout checks (`SIMPIPE_UI_GPU_CUSTOM`):
/// built-in and Python units with varied counts and latencies.
fn sample_gpu_unit(i: usize) -> serde_json::Value {
    const NAMES: [&str; 12] =
        ["tmma", "conv", "mac", "sort", "fft", "crc", "aes", "topk", "gemv", "hist", "scan", "dot"];
    let name = match NAMES.get(i) {
        Some(n) => n.to_string(),
        None => format!("unit{i}"),
    };
    let imp =
        if i % 3 == 1 { format!("python:kernels.{name}:{}", name.to_uppercase()) } else { "builtin:tile_mma".into() };
    let units = [2, 1, 4, 1, 2, 1][i % 6];
    serde_json::json!({ "name": name, "impl": imp, "units": units, "latency": 4 + 2 * i as u64, "interval": 1 })
}

/// A file of the bundled examples (`examples/...`), found as the app finds
/// them (`SIMPIPE_EXAMPLES`, next to the executable, such as the macOS
/// bundle's `Contents/Resources`, the current directory, then the installed
/// locations), so screenshot mode works in an installed app too. The
/// checkout the app was built from is the last resort.
fn bundled(rel: &str) -> PathBuf {
    simpipe_core::examples::resolve(rel)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel))
}

/// A bundled example program by name.
fn example_bin(name: &str) -> PathBuf {
    bundled(&format!("examples/bin/riscv/{name}"))
}

/// The program the wizard screenshots import (`SIMPIPE_UI_WIZARD_FILE` overrides it).
fn wizard_file() -> PathBuf {
    match std::env::var_os("SIMPIPE_UI_WIZARD_FILE") {
        Some(p) => PathBuf::from(p),
        None => bundled("examples/bin/riscv/coremark"),
    }
}

impl App {
    /// Put the app into state `k` of [`FILE_SHOTS`].
    fn files_shot_state(&mut self, k: usize, dir: &std::path::Path) {
        self.wizard.close();
        self.program_menu_shot = None;
        self.py.close_popups = true;
        self.prog_ui = Default::default();
        match FILE_SHOTS[k] {
            "home-cpu" => {
                self.mode = Mode::Cpu;
                self.tab = Tab::Home;
            }
            "home-gpu" => {
                self.mode = Mode::Gpu;
                self.tab = Tab::Home;
            }
            "menu-cpu" => {
                self.mode = Mode::Cpu;
                self.tab = Tab::Dashboard;
                self.program_menu_shot = Some("bin/coremark".into());
            }
            "menu-gpu" => {
                self.mode = Mode::Gpu;
                self.tab = Tab::Kernel;
                self.program_menu_shot = Some("gpu/matmul_tiled.simt".into());
            }
            "wizard-gpu" => {
                self.mode = Mode::Gpu;
                self.tab = Tab::Home;
                self.open_import();
            }
            "wizard-configure" | "wizard-review" => {
                self.mode = Mode::Cpu;
                self.tab = Tab::Home;
                self.open_import();
                self.wizard.set_file(&wizard_file());
                self.wizard.name = "CoreMark, lab build".into();
                self.wizard.description =
                    "EEMBC CoreMark as built for lab 3: -O2, static, 2000 iterations. Compare in-order and out-of-order cores.".into();
                self.wizard.args = "0x0 0x0 0x66 2000".into();
                self.wizard.env = "LAB=3".into();
                self.wizard.watchable = false;
                self.wizard.go(if FILE_SHOTS[k] == "wizard-review" { 3 } else { 2 }, true);
            }
            "mine-menu" | "edit-description" | "missing" => {
                self.mode = Mode::Cpu;
                self.tab = Tab::Dashboard;
                if crate::programs::list_saved(&self.programs_dir).is_empty() {
                    self.wizard.set_file(&wizard_file());
                    self.wizard.name = "CoreMark, lab build".into();
                    self.wizard.description =
                        "EEMBC CoreMark as built for lab 3: -O2, static, 2000 iterations. Compare in-order and out-of-order cores.".into();
                    self.wizard.args = "0x0 0x0 0x66 2000".into();
                    self.save_from_wizard();
                }
                let meta = crate::programs::list_saved(&self.programs_dir).first().map(|m| m.0.clone());
                let Some(meta) = meta else { return };
                match FILE_SHOTS[k] {
                    "mine-menu" => {
                        self.program_menu_shot =
                            Some(format!("mine/{}", meta.file_name().unwrap_or_default().to_string_lossy()));
                    }
                    "edit-description" => {
                        let d = crate::programs::load_saved(&meta).map(|p| p.description).unwrap_or_default();
                        self.prog_ui.edit = Some((meta, d));
                    }
                    _ => {
                        if let Ok(mut p) = crate::programs::load_saved(&meta) {
                            p.program.path = std::path::PathBuf::from("/Users/you/Downloads/coremark-lab3");
                            self.prog_ui.issue = Some(crate::programs::Issue {
                                meta,
                                prog: p,
                                state: crate::programs::FileState::Missing,
                                autorun: true,
                            });
                        }
                    }
                }
            }
            "load-error" => {
                self.mode = Mode::Cpu;
                self.tab = Tab::Dashboard;
                let p = dir.join("my machine.toml");
                let _ = std::fs::write(&p, "[ooo]\nrob_sise = 192\n");
                self.load_config_path(&p);
            }
            "export" => {
                self.mode = Mode::Cpu;
                self.tab = Tab::Dashboard;
                if let Some((text, _)) = self.stats_json() {
                    self.write_stats_json(&dir.join("export-stats.json"), &text);
                }
                // The window itself, through the export code path.
                self.start_window_png(&dir.join("export-window.png"));
            }
            _ => {}
        }
    }

    fn find_entry(&self, title: &str, isa: &str) -> Option<crate::catalog::Entry> {
        self.catalog.iter().find(|e| e.title == title && e.isa == isa).cloned()
    }

    fn load_showcase(&mut self) {
        // SIMPIPE_UI_PRESET / SIMPIPE_UI_GPU_PRESET pick the machines first.
        if let Ok(p) = std::env::var("SIMPIPE_UI_PRESET") {
            self.set_preset(&p);
        }
        if let Ok(p) = std::env::var("SIMPIPE_UI_GPU_PRESET") {
            self.set_gpu_preset(&p);
        }
        // SIMPIPE_UI_SET="cores=4,mem.l3=null" overrides CPU parameters (layout checks).
        if let Ok(sets) = std::env::var("SIMPIPE_UI_SET") {
            for kv in sets.split(',') {
                if let Some((k, v)) = kv.split_once('=') {
                    let val: serde_json::Value = serde_json::from_str(v).unwrap_or(serde_json::Value::String(v.into()));
                    let mut cur = &mut self.cfg_value;
                    for part in k.split('.') {
                        cur = &mut cur[part];
                    }
                    *cur = val;
                }
            }
            // Also for a program opened on the command line (it is loaded
            // already): the run below applies the configuration first.
            self.cfg_dirty = true;
        }
        // SIMPIPE_UI_GPU_SET="exec_model=mimd" does the same for the GPU configuration.
        if let Ok(sets) = std::env::var("SIMPIPE_UI_GPU_SET") {
            for kv in sets.split(',') {
                if let Some((k, v)) = kv.split_once('=') {
                    let val: serde_json::Value = serde_json::from_str(v).unwrap_or(serde_json::Value::String(v.into()));
                    let mut cur = &mut self.gpu_cfg_value;
                    for part in k.split('.') {
                        cur = &mut cur[part];
                    }
                    *cur = val;
                }
            }
        }
        // SIMPIPE_UI_CFG_OPEN="bpred,mem.l3" opens configuration sections (the first
        // scrolled into view); SIMPIPE_UI_GPU_CFG_OPEN the GPU's;
        // SIMPIPE_UI_CFG_FILTER pre-fills both searches; SIMPIPE_UI_CFG_ALL=1
        // shows every parameter.
        let list = |k: &str| -> Vec<String> {
            std::env::var(k).map(|v| v.split(',').map(|s| s.trim().to_string()).collect()).unwrap_or_default()
        };
        self.cfg_editor.open = list("SIMPIPE_UI_CFG_OPEN");
        self.gpu_editor.open = list("SIMPIPE_UI_GPU_CFG_OPEN");
        if let Ok(f) = std::env::var("SIMPIPE_UI_CFG_FILTER") {
            self.cfg_editor.filter = f.clone();
            self.gpu_editor.filter = f;
        }
        if std::env::var_os("SIMPIPE_UI_CFG_ALL").is_some() {
            self.cfg_editor.show_all = true;
            self.gpu_editor.show_all = true;
        }
        // SIMPIPE_UI_GPU_CUSTOM=<n>: n custom units on the GPU (layout checks).
        if let Some(n) = std::env::var("SIMPIPE_UI_GPU_CUSTOM").ok().and_then(|v| v.parse::<usize>().ok()) {
            self.gpu_cfg_value["custom_units"] = serde_json::Value::Array((0..n).map(sample_gpu_unit).collect());
        }
        // SIMPIPE_UI_PIPE_FILTER="ld sp" (optionally prefixed "dim:") pre-fills the pipeline filter.
        if let Ok(f) = std::env::var("SIMPIPE_UI_PIPE_FILTER") {
            let (dim, text) = match f.strip_prefix("dim:") {
                Some(t) => (true, t.to_string()),
                None => (false, f),
            };
            self.pipeline.filter.text = text;
            self.pipeline.filter.dim = dim;
        }
        let has_source = self.source.is_some();
        if !has_source {
            if let Some(e) = self.find_entry("CoreMark", "RISC-V") {
                self.launch_entry(&e, false);
            } else {
                self.load_demo(0);
            }
        }
        // SIMPIPE_UI_SPEED=<cycles per second> slows the showcase run, so the
        // shots catch it mid-run.
        let speed = std::env::var("SIMPIPE_UI_SPEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        self.set_speed(speed);
        self.start_running();
    }

    /// `SIMPIPE_UI_GPU_LAUNCH="grid=2,2,1;block=32,1,1;scalars=32;
    /// buffers=u32:512:ones,f32:1024:zero"`: the launch of the kernel given
    /// by `SIMPIPE_UI_GPU_KERNEL`.
    fn apply_launch_env(&mut self) {
        let Ok(spec) = std::env::var("SIMPIPE_UI_GPU_LAUNCH") else { return };
        let dims = |v: &str| -> Option<[u32; 3]> {
            let d: Vec<u32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            (!d.is_empty()).then(|| [d[0], d.get(1).copied().unwrap_or(1), d.get(2).copied().unwrap_or(1)])
        };
        for part in spec.split(';') {
            match part.split_once('=') {
                Some(("grid", v)) => self.grid = dims(v).unwrap_or(self.grid),
                Some(("block", v)) => self.block = dims(v).unwrap_or(self.block),
                Some(("scalars", v)) => self.scalars = v.replace(',', " "),
                Some(("buffers", v)) => {
                    self.buffers = v
                        .split(',')
                        .filter_map(|b| {
                            let f: Vec<&str> = b.split(':').collect();
                            let name = *f.first()?;
                            let ty = crate::worker::BufType::ALL.into_iter().find(|t| t.name() == name)?;
                            let count = f.get(1)?.parse().ok()?;
                            Some(crate::worker::BufSpec { ty, count, init: f.get(2).unwrap_or(&"zero").to_string() })
                        })
                        .collect();
                }
                _ => {}
            }
        }
    }

    /// Drive screenshot mode; call once per frame.
    pub(crate) fn drive_shots(&mut self, ctx: &egui::Context) {
        let Some(mut s) = self.shots.take() else { return };
        ctx.request_repaint();
        // Screenshot frames render much faster than real time: animations
        // follow a 30 fps frame clock instead, so they settle as on screen.
        self.arch.video_time = Some(self.arch.video_time.unwrap_or(0.0) + 1.0 / 30.0);
        let mut done = false;
        match s.phase {
            Phase::Start => {
                // Texts painted over each other are reported with the overflows.
                ctx.add_plugin(crate::widgets::TextOverlapCheck);
                // SIMPIPE_UI_BUFFER_SHOW=<n>: the Buffers tab shows n elements.
                if let Some(n) = std::env::var("SIMPIPE_UI_BUFFER_SHOW").ok().and_then(|v| v.parse().ok()) {
                    self.buffer_show = n;
                }
                // SIMPIPE_UI_MEMORY_OPEN=l1d[,l2]: these cache levels start open.
                if let Ok(levels) = std::env::var("SIMPIPE_UI_MEMORY_OPEN") {
                    for l in levels.split(',').filter(|l| !l.trim().is_empty()) {
                        ctx.data_mut(|d| d.insert_temp(crate::views::cache_level_open_id(l.trim()), true));
                    }
                }
                // Saved programs of the captures live with them, never in the user's folder.
                self.programs_dir = s.dir.join("programs");
                let _ = std::fs::remove_dir_all(&self.programs_dir);
                self.refresh_programs();
                self.mode = Mode::Cpu;
                self.tab = Tab::Home;
                s.phase = Phase::Settle(30);
            }
            Phase::Warm(n) => {
                // The first CPU shots need a run that has made visible progress; rendering
                // can be much faster than the simulation's first snapshots, so a fixed frame
                // count is not enough. Wait (bounded) for real progress.
                let mut progressed = self.snap.as_ref().is_some_and(|sn| sn.done || sn.stats.insts >= 500_000);
                if let Shot::CoresMt(n) = s.plan[s.idx] {
                    // The program has started its threads.
                    let threads = self.snap.as_ref().and_then(|sn| sn.cores.process.as_ref()).map(|p| p.threads.len());
                    progressed &= threads.is_some_and(|t| t >= n as usize);
                }
                if s.plan[s.idx] == Shot::Tab(Mode::Cpu, Tab::Cores) {
                    progressed = self.snap.as_ref().is_some_and(|sn| sn.cycle >= 600_000 && !sn.running);
                }
                let first = s.idx == 1 || matches!(s.plan[s.idx], Shot::CoresMt(_) | Shot::Tab(Mode::Cpu, Tab::Cores));
                let wait = n == 0 && first && !progressed && s.wait_budget > 0;
                if wait {
                    s.wait_budget -= 1;
                }
                s.phase = if wait {
                    Phase::Warm(0)
                } else if n == 0 {
                    self.enter(&mut s)
                } else {
                    Phase::Warm(n - 1)
                };
            }
            Phase::Settle(n) => {
                let dry_busy = self.wizard.dry.as_ref().map(|d| d.snapshot().running).unwrap_or(false);
                let wizard_moving = self.wizard.open && !self.wizard.settled(ctx.input(|i| i.time));
                let settled = s.entered.elapsed() >= std::time::Duration::from_millis(350);
                let live = matches!(s.plan.get(s.idx), Some(Shot::CoresLive | Shot::DashLive));
                if s.plan.get(s.idx) == Some(&Shot::CoresLive) {
                    self.pick_cores_sg();
                }
                let gpu_settled = if live { self.gpu_paused_past(pause_at()) } else { !self.gpu_busy };
                let compare_settled = !self.compare.busy() || compare_state() == Some(CompareState::Running);
                if n == 0 && settled && gpu_settled && !dry_busy && !wizard_moving && compare_settled {
                    // Layout check: anything the shot shows cut at a right edge.
                    let name = shot_name(s.numbers[s.idx], s.plan[s.idx]);
                    for o in crate::widgets::horizontal_overflows(ctx) {
                        eprintln!(
                            "overflow: {name}: widget x {:.0}..{:.0}, y {:.0}..{:.0} is clipped at x {:.0}",
                            o.rect.left(),
                            o.rect.right(),
                            o.rect.top(),
                            o.rect.bottom(),
                            o.visible.right()
                        );
                    }
                    for o in crate::widgets::last_text_overlaps(ctx) {
                        eprintln!(
                            "overlap: {name}: texts {:?} and {:?} overlap at x {:.0}..{:.0}, y {:.0}..{:.0}",
                            o.a,
                            o.b,
                            o.rect.left(),
                            o.rect.right(),
                            o.rect.top(),
                            o.rect.bottom()
                        );
                    }
                    let slot = s.slot.clone();
                    let c2 = ctx.clone();
                    ctx.request_screenshot(move |img| {
                        *slot.lock().unwrap() = Some(img);
                        c2.request_repaint();
                    });
                    s.phase = Phase::Waiting;
                } else {
                    s.phase = Phase::Settle(n.saturating_sub(1));
                }
            }
            Phase::Waiting => {
                let img = s.slot.lock().unwrap().take();
                if let Some(img) = img {
                    save_png(&s.dir.join(shot_name(s.numbers[s.idx], s.plan[s.idx])), &img);
                    s.idx += 1;
                    if s.idx >= s.plan.len() {
                        done = true;
                    } else if s.idx == 1 {
                        // After the home shot: load the showcase program and let it run.
                        self.load_showcase();
                        s.phase = Phase::Warm(150);
                    } else {
                        s.phase = self.enter(&mut s);
                    }
                }
            }
        }
        if done {
            // The CPU run's size and host speed (for performance checks).
            if let Some(sn) = &self.snap {
                eprintln!(
                    "CPU run: {} cycles, {} instructions, {} samples, {:.0} KIPS",
                    sn.cycle,
                    sn.stats.insts,
                    sn.stats.samples.len(),
                    sn.stats.kips
                );
            }
            // Surface warnings and errors from the session (toasts are not captured).
            for e in self.events.iter().filter(|e| e.level != crate::app::Level::Info) {
                eprintln!("{}", e.to_text());
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        } else {
            self.shots = Some(s);
        }
    }

    fn enter(&mut self, s: &mut Shots) -> Phase {
        s.entered = std::time::Instant::now();
        // Shots after the Settings window close it.
        self.session.settings_open = false;
        self.session.ui.confirm = None;
        self.session.ui.query.clear();
        self.py.sheet = None;
        self.py.untrusted = None;
        self.ocl.sheet = None;
        let (mode, tab) = match s.plan[s.idx] {
            Shot::Tab(Mode::Cpu, Tab::Cores) if s.cores_loaded == 0 => {
                // The showcase paused part-way, so the window is full.
                self.session.settings_open = false;
                self.mode = Mode::Cpu;
                self.reset();
                self.step_insts = false;
                self.send(crate::worker::Cmd::Step(600_000));
                s.cores_loaded = 1;
                return Phase::Warm(60);
            }
            Shot::Tab(m, t) => (m, t),
            Shot::Wizard(k) => {
                self.mode = Mode::Cpu;
                if self.running {
                    self.toggle_run();
                }
                if k == 0 {
                    self.tab = Tab::Home;
                    self.wizard.open_fresh();
                    self.wizard.set_file(&wizard_file());
                    self.wizard.go(0, true);
                } else {
                    self.wizard.go(k, true);
                }
                if k == 1 {
                    self.wizard.start_dry();
                }
                return Phase::Settle(if k == 1 { 40 } else { 30 });
            }
            Shot::Step if !s.step_ready => {
                // Load through the wizard and fill the pipeline...
                self.mode = Mode::Cpu;
                if self.running {
                    self.toggle_run();
                }
                if self.wizard.source.is_none() {
                    // The wizard shots were left out: fill it here.
                    self.wizard.open_fresh();
                    self.wizard.set_file(&wizard_file());
                    self.wizard.go(2, true);
                }
                self.wizard.watchable = true;
                self.wizard_action(crate::wizard::WizardAction::LoadOnly);
                self.step_insts = false;
                self.send(crate::worker::Cmd::Step(2000));
                self.pipeline.density = crate::pipeline::Density::Comfortable;
                s.step_ready = true;
                return Phase::Warm(40);
            }
            Shot::Step if s.step_ready && !s.step_sent => {
                // ...then step one instruction...
                self.step_insts = true;
                self.step(1);
                s.step_sent = true;
                return Phase::Warm(12);
            }
            Shot::Step => {
                // ...and frame what moved.
                self.pipeline.fit();
                self.pipeline.follow = true;
                self.toasts.clear();
                return Phase::Settle(12);
            }
            Shot::Compare => {
                // The showcase program on its machine (A) and on a smaller
                // out-of-order core (B), 2M instructions each.
                if self.running {
                    self.toggle_run();
                }
                self.mode = Mode::Cpu;
                self.tab = Tab::Compare;
                self.compare.base = [crate::compare::Base::Current, crate::compare::Base::Preset("ooo-small".into())];
                self.compare.max_insts = 2_000_000;
                // SIMPIPE_UI_COMPARE=running captures the runs in progress
                // (the whole program), =stopped right after a Stop.
                let state = compare_state();
                if state.is_some() {
                    self.compare.max_insts = 0;
                }
                self.compare_start();
                if state == Some(CompareState::Stopped) {
                    self.compare_stop(None);
                }
                self.toasts.clear();
                return Phase::Settle(30);
            }
            Shot::Settings(k) => {
                self.mode = Mode::Cpu;
                self.tab = Tab::Dashboard;
                self.settings_shot_state(SETTINGS_SHOTS[k]);
                self.toasts.clear();
                return Phase::Settle(30);
            }
            Shot::PyExtra(k) => {
                if self.running {
                    self.toggle_run();
                }
                self.mode = Mode::Cpu;
                self.tab = Tab::Dashboard;
                self.session.settings_open = true;
                // The machine of the showcase again (the Python machine
                // shots changed it).
                if let Some(c) = simpipe_core::config::preset(&self.preset) {
                    self.cfg_value = serde_json::to_value(crate::app::ui_cpu_defaults(c)).unwrap_or_default();
                }
                self.py_shot_named(PY_EXTRA_SHOTS[k]);
                self.toasts.clear();
                return Phase::Settle(30);
            }
            Shot::Python(k) => {
                if self.running {
                    self.toggle_run();
                }
                self.mode = Mode::Cpu;
                self.tab = Tab::Dashboard;
                self.session.settings_open = k < 7;
                self.py_shot_state(k);
                self.toasts.clear();
                return Phase::Settle(30);
            }
            Shot::OpenCl(k) => {
                if self.running {
                    self.toggle_run();
                }
                let over_window = k < 3;
                if over_window && self.mode != Mode::Gpu {
                    self.enter_gpu_showcase(false);
                }
                self.mode = if over_window { Mode::Gpu } else { Mode::Cpu };
                self.tab = if over_window { Tab::Kernel } else { Tab::Dashboard };
                self.session.settings_open = !over_window;
                self.session.ui.section = crate::settings::Section::OpenCl;
                self.ocl_shot_named(OCL_SHOTS[k]);
                if over_window {
                    self.ocl.scroll_to = false;
                }
                self.toasts.clear();
                return Phase::Settle(30);
            }
            Shot::Files(k) => {
                if self.running {
                    self.toggle_run();
                }
                self.session.settings_open = false;
                self.toasts.clear();
                self.files_shot_state(k, &s.dir);
                return Phase::Settle(36);
            }
            Shot::CoresMt(n) if s.cores_loaded != n => {
                // A pthreads program on `n` cores: four cores show the
                // overview and the threads table, sixteen the compact grid
                // beside a core's details. An import wizard left open by
                // the shots before must not cover them.
                self.session.settings_open = false;
                self.wizard.close();
                if self.running {
                    self.toggle_run();
                }
                self.mode = Mode::Cpu;
                self.cfg_value["cores"] = n.into();
                self.cfg_value["sim"]["multithreaded"] = true.into();
                let (name, args): (&str, &[&str]) = if n <= 4 {
                    ("mt-prodcons", &["2", "2", "400000"])
                } else {
                    ("mt-stencil", &["16", "65536", "400"])
                };
                match simpipe_core::sim::Program::from_file(&example_bin(name).to_string_lossy()) {
                    Ok(prog) => {
                        let mut argv = vec![name.to_string()];
                        argv.extend(args.iter().map(|a| a.to_string()));
                        self.load_source_pub(crate::worker::Source::Program {
                            prog,
                            name: name.into(),
                            args: argv,
                            io: Default::default(),
                        });
                    }
                    Err(e) => eprintln!("{name}: {e}"),
                }
                self.cores.compact = None;
                self.set_speed(0);
                self.start_running();
                s.cores_loaded = n;
                return Phase::Warm(90);
            }
            Shot::CoresMt(n) => {
                self.cores.selected = if n > 4 { Some(5) } else { None };
                self.tab = Tab::Cores;
                self.toasts.clear();
                return Phase::Settle(30);
            }
            Shot::CoresLive | Shot::DashLive => {
                // The showcase kernel again, paused part way.
                if self.mode != Mode::Gpu {
                    self.enter_gpu_showcase(false);
                }
                if self.gpu_busy {
                    self.send(crate::worker::Cmd::Gpu(crate::worker::GpuCmd::Stop));
                    self.gpu_busy = false;
                }
                self.gpu_result = None;
                self.mode = Mode::Gpu;
                let dash = s.plan[s.idx] == Shot::DashLive
                    || std::env::var("SIMPIPE_UI_LIVE_TAB").as_deref() == Ok("dashboard");
                self.tab = if dash { Tab::GpuDashboard } else { Tab::GpuCores };
                self.gpu_cores.selected_sg = None;
                if let Some(cu) = std::env::var("SIMPIPE_UI_CORES_CU").ok().and_then(|v| v.parse().ok()) {
                    self.gpu_cores.selected_cu = cu;
                }
                let chunk = self.gpu_chunk;
                self.launch_gpu_with(false);
                self.set_gpu_chunk(pause_at());
                self.gpu_step();
                self.set_gpu_chunk(chunk);
                self.toasts.clear();
                return Phase::Settle(40);
            }
        };
        if mode == Mode::Gpu && self.mode != Mode::Gpu {
            self.enter_gpu_showcase(true);
        }
        if tab == Tab::Events && self.events.counts()[1] + self.events.counts()[2] == 0 {
            self.shot_warnings();
        }
        self.mode = mode;
        self.tab = tab;
        self.toasts.clear();
        Phase::Settle(if tab == Tab::Pipeline { 40 } else { 24 })
    }
}

impl App {
    /// A warning and an error for the Events shots, from the app's own
    /// paths: a kernel that does not assemble (then the original again) and
    /// a program file that does not exist.
    fn shot_warnings(&mut self) {
        let src = std::mem::replace(&mut self.kernel_src, "kernel scale\n  ld.global r1, [r0]\n  fmul r2, r1\n".into());
        self.assemble();
        self.kernel_src = src;
        self.assemble();
        self.open_path(std::path::Path::new("inputs/matrix-512.bin"));
    }

    /// GPU mode with the showcase kernel (`SIMPIPE_UI_GPU_KERNEL` or the
    /// built-in vector add), launched when `launch`.
    fn enter_gpu_showcase(&mut self, launch: bool) {
        if self.running {
            self.toggle_run();
        }
        match std::env::var_os("SIMPIPE_UI_GPU_KERNEL") {
            Some(path) => {
                self.open_path(std::path::Path::new(&path));
                self.apply_launch_env();
            }
            None => {
                let gpu_demo =
                    crate::demos::DEMOS.iter().position(|d| d.kind == crate::demos::DemoKind::Simt).unwrap_or(0);
                self.load_demo(gpu_demo);
            }
        }
        self.mode = Mode::Gpu;
        if launch {
            self.launch_gpu();
        }
    }

    /// The paused launch's snapshot has reached cycle `at` (or the end).
    fn gpu_paused_past(&self, at: u64) -> bool {
        // A plan: its cycle, whatever it runs at that point.
        if let Some(p) = self.gpu_result.as_ref().and_then(|r| r.plan.as_ref()) {
            return !self.gpu_busy || (!self.gpu_running && p.cycle >= at);
        }
        let cores = self.gpu_result.as_ref().and_then(|r| r.cores.as_deref());
        match cores {
            Some(c) if self.gpu_busy => !self.gpu_running && c.cycle >= at,
            Some(_) => true,
            None => false,
        }
    }

    /// Live Cores shot: select an SG worth showing (a diverged one, else
    /// one at a barrier, else a stalled one).
    fn pick_cores_sg(&mut self) {
        if self.gpu_cores.selected_sg.is_some() {
            return;
        }
        let Some(s) = self.gpu_result.as_ref().and_then(|r| r.cores.as_deref()) else { return };
        if s.cycle < pause_at() && !s.done {
            return;
        }
        let Some(cu) = s.cus.iter().find(|c| c.id == self.gpu_cores.selected_cu) else { return };
        let mut sgs: Vec<_> = cu.schedulers.iter().flat_map(|sc| &sc.sgs).collect();
        sgs.sort_by_key(|g| (g.wg, g.index_in_wg));
        use simpipe_core::gpu::SgState;
        let pick = sgs
            .iter()
            .find(|g| !g.paths.is_empty())
            .or_else(|| sgs.iter().find(|g| g.state == SgState::Barrier))
            .or_else(|| sgs.iter().find(|g| g.state == SgState::Stalled))
            .or(sgs.first());
        self.gpu_cores.selected_sg = pick.map(|g| g.slot);
    }
}

/// Cycles the live Cores shot steps its launch (`SIMPIPE_UI_GPU_PAUSE_AT`).
fn pause_at() -> u64 {
    std::env::var("SIMPIPE_UI_GPU_PAUSE_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(3000)
}

// ------------------------------------------------------------------- video
/// Scripted actions of the product tour, keyed by video time (seconds).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Act {
    MoveTo(&'static str),
    Click,
    OpenShowcase,
    Tab(Tab),
    Speed(u64),
    Hover(Option<usize>),
    Zoom(f32),
    Preset(&'static str),
    Gpu,
    Launch,
    EnsureRunning,
    End,
    // ---- architecture tour
    /// CPU machine, cores and the phase program, on the Architecture tab.
    ArchCpu(&'static str, u32),
    /// Cycles simulated per video frame (0 stops).
    CpuStep(u64),
    /// GPU machine and execution model: a matrix multiply, launched paused.
    ArchGpu(&'static str, &'static str),
    /// GPU cycles per video frame (0 stops).
    GpuStep(u64),
    GpuView(GpuView),
    /// Ease the camera to (scale, focus x, focus y) over the seconds given.
    Cam(f32, f32, f32, f32),
    /// Point at a block (by name): the cursor moves there and its
    /// telemetry panel opens.
    Point(&'static str),
    Unpoint,
    /// Pull back to the wall of live heat maps.
    Finale,
}

/// The Architecture tour (`SIMPIPE_UI_VIDEO_ARCH`), 60 s.
const ARCH_SCRIPT: &[(f32, Act)] = &[
    // CPU core: a memory-bound phase heats the memory side, then a
    // core-bound phase heats the ports.
    (0.0, Act::ArchCpu("ooo-medium", 1)),
    (0.0, Act::CpuStep(1000)),
    (0.6, Act::Cam(1.12, 0.40, 0.52, 6.5)),
    (2.2, Act::Point("L3 cache")),
    (4.4, Act::Unpoint),
    (5.4, Act::Point("alu unit 1 of 4")),
    (7.6, Act::Unpoint),
    (8.0, Act::Cam(1.0, 0.5, 0.5, 1.6)),
    (10.2, Act::Point("Reorder buffer")),
    (12.2, Act::Unpoint),
    // In-order, four hardware threads.
    (14.0, Act::ArchCpu("simpipe-mt", 1)),
    (14.0, Act::CpuStep(1500)),
    (14.2, Act::Cam(1.06, 0.45, 0.45, 5.0)),
    (19.6, Act::Cam(1.0, 0.5, 0.5, 0.4)),
    // Four cores around the shared L3.
    (20.0, Act::ArchCpu("ooo-medium", 4)),
    (20.0, Act::CpuStep(1000)),
    (20.6, Act::Cam(1.1, 0.55, 0.5, 5.5)),
    (24.0, Act::Point("Shared L3 cache")),
    (26.2, Act::Unpoint),
    (26.8, Act::Cam(1.0, 0.5, 0.5, 1.0)),
    // GPU device: compute units heat up as the launch advances.
    (28.0, Act::CpuStep(0)),
    (28.0, Act::ArchGpu("research-medium", "simt")),
    (28.0, Act::GpuStep(250)),
    (28.4, Act::Cam(1.08, 0.5, 0.5, 4.5)),
    (33.4, Act::Cam(1.0, 0.5, 0.5, 1.0)),
    (34.6, Act::Point("Compute Unit (CU) 5")),
    (36.8, Act::Click),
    (37.0, Act::Unpoint),
    (37.0, Act::GpuView(GpuView::Cu(5))),
    // One compute unit.
    (37.4, Act::Cam(1.06, 0.45, 0.5, 6.0)),
    (39.6, Act::Point("Local Memory (banked scratchpad)")),
    (42.2, Act::Unpoint),
    (43.4, Act::Cam(1.0, 0.5, 0.5, 0.6)),
    // The same kernel under independent thread scheduling and MIMD.
    (44.0, Act::GpuView(GpuView::Cu(0))),
    (44.0, Act::ArchGpu("research-medium", "its")),
    (45.7, Act::ArchGpu("research-medium", "mimd")),
    (45.7, Act::GpuStep(60)),
    (47.6, Act::GpuView(GpuView::Device)),
    (47.6, Act::ArchGpu("research-medium", "simt")),
    (47.6, Act::GpuStep(250)),
    // The wall of live heat maps.
    (50.0, Act::Finale),
    (60.0, Act::End),
];

/// The phase program of the Architecture tour: independent cache misses
/// (memory bound), then register arithmetic (core bound), twice.
const PHASES_ASM: &str = "    .text\n_start:\n    li   s0, 0x40000000\n    li   s1, 0x3ffffc0\n    \
li   s2, 6364136223846793005\n    li   s3, 1442695040888963407\n    li   a0, 12345\n    li   s4, 2\n\
round:\n    li   t6, 6000\n1:  mul  a0, a0, s2\n    add  a0, a0, s3\n    srli t0, a0, 20\n    \
and  t0, t0, s1\n    add  t0, t0, s0\n    ld   t1, 0(t0)\n    add  a1, a1, t1\n    addi t6, t6, -1\n    \
bnez t6, 1b\n    li   t6, 30000\n2:  addi a2, a2, 1\n    addi a3, a3, 3\n    xor  a4, a4, a2\n    \
addi a5, a5, 5\n    mul  a6, a2, a3\n    add  a7, a7, a4\n    slli t2, a5, 1\n    addi t3, t3, 7\n    \
sub  t4, t4, a2\n    or   t5, t5, a3\n    addi t6, t6, -1\n    bnez t6, 2b\n    addi s4, s4, -1\n    \
bnez s4, round\n    li   a0, 0\n    li   a7, 93\n    ecall\n";

const SCRIPT: &[(f32, Act)] = &[
    (0.8, Act::MoveTo("card:CoreMark:RISC-V")),
    (3.0, Act::Click),
    (3.1, Act::OpenShowcase),
    (3.2, Act::Speed(150_000)),
    (11.0, Act::MoveTo("tab:Pipeline")),
    (12.2, Act::Click),
    (12.3, Act::Tab(Tab::Pipeline)),
    (12.3, Act::EnsureRunning),
    (12.3, Act::Speed(2_500)),
    (16.0, Act::Hover(Some(8))),
    (19.0, Act::Hover(None)),
    (20.0, Act::Zoom(24.0)),
    (24.0, Act::Zoom(16.0)),
    (26.0, Act::MoveTo("tab:Code")),
    (27.2, Act::Click),
    (27.3, Act::Tab(Tab::Code)),
    (27.3, Act::Speed(150_000)),
    (30.5, Act::MoveTo("tab:Architecture")),
    (31.7, Act::Click),
    (31.8, Act::Tab(Tab::Architecture)),
    (35.0, Act::MoveTo("preset")),
    (36.2, Act::Click),
    (36.3, Act::Preset("inorder-scalar")),
    (36.4, Act::Tab(Tab::Dashboard)),
    (36.5, Act::Speed(150_000)),
    (42.0, Act::MoveTo("mode:GPU")),
    (43.2, Act::Click),
    (43.3, Act::Gpu),
    (46.5, Act::MoveTo("launch")),
    (47.7, Act::Click),
    (47.8, Act::Launch),
    (49.0, Act::Tab(Tab::GpuDashboard)),
    (50.3, Act::MoveTo("tab:Architecture")),
    (51.5, Act::Click),
    (51.6, Act::Tab(Tab::Architecture)),
    (59.0, Act::End),
];

pub struct Video {
    script: &'static [(f32, Act)],
    /// Architecture tour state: per-frame stepping and the camera.
    cpu_step: u64,
    gpu_step: u64,
    /// Waiting for the snapshot of the last step: (gpu, value seen at send).
    awaiting: Option<(bool, u64)>,
    cam_from: crate::arch::Camera,
    cam_to: crate::arch::Camera,
    cam_t0: f32,
    cam_dur: f32,
    point: Option<&'static str>,
    out: PathBuf,
    slot: Slot,
    ffmpeg: Option<Child>,
    frames: u64,
    step: usize,
    cursor: Pos2,
    from: Pos2,
    target: Pos2,
    move_t0: f32,
    click_t: f32,
    pending: bool,
    size: [usize; 2],
}

impl Video {
    pub fn from_env() -> Option<Video> {
        if let Some(out) = std::env::var_os("SIMPIPE_UI_VIDEO") {
            return Some(Video::new(PathBuf::from(out), SCRIPT));
        }
        let out = std::env::var_os("SIMPIPE_UI_VIDEO_ARCH")?;
        Some(Video::new(PathBuf::from(out), ARCH_SCRIPT))
    }

    fn new(out: PathBuf, script: &'static [(f32, Act)]) -> Video {
        if let Some(d) = out.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        Video {
            script,
            cpu_step: 0,
            gpu_step: 0,
            awaiting: None,
            cam_from: Default::default(),
            cam_to: Default::default(),
            cam_t0: 0.0,
            cam_dur: 0.0,
            point: None,
            out,
            slot: Default::default(),
            ffmpeg: None,
            frames: 0,
            step: 0,
            cursor: pos2(800.0, 450.0),
            from: pos2(800.0, 450.0),
            target: pos2(800.0, 450.0),
            move_t0: 0.0,
            click_t: -10.0,
            pending: false,
            size: [0, 0],
        }
    }

    fn t(&self) -> f32 {
        self.frames as f32 / 30.0
    }

    fn start_ffmpeg(&mut self, w: usize, h: usize) {
        let ff = if std::path::Path::new("/opt/homebrew/bin/ffmpeg").exists() {
            "/opt/homebrew/bin/ffmpeg"
        } else {
            "ffmpeg"
        };
        let child = Command::new(ff)
            .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba"])
            .args(["-s", &format!("{w}x{h}"), "-r", "30", "-i", "-"])
            .args(["-vf", "scale=1600:900:flags=lanczos", "-c:v", "libx264", "-preset", "slow", "-crf", "20"])
            .args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
            .arg(&self.out)
            .stdin(Stdio::piped())
            .spawn();
        match child {
            Ok(c) => self.ffmpeg = Some(c),
            Err(e) => eprintln!("cannot start ffmpeg: {e}"),
        }
        self.size = [w, h];
    }

    fn write(&mut self, img: &egui::ColorImage) {
        if self.ffmpeg.is_none() {
            self.start_ffmpeg(img.resolution()[0], img.resolution()[1]);
        }
        if img.resolution() != self.size {
            return;
        }
        if let Some(c) = self.ffmpeg.as_mut() {
            let raw: Vec<u8> = img.pixels().iter().flat_map(|p| p.to_array()).collect();
            if let Some(stdin) = c.stdin.as_mut() {
                let _ = stdin.write_all(&raw);
            }
        }
        self.frames += 1;
    }

    fn finish(&mut self) {
        if let Some(mut c) = self.ffmpeg.take() {
            drop(c.stdin.take());
            let _ = c.wait();
            eprintln!("video written to {} ({} frames)", self.out.display(), self.frames);
        }
    }
}

fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

impl App {
    /// Drive the scripted demo video; call once per frame.
    pub(crate) fn drive_video(&mut self, ctx: &egui::Context) {
        let Some(mut v) = self.video.take() else { return };
        ctx.request_repaint();
        // Collect the previous frame.
        let img = v.slot.lock().unwrap().take();
        if let Some(img) = img {
            v.write(&img);
            v.pending = false;
        }
        let t = v.t();
        // The architecture tour advances the simulation by scripted steps:
        // a frame is captured only once the previous step's snapshot is in,
        // so the recording does not depend on host speed.
        let arch = std::ptr::eq(v.script, ARCH_SCRIPT);
        if arch && v.pending {
            // The last frame is not captured yet: hold everything still.
            if self.arch.finale.is_none() {
                let p = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::unique("demo_cursor")));
                draw_cursor(&p, v.cursor);
            }
            self.video = Some(v);
            return;
        }
        if let Some((gpu, seen)) = v.awaiting {
            let now = if gpu { self.gpu_seen() } else { self.cpu_seen() };
            let stopped = if gpu { !self.gpu_busy } else { self.snap.as_ref().is_some_and(|s| s.done) };
            if now == seen && !stopped {
                if self.arch.finale.is_none() {
                    let p =
                        ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::unique("demo_cursor")));
                    draw_cursor(&p, v.cursor);
                }
                self.video = Some(v);
                return;
            }
            v.awaiting = None;
        }
        if arch {
            self.arch.video_time = Some(t as f64);
        }
        // Run due script actions.
        let mut end = false;
        while v.step < v.script.len() && v.script[v.step].0 <= t {
            let act = v.script[v.step].1;
            v.step += 1;
            match act {
                Act::MoveTo(name) => {
                    if let Some(r) = self.marks.get(name) {
                        v.from = v.cursor;
                        v.target = r.center();
                        v.move_t0 = t;
                    }
                }
                Act::Click => v.click_t = t,
                Act::OpenShowcase => {
                    if let Some(e) = self.find_entry("CoreMark", "RISC-V") {
                        self.launch_entry(&e, true);
                    } else {
                        self.load_demo(0);
                        self.start_running();
                    }
                    self.tab = Tab::Dashboard;
                }
                Act::Tab(tb) => self.tab = tb,
                Act::Speed(sp) => self.set_speed(sp),
                Act::Hover(h) => self.pipeline.demo_hover = h,
                Act::Zoom(px) => self.pipeline.px_per_cycle = px,
                Act::Preset(p) => {
                    self.set_preset(p);
                    self.start_running();
                }
                Act::Gpu => {
                    if self.running {
                        self.toggle_run();
                    }
                    let gi =
                        crate::demos::DEMOS.iter().position(|d| d.kind == crate::demos::DemoKind::Simt).unwrap_or(0);
                    self.load_demo(gi);
                    self.mode = Mode::Gpu;
                    self.tab = Tab::Kernel;
                }
                Act::Launch => {
                    // Small steps at watching speed: the tour shows the launch live.
                    self.gpu_chunk = 10;
                    self.gpu_speed = crate::worker::GpuSpeed::Watch;
                    self.launch_gpu();
                }
                Act::EnsureRunning => self.start_running(),
                Act::End => end = true,
                Act::ArchCpu(preset, cores) => self.tour_cpu(preset, cores),
                Act::CpuStep(n) => v.cpu_step = n,
                Act::ArchGpu(preset, model) => self.tour_gpu(preset, model),
                Act::GpuStep(n) => {
                    v.gpu_step = n;
                    if n > 0 {
                        self.set_gpu_chunk(n);
                    }
                }
                Act::GpuView(gv) => self.arch.gpu_view = gv,
                Act::Cam(scale, fx, fy, dur) => {
                    v.cam_from = self.arch.camera;
                    v.cam_to = crate::arch::Camera { scale, focus: (fx, fy) };
                    v.cam_t0 = t;
                    v.cam_dur = dur.max(1e-3);
                }
                Act::Point(name) => {
                    v.point = Some(name);
                    v.from = v.cursor;
                    v.move_t0 = t;
                    self.arch.demo_hover = None;
                }
                Act::Unpoint => {
                    v.point = None;
                    self.arch.demo_hover = None;
                }
                Act::Finale => {
                    self.arch.camera = Default::default();
                    v.cam_from = Default::default();
                    v.cam_to = Default::default();
                    self.arch.finale = Some(finale_tiles());
                }
            }
        }
        if arch {
            // Camera.
            let k = ease_io((t - v.cam_t0) / v.cam_dur.max(1e-3));
            let (a, b) = (v.cam_from, v.cam_to);
            self.arch.camera = crate::arch::Camera {
                scale: a.scale + (b.scale - a.scale) * k,
                focus: (a.focus.0 + (b.focus.0 - a.focus.0) * k, a.focus.1 + (b.focus.1 - a.focus.1) * k),
            };
            // Pointing: follow the block (it moves with the camera); the
            // telemetry opens once the cursor has arrived.
            if let Some(name) = v.point {
                if let Some(c) = self.arch_block_center(name) {
                    v.target = c;
                }
                if t - v.move_t0 > 0.9 {
                    self.arch.demo_hover = Some(name.to_string());
                }
            }
            // One scripted step per frame.
            if v.cpu_step > 0 && self.mode == Mode::Cpu && self.snap.as_ref().is_some_and(|s| !s.done) {
                v.awaiting = Some((false, self.cpu_seen()));
                self.send(crate::worker::Cmd::Step(v.cpu_step));
            } else if v.gpu_step > 0 && self.mode == Mode::Gpu && self.gpu_busy {
                v.awaiting = Some((true, self.gpu_seen()));
                self.gpu_step();
            }
        }
        // Animate the cursor.
        let k = ease((t - v.move_t0) / 0.9);
        v.cursor = v.from + (v.target - v.from) * k;
        let layer = egui::LayerId::new(egui::Order::Tooltip, egui::Id::unique("demo_cursor"));
        let p = ctx.layer_painter(layer);
        let since = t - v.click_t;
        if (0.0..0.45).contains(&since) {
            let r = 6.0 + since * 60.0;
            let a = ((1.0 - since / 0.45) * 160.0) as u8;
            p.circle_stroke(v.cursor, r, Stroke::new(2.0, Color32::from_rgba_unmultiplied(0x6A, 0xA6, 0xFF, a)));
        }
        if self.arch.finale.is_none() {
            draw_cursor(&p, v.cursor);
        }
        if end {
            v.finish();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        // Request this frame.
        if !v.pending {
            let slot = v.slot.clone();
            ctx.request_screenshot(move |img| {
                *slot.lock().unwrap() = Some(img);
            });
            v.pending = true;
        }
        self.video = Some(v);
    }
}

fn ease_io(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x < 0.5 {
        4.0 * x * x * x
    } else {
        1.0 - (-2.0 * x + 2.0).powi(3) / 2.0
    }
}

impl App {
    /// Identity of the newest CPU snapshot (its cycle).
    fn cpu_seen(&self) -> u64 {
        self.snap.as_ref().map(|s| s.cycle).unwrap_or(u64::MAX)
    }

    /// Identity of the newest GPU snapshot (its cycle).
    fn gpu_seen(&self) -> u64 {
        self.gpu_result.as_ref().map(|r| r.stats.cycles).unwrap_or(u64::MAX)
    }

    /// Screen position of an Architecture block (through the camera).
    fn arch_block_center(&self, name: &str) -> Option<Pos2> {
        let b = self.arch.panel.scene.blocks.iter().find(|b| !b.mini && b.name == name)?;
        let canvas = self.arch.canvas;
        let c = self.arch.camera;
        let focus = pos2(canvas.left() + canvas.width() * c.focus.0, canvas.top() + canvas.height() * c.focus.1);
        Some(canvas.center() + (b.rect.center() - focus) * c.scale)
    }

    /// Tour: a CPU machine running the phase program on the Architecture tab.
    fn tour_cpu(&mut self, preset: &str, cores: u32) {
        if self.running {
            self.toggle_run();
        }
        self.mode = Mode::Cpu;
        self.set_preset(preset);
        self.cfg_value["cores"] = serde_json::json!(cores);
        let src = crate::worker::Source::Program {
            prog: simpipe_core::sim::Program::RiscvAsm(PHASES_ASM.into()),
            name: "phases.s".into(),
            args: vec![],
            io: Default::default(),
        };
        self.load_source_pub(src);
        self.tab = Tab::Architecture;
        self.arch.cpu_view = if cores > 1 { CpuView::Chip } else { CpuView::Core(0) };
    }

    /// Tour: a GPU machine and model with a 256 x 256 matrix multiply,
    /// launched paused and warmed up by one large step.
    fn tour_gpu(&mut self, preset: &str, model: &str) {
        self.mode = Mode::Gpu;
        self.tab = Tab::Architecture;
        self.set_gpu_preset(preset);
        self.gpu_cfg_value["exec_model"] = serde_json::json!(model);
        self.kernel_src = MATMUL.into();
        self.kernel_name = "matmul_tiled".into();
        self.assemble();
        use crate::worker::{BufSpec, BufType};
        self.buffers = vec![
            BufSpec { ty: BufType::F32, count: 65536, init: "rand".into() },
            BufSpec { ty: BufType::F32, count: 65536, init: "rand".into() },
            BufSpec { ty: BufType::F32, count: 65536, init: "zero".into() },
        ];
        self.grid = [16, 16, 1];
        self.block = [16, 16, 1];
        self.scalars = "256".into();
        if self.gpu_busy {
            self.send(crate::worker::Cmd::Gpu(crate::worker::GpuCmd::Stop));
            self.gpu_busy = false;
        }
        self.gpu_result = None;
        let chunk = self.gpu_chunk;
        self.launch_gpu_with(false);
        // Warm up past the launch latency so the first frame already works.
        let warm = if model == "mimd" { 1_500 } else { 6_000 };
        self.set_gpu_chunk(warm);
        self.gpu_step();
        self.set_gpu_chunk(chunk);
    }
}

const MATMUL: &str = include_str!("../../../examples/gpu/matmul_tiled.simt");

/// The finale's wall: every machine and view, each with its own short run
/// recorded frame by frame (deterministic).
pub(crate) fn finale_tiles() -> crate::arch::finale::Finale {
    use crate::arch::finale::{Finale, Tile, TileCfg, TileFrame};
    use crate::arch::View;
    let frames = 330;
    let mut tiles = Vec::new();
    for (label, preset, cores, view, warm, step) in [
        ("ooo-small · core", "ooo-small", 1, CpuView::Core(0), 120_000u64, 900u64),
        ("ooo-medium · core", "ooo-medium", 1, CpuView::Core(0), 150_000, 900),
        ("ooo-large · core", "ooo-large", 1, CpuView::Core(0), 140_000, 900),
        ("ideal · core", "ideal", 1, CpuView::Core(0), 30_000, 400),
        // The in-order cores wait out the memory-bound phase (blocking loads).
        ("inorder-scalar · core", "inorder-scalar", 1, CpuView::Core(0), 1_050_000, 900),
        ("inorder-dual · core", "inorder-dual", 1, CpuView::Core(0), 1_050_000, 900),
        ("simpipe-mt · 4 threads", "simpipe-mt", 1, CpuView::Core(0), 40_000, 900),
        ("ooo-medium · 4-core chip", "ooo-medium", 4, CpuView::Chip, 100_000, 900),
        ("ooo-small · 8-core chip", "ooo-small", 8, CpuView::Chip, 160_000, 900),
    ] {
        let mut cfg = simpipe_core::config::preset(preset).expect("preset");
        cfg.cores = cores;
        let prog = simpipe_core::sim::Program::RiscvAsm(PHASES_ASM.into());
        let mut out = Vec::new();
        if let Ok(mut sim) = simpipe_core::sim::Simulation::new(cfg.clone(), &prog, &["phases.s".to_string()]) {
            let _ = sim.step(warm);
            for _ in 0..frames {
                let _ = sim.step(step);
                out.push(TileFrame::Cpu(Box::new(sim.stats())));
            }
        }
        tiles.push(Tile::new(label, View::Cpu(view), TileCfg::Cpu(Box::new(cfg)), out));
    }
    for (label, preset, model, view, n, warm, step) in [
        ("edu-tiny · device", "edu-tiny", "simt", GpuView::Device, 64u32, 2_000u64, 40u64),
        ("edu-small · device", "edu-small", "simt", GpuView::Device, 128, 3_000, 60),
        ("research-large · device", "research-large", "simt", GpuView::Device, 256, 6_000, 120),
        ("research-medium · CU 5 · SIMT", "research-medium", "simt", GpuView::Cu(5), 256, 6_000, 120),
        ("research-medium · CU 5 · ITS", "research-medium", "its", GpuView::Cu(5), 256, 6_000, 120),
        ("edu-small · CU 1 · MIMD", "edu-small", "mimd", GpuView::Cu(1), 128, 1_500, 20),
    ] {
        let mut cfg = crate::app::ui_gpu_defaults(simpipe_core::gpu::preset(preset).expect("preset"));
        cfg.exec_model = match model {
            "its" => simpipe_core::gpu::ExecModel::Its,
            "mimd" => simpipe_core::gpu::ExecModel::Mimd,
            _ => simpipe_core::gpu::ExecModel::Simt,
        };
        let mut out = Vec::new();
        let mut run = || -> Result<(), String> {
            let k = simpipe_core::gpu::Gpu::assemble(MATMUL).map_err(|e| e.to_string())?;
            let mut g = simpipe_core::gpu::Gpu::new(cfg.clone()).map_err(|e| e.to_string())?;
            let words = (n * n) as usize;
            let mut params = Vec::new();
            let mut stream = simpipe_core::gpu::init::Stream::default();
            for init in ["rand", "rand", "zero"] {
                let spec =
                    crate::worker::BufSpec { ty: crate::worker::BufType::F32, count: words, init: init.to_string() };
                let a = g.try_alloc(4 * words as u64).map_err(|e| e.to_string())?;
                g.write_u32s(a, &spec.initial_words(&mut stream)?);
                params.push(a as u32);
            }
            params.push(n);
            let mut r = g.begin_launch(&k, [n / 16, n / 16, 1], [16, 16, 1], &params).map_err(|e| e.to_string())?;
            r.step(warm).map_err(|e| e.to_string())?;
            for _ in 0..frames {
                let _ = r.step(step);
                out.push(TileFrame::Gpu(Box::new(r.stats())));
            }
            Ok(())
        };
        if let Err(e) = run() {
            eprintln!("finale tile {label}: {e}");
        }
        tiles.push(Tile::new(label, View::Gpu(view), TileCfg::Gpu(Box::new(cfg)), out));
    }
    Finale::new(tiles, "research-medium · device · SIMT")
}

fn draw_cursor(p: &egui::Painter, at: Pos2) {
    let q = |x: f32, y: f32| at + vec2(x, y);
    // The arrow is concave, so it is filled as two convex parts.
    let head = vec![q(0.0, 0.0), q(0.0, 17.0), q(12.2, 12.2)];
    let tail = vec![q(4.2, 13.2), q(7.2, 19.5), q(9.8, 18.3), q(6.9, 12.2)];
    for part in [&head, &tail] {
        let sh: Vec<Pos2> = part.iter().map(|v| *v + vec2(1.0, 1.5)).collect();
        p.add(Shape::convex_polygon(sh, Color32::from_black_alpha(80), Stroke::NONE));
    }
    p.add(Shape::convex_polygon(head, Color32::WHITE, Stroke::NONE));
    p.add(Shape::convex_polygon(tail, Color32::WHITE, Stroke::NONE));
    let outline =
        vec![q(0.0, 0.0), q(0.0, 17.0), q(4.2, 13.2), q(7.2, 19.5), q(9.8, 18.3), q(6.9, 12.2), q(12.2, 12.2)];
    p.add(Shape::closed_line(outline, Stroke::new(1.3, Color32::BLACK)));
}

/// Named widget rectangles recorded during layout (for scripted demos).
pub type Marks = HashMap<String, Rect>;
