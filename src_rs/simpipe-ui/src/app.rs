//! Application state, layout and command routing.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use eframe::egui::{
    self, pos2, vec2, Align, Align2, Color32, CornerRadius, FontId, Key, Layout, Margin, Rect, RichText, Sense, Stroke,
    StrokeKind,
};
use serde_json::Value;
use simpipe_core::config::{self, SimConfig};
use simpipe_core::gpu::{self, GpuConfig, Kernel};
use simpipe_core::sim::Program;

use crate::catalog::{self, Entry, EntrySource, Group};
use crate::config_editor::{flatten, ConfigEditor};
use crate::demos::{DemoKind, DEMOS};
use crate::pipeline::PipelineView;
use crate::sweep::SweepState;
use crate::theme;
use crate::widgets::{self, Icon, Kind};
use crate::wizard::{ImportKind, ImportSource, Wizard, WizardAction};
use crate::worker::{self, BufSpec, BufType, Cmd, Event, GpuResult, Snapshot, Source, WorkerHandle};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Cpu,
    Gpu,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tab {
    Home,
    Dashboard,
    Pipeline,
    Code,
    Registers,
    Memory,
    Console,
    Sweep,
    Kernel,
    Launch,
    GpuDashboard,
    Buffers,
    Architecture,
    Compare,
    /// CPU cores and threads (after Pipeline).
    Cores,
    /// GPU mode: compute units, work-groups and sub-groups.
    GpuCores,
}

impl Tab {
    pub const CPU: [Tab; 11] = [
        Tab::Home,
        Tab::Dashboard,
        Tab::Architecture,
        Tab::Pipeline,
        Tab::Cores,
        Tab::Code,
        Tab::Registers,
        Tab::Memory,
        Tab::Console,
        Tab::Sweep,
        Tab::Compare,
    ];
    pub const GPU: [Tab; 8] = [
        Tab::Home,
        Tab::Kernel,
        Tab::Launch,
        Tab::GpuDashboard,
        Tab::Architecture,
        Tab::GpuCores,
        Tab::Buffers,
        Tab::Console,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Tab::Home => "Home",
            Tab::Dashboard => "Dashboard",
            Tab::Pipeline => "Pipeline",
            Tab::Code => "Code",
            Tab::Registers => "Registers",
            Tab::Memory => "Memory",
            Tab::Console => "Console",
            Tab::Sweep => "Sweep",
            Tab::Kernel => "Kernel",
            Tab::Launch => "Launch",
            Tab::GpuDashboard => "GPU Dashboard",
            Tab::Buffers => "Buffers",
            Tab::Architecture => "Architecture",
            Tab::Compare => "Compare",
            Tab::Cores => "Cores",
            Tab::GpuCores => "Cores",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Info,
    Warn,
    Error,
}

pub struct Toast {
    pub text: String,
    pub level: Level,
    pub born: Instant,
}

/// A simulation speed offered in the top bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Speed {
    /// Units per second (0 = as fast as possible).
    pub rate: u64,
    /// The rate counts committed instructions instead of cycles.
    pub insts: bool,
    pub label: &'static str,
    pub about: &'static str,
}

const fn sp(rate: u64, insts: bool, label: &'static str, about: &'static str) -> Speed {
    Speed { rate, insts, label, about }
}

pub const SPEEDS: [Speed; 10] = [
    sp(1, false, "1 cycle/s", "One cycle per second: follow every stage change"),
    sp(10, false, "10 cycles/s", "Slow motion"),
    sp(1, true, "1 instr/s", "One committed instruction per second"),
    sp(1_000, false, "1K cycles/s", "Watch the pipeline fill and drain"),
    sp(10_000, false, "10K cycles/s", "Watchable: the default for examples"),
    sp(100_000, false, "100K cycles/s", "Fast, still animated"),
    sp(1_000_000, false, "1M cycles/s", "Near full speed"),
    sp(0, false, "Max", "As fast as the host allows"),
    sp(5, true, "5 instr/s", "Five committed instructions per second"),
    // Appended, not inserted: saved sessions store the index.
    sp(100, false, "100 cycles/s", "Slow enough to follow instructions through the stages"),
];
/// Index of "Max" in [`SPEEDS`].
pub const SPEED_MAX: usize = 7;
/// Order in which the speed menu lists [`SPEEDS`].
const SPEED_MENU: [(&str, &[usize]); 3] =
    [("Step by step", &[0, 1, 2, 8]), ("Watch", &[9, 3, 4, 5]), ("Fast", &[6, 7])];

pub struct App {
    pub(crate) worker: WorkerHandle,
    pub(crate) mode: Mode,
    pub(crate) tab: Tab,
    // CPU
    pub(crate) preset: String,
    pub(crate) cfg_value: Value,
    pub(crate) cfg_editor: ConfigEditor,
    pub(crate) cfg_dirty: bool,
    pub(crate) cfg_error: Option<String>,
    pub(crate) source: Option<Source>,
    pub(crate) program_name: String,
    /// The latest snapshot, shared so that views copy it cheaply.
    pub(crate) snap: Option<Arc<Snapshot>>,
    /// The program's output (the most recent part of it).
    pub(crate) console: Console,
    /// The hardware thread of the Registers and Code tabs: (core, thread).
    pub(crate) ctx_sel: (usize, usize),
    pub(crate) prev_regs: HashMap<String, u64>,
    pub(crate) reg_changed: HashMap<String, Instant>,
    pub(crate) symbols: BTreeMap<u64, String>,
    pub(crate) running: bool,
    pub(crate) speed_idx: usize,
    /// Step resolution: false = cycles, true = committed instructions.
    pub(crate) step_insts: bool,
    pub(crate) wizard: Wizard,
    pub(crate) pipeline: PipelineView,
    pub(crate) log: Vec<(String, String, Level)>,
    pub(crate) log_filter: [bool; 3],
    pub(crate) toasts: Vec<Toast>,
    pub(crate) hex_regs: bool,
    pub(crate) code_focus: Option<u64>,
    pub(crate) catalog: Vec<Entry>,
    pub(crate) sweep: SweepState,
    pub(crate) last_error: Option<String>,
    pub(crate) run_started: Option<Instant>,
    pub(crate) run_secs: f64,
    pub(crate) ipc_history: Vec<f64>,
    pub(crate) show_zero_stalls: bool,
    /// Bumped whenever a new run starts so plots reset their bounds.
    pub(crate) plot_epoch: u64,
    // GPU
    pub(crate) gpu_preset: String,
    pub(crate) gpu_cfg_value: Value,
    pub(crate) gpu_editor: ConfigEditor,
    pub(crate) kernel_src: String,
    pub(crate) kernel_name: String,
    pub(crate) kernel: Result<Kernel, String>,
    pub(crate) grid: [u32; 3],
    pub(crate) block: [u32; 3],
    pub(crate) buffers: Vec<BufSpec>,
    pub(crate) scalars: String,
    pub(crate) gpu_result: Option<Box<GpuResult>>,
    /// A GPU launch session is alive (running or paused).
    pub(crate) gpu_busy: bool,
    /// The live launch is advancing (false while paused).
    pub(crate) gpu_running: bool,
    /// Cycles simulated per step of a GPU launch.
    pub(crate) gpu_chunk: u64,
    pub(crate) gpu_speed: worker::GpuSpeed,
    /// Configuration of the current (or last) launch.
    pub(crate) gpu_launch_cfg: Option<Value>,
    pub(crate) gpu_launch_started: Option<Instant>,
    pub(crate) gpu_launch_from_kernel: bool,
    pub(crate) buffer_show: usize,
    /// Bumped at every GPU launch (the Architecture tab resets its history).
    pub(crate) gpu_epoch: u64,
    pub(crate) arch: crate::arch::ArchView,
    /// The GPU Cores tab.
    pub(crate) gpu_cores: crate::gpu_cores::CoresView,
    pub(crate) buffer_hex: bool,
    title: String,
    start: Instant,
    pub(crate) shots: Option<crate::shots::Shots>,
    pub(crate) about_open: bool,
    pub(crate) video: Option<crate::shots::Video>,
    /// Widget rectangles recorded this frame (for scripted demos).
    pub(crate) marks: crate::shots::Marks,
    /// The Compare tab (A/B runs).
    pub(crate) compare: crate::compare_view::CompareState,
    /// PNG captures and plot positions for exports.
    pub(crate) export: crate::export::Exporter,
    /// Saved session, settings and recent files.
    pub(crate) session: crate::session::Session,
    /// The Cores tab (CPU).
    pub(crate) cores: crate::cores_tab::CoresView,
    /// The configuration panel: shown or hidden by the user, or (`None`)
    /// shown when the window has room for it ([`SIDE_AUTO_W`]).
    pub(crate) side_user: Option<bool>,
}

/// Below this content width (points) the configuration panel starts hidden,
/// as a narrow rail, so the views keep their room.
pub(crate) const SIDE_AUTO_W: f32 = 1000.0;

/// Apply the UI's capture defaults to a CPU config tree.
pub fn ui_cpu_defaults(mut c: SimConfig) -> SimConfig {
    if c.sim.pipeview_capacity == 0 {
        c.sim.pipeview_capacity = 4096;
    }
    if c.sim.sample_interval == 0 {
        c.sim.sample_interval = 2000;
    }
    c.sim.profile = true;
    c
}

pub fn ui_gpu_defaults(mut c: GpuConfig) -> GpuConfig {
    if c.timeline_interval == 0 {
        c.timeline_interval = 200;
    }
    c
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::with_context(&cc.egui_ctx, cc.storage)
    }

    /// The app on an egui context, with the saved session in `storage`.
    pub(crate) fn with_context(egui_ctx: &egui::Context, storage: Option<&dyn eframe::Storage>) -> Self {
        theme::apply(egui_ctx);
        let ctx = egui_ctx.clone();
        let worker = worker::spawn(move || ctx.request_repaint());
        let preset = "ooo-medium".to_string();
        let cfg = ui_cpu_defaults(config::preset(&preset).unwrap());
        let gpu_preset = "edu-small".to_string();
        let gcfg = ui_gpu_defaults(gpu::preset(&gpu_preset).unwrap());
        let demo = DEMOS.iter().find(|d| d.kind == DemoKind::Simt).unwrap();
        let kernel = gpu::Gpu::assemble(demo.source).map_err(|e| e.to_string());
        let catalog = catalog::build();
        let mut app = App {
            worker,
            mode: Mode::Cpu,
            tab: Tab::Home,
            cfg_editor: ConfigEditor::new(serde_json::to_value(config::preset("ooo-medium").unwrap()).unwrap()),
            cfg_value: serde_json::to_value(&cfg).unwrap(),
            cfg_error: None,
            preset,
            cfg_dirty: false,
            source: None,
            program_name: String::new(),
            snap: None,
            console: Console::default(),
            ctx_sel: (0, 0),
            prev_regs: HashMap::new(),
            reg_changed: HashMap::new(),
            symbols: BTreeMap::new(),
            running: false,
            speed_idx: SPEED_MAX,
            step_insts: false,
            wizard: Wizard::default(),
            pipeline: PipelineView::default(),
            log: Vec::new(),
            log_filter: [true; 3],
            toasts: Vec::new(),
            hex_regs: true,
            code_focus: None,
            catalog,
            sweep: SweepState::default(),
            last_error: None,
            run_started: None,
            run_secs: 0.0,
            ipc_history: Vec::new(),
            show_zero_stalls: false,
            plot_epoch: 0,
            gpu_editor: ConfigEditor::new(serde_json::to_value(gpu::preset("edu-small").unwrap()).unwrap()),
            gpu_cfg_value: serde_json::to_value(&gcfg).unwrap(),
            gpu_preset,
            kernel_src: demo.source.to_string(),
            kernel_name: "vector_add (built-in)".into(),
            kernel,
            grid: [16, 1, 1],
            block: [256, 1, 1],
            buffers: vec![
                BufSpec { ty: BufType::F32, count: 4096, init: "rand".into() },
                BufSpec { ty: BufType::F32, count: 4096, init: "rand".into() },
                BufSpec { ty: BufType::F32, count: 4096, init: "zero".into() },
            ],
            scalars: "4096".into(),
            gpu_result: None,
            gpu_busy: false,
            gpu_running: false,
            gpu_chunk: 1_000,
            gpu_speed: worker::GpuSpeed::Max,
            gpu_launch_cfg: None,
            gpu_launch_started: None,
            gpu_launch_from_kernel: false,
            buffer_show: 64,
            gpu_epoch: 0,
            arch: crate::arch::ArchView::from_env(),
            gpu_cores: Default::default(),
            buffer_hex: false,
            title: String::new(),
            start: Instant::now(),
            about_open: false,
            shots: crate::shots::Shots::from_env(),
            video: crate::shots::Video::from_env(),
            marks: Default::default(),
            compare: Default::default(),
            export: Default::default(),
            session: Default::default(),
            cores: Default::default(),
            side_user: None,
        };
        app.restore_session(storage, egui_ctx);
        let n = app.catalog.len();
        app.log(Level::Info, format!("simpipe {}: {n} examples available", simpipe_core::VERSION));
        app
    }

    // ------------------------------------------------------------ helpers
    pub(crate) fn log(&mut self, level: Level, msg: impl Into<String>) {
        let t = self.start.elapsed().as_secs_f64();
        let msg = msg.into();
        if level != Level::Info {
            self.toasts.push(Toast { text: msg.clone(), level, born: Instant::now() });
        }
        self.log.push((format!("{:>8.2}s", t), msg, level));
        if self.log.len() > 2000 {
            self.log.drain(..500);
        }
    }

    pub(crate) fn toast(&mut self, level: Level, msg: impl Into<String>) {
        self.toasts.push(Toast { text: msg.into(), level, born: Instant::now() });
    }

    pub(crate) fn cpu_cfg(&self) -> Result<SimConfig, String> {
        let c: SimConfig =
            serde_json::from_value(self.cfg_value.clone()).map_err(|e| format!("invalid configuration: {e}"))?;
        c.validate().map_err(|e| e.to_string())?;
        Ok(c)
    }

    pub(crate) fn gpu_cfg(&self) -> Result<GpuConfig, String> {
        let c: GpuConfig = serde_json::from_value(self.gpu_cfg_value.clone())
            .map_err(|e| format!("invalid GPU configuration: {e}"))?;
        c.validate().map_err(|e| e.to_string())?;
        Ok(c)
    }

    pub(crate) fn send(&self, c: Cmd) {
        let _ = self.worker.tx.send(c);
    }

    /// Set a cycle rate (0 = max), selecting the closest offered speed.
    pub(crate) fn set_speed(&mut self, cycles_per_sec: u64) {
        let idx = SPEEDS.iter().position(|s| !s.insts && s.rate == cycles_per_sec).unwrap_or_else(|| {
            SPEEDS
                .iter()
                .enumerate()
                .filter(|(_, s)| s.rate > 0 && !s.insts)
                .min_by_key(|(_, s)| s.rate.abs_diff(cycles_per_sec))
                .map(|(i, _)| i)
                .unwrap_or(SPEED_MAX)
        });
        self.speed_idx = idx;
        self.send(Cmd::SetSpeed(cycles_per_sec));
    }

    /// Select one of [`SPEEDS`].
    pub(crate) fn select_speed(&mut self, i: usize) {
        let s = SPEEDS[i.min(SPEEDS.len() - 1)];
        self.speed_idx = i;
        self.send(if s.insts { Cmd::SetInstSpeed(s.rate) } else { Cmd::SetSpeed(s.rate) });
    }

    /// Load a CPU program (scripted demos).
    pub(crate) fn load_source_pub(&mut self, source: Source) {
        self.load_source(source);
    }

    fn load_source(&mut self, source: Source) {
        match self.cpu_cfg() {
            Ok(cfg) => {
                self.program_name = source.name();
                self.source = Some(source.clone());
                self.snap = None;
                self.console.clear();
                self.code_focus = None;
                self.last_error = None;
                self.clear_run_view();
                self.send(Cmd::SetCodeFocus(None));
                self.send(Cmd::Load { source, cfg: Box::new(cfg) });
                self.cfg_dirty = false;
                self.mode = Mode::Cpu;
                if !Tab::CPU.contains(&self.tab) || self.tab == Tab::Home {
                    self.tab = Tab::Dashboard;
                }
            }
            Err(e) => self.log(Level::Error, e),
        }
    }

    pub(crate) fn load_demo(&mut self, i: usize) {
        let d = &DEMOS[i];
        match d.kind {
            DemoKind::RiscvAsm => {
                let src =
                    Source::Program { prog: Program::RiscvAsm(d.source.into()), name: d.name.into(), args: vec![] };
                self.load_source(src);
                self.log(Level::Info, format!("demo: {}: {}", d.name, d.about));
            }
            DemoKind::Simt => {
                self.kernel_src = d.source.into();
                self.kernel_name = format!("{} (built-in)", d.name);
                self.assemble();
                self.mode = Mode::Gpu;
                self.tab = Tab::Kernel;
            }
        }
    }

    /// Load a catalog entry and start it at its demo speed.
    pub(crate) fn launch_entry(&mut self, e: &Entry, autorun: bool) {
        match &e.source {
            EntrySource::Demo(i) => self.load_demo(*i),
            EntrySource::File(p) => self.open_path(p),
        }
        if e.is_gpu() {
            self.tab = Tab::Kernel;
            return;
        }
        self.set_speed(e.speed);
        if autorun && self.source.is_some() {
            self.send(Cmd::Run);
            self.running = true;
            self.run_started = Some(Instant::now());
        }
    }

    pub(crate) fn assemble(&mut self) {
        self.kernel = gpu::Gpu::assemble(&self.kernel_src).map_err(|e| e.to_string());
        match &self.kernel {
            Ok(k) => {
                let msg = format!(
                    "assembled {}: {} instructions, {} registers, {} B local memory, {} params",
                    k.name,
                    k.instrs.len(),
                    k.regs_used,
                    k.shared_bytes,
                    k.params_used
                );
                self.log(Level::Info, msg);
            }
            Err(e) => {
                let e = e.clone();
                self.log(Level::Warn, format!("assembler: {e}"));
            }
        }
    }

    pub(crate) fn open_path(&mut self, path: &Path) {
        let p = path.to_string_lossy().to_string();
        let lower = p.to_lowercase();
        if lower.ends_with(".simt") {
            match std::fs::read_to_string(path) {
                Ok(t) => {
                    self.kernel_src = t;
                    self.kernel_name = path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
                    self.assemble();
                    self.mode = Mode::Gpu;
                    self.tab = Tab::Kernel;
                    self.note_recent(path, crate::session::RecentKind::Program);
                }
                Err(e) => self.log(Level::Error, format!("{p}: {e}")),
            }
            return;
        }
        if path.is_dir() || lower.ends_with(".csv") {
            self.load_source(Source::Trace { path: p });
            self.note_recent(path, crate::session::RecentKind::Program);
            return;
        }
        match Program::from_file(&p) {
            Ok(prog) => {
                let name = path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or(p.clone());
                self.load_source(Source::Program { prog, name: name.clone(), args: vec![name] });
                self.note_recent(path, crate::session::RecentKind::Program);
            }
            Err(e) => self.log(Level::Error, format!("{p}: {e}")),
        }
    }

    fn open_dialog(&mut self) {
        let f = rfd::FileDialog::new()
            .set_title("Open program, trace or kernel")
            .add_filter("All supported", &["s", "S", "asm", "elf", "o", "csv", "simt", "rv64", "x86", "bin"])
            .add_filter("RISC-V assembly", &["s", "S", "asm"])
            .add_filter("SIMT GPU kernel", &["simt"])
            .add_filter("gem5 CSV trace", &["csv"])
            .add_filter("Any file (ELF)", &["*"])
            .pick_file();
        if let Some(p) = f {
            self.open_path(&p);
        }
    }

    pub(crate) fn reset(&mut self) {
        self.running = false;
        if self.cfg_dirty {
            self.apply_config();
        } else {
            self.send(Cmd::Reset);
            self.clear_run_view();
        }
    }

    /// Forget what the views kept of the previous run (a reset, a reload or
    /// a run again): the IPC history, the run time, the plot bounds and the
    /// last step's highlights.
    pub(crate) fn clear_run_view(&mut self) {
        self.ipc_history.clear();
        self.run_secs = 0.0;
        self.run_started = None;
        self.plot_epoch += 1;
        self.pipeline.change = None;
        self.prev_regs.clear();
        self.reg_changed.clear();
        self.pipeline.fit();
    }

    /// Show the registers and code of another hardware thread.
    pub(crate) fn select_context(&mut self, core: usize, thread: usize) {
        if self.ctx_sel != (core, thread) {
            self.ctx_sel = (core, thread);
            self.code_focus = None;
            self.send(Cmd::SetCodeFocus(None));
            self.send(Cmd::SetContext(core, thread));
        }
    }

    pub(crate) fn apply_config(&mut self) {
        match self.cpu_cfg() {
            Ok(cfg) => {
                if let Some(src) = self.source.clone() {
                    self.send(Cmd::Load { source: src, cfg: Box::new(cfg) });
                    self.clear_run_view();
                }
                self.cfg_dirty = false;
                self.cfg_error = None;
                self.log(Level::Info, "configuration applied");
            }
            Err(e) => {
                self.cfg_error = Some(e.clone());
                self.log(Level::Error, e);
            }
        }
    }

    pub(crate) fn set_preset(&mut self, name: &str) {
        if let Some(c) = config::preset(name) {
            self.preset = name.to_string();
            self.cfg_editor.defaults = serde_json::to_value(&c).unwrap();
            self.cfg_value = serde_json::to_value(ui_cpu_defaults(c)).unwrap();
            self.apply_config();
        }
    }

    pub(crate) fn set_gpu_preset(&mut self, name: &str) {
        if let Some(c) = gpu::preset(name) {
            self.gpu_preset = name.to_string();
            self.gpu_editor.defaults = serde_json::to_value(&c).unwrap();
            self.gpu_cfg_value = serde_json::to_value(ui_gpu_defaults(c)).unwrap();
        }
    }

    pub(crate) fn launch_gpu(&mut self) {
        self.launch_gpu_with(true);
    }

    /// Start a GPU launch, running or paused at cycle 0.
    pub(crate) fn launch_gpu_with(&mut self, run: bool) {
        if self.gpu_busy {
            return;
        }
        let cfg = match self.gpu_cfg() {
            Ok(c) => c,
            Err(e) => return self.log(Level::Error, e),
        };
        let mut scalars = Vec::new();
        for s in self.scalars.split([',', ' ']).filter(|s| !s.trim().is_empty()) {
            match worker::parse_scalar(s) {
                Ok(v) => scalars.push(v),
                Err(e) => return self.log(Level::Error, e),
            }
        }
        for (i, b) in self.buffers.iter().enumerate() {
            if let Err(e) = b.initial_words(i) {
                return self.log(Level::Error, e);
            }
        }
        self.gpu_busy = true;
        self.gpu_running = run;
        self.gpu_epoch += 1;
        let epoch = self.gpu_epoch;
        self.gpu_launch_from_kernel = self.tab == Tab::Kernel;
        self.gpu_launch_started = Some(Instant::now());
        self.gpu_launch_cfg = serde_json::to_value(&cfg).ok();
        self.send(Cmd::GpuLaunch {
            cfg: Box::new(cfg),
            source: self.kernel_src.clone(),
            grid: self.grid,
            block: self.block,
            buffers: self.buffers.clone(),
            scalars,
            chunk: self.gpu_chunk,
            speed: self.gpu_speed,
            run,
            epoch,
        });
        self.log(Level::Info, format!("launching grid {:?} x WG {:?}", self.grid, self.block));
    }

    /// Launch / pause / resume the GPU launch (the split button's action).
    pub(crate) fn gpu_toggle(&mut self) {
        if !self.gpu_busy {
            self.launch_gpu_with(true);
        } else if self.gpu_running {
            self.gpu_running = false;
            self.send(Cmd::Gpu(worker::GpuCmd::Pause));
        } else {
            self.gpu_running = true;
            self.send(Cmd::Gpu(worker::GpuCmd::Run));
        }
    }

    /// Advance a paused GPU launch by one step (starting one if needed).
    pub(crate) fn gpu_step(&mut self) {
        if !self.gpu_busy {
            if self.kernel.is_err() {
                return;
            }
            self.launch_gpu_with(false);
        }
        if self.gpu_running {
            self.gpu_running = false;
            self.send(Cmd::Gpu(worker::GpuCmd::Pause));
        }
        self.send(Cmd::Gpu(worker::GpuCmd::Step));
    }

    /// Abandon the current launch and start again, paused at cycle 0, with
    /// freshly initialized buffers.
    pub(crate) fn gpu_restart(&mut self) {
        if self.gpu_busy {
            self.send(Cmd::Gpu(worker::GpuCmd::Stop));
            self.gpu_busy = false;
        }
        self.gpu_result = None;
        self.launch_gpu_with(false);
    }

    pub(crate) fn set_gpu_chunk(&mut self, n: u64) {
        self.gpu_chunk = n.max(1);
        self.send(Cmd::Gpu(worker::GpuCmd::Chunk(self.gpu_chunk)));
    }

    pub(crate) fn set_gpu_speed(&mut self, s: worker::GpuSpeed) {
        self.gpu_speed = s;
        self.send(Cmd::Gpu(worker::GpuCmd::Speed(s)));
    }

    pub(crate) fn start_running(&mut self) {
        if !self.running {
            self.toggle_run();
        }
    }

    pub(crate) fn toggle_run(&mut self) {
        if self.running {
            self.send(Cmd::Pause);
            self.running = false;
            if let Some(t) = self.run_started.take() {
                self.run_secs += t.elapsed().as_secs_f64();
            }
        } else if self.source.is_some() {
            if self.cfg_dirty {
                self.apply_config();
            }
            if self.snap.as_ref().map(|s| s.done).unwrap_or(false) {
                self.clear_run_view();
            }
            self.send(Cmd::Run);
            self.running = true;
            self.last_error = None;
            self.run_started = Some(Instant::now());
        } else {
            self.toast(Level::Info, "Choose a program first: pick an example on the Home tab.");
            self.tab = Tab::Home;
        }
    }

    /// Step `n` units of the current resolution (cycles or instructions).
    pub(crate) fn step(&mut self, n: u64) {
        self.step_unit(n, self.step_insts);
    }

    pub(crate) fn step_unit(&mut self, n: u64, insts: bool) {
        if self.source.is_none() {
            self.toast(Level::Info, "Choose a program first: pick an example on the Home tab.");
            return;
        }
        if let Some(t) = self.run_started.take() {
            self.run_secs += t.elapsed().as_secs_f64();
        }
        self.running = false;
        self.send(if insts { Cmd::StepInsts(n) } else { Cmd::Step(n) });
    }

    pub(crate) fn elapsed_run(&self) -> f64 {
        self.run_secs + self.run_started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0)
    }

    // -------------------------------------------------------------- events
    fn drain_events(&mut self) {
        while let Ok(ev) = self.worker.rx.try_recv() {
            match ev {
                Event::Loaded { name, symbols } => {
                    self.symbols = symbols;
                    self.program_name = name;
                    self.last_error = None;
                }
                Event::Notice(m) => self.toast(Level::Info, m),
                Event::Snapshot => {
                    let Some(mut s) = self.worker.snapshots.take() else { continue };
                    self.console.take(&mut s);
                    let now = Instant::now();
                    // Another hardware thread's registers did not change.
                    if self.snap.as_ref().is_some_and(|p| p.ctx != s.ctx) {
                        self.prev_regs.clear();
                        self.reg_changed.clear();
                    }
                    for r in &s.regs {
                        if let Some(&old) = self.prev_regs.get(&r.name) {
                            if old != r.value {
                                self.reg_changed.insert(r.name.clone(), now);
                            }
                        }
                    }
                    self.reg_changed.retain(|_, t| t.elapsed().as_secs_f32() < 1.2);
                    self.prev_regs = s.regs.iter().map(|r| (r.name.clone(), r.value)).collect();
                    // Single steps and slow speeds: remember what moved.
                    if s.fine {
                        if let Some(prev) =
                            self.snap.as_ref().filter(|p| p.cycle <= s.cycle && p.pipe_core == s.pipe_core)
                        {
                            self.pipeline.change = Some(crate::pipeline::StepChange {
                                from_cycle: prev.cycle,
                                to_cycle: s.cycle,
                                committed: s.committed.saturating_sub(prev.committed),
                                ids: crate::pipeline::changed_ids(&prev.pipeview, &s.pipeview),
                                at: now,
                            });
                        }
                    } else if s.running || self.snap.is_none() {
                        self.pipeline.change = None;
                    }
                    if s.done {
                        if let Some(t) = self.run_started.take() {
                            self.run_secs += t.elapsed().as_secs_f64();
                        }
                    }
                    self.running = s.running;
                    self.cores.observe(&s.cores);
                    if s.stats.cycles > 0 {
                        self.ipc_history.push(s.stats.ipc);
                        if self.ipc_history.len() > 120 {
                            self.ipc_history.remove(0);
                        }
                    }
                    self.snap = Some(Arc::from(s));
                }
                Event::Log(m) => self.log(Level::Info, m),
                Event::Error(e) => {
                    self.running = false;
                    self.last_error = Some(e.clone());
                    self.log(Level::Error, e);
                }
                Event::Kanata(text) => {
                    if let Some(p) = rfd::FileDialog::new().set_file_name("simpipe.kanata.log").save_file() {
                        match std::fs::write(&p, text) {
                            Ok(_) => self.log(Level::Info, format!("Kanata log written to {}", p.display())),
                            Err(e) => self.log(Level::Error, e.to_string()),
                        }
                    }
                }
                Event::GpuSnapshot => {
                    // Live statistics and buffers between steps, of the
                    // current launch only (not of one abandoned by a restart).
                    let Some(sn) = self.worker.gpu_snapshots.take() else { continue };
                    if gpu_event_current(self.gpu_busy, self.gpu_epoch, sn.epoch) {
                        self.gpu_running = sn.running;
                        let sn = *sn;
                        self.gpu_result =
                            Some(Box::new(GpuResult { stats: sn.stats, buffers: sn.buffers, cores: sn.cores }));
                    }
                }
                Event::GpuDone(epoch, _) | Event::GpuError(epoch, _)
                    if !gpu_event_current(self.gpu_busy, self.gpu_epoch, epoch) => {}
                Event::GpuDone(_, r) => {
                    self.gpu_busy = false;
                    self.gpu_running = false;
                    let dt = self.gpu_launch_started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
                    self.log(
                        Level::Info,
                        format!(
                            "kernel {} finished: {} cycles, IPC {:.2} ({:.2}s host)",
                            r.stats.kernel, r.stats.cycles, r.stats.ipc, dt
                        ),
                    );
                    // The Cores tab keeps the last live view of the launch.
                    let prev = self.gpu_result.take().and_then(|g| g.cores);
                    self.gpu_cores.launch_done(self.gpu_epoch, prev);
                    self.gpu_result = Some(r);
                    if self.tab == Tab::Launch && !self.gpu_launch_from_kernel {
                        self.tab = Tab::GpuDashboard;
                    }
                }
                Event::GpuError(_, e) => {
                    self.gpu_busy = false;
                    self.gpu_running = false;
                    self.log(Level::Error, format!("GPU launch failed: {e}"));
                }
            }
        }
        self.sweep.poll();
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        // Keys are consumed only when no widget has focus, so a focused
        // button does not also react to Space.
        if self.wizard.open {
            return;
        }
        let focused = ctx.memory(|m| m.focused().is_some());
        // Extra Shift is ignored when matching, so Shift+S is checked
        // before S, and Cmd+R before R.
        let (space, shift_s, s, cmd_r, r, open, enter) = ctx.input_mut(|i| {
            (
                !focused && i.consume_key(egui::Modifiers::NONE, Key::Space),
                !focused && i.consume_key(egui::Modifiers::SHIFT, Key::S),
                !focused && i.consume_key(egui::Modifiers::NONE, Key::S),
                i.consume_key(egui::Modifiers::COMMAND, Key::R),
                !focused && i.consume_key(egui::Modifiers::NONE, Key::R),
                i.consume_key(egui::Modifiers::COMMAND, Key::O),
                i.consume_key(egui::Modifiers::COMMAND, Key::Enter),
            )
        });
        let space = space || cmd_r;
        if open {
            self.wizard.open_fresh();
        }
        self.app_shortcuts(ctx);
        match self.mode {
            Mode::Cpu => {
                if space {
                    self.toggle_run();
                }
                if s {
                    self.step(1);
                }
                if shift_s {
                    self.step_unit(1, true);
                }
                if r {
                    self.reset();
                }
            }
            Mode::Gpu => {
                if space {
                    self.gpu_toggle();
                }
                if enter && !self.gpu_busy {
                    self.launch_gpu();
                }
                if s {
                    self.gpu_step();
                }
                if r {
                    self.gpu_restart();
                }
            }
        }
    }

    fn update_title(&mut self, ctx: &egui::Context) {
        let t = match self.mode {
            Mode::Cpu if !self.program_name.is_empty() => format!("simpipe - {} [{}]", self.program_name, self.preset),
            Mode::Gpu => format!("simpipe - GPU - {} [{}]", self.kernel_name, self.gpu_preset),
            _ => "simpipe".to_string(),
        };
        if t != self.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(t.clone()));
            self.title = t;
        }
    }

    // ------------------------------------------------------------- top bar
    fn top_bar(&mut self, ui: &mut egui::Ui) {
        let d = top_density(ui);
        ui.horizontal_centered(|ui| {
            if d >= 4 {
                ui.spacing_mut().item_spacing.x = 6.0;
            }
            // Wordmark (the mark alone in narrow windows).
            let (r, _) = ui.allocate_exact_size(vec2(22.0, 22.0), Sense::hover());
            let p = ui.painter();
            for (k, c) in [(0.0, theme::STAGE[0]), (1.0, theme::STAGE[1]), (2.0, theme::STAGE[3])] {
                let y = r.top() + 3.0 + k * 6.0;
                let x = r.left() + k * 4.0;
                p.rect_filled(Rect::from_min_size(pos2(x, y), vec2(12.0, 4.0)), CornerRadius::same(2), c);
            }
            if d < 3 {
                ui.label(RichText::new("simpipe").family(theme::semibold()).size(17.0).color(theme::TEXT));
            }
            if d < 2 {
                ui.label(theme::hint(format!("v{}", simpipe_core::VERSION)));
            }
            ui.add_space(if d < 3 { 14.0 } else { 6.0 });
            let sel = if self.mode == Mode::Cpu { 0 } else { 1 };
            let (pick, rects) = widgets::segmented_ex(ui, "mode", &["CPU", "GPU"], sel, 32.0);
            for (n, r) in ["mode:CPU", "mode:GPU"].iter().zip(rects) {
                self.marks.insert(n.to_string(), r);
            }
            if let Some(i) = pick {
                self.mode = if i == 0 { Mode::Cpu } else { Mode::Gpu };
                self.tab = match (self.mode, self.tab) {
                    (_, Tab::Home) => Tab::Home,
                    (Mode::Cpu, _) => {
                        if self.source.is_some() {
                            Tab::Dashboard
                        } else {
                            Tab::Home
                        }
                    }
                    (Mode::Gpu, _) => Tab::Kernel,
                };
            }
            ui.add_space(if d < 3 { 10.0 } else { 4.0 });
            self.program_picker(ui);
            ui.add_space(4.0);
            self.preset_picker(ui);
            ui.add_space(if d < 3 { 14.0 } else { 6.0 });
            match self.mode {
                Mode::Cpu => self.cpu_transport(ui),
                Mode::Gpu => self.gpu_transport(ui),
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                self.more_menu(ui);
                ui.add_space(4.0);
                match self.mode {
                    Mode::Cpu => {
                        if let Some(s) = &self.snap {
                            let st = &s.stats;
                            let room = ui.available_width();
                            if room > 130.0 {
                                widgets::stat_pill(ui, "IPC", &format!("{:.3}", st.ipc), theme::ACCENT_2);
                            }
                            if room > 260.0 {
                                widgets::stat_pill(ui, "Cycle", &widgets::fmt_count(s.cycle), theme::TEXT);
                            }
                            if room > 380.0 {
                                widgets::stat_pill(ui, "Insts", &widgets::fmt_count(st.insts), theme::TEXT);
                            }
                        }
                    }
                    Mode::Gpu => {
                        if let Some(r) = &self.gpu_result {
                            let room = ui.available_width();
                            if room > 120.0 {
                                widgets::stat_pill(ui, "IPC", &format!("{:.2}", r.stats.ipc), theme::ACCENT_2);
                            }
                            if room > 260.0 {
                                widgets::stat_pill(ui, "Cycles", &widgets::fmt_sep(r.stats.cycles), theme::TEXT);
                            }
                        }
                    }
                }
            });
        });
    }

    fn program_picker(&mut self, ui: &mut egui::Ui) {
        let label = match self.mode {
            Mode::Cpu if !self.program_name.is_empty() => self.program_name.clone(),
            Mode::Cpu => "Choose a program".to_string(),
            Mode::Gpu => self.kernel_name.clone(),
        };
        let resp = picker_button(ui, &label, "PROGRAM", [210.0, 160.0, 130.0, 120.0, 128.0][top_density(ui)]);
        let mut chosen: Option<Entry> = None;
        let mut open = false;
        egui::Popup::menu(&resp).width(460.0).show(|ui| {
            ui.set_max_height(560.0);
            egui::ScrollArea::vertical().max_height(540.0).show(ui, |ui| {
                for g in [Group::Demo, Group::Benchmark, Group::Assembly, Group::Gpu, Group::Trace] {
                    let items: Vec<&Entry> = self.catalog.iter().filter(|e| e.group == g).collect();
                    if items.is_empty() {
                        continue;
                    }
                    ui.add_space(4.0);
                    ui.label(theme::caption(g.title()));
                    for e in items {
                        let resp = catalog_row(ui, e);
                        if resp.clicked() {
                            chosen = Some(e.clone());
                            ui.close();
                        }
                    }
                }
                ui.separator();
                if widgets::button(ui, Some(Icon::Upload), "Import program...", Kind::Ghost).clicked() {
                    open = true;
                    ui.close();
                }
            });
        });
        if let Some(e) = chosen {
            self.launch_entry(&e, true);
        }
        if open {
            self.wizard.open_fresh();
        }
    }

    fn preset_picker(&mut self, ui: &mut egui::Ui) {
        let (cur, list): (String, Vec<(String, String)>) = match self.mode {
            Mode::Cpu => {
                (self.preset.clone(), config::PRESETS.iter().map(|(n, d)| (n.to_string(), d.to_string())).collect())
            }
            Mode::Gpu => {
                (self.gpu_preset.clone(), gpu::PRESETS.iter().map(|n| (n.to_string(), gpu_preset_desc(n))).collect())
            }
        };
        let resp = picker_button(ui, &cur, "MACHINE", [152.0, 128.0, 128.0, 124.0, 120.0][top_density(ui)]);
        self.marks.insert("preset".into(), resp.rect);
        let mut chosen = None;
        egui::Popup::menu(&resp).width(380.0).show(|ui| {
            for (n, d) in &list {
                let r = ui.add(egui::Button::selectable(*n == cur, RichText::new(n).family(theme::semibold())));
                ui.label(theme::hint(d.clone()));
                ui.add_space(2.0);
                if r.clicked() {
                    chosen = Some(n.clone());
                    ui.close();
                }
            }
        });
        if let Some(n) = chosen {
            match self.mode {
                Mode::Cpu => self.set_preset(&n),
                Mode::Gpu => self.set_gpu_preset(&n),
            }
        }
    }

    fn cpu_transport(&mut self, ui: &mut egui::Ui) {
        let d = top_density(ui);
        let done = self.snap.as_ref().map(|s| s.done).unwrap_or(false);
        let (icon, label, kind) = if self.running {
            (Icon::Pause, "Pause", Kind::Secondary)
        } else if done {
            (Icon::Reset, "Run again", Kind::Run)
        } else {
            (Icon::Play, "Run", Kind::Run)
        };
        // The narrowest top bar shows the buttons' icons only (the tooltips name them).
        let tip = format!("{label}: run / pause (Space, {})", crate::session::sc("R"));
        let shown = if d >= 4 { "" } else { label };
        if widgets::button_sized(ui, Some(icon), shown, kind, 32.0).on_hover_text(tip).clicked() {
            self.toggle_run();
        }
        let unit = if self.step_insts { "instruction" } else { "cycle" };
        // A split button: the left part steps once, the chevron offers larger steps.
        let (step, chev) =
            widgets::split_button(ui, Some(Icon::Step), if d >= 4 { "" } else { "Step" }, Kind::Secondary, 32.0, "");
        self.marks.insert("step".into(), step.rect);
        if step.on_hover_text(format!("Step one {unit} (S; Shift+S steps one instruction)")).clicked() {
            self.step(1);
        }
        let chev = chev.on_hover_text(format!("Step 10 to 100,000 {unit}s at once"));
        self.marks.insert("step_more".into(), chev.rect);
        egui::Popup::menu(&chev).width(210.0).show(|ui| {
            ui.label(theme::caption(if self.step_insts { "Step instructions" } else { "Step cycles" }));
            for n in [1u64, 10, 100, 1_000, 10_000, 100_000] {
                let label = format!("{} {unit}{}", widgets::fmt_sep(n), if n > 1 { "s" } else { "" });
                if ui.button(label).clicked() {
                    self.step(n);
                    ui.close();
                }
            }
        });
        // Narrow windows drop the step-unit switch (Shift+S still steps an instruction).
        let (pick, rects) = if d < 2 {
            widgets::segmented_ex(ui, "step_unit", &["Cycle", "Instr"], usize::from(self.step_insts), 30.0)
        } else {
            (None, Vec::new())
        };
        for (k, r) in rects.iter().enumerate() {
            let tip = if k == 0 { "Step one clock cycle at a time" } else { "Step until the next instruction commits" };
            ui.interact(*r, ui.scope_id().with(("unit_tip", k)), Sense::hover()).on_hover_text(tip);
        }
        if let Some(i) = pick {
            self.step_insts = i == 1;
        }
        // The narrowest top bar keeps the speed in the More menu.
        if d < 4 {
            ui.add_space(4.0);
            self.speed_picker(ui);
        }
        ui.add_space(4.0);
        if widgets::button_sized(ui, Some(Icon::Reset), "", Kind::Reset, 32.0)
            .on_hover_text("Reset the simulation (R)")
            .clicked()
        {
            self.reset();
        }
    }

    fn speed_picker(&mut self, ui: &mut egui::Ui) {
        let cur = SPEEDS[self.speed_idx.min(SPEEDS.len() - 1)];
        // Wide enough for the speed's name (pickers elide longer values).
        let need =
            ui.painter().layout_no_wrap(cur.label.into(), FontId::new(13.0, theme::semibold()), theme::TEXT).size().x
                + 40.0;
        let width = [124.0, 108.0, 108.0, 96.0, 96.0][top_density(ui)];
        let resp = picker_button(ui, cur.label, "SPEED", need.clamp(width, width + 32.0));
        self.marks.insert("speed".into(), resp.rect);
        let mut chosen = None;
        egui::Popup::menu(&resp).width(300.0).show(|ui| {
            for (k, (group, idx)) in SPEED_MENU.iter().enumerate() {
                if k > 0 {
                    ui.add_space(4.0);
                }
                ui.label(theme::caption(group));
                for &i in idx.iter() {
                    let s = SPEEDS[i];
                    let r = ui.add(
                        egui::Button::selectable(
                            i == self.speed_idx,
                            RichText::new(s.label).family(theme::semibold()).color(theme::TEXT),
                        )
                        .min_size(vec2(280.0, 0.0)),
                    );
                    ui.label(theme::hint(s.about));
                    if r.clicked() {
                        chosen = Some(i);
                        ui.close();
                    }
                }
            }
        });
        if let Some(i) = chosen {
            self.select_speed(i);
        }
    }

    fn gpu_transport(&mut self, ui: &mut egui::Ui) {
        if widgets::button_sized(ui, Some(Icon::Check), "", Kind::Secondary, 32.0)
            .on_hover_text("Assemble the kernel")
            .clicked()
        {
            self.assemble();
        }
        let (icon, label, kind, tip) = if !self.gpu_busy {
            (Icon::Play, "Launch", Kind::Run, "Launch the kernel and run it step by step to the end (Space")
        } else if self.gpu_running {
            (Icon::Pause, "Pause", Kind::Secondary, "Pause after the current step (Space")
        } else {
            (Icon::Play, "Resume", Kind::Run, "Resume the launch (Space")
        };
        let tip = format!("{tip}, {})", crate::session::sc("R"));
        let d = top_density(ui);
        // Narrow top bars drop the caption, then the labels (the tooltips name them).
        let caption = if d < 3 { format!("{} cyc/step", chunk_label(self.gpu_chunk)) } else { String::new() };
        let label = if d >= 4 { "" } else { label };
        let mut action = None;
        ui.add_enabled_ui(self.kernel.is_ok() || self.gpu_busy, |ui| {
            let (main, chev) = widgets::split_button(ui, Some(icon), label, kind, 32.0, &caption);
            self.marks.insert("launch".into(), main.rect);
            if main.on_hover_text(tip).clicked() {
                action = Some(0);
            }
            let chev = chev.on_hover_text(format!(
                "Cycles per step ({}), speed and launch options",
                widgets::fmt_sep(self.gpu_chunk)
            ));
            egui::Popup::menu(&chev).width(250.0).show(|ui| {
                ui.label(theme::caption("Cycles per step"));
                for n in [1u64, 10, 100, 1_000, 10_000, 100_000] {
                    let l = format!("{} cycle{}", widgets::fmt_sep(n), if n > 1 { "s" } else { "" });
                    if widgets::check_row(ui, &l, self.gpu_chunk == n, "").clicked() {
                        self.set_gpu_chunk(n);
                        ui.close();
                    }
                }
                ui.add_space(4.0);
                ui.label(theme::caption("Speed"));
                for sp in worker::GpuSpeed::ALL {
                    if widgets::check_row(ui, sp.label(), self.gpu_speed == sp, "").on_hover_text(sp.about()).clicked()
                    {
                        self.set_gpu_speed(sp);
                        ui.close();
                    }
                }
                ui.separator();
                if widgets::check_row(ui, "Step one chunk", false, "S").clicked() {
                    action = Some(1);
                    ui.close();
                }
                if widgets::check_row(ui, "Restart with fresh buffers", false, "R").clicked() {
                    action = Some(2);
                    ui.close();
                }
            });
        });
        let step = widgets::button_sized(ui, Some(Icon::Step), if d >= 4 { "" } else { "Step" }, Kind::Secondary, 32.0)
            .on_hover_text(format!(
                "Advance the launch by {} cycles (S); the split menu sets the cycles per step",
                widgets::fmt_sep(self.gpu_chunk)
            ));
        if step.clicked() {
            action = Some(1);
        }
        if widgets::button_sized(ui, Some(Icon::Reset), "", Kind::Reset, 32.0)
            .on_hover_text("Restart the launch with fresh buffers (R)")
            .clicked()
        {
            action = Some(2);
        }
        match action {
            Some(0) => self.gpu_toggle(),
            Some(1) => self.gpu_step(),
            Some(2) => self.gpu_restart(),
            _ => {}
        }
    }

    fn more_menu(&mut self, ui: &mut egui::Ui) {
        let d = top_density(ui);
        let resp = widgets::button_sized(ui, Some(Icon::Chevron), if d >= 4 { "" } else { "More" }, Kind::Ghost, 32.0)
            .on_hover_text("Files, exports, Compare, Settings and the keyboard reference");
        self.marks.insert("more".into(), resp.rect);
        let mut action = 0;
        let mut speed = None;
        egui::Popup::menu(&resp).width(280.0).show(|ui| {
            if d >= 4 && self.mode == Mode::Cpu {
                // The top bar has no room for the speed picker.
                let cur = SPEEDS[self.speed_idx.min(SPEEDS.len() - 1)];
                ui.menu_button(format!("Speed: {}", cur.label), |ui| {
                    for (group, idx) in SPEED_MENU.iter() {
                        ui.label(theme::caption(group));
                        for &i in idx.iter() {
                            if ui.add(egui::Button::selectable(i == self.speed_idx, SPEEDS[i].label)).clicked() {
                                speed = Some(i);
                                ui.close();
                            }
                        }
                    }
                });
                ui.separator();
            }
            ui.label(theme::caption("File"));
            if ui.add(egui::Button::new("Import program...").shortcut_text(crate::session::sc("O"))).clicked() {
                action = 1;
                ui.close();
            }
            self.recent_menu(ui);
            if ui.button("Open a file directly...").clicked() {
                action = 7;
                ui.close();
            }
            if ui.button("Open gem5 trace directory...").clicked() {
                action = 2;
                ui.close();
            }
            if ui.button("Save configuration...").clicked() {
                action = 3;
                ui.close();
            }
            if ui.button("Load configuration...").clicked() {
                action = 4;
                ui.close();
            }
            match self.export_menu_items(ui) {
                Some(1) => action = 8,
                Some(2) => action = 9,
                _ => {}
            }
            ui.separator();
            if ui.button("Compare runs (A/B)").clicked() {
                action = 10;
                ui.close();
            }
            if ui
                .add(egui::Button::new("Settings and all shortcuts...").shortcut_text(crate::session::sc(",")))
                .clicked()
            {
                action = 11;
                ui.close();
            }
            ui.separator();
            ui.label(theme::caption("Keyboard"));
            for (k, d) in [
                ("Space".to_string(), "Run / pause (launch in GPU mode)"),
                ("S / Shift+S".to_string(), "Step a cycle / an instruction"),
                ("R".to_string(), "Reset (applies pending config)"),
                ("Tab".to_string(), "Move the focus between controls"),
            ] {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(k).monospace().color(theme::TEXT));
                    ui.label(theme::hint(d));
                });
            }
            ui.separator();
            if ui.button("About, credits and citation").clicked() {
                action = 6;
                ui.close();
            }
            ui.label(theme::hint(format!("simpipe {} by David Leon", simpipe_core::VERSION)));
            if ui.button("Quit").clicked() {
                action = 5;
            }
        });
        if let Some(i) = speed {
            self.select_speed(i);
        }
        match action {
            1 => self.wizard.open_fresh(),
            7 => self.open_dialog(),
            2 => {
                if let Some(d) = rfd::FileDialog::new().pick_folder() {
                    self.open_path(&d);
                }
            }
            3 => self.save_config(),
            4 => self.load_config(),
            5 => ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close),
            6 => self.about_open = true,
            8 => self.export_stats_json(),
            9 => self.export_view_png(),
            10 => {
                self.mode = Mode::Cpu;
                self.tab = Tab::Compare;
            }
            11 => self.session.settings_open = true,
            _ => {}
        }
    }

    // ---------------------------------------------------------- side panel
    fn side_panel(&mut self, ui: &mut egui::Ui) {
        match self.mode {
            Mode::Cpu => {
                ui.horizontal(|ui| {
                    widgets::icon(ui, Icon::Sliders, 16.0, theme::TEXT_2);
                    ui.label(theme::h("Machine configuration"));
                    let diff = self.cfg_changed();
                    if diff > 0 {
                        badge(ui, &format!("{diff} changed"), theme::WARN);
                    }
                    self.side_hide_button(ui);
                });
                ui.label(theme::hint(format!("Preset {}", self.preset)));
                ui.add_space(6.0);
                let footer_h = 48.0 + if self.cfg_error.is_some() { 40.0 } else { 0.0 };
                let avail = ui.available_height() - footer_h;
                egui::ScrollArea::vertical().max_height(avail.max(80.0)).auto_shrink([false, false]).show(ui, |ui| {
                    if self.cfg_editor.ui(ui, &mut self.cfg_value, "cpu") {
                        self.cfg_dirty = true;
                        self.cfg_error = self.cpu_cfg().err();
                    }
                });
                ui.separator();
                if let Some(e) = &self.cfg_error {
                    ui.horizontal_wrapped(|ui| {
                        widgets::icon(ui, Icon::Warn, 14.0, theme::ERROR);
                        ui.label(RichText::new(e).size(12.0).color(theme::ERROR));
                    });
                }
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(self.cfg_dirty && self.cfg_error.is_none(), |ui| {
                        if widgets::button(ui, Some(Icon::Check), "Apply & reset", Kind::Primary).clicked() {
                            self.apply_config();
                        }
                    });
                    if widgets::button(ui, None, "Revert", Kind::Ghost).on_hover_text("Revert to the preset").clicked()
                    {
                        let p = self.preset.clone();
                        self.set_preset(&p);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if widgets::icon_button(ui, Icon::Open, "Load configuration (JSON/TOML)").clicked() {
                            self.load_config();
                        }
                        if widgets::icon_button(ui, Icon::Save, "Save configuration (JSON/TOML)").clicked() {
                            self.save_config();
                        }
                    });
                });
            }
            Mode::Gpu => {
                ui.horizontal(|ui| {
                    widgets::icon(ui, Icon::Gpu, 16.0, theme::TEXT_2);
                    ui.label(theme::h("GPU configuration"));
                    self.side_hide_button(ui);
                });
                ui.label(theme::hint(format!("Preset {}", self.gpu_preset)));
                if let (Ok(k), Ok(cfg)) = (&self.kernel, self.gpu_cfg()) {
                    if let Ok(g) = gpu::Gpu::new(cfg) {
                        if let Ok((bps, lim, frac)) = g.occupancy(k, self.block) {
                            ui.add_space(6.0);
                            theme::card_frame().inner_margin(Margin::same(10)).show(ui, |ui| {
                                ui.label(theme::caption("Theoretical occupancy"));
                                ui.label(
                                    RichText::new(format!("{:.0}%", frac * 100.0))
                                        .family(theme::semibold())
                                        .size(20.0)
                                        .color(theme::ACCENT_2),
                                );
                                let mimd =
                                    self.gpu_cfg_value.get("exec_model").and_then(|v| v.as_str()) == Some("mimd");
                                ui.label(theme::hint(format!(
                                    "{}, limited by {}",
                                    crate::gpu_view::wgs_per_cu(bps),
                                    crate::gpu_view::limiter_label(&lim, mimd)
                                )));
                            });
                        }
                    }
                }
                ui.add_space(6.0);
                let avail = ui.available_height() - 48.0;
                egui::ScrollArea::vertical().max_height(avail.max(80.0)).auto_shrink([false, false]).show(ui, |ui| {
                    self.gpu_editor.ui(ui, &mut self.gpu_cfg_value, "gpu");
                });
                ui.separator();
                ui.horizontal(|ui| {
                    if widgets::button(ui, None, "Revert", Kind::Ghost).clicked() {
                        let p = self.gpu_preset.clone();
                        self.set_gpu_preset(&p);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if widgets::icon_button(ui, Icon::Open, "Load GPU configuration (JSON)").clicked() {
                            if let Some(p) = rfd::FileDialog::new().add_filter("JSON", &["json"]).pick_file() {
                                match std::fs::read_to_string(&p)
                                    .map_err(|e| e.to_string())
                                    .and_then(|t| serde_json::from_str::<GpuConfig>(&t).map_err(|e| e.to_string()))
                                {
                                    Ok(c) => self.gpu_cfg_value = serde_json::to_value(c).unwrap(),
                                    Err(e) => self.log(Level::Error, e),
                                }
                            }
                        }
                        if widgets::icon_button(ui, Icon::Save, "Save GPU configuration (JSON)").clicked() {
                            if let Some(p) = rfd::FileDialog::new().set_file_name("gpu_config.json").save_file() {
                                let s = serde_json::to_string_pretty(&self.gpu_cfg_value).unwrap();
                                if let Err(e) = std::fs::write(&p, s) {
                                    self.log(Level::Error, e.to_string());
                                }
                            }
                        }
                    });
                });
            }
        }
    }

    /// CPU parameters changed from the preset (the `sim.` run controls aside).
    fn cfg_changed(&self) -> usize {
        let mut flat_now = serde_json::Map::new();
        let mut flat_def = serde_json::Map::new();
        flatten(&self.cfg_value, "", &mut flat_now);
        flatten(&self.cfg_editor.defaults, "", &mut flat_def);
        flat_now.iter().filter(|(k, v)| !k.starts_with("sim.") && flat_def.get(*k) != Some(v)).count()
    }

    fn side_hide_button(&mut self, ui: &mut egui::Ui) {
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if widgets::icon_button(ui, Icon::ArrowLeft, "Hide the configuration panel (more room for the views)")
                .clicked()
            {
                self.side_user = Some(false);
            }
        });
    }

    /// The hidden configuration panel: a narrow rail that opens it.
    fn side_rail(&mut self, ui: &mut egui::Ui) {
        let r = ui.max_rect();
        let resp = ui.interact(r, ui.scope_id().with("side_rail"), Sense::click());
        let p = ui.painter();
        if resp.hovered() {
            p.rect_filled(r, CornerRadius::ZERO, theme::HOVER);
        }
        let (icon, title) = match self.mode {
            Mode::Cpu => (Icon::Sliders, "MACHINE CONFIGURATION"),
            Mode::Gpu => (Icon::Gpu, "GPU CONFIGURATION"),
        };
        let c = if resp.hovered() { theme::TEXT } else { theme::TEXT_2 };
        widgets::paint_icon(p, Rect::from_center_size(pos2(r.center().x, r.top() + 22.0), vec2(16.0, 16.0)), icon, c);
        widgets::paint_icon(
            p,
            Rect::from_center_size(pos2(r.center().x, r.top() + 50.0), vec2(12.0, 12.0)),
            Icon::ArrowRight,
            theme::TEXT_3,
        );
        // The title, reading upwards.
        let g = p.layout_no_wrap(title.into(), FontId::new(10.5, theme::semibold()), theme::TEXT_3);
        let tw = g.size().x;
        let at = pos2(r.center().x - g.size().y / 2.0, r.top() + 72.0 + tw);
        p.add(egui::epaint::TextShape::new(at, g, theme::TEXT_3).with_angle(-std::f32::consts::FRAC_PI_2));
        let diff = if self.mode == Mode::Cpu { self.cfg_changed() } else { 0 };
        if diff > 0 {
            let at = pos2(r.center().x, r.top() + 72.0 + tw + 18.0);
            p.circle_filled(at, 9.0, theme::mix(theme::BG, theme::WARN, 0.25));
            p.text(at, Align2::CENTER_CENTER, diff.to_string(), FontId::new(10.5, theme::semibold()), theme::WARN);
        }
        if resp.has_focus() {
            p.rect_stroke(r.shrink(3.0), CornerRadius::same(6), Stroke::new(2.0, theme::ACCENT), StrokeKind::Inside);
        }
        let tip = if diff > 0 {
            format!("Show the configuration panel ({diff} parameters changed)")
        } else {
            "Show the configuration panel".to_string()
        };
        if resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(tip).clicked() {
            self.side_user = Some(true);
        }
    }

    fn save_config(&mut self) {
        let Some(p) = rfd::FileDialog::new()
            .add_filter("JSON", &["json"])
            .add_filter("TOML", &["toml"])
            .set_file_name("simpipe_config.json")
            .save_file()
        else {
            return;
        };
        let res = match self.cpu_cfg() {
            Ok(c) => {
                let text = if p.extension().map(|e| e == "toml").unwrap_or(false) { c.to_toml() } else { c.to_json() };
                std::fs::write(&p, text).map_err(|e| e.to_string())
            }
            Err(e) => Err(e),
        };
        match res {
            Ok(_) => {
                self.note_recent(&p, crate::session::RecentKind::Config);
                self.log(Level::Info, format!("configuration saved to {}", p.display()))
            }
            Err(e) => self.log(Level::Error, e),
        }
    }

    fn load_config(&mut self) {
        let Some(p) = rfd::FileDialog::new().add_filter("Config", &["json", "toml"]).pick_file() else { return };
        self.load_config_path(&p);
    }

    // ---------------------------------------------------------- status bar
    fn state(&self) -> (Color32, &'static str) {
        match self.mode {
            Mode::Gpu => {
                if self.gpu_busy && self.gpu_running {
                    (theme::SUCCESS, "GPU running")
                } else if self.gpu_busy {
                    (theme::WARN, "GPU paused")
                } else if self.gpu_result.is_some() {
                    (theme::SUCCESS, "GPU finished")
                } else {
                    (theme::TEXT_3, "GPU idle")
                }
            }
            Mode::Cpu => {
                if self.last_error.is_some() {
                    (theme::ERROR, "Error")
                } else if self.running {
                    (theme::SUCCESS, "Running")
                } else if self.snap.as_ref().map(|s| s.done).unwrap_or(false) {
                    (theme::ACCENT, "Finished")
                } else if self.source.is_some() {
                    (theme::WARN, "Paused")
                } else {
                    (theme::TEXT_3, "No program")
                }
            }
        }
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_centered(|ui| {
            let (c, state) = self.state();
            widgets::icon(ui, Icon::Dot, 10.0, c);
            ui.label(RichText::new(state).family(theme::semibold()).size(12.5).color(c));
            sep(ui);
            match self.mode {
                Mode::Cpu => {
                    ui.label(theme::dim(if self.program_name.is_empty() {
                        "no program loaded"
                    } else {
                        &self.program_name
                    }));
                    if let Some(s) = &self.snap {
                        sep(ui);
                        ui.label(theme::hint(format!("{} on {}", s.stats.isa, s.stats.config_name)));
                        if s.done {
                            sep(ui);
                            ui.label(theme::hint(&s.stats.stop_reason));
                        }
                    }
                    if let Some(e) = &self.last_error {
                        sep(ui);
                        ui.label(RichText::new(e).size(12.5).color(theme::ERROR)).on_hover_text(e);
                    }
                }
                Mode::Gpu => {
                    ui.label(theme::dim(&self.kernel_name));
                    sep(ui);
                    ui.label(theme::hint(&self.gpu_preset));
                }
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(theme::hint(format!("simpipe {}", simpipe_core::VERSION)));
                if let (Mode::Cpu, Some(s)) = (self.mode, &self.snap) {
                    sep(ui);
                    ui.label(theme::hint(format!("{:.0} KIPS host speed", s.stats.kips)));
                }
            });
        });
    }

    /// Always-visible live metrics for the current run (CPU) or launch (GPU).
    fn metrics_strip(&mut self, ui: &mut egui::Ui) {
        // Chips that do not fit are left out, with the ones after them.
        fn chip(ui: &mut egui::Ui, full: &mut bool, label: &str, value: Option<String>, color: Color32, tip: &str) {
            let v = value.unwrap_or_else(|| "-".to_string());
            let cap = theme::caption(label);
            let val = RichText::new(&v).monospace().size(13.0).color(color);
            let w = |t: egui::WidgetText| {
                t.into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Body).size().x
            };
            let need = w(cap.clone().into()) + w(val.clone().into()) + ui.spacing().item_spacing.x * 2.0;
            *full |= ui.available_width() < need;
            if *full {
                return;
            }
            ui.label(cap).on_hover_text(tip);
            ui.label(val).on_hover_text(tip);
            ui.add_space(14.0);
        }
        let mut full = false;
        let pct = |x: f64| format!("{:.1}%", x * 100.0);
        ui.horizontal_centered(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            match self.mode {
                Mode::Cpu => {
                    let st = self.snap.as_ref().map(|s| &s.stats);
                    // All cores combined (the only core of a single-core run).
                    let core = self.snap.as_ref().map(|s| &s.all_cores);
                    let ipc = st.map(|s| s.ipc);
                    chip(
                        ui,
                        &mut full,
                        "IPC",
                        ipc.map(|v| format!("{v:.3}")),
                        theme::ACCENT,
                        "Committed instructions per cycle",
                    );
                    chip(
                        ui,
                        &mut full,
                        "CPI",
                        core.map(|c| format!("{:.3}", c.cpi)),
                        theme::TEXT,
                        "Cycles per instruction",
                    );
                    chip(
                        ui,
                        &mut full,
                        "Cycles",
                        st.map(|s| widgets::fmt_count(s.cycles)),
                        theme::TEXT,
                        "Simulated cycles",
                    );
                    chip(
                        ui,
                        &mut full,
                        "Insts",
                        st.map(|s| widgets::fmt_count(s.insts)),
                        theme::TEXT,
                        "Committed instructions",
                    );
                    let mpki = core.map(|c| c.branch_mpki);
                    let mpki_c = if mpki.unwrap_or(0.0) > 5.0 { theme::WARN } else { theme::TEXT };
                    chip(
                        ui,
                        &mut full,
                        "Branch MPKI",
                        mpki.map(|v| format!("{v:.2}")),
                        mpki_c,
                        "Branch mispredictions per 1000 instructions",
                    );
                    chip(
                        ui,
                        &mut full,
                        "Pred. acc.",
                        core.map(|c| pct(c.bpred.accuracy())),
                        theme::TEXT,
                        "Branch prediction accuracy",
                    );
                    let l1 = st.and_then(|s| s.level_miss_rate("l1d"));
                    let l1_c = if l1.unwrap_or(0.0) > 0.10 { theme::WARN } else { theme::TEXT };
                    chip(ui, &mut full, "L1D miss", l1.map(pct), l1_c, "L1 data cache miss rate");
                    chip(
                        ui,
                        &mut full,
                        "L2 miss",
                        st.and_then(|s| s.level_miss_rate("l2")).map(pct),
                        theme::TEXT,
                        "L2 cache miss rate (of L2 accesses)",
                    );
                    chip(
                        ui,
                        &mut full,
                        "Load lat.",
                        core.map(|c| format!("{:.1} cyc", c.avg_load_latency)),
                        theme::TEXT,
                        "Average load latency",
                    );
                    if core.map(|c| c.avg_rob_occupancy > 0.0).unwrap_or(false) {
                        chip(
                            ui,
                            &mut full,
                            "ROB occ.",
                            core.map(|c| format!("{:.0}", c.avg_rob_occupancy)),
                            theme::TEXT,
                            "Average reorder-buffer occupancy",
                        );
                    }
                    if let Some(c) = core {
                        let slots = c.topdown.slots.max(1) as f64;
                        chip(
                            ui,
                            &mut full,
                            "Retiring",
                            Some(pct(c.topdown.retiring as f64 / slots)),
                            theme::SUCCESS,
                            "Top-down: share of issue slots doing useful work",
                        );
                    }
                }
                Mode::Gpu => {
                    let st = self.gpu_result.as_ref().map(|r| &r.stats);
                    // Under MIMD every issue slot holds one thread: there are
                    // no SG instructions and no SIMD lanes to be idle.
                    let mimd = st.is_some_and(|s| s.exec_model == "mimd");
                    chip(
                        ui,
                        &mut full,
                        "IPC",
                        st.map(|s| format!("{:.2}", s.ipc)),
                        theme::ACCENT,
                        if mimd {
                            "Thread instructions issued per cycle (all CUs)"
                        } else {
                            "SG instructions per cycle (all CUs)"
                        },
                    );
                    chip(
                        ui,
                        &mut full,
                        "Cycles",
                        st.map(|s| widgets::fmt_count(s.cycles)),
                        theme::TEXT,
                        "Kernel cycles",
                    );
                    chip(
                        ui,
                        &mut full,
                        if mimd { "Issued" } else { "SG insts" },
                        st.map(|s| widgets::fmt_count(s.warp_insts)),
                        theme::TEXT,
                        if mimd {
                            "Instructions issued by the MIMD cores"
                        } else {
                            "Sub-Group (SG) instructions issued"
                        },
                    );
                    chip(
                        ui,
                        &mut full,
                        "Occupancy",
                        st.map(|s| pct(s.achieved_occupancy)),
                        theme::TEXT,
                        "Achieved occupancy (average active SGs / maximum)",
                    );
                    if mimd {
                        chip(
                            ui,
                            &mut full,
                            "Core util.",
                            st.map(|s| pct(s.issue_utilization)),
                            theme::TEXT,
                            "Issue slots of the MIMD cores that issued an instruction",
                        );
                    } else {
                        chip(
                            ui,
                            &mut full,
                            "SIMD eff.",
                            st.map(|s| pct(s.simd_efficiency)),
                            theme::TEXT,
                            "Average active lanes per SG instruction",
                        );
                    }
                    chip(
                        ui,
                        &mut full,
                        "Coalescing",
                        st.map(|s| pct(s.coalescing_efficiency)),
                        theme::TEXT,
                        "Requested bytes / transferred bytes",
                    );
                    chip(
                        ui,
                        &mut full,
                        "L1 hit",
                        st.map(|s| pct(s.l1_hit_rate)),
                        theme::TEXT,
                        "L1 data cache hit rate",
                    );
                    chip(ui, &mut full, "L2 hit", st.map(|s| pct(s.l2_hit_rate)), theme::TEXT, "L2 cache hit rate");
                }
            }
        });
    }

    fn toasts(&mut self, ctx: &egui::Context) {
        self.toasts.retain(|t| t.born.elapsed().as_secs_f32() < 6.0);
        // Exported images show the app, not its notifications.
        if self.toasts.is_empty() || self.export.busy() {
            return;
        }
        let mut dismiss = None;
        egui::Area::new(egui::Id::unique("simpipe_toasts"))
            .anchor(Align2::RIGHT_BOTTOM, vec2(-16.0, -40.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                for (i, t) in self.toasts.iter().enumerate().rev().take(4) {
                    let (c, ic) = match t.level {
                        Level::Info => (theme::ACCENT, Icon::Info),
                        Level::Warn => (theme::WARN, Icon::Warn),
                        Level::Error => (theme::ERROR, Icon::Warn),
                    };
                    egui::Frame::new()
                        .fill(theme::RAISED)
                        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
                        .corner_radius(10)
                        .shadow(egui::Shadow {
                            offset: [0, 6],
                            blur: 18,
                            spread: 0,
                            color: Color32::from_black_alpha(120),
                        })
                        .inner_margin(Margin::symmetric(12, 10))
                        .show(ui, |ui| {
                            ui.set_max_width(420.0);
                            ui.horizontal(|ui| {
                                widgets::icon(ui, ic, 16.0, c);
                                ui.label(RichText::new(&t.text).color(theme::TEXT));
                                if widgets::icon_button(ui, Icon::Close, "Dismiss").clicked() {
                                    dismiss = Some(i);
                                }
                            });
                        });
                    ui.add_space(8.0);
                }
            });
        if let Some(i) = dismiss {
            self.toasts.remove(i);
        }
        ctx.request_repaint_after(std::time::Duration::from_millis(250));
    }

    fn tabs_row(&mut self, ui: &mut egui::Ui) {
        let tabs: Vec<Tab> = match self.mode {
            Mode::Cpu => Tab::CPU.to_vec(),
            Mode::Gpu => Tab::GPU.to_vec(),
        };
        let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width(), 38.0), Sense::hover());
        let font = FontId::new(13.5, theme::semibold());
        let widths: Vec<f32> = tabs
            .iter()
            .map(|t| ui.painter().layout_no_wrap(t.label().to_string(), font.clone(), theme::TEXT).size().x)
            .collect();
        // Narrow windows (or a large interface scale): tighter tabs, and the
        // tabs that still do not fit go into a menu at the end of the row.
        let (shown, pad) = tab_fit(&widths, tabs.iter().position(|t| *t == self.tab), bar.width(), TAB_MORE_W);
        let mut x = bar.left();
        let mut sel_rect = None;
        for &i in &shown {
            let t = tabs[i];
            let w = widths[i] + pad;
            let r = Rect::from_min_size(pos2(x, bar.top()), vec2(w, bar.height()));
            let resp = ui.interact(r, ui.scope_id().with(("tab", t.label())), Sense::click());
            let sel = self.tab == t;
            let c = if sel || resp.hovered() { theme::TEXT } else { theme::TEXT_3 };
            ui.painter().text(r.center() - vec2(0.0, 2.0), Align2::CENTER_CENTER, t.label(), font.clone(), c);
            if sel {
                sel_rect = Some(r);
            }
            // Keyboard focus (Tab): a ring; Enter or Space selects.
            if resp.has_focus() {
                ui.painter().rect_stroke(
                    r.shrink2(vec2(2.0, 5.0)),
                    CornerRadius::same(6),
                    Stroke::new(2.0, theme::ACCENT),
                    StrokeKind::Inside,
                );
            }
            self.marks.insert(format!("tab:{}", t.label()), r);
            if resp.clicked() {
                self.tab = t;
            }
            resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            x += w;
        }
        let hidden: Vec<Tab> = (0..tabs.len()).filter(|i| !shown.contains(i)).map(|i| tabs[i]).collect();
        if !hidden.is_empty() {
            // The overflow menu: a chevron with the number of tabs it holds.
            let r = Rect::from_min_size(pos2(bar.right() - TAB_MORE_W, bar.top()), vec2(TAB_MORE_W, bar.height()));
            let resp = ui.interact(r, ui.scope_id().with("tab_more"), Sense::click());
            let pill = Rect::from_center_size(r.center() - vec2(0.0, 2.0), vec2(TAB_MORE_W - 8.0, 24.0));
            let p = ui.painter();
            if resp.hovered() || resp.has_focus() {
                p.rect_filled(pill, CornerRadius::same(6), theme::HOVER);
            }
            p.text(
                pill.left_center() + vec2(9.0, 0.0),
                Align2::LEFT_CENTER,
                format!("+{}", hidden.len()),
                FontId::new(12.5, theme::semibold()),
                if resp.hovered() { theme::TEXT } else { theme::TEXT_2 },
            );
            widgets::paint_icon(
                p,
                Rect::from_center_size(pos2(pill.right() - 12.0, pill.center().y), vec2(11.0, 11.0)),
                Icon::Chevron,
                theme::TEXT_2,
            );
            if resp.has_focus() {
                p.rect_stroke(pill, CornerRadius::same(6), Stroke::new(2.0, theme::ACCENT), StrokeKind::Inside);
            }
            self.marks.insert("tab:more".into(), r);
            let names: Vec<&str> = hidden.iter().map(|t| t.label()).collect();
            let resp = resp
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .on_hover_text(format!("More tabs: {}", names.join(", ")));
            egui::Popup::menu(&resp).width(180.0).show(|ui| {
                for t in &hidden {
                    if ui.add(egui::Button::selectable(self.tab == *t, t.label())).clicked() {
                        self.tab = *t;
                        ui.close();
                    }
                }
            });
        }
        ui.painter().line_segment([bar.left_bottom(), bar.right_bottom()], Stroke::new(1.0, theme::BORDER));
        if let Some(r) = sel_rect {
            // Animated underline.
            let id = ui.scope_id().with("tab_underline");
            let ax = ui.ctx().animate_value_with_time(id.with("x"), r.left(), 0.18);
            let aw = ui.ctx().animate_value_with_time(id.with("w"), r.width(), 0.18);
            let u = Rect::from_min_size(pos2(ax + 8.0, bar.bottom() - 2.5), vec2(aw - 16.0, 2.5));
            ui.painter().rect_filled(u, CornerRadius::same(1), theme::ACCENT);
        }
        ui.add_space(8.0);
    }

    /// Run-state banner (CPU mode).
    fn banner(&mut self, ui: &mut egui::Ui) {
        if self.mode != Mode::Cpu || self.source.is_none() || self.tab == Tab::Home {
            return;
        }
        let Some(s) = &self.snap else { return };
        let st = &s.stats;
        let cycle_now = s.cycle;
        let (c, fill, title, detail) = if let Some(e) = &self.last_error {
            (
                theme::ERROR,
                theme::mix(theme::BG, theme::ERROR, 0.12),
                "Error".to_string(),
                vec![BannerField::text(e.clone())],
            )
        } else if self.running {
            (
                theme::SUCCESS,
                theme::mix(theme::BG, theme::SUCCESS, 0.08),
                "Running".to_string(),
                vec![
                    BannerField::num("", format!("{:.1}", self.elapsed_run()), " s"),
                    BannerField::num("", widgets::fmt_sep(s.cycle), " cycles"),
                    BannerField::num("", widgets::fmt_sep(st.insts), " instructions"),
                    BannerField::num("IPC ", format!("{:.3}", st.ipc), ""),
                ],
            )
        } else if s.done {
            let mut fields = Vec::new();
            if let Some(e) = st.exit_code {
                fields.push(BannerField::num("exit ", e.to_string(), ""));
            }
            fields.extend([
                BannerField::num("", widgets::fmt_sep(st.cycles), " cycles"),
                BannerField::num("", widgets::fmt_sep(st.insts), " instructions"),
                BannerField::num("IPC ", format!("{:.3}", st.ipc), ""),
                BannerField::text(st.stop_reason.clone()),
            ]);
            (theme::ACCENT, theme::mix(theme::BG, theme::ACCENT, 0.10), "Finished".to_string(), fields)
        } else {
            (
                theme::WARN,
                theme::mix(theme::BG, theme::WARN, 0.07),
                if s.cycle == 0 { "Ready".to_string() } else { "Paused".to_string() },
                if s.cycle == 0 {
                    vec![BannerField::text(
                        "Press Run (Space) to start the simulation, or Step (S) to advance one cycle.".into(),
                    )]
                } else {
                    vec![
                        BannerField::num("cycle ", widgets::fmt_sep(s.cycle), ""),
                        BannerField::num("", widgets::fmt_sep(st.insts), " instructions"),
                        BannerField::num("IPC ", format!("{:.3}", st.ipc), ""),
                    ]
                },
            )
        };
        let running = self.running;
        let done = s.done;
        let has_err = self.last_error.is_some();
        let mut action = 0;
        let mut marks: Vec<(&str, Rect)> = Vec::new();
        let frame = egui::Frame::new()
            .fill(fill)
            .stroke(Stroke::new(1.0, theme::mix(theme::BG, c, 0.35)))
            .corner_radius(8)
            .inner_margin(Margin::symmetric(12, 7))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    // The buttons first, at the right, so they keep their room; the title
                    // and the fields take what is left, and fields that do not fit are left out.
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let narrow = ui.available_width() < 640.0;
                        if done && !has_err {
                            if !narrow {
                                let r = widgets::button(ui, None, "Open pipeline", Kind::Ghost);
                                marks.push(("banner:open_pipeline", r.rect));
                                if r.clicked() {
                                    action = 2;
                                }
                            }
                            let r = widgets::button(ui, Some(Icon::Reset), "Run again", Kind::Run);
                            marks.push(("banner:run_again", r.rect));
                            if r.clicked() {
                                action = 1;
                            }
                        }
                        if has_err && widgets::button(ui, Some(Icon::Reset), "Reset", Kind::Secondary).clicked() {
                            action = 3;
                        }
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            let clip = ui.max_rect().intersect(ui.clip_rect());
                            ui.set_clip_rect(clip);
                            if running {
                                ui.add(egui::Spinner::new().size(14.0).color(c));
                            } else {
                                widgets::icon(
                                    ui,
                                    if has_err {
                                        Icon::Warn
                                    } else if done {
                                        Icon::Check
                                    } else {
                                        Icon::Info
                                    },
                                    15.0,
                                    c,
                                );
                            }
                            ui.label(RichText::new(&title).family(theme::semibold()).color(c));
                            banner_fields(ui, &title, cycle_now, &detail);
                            marks.push(("banner:text", ui.min_rect()));
                        });
                    });
                });
            });
        for (k, r) in marks {
            self.marks.insert(k.into(), r);
        }
        // Progress sweep while running, along the banner's bottom edge.
        if running {
            let r = frame.response.rect.shrink2(vec2(8.0, 0.0));
            let t = ui.input(|i| i.time) as f32;
            let w = r.width() * 0.25;
            let x = r.left() + ((t * 0.6).fract()) * (r.width() + w) - w;
            let bar =
                Rect::from_min_max(pos2(x.max(r.left()), r.bottom() - 2.0), pos2((x + w).min(r.right()), r.bottom()));
            ui.painter().rect_filled(bar, CornerRadius::same(1), theme::SUCCESS);
            ui.ctx().request_repaint();
        }
        match action {
            1 => self.toggle_run(),
            2 => self.tab = Tab::Pipeline,
            3 => self.reset(),
            _ => {}
        }
        ui.add_space(8.0);
    }

    // ---------------------------------------------------------------- home
    pub(crate) fn home(&mut self, ui: &mut egui::Ui) {
        let mut chosen: Option<Entry> = None;
        let mut open = false;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.add_space(12.0);
            ui.label(RichText::new("Simulate a processor in seconds").family(theme::semibold()).size(26.0).color(theme::TEXT));
            ui.label(
                RichText::new(
                    "Pick a program below. It loads, starts running at a watchable speed, and every view fills in live: \
                     the pipeline diagram, top-down analysis, caches and branch prediction.",
                )
                .size(14.5)
                .color(theme::TEXT_2),
            );
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if widgets::button_sized(ui, Some(Icon::Open), "Open program...", Kind::Primary, 34.0).clicked() {
                    open = true;
                }
                ui.label(theme::hint("ELF (RISC-V or x86-64), RISC-V assembly, gem5 trace or SIMT kernel. You can also drop a file here."));
            });
            ui.add_space(16.0);
            for g in [Group::Demo, Group::Benchmark, Group::Assembly, Group::Gpu, Group::Trace] {
                let items: Vec<Entry> = self
                    .catalog
                    .iter()
                    .filter(|e| e.group == g && !(g == Group::Benchmark && e.isa != "RISC-V" && e.title != "CoreMark" && e.title != "Dhrystone 2.1"))
                    .cloned()
                    .collect();
                if items.is_empty() {
                    continue;
                }
                ui.label(theme::caption(g.title()));
                if g == Group::Benchmark {
                    ui.label(theme::hint("CoreMark, Dhrystone and Embench-IoT, prebuilt as static Linux binaries (sources in examples/third_party)."));
                }
                ui.add_space(6.0);
                let gap = 12.0;
                let w = ui.available_width();
                let cols = (((w + gap) / (300.0 + gap)).floor() as usize).max(1);
                let cw = (w - gap * (cols as f32 - 1.0)) / cols as f32;
                for row in items.chunks(cols) {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = gap;
                        for e in row {
                            let r = example_card(ui, e, cw);
                            self.marks.insert(format!("card:{}:{}", e.title, e.isa), r.rect);
                            if r.clicked() {
                                chosen = Some(e.clone());
                            }
                        }
                    });
                    ui.add_space(gap - 6.0);
                }
                ui.add_space(14.0);
            }
            // Credits and citation.
            ui.add_space(10.0);
            ui.separator();
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(theme::hint("simpipe is created, developed and maintained by"));
                ui.label(RichText::new("David Leon").size(12.5).color(theme::TEXT));
                ui.label(theme::hint(". The original simpipe was co-developed with"));
                ui.hyperlink_to(RichText::new("Yossi Eni").size(12.5), YOSSI_URL);
                ui.label(theme::hint(". Using simpipe in a paper or a course?"));
                if ui.link(RichText::new("Cite simpipe").size(12.5)).clicked() {
                    self.about_open = true;
                }
            });
            ui.add_space(14.0);
        });
        if let Some(e) = chosen {
            let to_pipeline = e.group == Group::Demo;
            self.launch_entry(&e, true);
            if !e.is_gpu() {
                self.tab = if to_pipeline { Tab::Pipeline } else { Tab::Dashboard };
            }
        }
        if open {
            self.wizard.open_fresh();
        }
    }

    /// About window: author, credits and how to cite.
    fn about_window(&mut self, ctx: &egui::Context) {
        if !self.about_open {
            return;
        }
        let mut open = self.about_open;
        egui::Window::new(RichText::new("About simpipe").family(theme::semibold()).size(15.0).color(theme::TEXT))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(560.0)
            .anchor(Align2::CENTER_CENTER, vec2(0.0, 0.0))
            .frame(theme::dialog_frame())
            .show(ctx, |ui| {
                ui.label(RichText::new(format!("simpipe {}", simpipe_core::VERSION)).size(14.0).color(theme::TEXT));
                ui.label(theme::dim("Fast, flexible and accurate CPU/GPU micro-architecture simulator."));
                ui.add_space(10.0);
                ui.label(theme::caption("Author, main developer and maintainer"));
                ui.horizontal(|ui| {
                    ui.label(RichText::new("David Leon").size(13.5).color(theme::TEXT));
                    ui.hyperlink_to("github.com/leondavi", "https://github.com/leondavi");
                });
                ui.add_space(8.0);
                ui.label(theme::caption("Credits"));
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.hyperlink_to(RichText::new("Yossi Eni").size(13.5), YOSSI_URL);
                    ui.label(theme::dim(": co-author; co-developed the original simpipe (v1) pipeline model"));
                });
                ui.label(theme::hint(
                    "Bundled benchmarks: CoreMark (EEMBC), Dhrystone 2.1 (riscv-tests), Embench-IoT. \
                     Fonts: Inter and JetBrains Mono (SIL Open Font License).",
                ));
                ui.add_space(8.0);
                ui.label(theme::caption("Cite simpipe"));
                ui.label(theme::dim(CITE_APA));
                ui.add_space(4.0);
                egui::Frame::new()
                    .fill(theme::BG)
                    .stroke(Stroke::new(1.0, theme::BORDER))
                    .corner_radius(6)
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.label(RichText::new(CITE_BIBTEX).monospace().size(12.0).color(theme::TEXT));
                    });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if widgets::button(ui, Some(Icon::Check), "Copy BibTeX", Kind::Primary).clicked() {
                        ui.ctx().copy_text(CITE_BIBTEX.to_string());
                        self.toast(Level::Info, "BibTeX copied to the clipboard");
                    }
                    ui.label(theme::hint("License: GPL-3.0-or-later"));
                });
            });
        self.about_open = open;
    }

    /// Carry out what the import wizard asked for.
    pub(crate) fn wizard_action(&mut self, act: WizardAction) {
        match act {
            WizardAction::None => {}
            WizardAction::Browse => {
                let mut d = rfd::FileDialog::new()
                    .set_title("Choose a program to import")
                    .add_filter("All supported", &["s", "S", "asm", "o", "elf", "csv", "simt", "rv64", "x86", "bin"])
                    .add_filter("Executables and objects (ELF)", &["*"])
                    .add_filter("RISC-V assembly", &["s", "S", "asm"])
                    .add_filter("gem5 CSV trace", &["csv"])
                    .add_filter("SIMT GPU kernel", &["simt"]);
                if let Some(dir) = &self.wizard.last_dir {
                    d = d.set_directory(dir);
                }
                if let Some(p) = d.pick_file() {
                    self.wizard.set_file(&p);
                    self.wizard.go(1, true);
                }
            }
            WizardAction::BrowseDir => {
                let mut d = rfd::FileDialog::new().set_title("Choose a directory of gem5 traces");
                if let Some(dir) = &self.wizard.last_dir {
                    d = d.set_directory(dir);
                }
                if let Some(p) = d.pick_folder() {
                    self.wizard.set_file(&p);
                    self.wizard.go(1, true);
                }
            }
            WizardAction::OpenExamples => {
                self.wizard.close();
                self.mode = Mode::Cpu;
                self.tab = Tab::Home;
            }
            WizardAction::OpenDirect => {
                self.wizard.close();
                self.open_dialog();
            }
            WizardAction::Run => self.wizard_apply(true),
            WizardAction::LoadOnly => self.wizard_apply(false),
        }
    }

    /// Load what the wizard configured, and optionally start it.
    fn wizard_apply(&mut self, run: bool) {
        let (Some(src), Some(ins)) = (self.wizard.source.clone(), self.wizard.inspection.clone()) else { return };
        let name = src.name();
        if ins.kind == ImportKind::Simt {
            let ImportSource::File(path) = &src else { return };
            match std::fs::read_to_string(path) {
                Ok(t) => {
                    self.kernel_src = t;
                    self.kernel_name = name.clone();
                    let gp = self.wizard.gpu_preset.clone();
                    if gp != self.gpu_preset {
                        self.set_gpu_preset(&gp);
                    }
                    self.assemble();
                    self.mode = Mode::Gpu;
                    self.tab = Tab::Launch;
                    if run && self.kernel.is_ok() {
                        self.launch_gpu();
                        self.tab = Tab::GpuDashboard;
                    }
                    self.wizard.close();
                    self.toast(Level::Info, format!("Imported {name}"));
                }
                Err(e) => self.toast(Level::Error, format!("{name}: {e}")),
            }
            return;
        }
        // Machine preset (a different preset replaces customizations).
        let w = &self.wizard;
        let (preset, watch, sampling) = (w.preset.clone(), w.watchable, w.sampling);
        if preset != self.preset {
            if let Some(c) = config::preset(&preset) {
                self.preset = preset;
                self.cfg_editor.defaults = serde_json::to_value(&c).unwrap_or_default();
                self.cfg_value = serde_json::to_value(ui_cpu_defaults(c)).unwrap_or_default();
            }
        }
        if let Some(sim) = self.cfg_value.get_mut("sim").and_then(|v| v.as_object_mut()) {
            sim.insert("max_insts".into(), w.max_insts.into());
            sim.insert("warmup_insts".into(), w.warmup.into());
            sim.insert("roi_only".into(), w.roi_only.into());
            sim.insert("pipeview_capacity".into(), w.pipeview.into());
            if let Some(smp) = sim.get_mut("sampling").and_then(|v| v.as_object_mut()) {
                smp.insert("unit_insts".into(), w.unit.into());
                smp.insert("interval_insts".into(), w.interval.into());
            }
        }
        let mut args = vec![name.clone()];
        args.extend(w.argv());
        let small = w.dry_insts().map(|n| n <= 2_000_000).unwrap_or(ins.kind == ImportKind::Asm);
        let source = match &src {
            ImportSource::Pasted(t) => Source::Program { prog: Program::RiscvAsm(t.clone()), name: name.clone(), args },
            ImportSource::File(p) if ins.kind == ImportKind::Trace => {
                Source::Trace { path: p.to_string_lossy().into_owned() }
            }
            ImportSource::File(p) => match Program::from_file(&p.to_string_lossy()) {
                Ok(prog) => Source::Program { prog, name: name.clone(), args },
                Err(e) => return self.toast(Level::Error, format!("{name}: {e}")),
            },
        };
        if let ImportSource::File(p) = &src {
            self.note_recent(p, crate::session::RecentKind::Program);
        }
        self.cfg_dirty = false;
        self.load_source(source);
        if self.source.is_none() {
            return;
        }
        self.wizard.close();
        self.set_speed(if watch { crate::wizard::WATCH_SPEED } else { 0 });
        if run && sampling {
            self.send(Cmd::RunSampled);
            self.tab = Tab::Dashboard;
            self.toast(Level::Info, format!("Sampling {name}: the estimate appears when the run completes"));
        } else if run {
            self.send(Cmd::Run);
            self.running = true;
            self.last_error = None;
            self.run_started = Some(Instant::now());
            self.tab = if small && watch { Tab::Pipeline } else { Tab::Dashboard };
            self.toast(Level::Info, format!("Running {name}"));
        } else {
            self.tab = Tab::Pipeline;
            self.toast(Level::Info, format!("Loaded {name}: press Run, or Step to go cycle by cycle"));
        }
    }

    fn handle_drops(&mut self, ctx: &egui::Context) {
        let files: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).collect());
        if let Some(p) = files.first() {
            // Every drop goes through the import wizard, at the Inspect step.
            self.wizard.open_with(p);
        }
    }
}

const YOSSI_URL: &str = "https://www.linkedin.com/in/yossi-eni-b2aa96133/";

const CITE_APA: &str = "Leon, D., & Eni, Y. (2026). simpipe: A Fast, Flexible and Accurate CPU/GPU Micro-architecture \
                        Simulator (Version 0.1.5) [Computer software]. https://github.com/leondavi/simpipe";

const CITE_BIBTEX: &str = "@software{leon_simpipe_2026,
  author  = {Leon, David and Eni, Yossi},
  title   = {simpipe: A Fast, Flexible and Accurate {CPU/GPU}
             Micro-architecture Simulator},
  year    = {2026},
  version = {0.1.5},
  url     = {https://github.com/leondavi/simpipe},
  license = {GPL-3.0-or-later}
}";

fn gpu_preset_desc(n: &str) -> String {
    match gpu::preset(n) {
        Some(c) => format!(
            "{} CU{}, SG size {}, {} SGs/CU, {} scheduling",
            c.num_sms,
            if c.num_sms == 1 { "" } else { "s" },
            c.warp_size,
            c.max_warps_per_sm,
            serde_json::to_value(c.scheduler).ok().and_then(|v| v.as_str().map(String::from)).unwrap_or_default()
        ),
        None => String::new(),
    }
}

/// Short label of a GPU step size: 1, 10, 100, 1K, 10K, 100K.
pub(crate) fn chunk_label(n: u64) -> String {
    if n >= 1_000 && n.is_multiple_of(1_000) {
        format!("{}K", n / 1_000)
    } else {
        n.to_string()
    }
}

fn sep(ui: &mut egui::Ui) {
    let (r, _) = ui.allocate_exact_size(vec2(9.0, 14.0), Sense::hover());
    ui.painter().line_segment([r.center_top(), r.center_bottom()], Stroke::new(1.0, theme::BORDER_STRONG));
}

fn badge(ui: &mut egui::Ui, text: &str, c: Color32) {
    let font = FontId::new(11.0, theme::semibold());
    let g = ui.painter().layout_no_wrap(text.to_string(), font, c);
    let (r, _) = ui.allocate_exact_size(g.size() + vec2(14.0, 6.0), Sense::hover());
    ui.painter().rect(
        r,
        CornerRadius::same(9),
        theme::mix(theme::BG, c, 0.15),
        Stroke::new(1.0, theme::mix(theme::BG, c, 0.5)),
        StrokeKind::Inside,
    );
    ui.painter().galley(r.min + vec2(7.0, 3.0), g, c);
}

/// Width of the tab row's overflow menu button.
const TAB_MORE_W: f32 = 52.0;

/// Which tabs fit in a row `room` wide, and their padding: every tab, with
/// the padding spread evenly (8 to 24 points), when they fit; otherwise as
/// many as fit at the tightest padding beside a `more_w` menu button, in
/// order, with the selected tab always among them (it replaces the last
/// one that fits).
fn tab_fit(widths: &[f32], selected: Option<usize>, room: f32, more_w: f32) -> (Vec<usize>, f32) {
    const PAD_MIN: f32 = 8.0;
    let n = widths.len();
    let text: f32 = widths.iter().sum();
    if text + PAD_MIN * n as f32 <= room {
        return ((0..n).collect(), ((room - text) / n.max(1) as f32).clamp(PAD_MIN, 24.0));
    }
    let room = room - more_w;
    let mut shown: Vec<usize> = Vec::new();
    let mut used = 0.0;
    for (i, w) in widths.iter().enumerate() {
        if used + w + PAD_MIN > room {
            break;
        }
        used += w + PAD_MIN;
        shown.push(i);
    }
    if let Some(s) = selected.filter(|s| !shown.contains(s)) {
        // Make room for the selected tab at the end.
        while !shown.is_empty() && used + widths[s] + PAD_MIN > room {
            let last = shown.pop().unwrap_or(0);
            used -= widths[last] + PAD_MIN;
        }
        shown.push(s);
    }
    (shown, PAD_MIN)
}

/// How tightly the top bar packs: 0 normal, 1 compact, 2 tight (narrow
/// windows, or a large interface scale), so the More menu stays in view.
/// 3 drops the wordmark's name and narrows the pickers; 4 (the narrowest)
/// shows the run buttons as icons and moves the speed into the More menu.
fn top_density(ui: &egui::Ui) -> usize {
    density_for(ui.ctx().content_rect().width())
}

fn density_for(w: f32) -> usize {
    match w {
        w if w >= 1280.0 => 0,
        w if w >= 1160.0 => 1,
        w if w >= 1000.0 => 2,
        w if w >= 880.0 => 3,
        _ => 4,
    }
}

/// A field-like button: caption on top, value below, chevron on the right.
fn picker_button(ui: &mut egui::Ui, value: &str, caption: &str, width: f32) -> egui::Response {
    let (r, resp) = ui.allocate_exact_size(vec2(width, 36.0), Sense::click());
    // The value never runs under the chevron: long ones end in an ellipsis
    // (the tooltip has all of it).
    let font = FontId::new(13.0, theme::semibold());
    let room = width - 10.0 - 28.0;
    let (shown, cut) = elide(ui, value, &font, room);
    let resp = if cut { resp.on_hover_text(value) } else { resp };
    let value = shown.as_str();
    let p = ui.painter();
    let fill = if resp.hovered() { theme::HOVER } else { theme::RAISED };
    p.rect(r, CornerRadius::same(7), fill, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
    p.text(
        r.left_top() + vec2(10.0, 4.0),
        Align2::LEFT_TOP,
        caption,
        FontId::new(9.5, theme::semibold()),
        theme::TEXT_3,
    );
    p.text(
        r.left_bottom() + vec2(10.0, -5.0),
        Align2::LEFT_BOTTOM,
        value,
        FontId::new(13.0, theme::semibold()),
        theme::TEXT,
    );
    widgets::paint_icon(
        p,
        Rect::from_center_size(pos2(r.right() - 14.0, r.center().y), vec2(12.0, 12.0)),
        Icon::Chevron,
        theme::TEXT_2,
    );
    if resp.has_focus() {
        p.rect_stroke(r.expand(2.0), CornerRadius::same(9), Stroke::new(2.0, theme::ACCENT), StrokeKind::Outside);
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// `text` shortened with an ellipsis to fit `room` points in `font`;
/// whether it was shortened.
pub(crate) fn elide(ui: &egui::Ui, text: &str, font: &FontId, room: f32) -> (String, bool) {
    let w = |t: &str| ui.painter().layout_no_wrap(t.to_string(), font.clone(), theme::TEXT).size().x;
    if w(text) <= room {
        return (text.to_string(), false);
    }
    let chars: Vec<char> = text.chars().collect();
    // The longest prefix that fits with the ellipsis (binary search).
    let (mut lo, mut hi) = (0usize, chars.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let t: String = chars[..mid].iter().collect::<String>() + "\u{2026}";
        if w(&t) <= room {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    (chars[..lo].iter().collect::<String>().trim_end().to_string() + "\u{2026}", true)
}

fn isa_color(isa: &str) -> Color32 {
    match isa {
        "RISC-V" => theme::ACCENT,
        "x86-64" => theme::SERIES[1],
        "SIMT" => theme::ACCENT_2,
        _ => theme::TEXT_3,
    }
}

fn tag(ui: &mut egui::Ui, p: &egui::Painter, at: egui::Pos2, text: &str, c: Color32) -> f32 {
    let font = FontId::new(10.5, theme::semibold());
    let g = ui.painter().layout_no_wrap(text.to_string(), font, c);
    let r = Rect::from_min_size(at, g.size() + vec2(12.0, 6.0));
    p.rect(r, CornerRadius::same(5), theme::mix(theme::CARD, c, 0.14), Stroke::NONE, StrokeKind::Inside);
    p.galley(r.min + vec2(6.0, 3.0), g, c);
    r.width()
}

fn example_card(ui: &mut egui::Ui, e: &Entry, w: f32) -> egui::Response {
    let (r, resp) = ui.allocate_exact_size(vec2(w, 118.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter().clone();
    let fill = if hovered { theme::RAISED } else { theme::CARD };
    let stroke = if hovered { Stroke::new(1.0, theme::ACCENT) } else { Stroke::new(1.0, theme::BORDER) };
    p.rect(r, CornerRadius::same(10), fill, stroke, StrokeKind::Inside);
    p.text(
        r.left_top() + vec2(14.0, 14.0),
        Align2::LEFT_TOP,
        &e.title,
        FontId::new(15.0, theme::semibold()),
        theme::TEXT,
    );
    let mut job = egui::text::LayoutJob::single_section(
        e.about.clone(),
        egui::TextFormat::simple(FontId::proportional(12.5), theme::TEXT_2),
    );
    job.wrap.max_width = w - 28.0;
    job.wrap.max_rows = 2;
    let g = ui.fonts_mut(|f| f.layout_job(job));
    p.galley(r.left_top() + vec2(14.0, 38.0), g, theme::TEXT_2);
    let mut x = r.left() + 14.0;
    let y = r.bottom() - 30.0;
    x += tag(ui, &p, pos2(x, y), e.isa, isa_color(e.isa)) + 6.0;
    for t in e.tags.iter().take(2) {
        x += tag(ui, &p, pos2(x, y), t, theme::TEXT_2) + 6.0;
    }
    // Run affordance.
    let br = Rect::from_center_size(pos2(r.right() - 26.0, r.bottom() - 26.0), vec2(30.0, 30.0));
    p.circle_filled(br.center(), 15.0, if hovered { theme::SUCCESS_FILL } else { theme::RAISED });
    widgets::paint_icon(&p, br.shrink(9.0), Icon::Play, if hovered { theme::ON_FILL } else { theme::TEXT_2 });
    resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Load and run")
}

fn catalog_row(ui: &mut egui::Ui, e: &Entry) -> egui::Response {
    let w = ui.available_width();
    let (r, resp) = ui.allocate_exact_size(vec2(w, 40.0), Sense::click());
    let p = ui.painter().clone();
    if resp.hovered() {
        p.rect_filled(r, CornerRadius::same(6), theme::HOVER);
    }
    p.text(
        r.left_top() + vec2(10.0, 5.0),
        Align2::LEFT_TOP,
        &e.title,
        FontId::new(13.0, theme::semibold()),
        theme::TEXT,
    );
    let about: String = e.about.chars().take(70).collect();
    p.text(r.left_bottom() + vec2(10.0, -5.0), Align2::LEFT_BOTTOM, about, FontId::proportional(11.5), theme::TEXT_3);
    let g = ui.painter().layout_no_wrap(e.isa.to_string(), FontId::new(10.5, theme::semibold()), isa_color(e.isa));
    p.galley(pos2(r.right() - g.size().x - 10.0, r.top() + 8.0), g, isa_color(e.isa));
    resp
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.drain_events();
        self.drive_shots(&ctx);
        // Marks from the previous frame drive the scripted demo cursor.
        self.drive_video(&ctx);
        self.marks.clear();
        self.session_frame(&ctx);
        self.compare_poll();
        self.export_frame(&ctx);
        self.handle_drops(&ctx);
        self.shortcuts(&ctx);
        self.update_title(&ctx);
        egui::Panel::top("top")
            .exact_size(56.0)
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .inner_margin(Margin::symmetric(14, 0))
                    .stroke(Stroke::new(1.0, theme::BORDER)),
            )
            .show(ui, |ui| self.top_bar(ui));
        egui::Panel::bottom("status")
            .exact_size(28.0)
            .frame(
                egui::Frame::new()
                    .fill(theme::SURFACE)
                    .inner_margin(Margin::symmetric(14, 0))
                    .stroke(Stroke::new(1.0, theme::BORDER)),
            )
            .show(ui, |ui| self.status_bar(ui));
        egui::Panel::bottom("metrics")
            .exact_size(34.0)
            .frame(
                egui::Frame::new()
                    .fill(theme::BG)
                    .inner_margin(Margin::symmetric(14, 0))
                    .stroke(Stroke::new(1.0, theme::BORDER)),
            )
            .show(ui, |ui| self.metrics_strip(ui));
        // Narrow windows (or a large interface scale) hide the configuration
        // panel behind a rail, unless the user opened it.
        let side_open = self.side_user.unwrap_or(ctx.content_rect().width() >= SIDE_AUTO_W);
        if side_open {
            egui::Panel::left("config")
                .resizable(true)
                .default_size(350.0)
                .size_range(280.0..=620.0)
                .frame(
                    egui::Frame::new()
                        .fill(theme::SURFACE)
                        .inner_margin(Margin::same(14))
                        .stroke(Stroke::new(1.0, theme::BORDER)),
                )
                .show(ui, |ui| self.side_panel(ui));
        } else {
            egui::Panel::left("config_rail")
                .resizable(false)
                .exact_size(40.0)
                .frame(egui::Frame::new().fill(theme::SURFACE).stroke(Stroke::new(1.0, theme::BORDER)))
                .show(ui, |ui| self.side_rail(ui));
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(theme::BG).inner_margin(Margin { left: 18, right: 18, top: 6, bottom: 12 }))
            .show(ui, |ui| {
                self.tabs_row(ui);
                self.banner(ui);
                match self.tab {
                    Tab::Home => self.home(ui),
                    Tab::Dashboard => self.dashboard(ui),
                    Tab::Pipeline => self.pipeline_tab(ui),
                    Tab::Code => self.code_tab(ui),
                    Tab::Registers => self.registers_tab(ui),
                    Tab::Memory => self.memory_tab(ui),
                    Tab::Console => self.console_tab(ui),
                    Tab::Sweep => self.sweep_tab(ui),
                    Tab::Kernel => self.kernel_tab(ui),
                    Tab::Launch => self.launch_tab(ui),
                    Tab::GpuDashboard => self.gpu_dashboard(ui),
                    Tab::Buffers => self.buffers_tab(ui),
                    Tab::Architecture => self.arch_tab(ui),
                    Tab::Compare => self.compare_tab(ui),
                    Tab::Cores => self.cores_tab(ui),
                    Tab::GpuCores => self.gpu_cores_tab(ui),
                }
            });
        self.about_window(&ctx);
        self.settings_window(&ctx);
        let act = self.wizard.show(&ctx);
        self.wizard_action(act);
        self.toasts(&ctx);
        if self.running || self.gpu_busy || self.sweep.running || self.compare.busy() || !self.reg_changed.is_empty() {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        self.save_session(storage);
    }

    fn persist_egui_memory(&self) -> bool {
        !self.session.capture
    }
}

/// Whether a GPU event of launch `epoch` belongs to the current launch.
pub(crate) fn gpu_event_current(busy: bool, current: u64, epoch: u64) -> bool {
    busy && epoch == current
}

/// The program output shown in the Console: the most recent
/// [`worker::CONSOLE_KEEP`] bytes, built from the snapshots' increments.
#[derive(Default)]
pub(crate) struct Console {
    pub text: String,
    /// Bytes of earlier output no longer kept.
    pub skipped: u64,
}

impl Console {
    pub fn clear(&mut self) {
        self.text.clear();
        self.skipped = 0;
    }

    /// Move a snapshot's new output into the console.
    pub fn take(&mut self, s: &mut Snapshot) {
        if s.output_reset {
            self.clear();
        }
        if s.output_skipped > 0 {
            // A gap (the middle of a long output, which the simulator does
            // not keep): a mark where it is.
            self.skipped += s.output_skipped;
            if !self.text.is_empty() {
                self.text.push_str(&worker::gap_note(s.output_skipped));
            }
        }
        self.text.push_str(&std::mem::take(&mut s.output_new));
        self.skipped += worker::keep_tail(&mut self.text, worker::CONSOLE_KEEP) as u64;
    }
}

/// One item of the status banner: a number shown in a fixed-width slot, or plain text.
struct BannerField {
    pre: &'static str,
    value: String,
    post: &'static str,
    numeric: bool,
}

impl BannerField {
    fn num(pre: &'static str, value: String, post: &'static str) -> Self {
        BannerField { pre, value, post, numeric: true }
    }
    fn text(value: String) -> Self {
        BannerField { pre: "", value, post: "", numeric: false }
    }
}

/// Slot widths remembered between frames so the banner text never shifts.
#[derive(Clone, Default)]
struct BannerSlots {
    title: String,
    cycle: u64,
    widths: Vec<f32>,
}

/// Lay out the banner fields. Numbers use the monospace font, right-aligned in
/// slots that only grow, so labels and separators keep their place while the
/// values change. The slots reset when the banner state changes or the run restarts.
fn banner_fields(ui: &mut egui::Ui, title: &str, cycle: u64, fields: &[BannerField]) {
    let size = egui::TextStyle::Body.resolve(ui.style()).size;
    let mono = egui::FontId::monospace(size);
    let id = egui::Id::unique("banner_slots");
    let mut slots: BannerSlots = ui.data_mut(|d| d.get_temp(id)).unwrap_or_default();
    if slots.title != title || cycle < slots.cycle || slots.widths.len() != fields.len() {
        slots = BannerSlots { title: title.to_string(), cycle, widths: vec![0.0; fields.len()] };
    }
    slots.cycle = cycle;
    let row_h = ui.text_style_height(&egui::TextStyle::Body);
    let body = egui::TextStyle::Body.resolve(ui.style());
    let text_w =
        |ui: &egui::Ui, t: &str| ui.painter().layout_no_wrap(t.to_string(), body.clone(), theme::TEXT).size().x;
    let gap = ui.spacing().item_spacing.x;
    for (i, f) in fields.iter().enumerate() {
        // A field that does not fit is left out, with the ones after it;
        // plain text (a stop reason, an error) is shortened instead.
        let galley = ui.painter().layout_no_wrap(f.value.clone(), mono.clone(), theme::TEXT);
        let need = if f.numeric {
            let parts = [f.pre.trim_end(), f.post.trim_start()];
            parts.iter().filter(|p| !p.is_empty()).map(|p| text_w(ui, p) + gap).sum::<f32>()
                + slots.widths[i].max(galley.size().x)
        } else {
            text_w(ui, &f.value).min(80.0)
        };
        let sep = if i > 0 { text_w(ui, "·") + gap * 2.0 } else { 0.0 };
        if ui.available_width() < sep + need {
            break;
        }
        if i > 0 {
            ui.label(RichText::new("·").color(theme::TEXT_3));
        }
        if !f.numeric {
            ui.add(egui::Label::new(RichText::new(&f.value).color(theme::TEXT_2)).truncate());
            continue;
        }
        if !f.pre.is_empty() {
            ui.add(egui::Label::new(RichText::new(f.pre.trim_end()).color(theme::TEXT_2)).selectable(false));
        }
        let w = slots.widths[i].max(galley.size().x);
        slots.widths[i] = w;
        let (rect, _) = ui.allocate_exact_size(egui::vec2(w, row_h), egui::Sense::hover());
        ui.painter().galley(
            pos2(rect.right() - galley.size().x, rect.center().y - galley.size().y / 2.0),
            galley,
            theme::TEXT,
        );
        if !f.post.is_empty() {
            ui.add(egui::Label::new(RichText::new(f.post.trim_start()).color(theme::TEXT_2)).selectable(false));
        }
    }
    ui.data_mut(|d| d.insert_temp(id, slots));
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{Event, PointerButton, Pos2, RawInput, Vec2};

    #[test]
    fn speed_menu_lists_every_speed_once_in_rising_order() {
        let mut seen = vec![0; SPEEDS.len()];
        let mut last_cycles = 0;
        for (_, idx) in SPEED_MENU {
            for &i in idx {
                seen[i] += 1;
                let s = SPEEDS[i];
                if !s.insts && s.rate != 0 {
                    assert!(s.rate > last_cycles, "{} is listed after a faster cycle rate", s.label);
                    last_cycles = s.rate;
                }
            }
        }
        assert!(seen.iter().all(|&n| n == 1), "every speed appears once in the menu: {seen:?}");
        // Saved sessions store an index: existing entries keep their position.
        assert_eq!(SPEEDS[SPEED_MAX].label, "Max");
        assert_eq!(SPEEDS[3].label, "1K cycles/s");
        assert_eq!(SPEEDS[8].label, "5 instr/s");
        assert_eq!(SPEEDS[9], sp(100, false, "100 cycles/s", SPEEDS[9].about));
    }

    #[test]
    fn a_rate_of_100_cycles_per_second_selects_its_entry() {
        let (mut app, _ctx) = app();
        app.set_speed(100);
        assert_eq!(SPEEDS[app.speed_idx].rate, 100);
        assert!(!SPEEDS[app.speed_idx].insts);
    }

    fn app() -> (App, egui::Context) {
        let ctx = egui::Context::default();
        let app = App::with_context(&ctx, None);
        (app, ctx)
    }

    /// One frame of the whole app in a window of `size` points.
    fn frame(app: &mut App, ctx: &egui::Context, size: Vec2, events: Vec<Event>) {
        let input = RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)), events, ..Default::default() };
        let mut f = eframe::Frame::_new_kittest();
        let _ = ctx.run_ui(input, |ui| eframe::App::ui(app, ui, &mut f));
    }

    fn click(app: &mut App, ctx: &egui::Context, size: Vec2, at: Pos2) {
        frame(app, ctx, size, vec![Event::PointerMoved(at)]);
        let press = |pressed| Event::PointerButton {
            pos: at,
            button: PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        frame(app, ctx, size, vec![press(true)]);
        frame(app, ctx, size, vec![press(false)]);
    }

    /// Run frames until `done` holds (the worker answers asynchronously).
    fn until(app: &mut App, ctx: &egui::Context, size: Vec2, done: impl Fn(&App) -> bool) {
        let t0 = Instant::now();
        while !done(app) {
            assert!(t0.elapsed().as_secs() < 30, "timed out");
            frame(app, ctx, size, vec![]);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// The Step button steps (it used to only open its menu).
    #[test]
    fn the_step_button_steps_once() {
        let (mut a, ctx) = app();
        let size = vec2(1400.0, 860.0);
        a.load_demo(0);
        until(&mut a, &ctx, size, |a| a.snap.is_some());
        frame(&mut a, &ctx, size, vec![]);
        let step = a.marks["step"];
        click(&mut a, &ctx, size, step.center());
        until(&mut a, &ctx, size, |a| a.snap.as_ref().is_some_and(|s| s.cycle == 1));
        // The chevron opens the larger steps instead.
        let more = a.marks["step_more"];
        assert!(more.left() >= step.right() - 0.5);
        click(&mut a, &ctx, size, more.center());
        frame(&mut a, &ctx, size, vec![]);
        assert_eq!(a.snap.as_ref().map(|s| s.cycle), Some(1), "the chevron does not step");
    }

    /// The pipeline diagram gets the tab's width below its toolbar, with one
    /// core and with several (the core picker once pushed it off the window).
    #[test]
    fn the_pipeline_diagram_fills_the_tab() {
        for (cores, w) in [(1u32, 1400.0), (2, 1400.0), (2, 800.0)] {
            let size = vec2(w, 860.0);
            let (mut a, ctx) = app();
            a.cfg_value["cores"] = cores.into();
            a.load_demo(0);
            until(&mut a, &ctx, size, |a| a.snap.is_some());
            a.tab = Tab::Pipeline;
            for _ in 0..3 {
                frame(&mut a, &ctx, size, vec![]);
            }
            let d = a.marks["pipeline:diagram"];
            assert!(d.left() < w * 0.45 && d.width() > w * 0.5, "{cores} cores at {w}: diagram {d:?}");
            assert!(d.top() < 400.0 && d.height() > 300.0, "{cores} cores at {w}: diagram {d:?}");
        }
    }

    /// Reset forgets the previous run's history, time and highlights.
    #[test]
    fn reset_clears_the_run_view() {
        let (mut a, _ctx) = app();
        a.load_demo(0);
        a.ipc_history = vec![1.0, 2.0];
        a.run_secs = 3.0;
        a.pipeline.change = Some(crate::pipeline::StepChange {
            from_cycle: 1,
            to_cycle: 2,
            committed: 1,
            ids: Default::default(),
            at: Instant::now(),
        });
        let epoch = a.plot_epoch;
        a.cfg_dirty = false;
        a.reset();
        assert!(a.ipc_history.is_empty());
        assert_eq!(a.run_secs, 0.0);
        assert!(a.pipeline.change.is_none());
        assert!(a.plot_epoch > epoch, "plots reset their bounds");
    }

    /// Events of an abandoned GPU launch (a restart) are dropped.
    #[test]
    fn stale_gpu_events_are_dropped() {
        assert!(gpu_event_current(true, 3, 3));
        assert!(!gpu_event_current(true, 3, 2), "a launch abandoned by a restart");
        assert!(!gpu_event_current(false, 3, 3), "no launch running");
    }

    /// Every tab, the More menu and the run controls stay reachable from
    /// the minimum window at 100% (1100 points) down to 720 points (the
    /// 200% content minimum), in CPU and GPU mode.
    #[test]
    fn every_control_is_reachable_in_narrow_windows() {
        for (w, h) in [(1100.0, 680.0), (1066.0, 600.0), (880.0, 544.0), (800.0, 450.0), (720.0, 460.0)] {
            let size = vec2(w, h);
            let (mut a, ctx) = app();
            a.load_demo(0);
            a.toggle_run();
            until(&mut a, &ctx, size, |a| a.snap.as_ref().is_some_and(|s| s.done));
            for mode in [Mode::Cpu, Mode::Gpu] {
                a.mode = mode;
                a.tab = if mode == Mode::Cpu { Tab::Dashboard } else { Tab::GpuDashboard };
                for _ in 0..3 {
                    frame(&mut a, &ctx, size, vec![]);
                }
                let m = &a.marks;
                let more = m["more"];
                assert!(more.right() <= w + 0.5, "{w}: More at {more:?}");
                let run = if mode == Mode::Cpu { m["step"] } else { m["launch"] };
                assert!(run.right() <= more.left() + 0.5, "{w} {mode:?}: run controls {run:?} under More {more:?}");
                let tabs: &[Tab] = if mode == Mode::Cpu { &Tab::CPU } else { &Tab::GPU };
                let overflow = m.get("tab:more").copied();
                for t in tabs {
                    match m.get(&format!("tab:{}", t.label())) {
                        Some(r) => assert!(r.right() <= w + 0.5, "{w} {mode:?}: tab {} at {r:?}", t.label()),
                        None => assert!(overflow.is_some(), "{w} {mode:?}: tab {} unreachable", t.label()),
                    }
                }
                if let Some(o) = overflow {
                    assert!(o.right() <= w + 0.5);
                }
                if mode == Mode::Cpu {
                    let b = m["banner:run_again"];
                    assert!(b.right() <= w + 0.5, "{w}: banner button {b:?}");
                    let text = m["banner:text"];
                    assert!(text.right() <= b.left() + 0.5, "{w}: banner text {text:?} under its button {b:?}");
                }
            }
        }
    }

    #[test]
    fn tabs_that_do_not_fit_go_into_the_menu() {
        let widths = [40.0; 10];
        // Room for all: evenly padded.
        let (all, pad) = tab_fit(&widths, Some(0), 700.0, 50.0);
        assert_eq!(all.len(), 10);
        assert!((pad - 24.0).abs() < 1e-3);
        // Room for some: in order, the selected one always shown.
        let (some, pad) = tab_fit(&widths, Some(9), 300.0, 50.0);
        assert_eq!(pad, 8.0);
        assert!(some.len() < 10 && some.contains(&9), "{some:?}");
        assert!(some.len() as f32 * 48.0 <= 250.0);
        assert!(some.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn the_top_bar_tightens_with_the_width() {
        assert_eq!(density_for(1600.0), 0);
        assert_eq!(density_for(1100.0), 2);
        assert_eq!(density_for(900.0), 3);
        assert_eq!(density_for(800.0), 4);
    }

    #[test]
    fn console_keeps_the_latest_output() {
        let mut c = Console::default();
        let snap = |c: &mut Console, out: &str, reset: bool, skipped: u64| {
            let mut s = Snapshot {
                stats: Default::default(),
                all_cores: Default::default(),
                pipeview: vec![],
                output_new: out.into(),
                output_reset: reset,
                output_skipped: skipped,
                ctx: (0, 0),
                regs: vec![],
                pc: 0,
                code: vec![],
                hot: vec![],
                running: false,
                done: false,
                cycle: 0,
                committed: 0,
                fine: false,
                cores: Default::default(),
                pipe_core: 0,
                cores_disasm: Default::default(),
            };
            c.take(&mut s);
        };
        snap(&mut c, "hello ", true, 0);
        snap(&mut c, "world", false, 0);
        assert_eq!((c.text.as_str(), c.skipped), ("hello world", 0));
        snap(&mut c, "again", true, 0);
        assert_eq!(c.text, "again");
        snap(&mut c, "tail", false, 10);
        assert_eq!(c.text, format!("again{}tail", worker::gap_note(10)), "a gap is marked where it is");
        assert_eq!(c.skipped, 10);
        let big = "x".repeat(worker::CONSOLE_KEEP + 100);
        snap(&mut c, &big, false, 0);
        assert_eq!(c.text.len(), worker::CONSOLE_KEEP);
        assert!(c.skipped > 10 + 100);
    }
}
