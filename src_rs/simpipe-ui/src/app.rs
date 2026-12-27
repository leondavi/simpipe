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
use crate::config_editor::ConfigEditor;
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
    /// The event log (after Console).
    Events,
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
    pub const CPU: [Tab; 12] = [
        Tab::Home,
        Tab::Dashboard,
        Tab::Architecture,
        Tab::Pipeline,
        Tab::Cores,
        Tab::Code,
        Tab::Registers,
        Tab::Memory,
        Tab::Console,
        Tab::Events,
        Tab::Sweep,
        Tab::Compare,
    ];
    pub const GPU: [Tab; 9] = [
        Tab::Home,
        Tab::Kernel,
        Tab::Launch,
        Tab::GpuDashboard,
        Tab::Architecture,
        Tab::GpuCores,
        Tab::Buffers,
        Tab::Console,
        Tab::Events,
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
            Tab::Events => "Events",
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

/// A start of a simulation. Every one goes through [`App::start`], which
/// checks the Python trust gate first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Start {
    /// Run the loaded CPU program (Run, Space, a menu pick, the wizard).
    Run,
    /// Run the loaded CPU program sampled (the estimate comes at the end).
    Sampled,
    /// Step the loaded CPU program by `n` cycles or instructions.
    Step { n: u64, insts: bool },
    /// Start a GPU launch, running or paused at cycle 0.
    GpuLaunch { run: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Info,
    Warn,
    Error,
}

pub struct Toast {
    pub text: String,
    pub level: Level,
    pub born: Instant,
    /// The event it announces (a click opens it in the Events tab).
    pub event: Option<u64>,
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
    /// The configuration sent with the last load (or applied), which the
    /// snapshots come from, and its generation (bumped at every send).
    pub(crate) cpu_run_cfg: Option<Value>,
    pub(crate) cpu_run_gen: u64,
    /// Bumped at every load, reset or applied configuration (the
    /// Architecture tab starts its history again).
    pub(crate) cpu_epoch: u64,
    /// The worker generation of the current program and run (see
    /// [`worker::Cmd::Generation`]): snapshots, load notices and errors of
    /// an earlier one are dropped.
    pub(crate) cpu_gen: u64,
    /// The run epoch `snap` arrived in.
    pub(crate) snap_epoch: u64,
    /// The program's output (the most recent part of it) and the Console's view.
    pub(crate) console: crate::console::Console,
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
    /// The event log (the Events tab).
    pub(crate) events: crate::events::EventLog,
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
    /// The live launch has been run or stepped at least once. A launch
    /// prepared by a restart stays at cycle 0 until then, and the transport
    /// offers "Launch" rather than "Resume".
    pub(crate) gpu_started: bool,
    /// The kernel source `kernel` was assembled from; a launch assembles
    /// again when the editor's source differs.
    pub(crate) gpu_assembled_src: String,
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
    /// The launch `gpu_result` belongs to.
    pub(crate) gpu_result_epoch: u64,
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
    /// Settings > Python components and its sheet.
    pub(crate) py: crate::pymode_ui::PyUi,
    /// Settings > OpenCL support and its sheets.
    pub(crate) ocl: crate::opencl_ui::OclUi,
    /// The architecture file the CPU machine came from (the trust rule of
    /// Python components).
    pub(crate) arch_file: Option<std::path::PathBuf>,
    /// The machine picker's list of architectures.
    pub(crate) picker: crate::machine_picker::PickerCache,
    /// Screenshot mode: open the machine picker.
    pub(crate) picker_open_shot: bool,
    /// Where "Your programs" are saved (`<simpipe home>/programs`).
    pub(crate) programs_dir: std::path::PathBuf,
    pub(crate) prog_ui: crate::programs::ProgramsUi,
    /// The SHA-256 of a large saved program's file, being computed.
    pub(crate) prog_hash: Option<crate::programs::HashJob>,
    /// Screenshot mode: open the PROGRAM menu with this entry's description shown.
    pub(crate) program_menu_shot: Option<String>,
    /// The start the Python trust gate held back (the trust sheet's Run
    /// carries it out).
    pub(crate) pending_start: Option<Start>,
    /// A catalog entry's machine overrides: the machine before them and
    /// with them. They belong to that entry only: the next program picked
    /// gets the machine back, unless it was edited meanwhile.
    pub(crate) entry_overrides: Option<(Value, Value)>,
    /// The launch plan the GPU program runs (a plan, or a kernel whose
    /// inputs a plan holds): Launch runs the whole plan.
    pub(crate) gpu_plan: Option<Box<crate::programs::PlanSetup>>,
    /// The plan launch (command index) the GPU tabs show, picked in the
    /// GPU Dashboard or the Cores tab; `None` follows the plan (see
    /// `PlanView::focus`).
    pub(crate) gpu_plan_sel: Option<usize>,
    /// The file of the kernel in the Kernel tab and the kernel picked in it.
    pub(crate) gpu_kernel_file: Option<(std::path::PathBuf, Option<String>)>,
    /// A launch problem being shown (see `launch_issue`).
    pub(crate) launch_issue: Option<crate::launch_issue::Issue>,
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
        // Python-mode children (only ever started after the user opts in)
        // must not open console windows on Windows.
        simpipe_core::pymode::set_no_console_window(true);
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
            cpu_run_cfg: None,
            cpu_run_gen: 0,
            cpu_epoch: 0,
            cpu_gen: 0,
            snap_epoch: 0,
            console: Default::default(),
            ctx_sel: (0, 0),
            prev_regs: HashMap::new(),
            reg_changed: HashMap::new(),
            symbols: BTreeMap::new(),
            running: false,
            speed_idx: SPEED_MAX,
            step_insts: false,
            wizard: Wizard::default(),
            pipeline: PipelineView::default(),
            events: Default::default(),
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
            gpu_started: false,
            gpu_assembled_src: String::new(),
            gpu_chunk: 1_000,
            gpu_speed: worker::GpuSpeed::Max,
            gpu_launch_cfg: None,
            gpu_launch_started: None,
            gpu_launch_from_kernel: false,
            buffer_show: 64,
            gpu_epoch: 0,
            gpu_result_epoch: 0,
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
            py: Default::default(),
            ocl: Default::default(),
            arch_file: None,
            picker: Default::default(),
            picker_open_shot: false,
            programs_dir: crate::programs::store_dir(),
            prog_ui: Default::default(),
            prog_hash: None,
            program_menu_shot: None,
            pending_start: None,
            gpu_plan: None,
            gpu_plan_sel: None,
            gpu_kernel_file: None,
            launch_issue: None,
            entry_overrides: None,
        };
        app.restore_session(storage, egui_ctx);
        app.refresh_programs();
        let n = app.catalog.len();
        app.log(Level::Info, format!("simpipe {}: {n} examples available", simpipe_core::VERSION));
        app
    }

    // ------------------------------------------------------------ helpers
    /// Add an event to the Events tab (warnings and errors also show a
    /// toast). Its source comes from the calling file and the message (see
    /// [`crate::events::classify`]); its cycle from the run or launch.
    #[track_caller]
    pub(crate) fn log(&mut self, level: Level, msg: impl Into<String>) {
        let file = std::panic::Location::caller().file();
        let mut msg = msg.into();
        if level != Level::Info {
            // The engine's error categories ("config error: ", ...) say
            // nothing to the user: the message itself does (its details,
            // the lines after the first, stay as they are).
            msg = match msg.split_once('\n') {
                Some((first, rest)) => format!("{}\n{rest}", crate::launch_issue::without_categories(first)),
                None => crate::launch_issue::without_categories(&msg),
            };
        }
        let source = crate::events::classify(file, &msg, self.mode);
        self.log_from(level, source, msg);
    }

    /// [`App::log`] with the source given.
    pub(crate) fn log_from(&mut self, level: Level, source: crate::events::EventSource, msg: String) -> u64 {
        use crate::events::EventSource as S;
        let t = self.start.elapsed().as_secs_f64();
        let cycle = match source {
            S::Cpu | S::Python => self.snap.as_ref().filter(|_| self.snap_epoch == self.cpu_epoch).map(|s| s.cycle),
            // A plan's events carry the plan's cycle, not its shown launch's.
            S::Gpu => self.gpu_result.as_ref().map(|r| r.plan.as_ref().map_or(r.stats.cycles, |p| p.cycle)),
            _ => None,
        };
        let summary = msg.lines().next().unwrap_or("").to_string();
        let id = self.events.push(level, source, msg, t, cycle);
        if matches!(source, S::Cpu | S::Python) {
            self.events.stamp_later(id);
        }
        if level != Level::Info {
            self.toasts.push(Toast { text: summary, level, born: Instant::now(), event: Some(id) });
        }
        // Settings > Console and Events: errors open the Events tab.
        if level == Level::Error && self.session.settings.events_on_error && !self.session.capture {
            self.open_event(id);
        }
        id
    }

    pub(crate) fn toast(&mut self, level: Level, msg: impl Into<String>) {
        self.toasts.push(Toast { text: msg.into(), level, born: Instant::now(), event: None });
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

    /// The GPU machine a launch or plan runs on: [`App::gpu_cfg`] with the
    /// host threads of Settings > Simulation (the results do not depend on
    /// them).
    pub(crate) fn gpu_run_cfg(&self) -> Result<GpuConfig, String> {
        let mut c = self.gpu_cfg()?;
        if let Some(n) = self.session.settings.gpu_host_threads {
            c.host_threads = n;
        }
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
        // Another program: a catalog entry's overrides do not carry over,
        // and A/B runs of the previous one stop.
        self.drop_entry_overrides();
        self.compare_stop(Some("another program was loaded"));
        match self.cpu_cfg() {
            Ok(cfg) => {
                // The worker stops whatever ran before (see `Cmd::Load`).
                self.running = false;
                self.program_name = source.name();
                self.source = Some(source.clone());
                self.snap = None;
                self.console.clear();
                self.code_focus = None;
                self.last_error = None;
                self.clear_run_view();
                self.send(Cmd::SetCodeFocus(None));
                self.note_run_cfg(&cfg);
                self.next_cpu_gen();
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
                let src = Source::Program {
                    prog: Program::RiscvAsm(d.source.into()),
                    name: d.name.into(),
                    args: vec![],
                    io: Default::default(),
                };
                self.load_source(src);
                self.log(Level::Info, format!("demo: {}: {}", d.name, d.about));
            }
            DemoKind::Simt => {
                self.end_gpu_launch();
                self.gpu_plan = None;
                self.gpu_kernel_file = None;
                self.kernel_src = d.source.into();
                self.kernel_name = format!("{} (built-in)", d.name);
                self.assemble();
                self.mode = Mode::Gpu;
                self.tab = Tab::Kernel;
            }
        }
    }

    /// Load a catalog entry (with its arguments, machine overrides or GPU
    /// launch) and start it at its demo speed.
    pub(crate) fn launch_entry(&mut self, e: &Entry, autorun: bool) {
        // A GPU kernel opens again from here once OpenCL support is set up.
        let held = self.ocl.hold;
        if e.is_gpu() {
            self.ocl.opening(crate::opencl_ui::Reopen::Entry(Box::new(e.clone()), autorun));
            self.ocl.hold = true;
        }
        self.launch_entry_held(e, autorun);
        self.ocl.hold = held;
    }

    fn launch_entry_held(&mut self, e: &Entry, autorun: bool) {
        // The previous entry's machine overrides end with it.
        self.drop_entry_overrides();
        if let Some(meta) = &e.saved {
            let meta = meta.clone();
            self.open_saved_program(&meta, autorun);
            return;
        }
        let mut before_overrides = None;
        if !e.config.is_empty() && !e.gpu {
            let before = self.cfg_value.clone();
            if let Err(err) = self.apply_overrides(&e.config) {
                return self.log(Level::Error, format!("{}: {err}", e.title));
            }
            before_overrides = Some(before);
        }
        match &e.source {
            EntrySource::Demo(i) => self.load_demo(*i),
            EntrySource::File(p) if e.gpu => {
                // A kernel whose inputs a launch plan holds runs from it.
                let loaded = match &e.plan {
                    Some(plan) => crate::programs::load_plan(plan, Some((p, e.kernel.as_deref()))),
                    None => crate::programs::load_gpu_file(p, e.kernel.as_deref()),
                };
                match loaded {
                    Ok(mut g) => {
                        if e.launch.is_some() && g.plan.is_none() {
                            g.launch = e.launch.clone();
                        }
                        g.name = e.title.clone();
                        self.open_gpu_program(g);
                    }
                    Err(err) => self.report_issue(crate::launch_issue::explain(&err)),
                }
            }
            EntrySource::File(p) if !e.args.is_empty() => match Program::from_file(&p.to_string_lossy()) {
                Ok(prog) => {
                    let name = p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
                    let mut argv = vec![name.clone()];
                    argv.extend(e.args.iter().cloned());
                    self.load_source(Source::Program { prog, name, args: argv, io: Default::default() });
                }
                Err(err) => self.log(Level::Error, err.to_string()),
            },
            EntrySource::File(p) => self.open_path(p),
        }
        if let Some(before) = before_overrides {
            self.entry_overrides = Some((before, self.cfg_value.clone()));
        }
        if e.is_gpu() {
            self.tab = Tab::Kernel;
            return;
        }
        self.set_speed(e.speed);
        if autorun && self.source.is_some() {
            self.start(Start::Run);
        }
    }

    /// Give back the machine a catalog entry's overrides changed, unless it
    /// was edited since (the edits stay).
    fn drop_entry_overrides(&mut self) {
        if let Some((before, with)) = self.entry_overrides.take() {
            if self.cfg_value == with {
                self.cfg_value = before;
                self.cfg_dirty = true;
            }
        }
    }

    /// Apply `key=value` overrides to the machine of the left panel (they
    /// show as changes from the preset).
    pub(crate) fn apply_overrides(&mut self, sets: &[String]) -> Result<(), String> {
        let mut c = self.cpu_cfg()?;
        let mut pairs = Vec::with_capacity(sets.len());
        for kv in sets {
            pairs.push(kv.split_once('=').ok_or_else(|| format!("`{kv}` is not key=value"))?);
        }
        c.set_all(&pairs).map_err(|e| e.to_string())?;
        c.validate().map_err(|e| e.to_string())?;
        self.cfg_value = serde_json::to_value(&c).map_err(|e| e.to_string())?;
        self.cfg_dirty = true;
        Ok(())
    }

    pub(crate) fn assemble(&mut self) {
        self.kernel = gpu::Gpu::assemble(&self.kernel_src).map_err(|e| e.to_string());
        self.gpu_assembled_src.clone_from(&self.kernel_src);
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
        let ext = |e| simpipe_core::hostpath::has_extension(path, e);
        if !path.exists() {
            self.log(Level::Error, format!("{p}: no such file or folder"));
            return;
        }
        if crate::programs::is_gpu_file(path) {
            self.ocl.opening(crate::opencl_ui::Reopen::Path(path.to_path_buf()));
            match crate::programs::load_gpu_file(path, None) {
                Ok(g) => {
                    self.open_gpu_program(g);
                    self.note_recent(path, crate::session::RecentKind::Program);
                }
                Err(e) => self.report_issue(crate::launch_issue::explain(&e)),
            }
            return;
        }
        if (ext("toml") || ext("json")) && path.is_file() {
            // A configuration or architecture file, opened like Load configuration.
            self.load_config_path(path);
            return;
        }
        if path.is_dir() || ext("csv") {
            self.load_source(Source::Trace { path: p });
            self.note_recent(path, crate::session::RecentKind::Program);
            return;
        }
        match Program::from_file(&p) {
            Ok(prog) => {
                let name = path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or(p.clone());
                self.load_source(Source::Program {
                    prog,
                    name: name.clone(),
                    args: vec![name],
                    io: Default::default(),
                });
                self.note_recent(path, crate::session::RecentKind::Program);
            }
            Err(e) => self.log(Level::Error, e.to_string().trim_start_matches("load error: ").to_string()),
        }
    }

    /// Show a GPU kernel read from a file in the Kernel tab (with its plan's
    /// preset and launch, if it came from a plan).
    /// Another kernel replaces the current one: its launch ends, its late
    /// events (another epoch, not busy) are dropped, and its results are
    /// not shown as the new kernel's.
    pub(crate) fn end_gpu_launch(&mut self) {
        if self.gpu_busy {
            self.send(Cmd::Gpu(worker::GpuCmd::Stop));
            self.gpu_busy = false;
            self.gpu_running = false;
        }
        self.gpu_epoch += 1;
        self.gpu_result = None;
    }

    pub(crate) fn open_gpu_program(&mut self, g: crate::programs::GpuProgram) {
        self.end_gpu_launch();
        if let Some(pr) = g.preset.as_deref().filter(|p| *p != self.gpu_preset) {
            if gpu::preset(pr).is_some() {
                self.set_gpu_preset(pr);
            }
        }
        let no_launch = g.launch.is_none() && g.plan.is_none();
        if let Some(l) = g.launch {
            self.grid = l.grid;
            self.block = l.block;
            self.buffers = l.buffers;
            self.scalars = l.scalars;
        }
        // The Launch tab shows the plan's first launch of the kernel shown
        // (the plan runs whole).
        if let Some(p) = &g.plan {
            if let Some(l) = p.launches.iter().find(|l| l.kernel == p.kernel_key).or(p.launches.first()) {
                self.grid = l.grid;
                self.block = l.block;
            }
        }
        self.gpu_plan_sel = None;
        self.gpu_plan = g.plan;
        self.gpu_kernel_file = g.file;
        self.kernel_src = g.simt;
        self.kernel_name = g.name;
        self.assemble();
        // A kernel without a launch whose declared parameters the current
        // arguments do not fit gets arguments of the right kinds.
        if no_launch {
            if let Ok(k) = &self.kernel {
                let scalars = self.scalars.split([',', ' ']).filter(|s| !s.trim().is_empty()).count();
                if k.bind(self.buffers.len(), scalars).is_err() {
                    let threads = self.grid.iter().map(|&d| d as u64).product::<u64>()
                        * self.block.iter().map(|&d| d as u64).product::<u64>();
                    let (b, s) = crate::launch_issue::fill_arguments(k, threads);
                    self.buffers = b;
                    self.scalars = s;
                    let msg = format!(
                        "{}: arguments set from its parameters ({}); edit them in the Launch tab",
                        k.name,
                        crate::launch_issue::kinds_text(k)
                    );
                    self.log(Level::Info, msg);
                }
            }
        }
        self.mode = Mode::Gpu;
        self.tab = Tab::Kernel;
        if let Some(n) = g.note {
            self.log(Level::Info, n.clone());
            self.toast(Level::Info, n);
        }
    }

    /// Open the import wizard for the current mode (GPU kernels in GPU
    /// mode, programs in CPU mode).
    pub(crate) fn open_import(&mut self) {
        self.wizard.gpu = self.mode == Mode::Gpu;
        self.wizard.open_fresh();
    }

    fn open_dialog(&mut self) {
        let d = crate::dialogs::FileDialog::new();
        let f = if self.mode == Mode::Gpu {
            d.set_title("Open a GPU kernel or launch plan")
                .add_filter("GPU kernel or launch plan", &["simt", "cl", "spv", "toml"])
                .add_filter("Any file", &["*"])
                .pick_file()
        } else {
            d.set_title("Open a program or trace")
                .add_filter("All supported", &["s", "S", "asm", "elf", "o", "csv", "rv64", "x86", "bin", "ckpt"])
                .add_filter("RISC-V assembly", &["s", "S", "asm"])
                .add_filter("gem5 CSV trace", &["csv"])
                .add_filter("Any file (ELF, checkpoint)", &["*"])
                .pick_file()
        };
        if let Some(p) = f {
            self.open_path(&p);
        }
    }

    pub(crate) fn reset(&mut self) {
        self.running = false;
        if self.cfg_dirty {
            self.apply_config();
        } else {
            self.next_cpu_gen();
            self.send(Cmd::Reset);
            self.clear_run_view();
        }
    }

    /// Start a new worker generation before a load, reset or new
    /// configuration: what the worker already sent for the previous program
    /// or run is dropped when it arrives.
    pub(crate) fn next_cpu_gen(&mut self) {
        self.cpu_gen += 1;
        self.send(Cmd::Generation(self.cpu_gen));
    }

    /// Forget what the views kept of the previous run (a reset, a reload or
    /// a run again): the IPC history, the run time, the plot bounds and the
    /// last step's highlights.
    pub(crate) fn clear_run_view(&mut self) {
        self.cpu_epoch += 1;
        self.ipc_history.clear();
        self.run_secs = 0.0;
        self.run_started = None;
        self.plot_epoch += 1;
        self.pipeline.change = None;
        self.prev_regs.clear();
        self.reg_changed.clear();
        self.pipeline.fit();
    }

    /// Remember the configuration a load sends: the snapshots that follow
    /// come from it (the editor may change meanwhile).
    fn note_run_cfg(&mut self, cfg: &SimConfig) {
        self.cpu_run_cfg = serde_json::to_value(cfg).ok();
        self.cpu_run_gen += 1;
    }

    /// Take the latest statistics into the Architecture tab's history,
    /// whatever tab is open, so its live window is ready when it opens.
    fn arch_ingest(&mut self) {
        let now = self.arch.now();
        let snap = self.snap.as_ref();
        self.arch.panel.push_cpu(now, snap.map(|s| &s.stats), snap.map_or(0, |s| s.cycle), self.snap_epoch);
        let g = self.gpu_result.as_ref().map(|r| &*r.stats);
        // Each launch of a plan has a history of its own.
        let key = match self.plan_focus() {
            Some(c) => (self.gpu_result_epoch << 20) | (c as u64 + 1),
            None => self.gpu_result_epoch << 20,
        };
        self.arch.panel.push_gpu(now, g, key);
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
                    self.note_run_cfg(&cfg);
                    self.next_cpu_gen();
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
            self.arch_file = None;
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
        self.start(Start::GpuLaunch { run });
    }

    /// The GPU launch itself (see [`App::start`]).
    fn gpu_launch_now(&mut self, run: bool) -> bool {
        if self.gpu_busy {
            return false;
        }
        // Launch what the editor shows: assemble again if the source changed.
        if self.kernel_src != self.gpu_assembled_src {
            self.assemble();
        }
        if self.kernel.is_err() {
            return false;
        }
        let cfg = match self.gpu_run_cfg() {
            Ok(c) => c,
            Err(e) => {
                self.log(Level::Error, e);
                return false;
            }
        };
        if let Some(p) = &self.gpu_plan {
            return self.gpu_plan_now(cfg, p.clone(), run);
        }
        let mut scalars = Vec::new();
        for s in self.scalars.split([',', ' ']).filter(|s| !s.trim().is_empty()) {
            match worker::parse_scalar(s) {
                Ok(v) => scalars.push(v),
                Err(e) => {
                    self.report_issue(crate::launch_issue::explain(&e));
                    return false;
                }
            }
        }
        for b in &self.buffers {
            if let Err(e) = b.initial_words(&mut Default::default()) {
                self.report_issue(crate::launch_issue::explain(&e));
                return false;
            }
        }
        // Arguments that do not match the parameters the kernel declares
        // are explained before anything runs.
        if let Ok(k) = &self.kernel {
            if let Err(e) = k.bind(self.buffers.len(), scalars.len()) {
                let plan = self.gpu_kernel_file.as_ref().and_then(|(f, n)| {
                    simpipe_core::gpu::plan::PlanFile::bundled_for_kernel(f, n.as_deref()).into_iter().next()
                });
                let issue =
                    crate::launch_issue::argument_mismatch(k, self.buffers.len(), scalars.len(), plan, e.to_string());
                self.report_issue(issue);
                return false;
            }
        }
        self.gpu_busy = true;
        self.gpu_running = run;
        self.gpu_started = run;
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
        true
    }

    /// Start the whole launch plan (see [`App::gpu_launch_now`]): its
    /// buffers, copies and launches on their streams, the Kernel tab's
    /// source standing in for the kernel it shows.
    fn gpu_plan_now(&mut self, cfg: GpuConfig, p: Box<crate::programs::PlanSetup>, run: bool) -> bool {
        let file = match p.file_with(&self.kernel_src) {
            Ok(f) => f,
            Err(e) => {
                self.report_issue(crate::launch_issue::explain(&e));
                return false;
            }
        };
        let cfg = if file.set.is_empty() {
            cfg
        } else {
            match simpipe_core::hetero::apply_gpu_sets(cfg, &file.set) {
                Ok(c) => c,
                Err(e) => {
                    self.report_issue(crate::launch_issue::explain(&e.to_string()));
                    return false;
                }
            }
        };
        self.gpu_busy = true;
        self.gpu_running = run;
        self.gpu_started = run;
        self.gpu_epoch += 1;
        // The GPU tabs follow the plan from launch to launch.
        self.gpu_plan_sel = None;
        let epoch = self.gpu_epoch;
        self.gpu_launch_from_kernel = self.tab == Tab::Kernel;
        self.gpu_launch_started = Some(Instant::now());
        self.gpu_launch_cfg = serde_json::to_value(&cfg).ok();
        let name = p.name();
        self.log(
            Level::Info,
            format!("running launch plan {name}: {} commands, {} launches", p.commands, p.launches.len()),
        );
        self.send(Cmd::GpuPlan {
            cfg: Box::new(cfg),
            plan: Box::new(file),
            name,
            chunk: self.gpu_chunk,
            speed: self.gpu_speed,
            run,
            epoch,
        });
        true
    }

    /// A plan's result shows the statistics and compute units of the launch
    /// the GPU tabs show (see [`App::plan_focus`]): the status bar, the top
    /// bar and the other GPU tabs read them.
    pub(crate) fn sync_plan_stats(&mut self) {
        let sel = self.gpu_plan_sel;
        if let Some(r) = self.gpu_result.as_mut() {
            if let Some(p) = &r.plan {
                let focus = p.focus(sel);
                if let Some(i) = focus.and_then(|c| p.kernels.iter().position(|k| k.0 == c)) {
                    r.stats = Arc::clone(&p.kernels[i].1);
                }
                r.cores = focus.and_then(|c| p.cores_of(c)).cloned();
            }
        }
    }

    /// The plan launch (command index) the GPU tabs show: the one picked,
    /// else the one running, else the last to start (see
    /// `PlanView::focus`).
    pub(crate) fn plan_focus(&self) -> Option<usize> {
        self.gpu_result.as_ref()?.plan.as_ref()?.focus(self.gpu_plan_sel)
    }

    /// Show plan launch `cmd` in the GPU tabs (`None`: follow the plan).
    pub(crate) fn pick_plan_launch(&mut self, cmd: Option<usize>) {
        self.gpu_plan_sel = cmd;
        self.sync_plan_stats();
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
            self.gpu_started = true;
            self.send(Cmd::Gpu(worker::GpuCmd::Run));
        }
    }

    /// Advance a paused GPU launch by one step (starting one if needed).
    pub(crate) fn gpu_step(&mut self) {
        if !self.gpu_busy {
            // Assembles first if the source changed; no launch on errors.
            self.launch_gpu_with(false);
            if !self.gpu_busy {
                return;
            }
        }
        if self.gpu_running {
            self.gpu_running = false;
            self.send(Cmd::Gpu(worker::GpuCmd::Pause));
        }
        self.gpu_started = true;
        self.send(Cmd::Gpu(worker::GpuCmd::Step));
    }

    /// The cycle at which the running launch's first WGs issue (the kernel
    /// launch latency, then the WG launch latency), while the launch has
    /// not reached it yet: until then no SG issues, so a step of a few
    /// cycles changes nothing visible.
    pub(crate) fn gpu_first_issue_pending(&self) -> Option<u64> {
        // A plan starts with its copies, and its launches start when their
        // streams reach them.
        if !self.gpu_busy || self.gpu_plan.is_some() {
            return None;
        }
        let cfg = self.gpu_launch_cfg.as_ref()?;
        let lat = |k: &str| cfg.get(k).and_then(Value::as_u64).unwrap_or(0);
        let first = lat("kernel_launch_latency") + lat("block_launch_latency");
        let now = self.gpu_result.as_ref().map_or(0, |r| r.stats.cycles);
        (now < first).then_some(first)
    }

    /// Advance the paused launch to the cycle its first WGs issue at,
    /// whatever the cycles per step (starting a launch if needed).
    pub(crate) fn gpu_step_to_first_issue(&mut self) {
        if !self.gpu_busy {
            self.launch_gpu_with(false);
        }
        let Some(first) = self.gpu_first_issue_pending() else {
            return;
        };
        let now = self.gpu_result.as_ref().map_or(0, |r| r.stats.cycles);
        // One step of the remaining cycles, then the chosen step size again.
        let chunk = self.gpu_chunk;
        self.send(Cmd::Gpu(worker::GpuCmd::Chunk(first - now)));
        self.gpu_step();
        self.send(Cmd::Gpu(worker::GpuCmd::Chunk(chunk)));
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
            self.start(Start::Run);
        }
    }

    pub(crate) fn toggle_run(&mut self) {
        if self.running {
            self.send(Cmd::Pause);
            self.running = false;
            if let Some(t) = self.run_started.take() {
                self.run_secs += t.elapsed().as_secs_f64();
            }
        } else {
            self.start(Start::Run);
        }
    }

    /// The one way a simulation starts: the transport buttons, their
    /// shortcuts, a program picked from the menu or the Home tab, a saved
    /// program, the import wizard and a GPU launch all come here. A CPU
    /// start first passes the Python trust gate ([`App::py_gate`]: Python
    /// mode on and current, the architecture's Python code trusted), as a
    /// CPU machine with Python components runs in the Python environment; a
    /// start the gate holds back is remembered, and the trust sheet's Run
    /// carries it out. GPU launches, sweeps and comparisons run in the
    /// app's own engine, which has no Python environment: a `python:` unit
    /// fails there with the opt-in message, so they never run Python code
    /// and need no gate. Returns whether the simulation started.
    pub(crate) fn start(&mut self, s: Start) -> bool {
        if let Start::GpuLaunch { run } = s {
            return self.gpu_launch_now(run);
        }
        if self.source.is_none() {
            self.toast(Level::Info, "Choose a program first: pick an example on the Home tab.");
            if s == Start::Run {
                self.tab = Tab::Home;
            }
            return false;
        }
        // A machine with Python components runs at full speed in the Python
        // environment: no stepping (the Step controls are off for it).
        if matches!(s, Start::Step { .. }) && self.py_machine() {
            return false;
        }
        if !self.py_gate() {
            self.pending_start = Some(s);
            return false;
        }
        self.pending_start = None;
        match s {
            Start::Run => {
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
            }
            Start::Sampled => {
                self.running = false;
                self.send(Cmd::RunSampled);
            }
            Start::Step { n, insts } => {
                if let Some(t) = self.run_started.take() {
                    self.run_secs += t.elapsed().as_secs_f64();
                }
                self.running = false;
                self.send(if insts { Cmd::StepInsts(n) } else { Cmd::Step(n) });
            }
            Start::GpuLaunch { .. } => unreachable!("handled above"),
        }
        true
    }

    /// Carry out the start the Python trust gate held back (after the trust
    /// sheet's Run).
    pub(crate) fn resume_start(&mut self) {
        let s = self.pending_start.take().unwrap_or(Start::Run);
        self.start(s);
    }

    /// Step `n` units of the current resolution (cycles or instructions).
    pub(crate) fn step(&mut self, n: u64) {
        self.step_unit(n, self.step_insts);
    }

    pub(crate) fn step_unit(&mut self, n: u64, insts: bool) {
        self.start(Start::Step { n, insts });
    }

    pub(crate) fn elapsed_run(&self) -> f64 {
        self.run_secs + self.run_started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0)
    }

    // -------------------------------------------------------------- events
    fn drain_events(&mut self) {
        while let Ok(ev) = self.worker.rx.try_recv() {
            match ev {
                Event::Loaded { gen, .. } | Event::Error(gen, _) if gen != self.cpu_gen => {}
                Event::Loaded { name, symbols, .. } => {
                    self.symbols = symbols;
                    self.program_name = name;
                    self.last_error = None;
                }
                Event::Notice(m) => self.toast(Level::Info, m),
                Event::Snapshot => {
                    let Some(mut s) = self.worker.snapshots.take() else { continue };
                    // A snapshot of the previous program or run, sent
                    // before the worker saw the load or reset.
                    if s.gen != self.cpu_gen {
                        continue;
                    }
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
                    self.events.stamp_pending(s.cycle);
                    self.snap = Some(Arc::from(s));
                    self.snap_epoch = self.cpu_epoch;
                }
                Event::Log(m) => self.log(Level::Info, m),
                Event::Warn(m) => self.log(Level::Warn, m),
                Event::Error(_, e) => {
                    self.running = false;
                    self.last_error = Some(e.clone());
                    self.log(Level::Error, e);
                }
                Event::Kanata(text) => {
                    if let Some(p) = crate::dialogs::FileDialog::new().set_file_name("simpipe.kanata.log").save_file() {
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
                        self.gpu_started |= sn.running;
                        let sn = *sn;
                        self.gpu_result = Some(Box::new(GpuResult {
                            stats: sn.stats,
                            buffers: sn.buffers,
                            cores: sn.cores,
                            last_live: None,
                            plan: sn.plan,
                        }));
                        self.gpu_result_epoch = self.gpu_epoch;
                        self.sync_plan_stats();
                    }
                }
                Event::GpuDone(epoch, _) | Event::GpuError(epoch, _)
                    if !gpu_event_current(self.gpu_busy, self.gpu_epoch, epoch) => {}
                Event::GpuDone(_, r) => {
                    self.gpu_busy = false;
                    self.gpu_running = false;
                    let dt = self.gpu_launch_started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
                    let msg = match &r.plan {
                        Some(p) => format!(
                            "launch plan {} finished: {} cycles, {} commands, {} launches ({:.2}s host)",
                            p.name,
                            p.cycle,
                            p.timings.len(),
                            p.kernels.len(),
                            dt
                        ),
                        None => format!(
                            "kernel {} finished: {} cycles, IPC {:.2} ({:.2}s host)",
                            r.stats.kernel, r.stats.cycles, r.stats.ipc, dt
                        ),
                    };
                    // The Cores tab keeps the last live view of the launch:
                    // the worker's (taken where the launch first issued, if
                    // a step ran it whole), else the last one shown. A
                    // plan's launches keep theirs in its view.
                    let shown = self.gpu_result.take().and_then(|g| g.cores);
                    let prev = r.last_live.clone().or(shown);
                    self.gpu_cores.launch_done(self.gpu_epoch, prev);
                    self.gpu_result = Some(r);
                    self.gpu_result_epoch = self.gpu_epoch;
                    self.sync_plan_stats();
                    // After the result: the event carries the launch's last cycle.
                    self.log(Level::Info, msg);
                    if self.tab == Tab::Launch && !self.gpu_launch_from_kernel {
                        self.tab = Tab::GpuDashboard;
                    }
                }
                Event::GpuError(_, e) => {
                    self.gpu_busy = false;
                    self.gpu_running = false;
                    self.report_issue(crate::launch_issue::explain(&e));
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
            self.open_import();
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
        let d = self.top_density(ui);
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
            ui.add_space(top_group_gap(d));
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
            ui.add_space(top_group_gap(d));
            match self.mode {
                Mode::Cpu => self.cpu_transport(ui),
                Mode::Gpu => self.gpu_transport(ui),
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                // Settings sits just left of More, as one group.
                ui.scope(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    self.more_menu(ui);
                    self.settings_button(ui);
                });
                ui.add_space(4.0);
                match self.mode {
                    Mode::Cpu => {
                        if let Some(s) = &self.snap {
                            // Fixed-width values, so the pills keep still as the numbers change.
                            let st = &s.stats;
                            let room = ui.available_width();
                            let id = egui::Id::unique("pills_cpu");
                            let mut slots = widgets::Slots::load(ui, id, s.cycle);
                            let pills = [
                                ("IPC", fmt_ipc(st.ipc), T_IPC, theme::ACCENT_2, 130.0),
                                ("Cycle", widgets::fmt_count(s.cycle), T_COUNT, theme::TEXT, 260.0),
                                ("Insts", widgets::fmt_count(st.insts), T_COUNT, theme::TEXT, 380.0),
                            ];
                            for (i, (cap, v, t, c, min_room)) in pills.into_iter().enumerate() {
                                if room > min_room {
                                    let w = slots.fit(i, pill_w(ui, t), pill_w(ui, &v));
                                    widgets::stat_pill_slot(ui, cap, &v, w, c);
                                }
                            }
                            slots.store(ui, id);
                        }
                    }
                    Mode::Gpu => {
                        if let Some(r) = &self.gpu_result {
                            let room = ui.available_width();
                            let id = egui::Id::unique("pills_gpu");
                            // A plan's cycles are the plan's total (its
                            // IPC that of the launch the dashboard shows).
                            let cycles = r.plan.as_ref().map_or(r.stats.cycles, |p| p.cycle);
                            let mut slots = widgets::Slots::load(ui, id, cycles);
                            let pills = [
                                ("IPC", format!("{:.2}", r.stats.ipc), T_GPU_IPC, theme::ACCENT_2, 120.0),
                                ("Cycles", widgets::fmt_sep(cycles), T_SEP, theme::TEXT, 260.0),
                            ];
                            for (i, (cap, v, t, c, min_room)) in pills.into_iter().enumerate() {
                                if room > min_room {
                                    let w = slots.fit(i, pill_w(ui, t), pill_w(ui, &v));
                                    widgets::stat_pill_slot(ui, cap, &v, w, c);
                                }
                            }
                            slots.store(ui, id);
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
        let resp = picker_button(ui, &label, "PROGRAM", [210.0, 160.0, 130.0, 120.0, 128.0][self.top_density(ui)]);
        self.marks.insert("program".into(), resp.rect);
        let mut chosen: Option<Entry> = None;
        let mut open = false;
        let gpu = self.mode == Mode::Gpu;
        let shot_tip = self.program_menu_shot.clone();
        if shot_tip.is_some() && !egui::Popup::is_id_open(&resp.ctx, egui::Popup::default_response_id(&resp)) {
            egui::Popup::open_id(&resp.ctx, egui::Popup::default_response_id(&resp));
        }
        let mut tip_shown = false;
        egui::Popup::menu(&resp).width(460.0).show(|ui| {
            // Copied only while the menu is open (rows may change it).
            let all = self.catalog.clone();
            ui.set_max_height(560.0);
            // The menu's outer edges: the description cards sit beside it.
            let m = ui.spacing().menu_margin;
            let menu_x = egui::Rangef::new(ui.max_rect().left() - m.leftf(), ui.max_rect().right() + m.rightf());
            egui::ScrollArea::vertical().max_height(540.0).show(ui, |ui| {
                for g in Group::ALL {
                    let items = catalog::for_mode(&all, gpu, g);
                    if items.is_empty() {
                        continue;
                    }
                    ui.add_space(4.0);
                    ui.label(theme::caption(g.title()));
                    for e in items {
                        let resp = catalog_row(ui, e);
                        // Hover and keyboard focus show the description.
                        let shot = !tip_shown && shot_tip.as_deref() == Some(e.key.as_str());
                        tip_shown |= shot;
                        let always = shot || (resp.has_focus() && !resp.hovered());
                        beside_menu(&resp, menu_x, always).show(|ui| catalog::tooltip_ui(ui, &all, e));
                        self.marks.insert(format!("prog:{}:{}", e.key, e.isa), resp.rect);
                        self.saved_row_menu(&resp, e);
                        if resp.clicked() {
                            chosen = Some(e.clone());
                            ui.close();
                        }
                    }
                }
                ui.separator();
                let label = if gpu { "Import a GPU kernel..." } else { "Import program..." };
                if widgets::button(ui, Some(Icon::Upload), label, Kind::Ghost).clicked() {
                    open = true;
                    ui.close();
                }
            });
        });
        if let Some(e) = chosen {
            self.launch_entry(&e, self.session.settings.autorun);
        }
        if open {
            self.open_import();
        }
    }

    fn preset_picker(&mut self, ui: &mut egui::Ui) {
        let cur = match self.mode {
            Mode::Cpu => self.preset.clone(),
            Mode::Gpu => self.gpu_preset.clone(),
        };
        let resp = picker_button(ui, &cur, "MACHINE", [152.0, 128.0, 128.0, 124.0, 120.0][self.top_density(ui)]);
        self.marks.insert("preset".into(), resp.rect);
        self.machine_picker_popup(&resp);
    }

    fn cpu_transport(&mut self, ui: &mut egui::Ui) {
        let d = self.top_density(ui);
        let done = self.snap.as_ref().map(|s| s.done).unwrap_or(false);
        let py = self.py_machine();
        let (icon, label, kind) = if self.running && py {
            (Icon::Close, "Stop", Kind::Secondary)
        } else if self.running {
            (Icon::Pause, "Pause", Kind::Secondary)
        } else if done {
            (Icon::Reset, "Run again", Kind::Run)
        } else {
            (Icon::Play, "Run", Kind::Run)
        };
        // The narrowest top bar shows the buttons' icons only (the tooltips name them).
        let tip = if py {
            format!(
                "{label}: run in the Python environment at full speed, or stop (Space, {})",
                crate::session::sc("R")
            )
        } else {
            format!("{label}: run / pause (Space, {})", crate::session::sc("R"))
        };
        let shown = if d >= 4 { "" } else { label };
        if widgets::button_sized(ui, Some(icon), shown, kind, 32.0).on_hover_text(tip).clicked() {
            self.toggle_run();
        }
        // Machines with Python components run at full speed in the Python
        // environment: stepping, the step unit and the speed are off.
        ui.add_enabled_ui(!py, |ui| self.cpu_step_controls(ui, d));
        if py {
            // In place of the speed picker (a delegated run is always at
            // full speed).
            ui.add_space(4.0);
            let label = if d >= 2 { "Python" } else { "Python environment" };
            ui.scope(|ui| crate::machine_picker::chip(ui, label, theme::ACCENT_2))
                .response
                .on_hover_text(crate::delegated::NO_STEPPING);
        }
        ui.add_space(4.0);
        let reset = widgets::button_sized(ui, Some(Icon::Reset), "", Kind::Reset, 32.0);
        self.marks.insert("reset".into(), reset.rect);
        if reset.on_hover_text("Reset the simulation (R)").clicked() {
            self.reset();
        }
    }

    /// Step, the step unit and the speed picker of the CPU transport.
    fn cpu_step_controls(&mut self, ui: &mut egui::Ui, d: usize) {
        let enabled = ui.is_enabled();
        let unit = if self.step_insts { "instruction" } else { "cycle" };
        // A split button: the left part steps once, the chevron offers larger steps.
        let (step, chev) =
            widgets::split_button(ui, Some(Icon::Step), if d >= 4 { "" } else { "Step" }, Kind::Secondary, 32.0, "");
        self.marks.insert("step".into(), step.rect);
        let step = if enabled { step } else { step.on_disabled_hover_text(crate::delegated::NO_STEPPING) };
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
        // The narrowest top bar keeps the speed in the More menu; a machine
        // with Python components shows its badge there instead.
        if d < 4 && enabled {
            ui.add_space(4.0);
            self.speed_picker(ui);
        }
    }

    fn speed_picker(&mut self, ui: &mut egui::Ui) {
        let cur = SPEEDS[self.speed_idx.min(SPEEDS.len() - 1)];
        // Wide enough for the speed's name (pickers elide longer values).
        let need =
            ui.painter().layout_no_wrap(cur.label.into(), FontId::new(13.0, theme::semibold()), theme::TEXT).size().x
                + 40.0;
        let width = [124.0, 108.0, 108.0, 96.0, 96.0][self.top_density(ui)];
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
        // Laid out like the CPU transport: run control, step split button,
        // speed picker, reset. Launch assembles the kernel when its source
        // changed (the Kernel tab keeps an explicit Assemble button).
        let (icon, label, kind, tip) = if !self.gpu_busy || !self.gpu_started {
            // No launch, or one a restart prepared at cycle 0 and nobody has
            // run or stepped yet: it starts from the beginning.
            (Icon::Play, "Launch", Kind::Run, "Launch the kernel and run it step by step to the end (Space")
        } else if self.gpu_running {
            (Icon::Pause, "Pause", Kind::Secondary, "Pause after the current step (Space")
        } else {
            (Icon::Play, "Resume", Kind::Run, "Resume the launch (Space")
        };
        let tip = format!("{tip}, {})", crate::session::sc("R"));
        let d = self.top_density(ui);
        let shown = if d >= 4 { "" } else { label };
        let mut action = None;
        let can_run = self.kernel.is_ok() || self.gpu_busy || self.kernel_src != self.gpu_assembled_src;
        ui.add_enabled_ui(can_run, |ui| {
            let main = widgets::button_sized(ui, Some(icon), shown, kind, 32.0);
            self.marks.insert("launch".into(), main.rect);
            if main.on_hover_text(tip).clicked() {
                action = Some(0);
            }
            // A split button like the CPU's Step: the left part advances one
            // step, the chevron sets the cycles per step.
            let caption = if d < 3 { chunk_label(self.gpu_chunk) } else { String::new() };
            let (step, chev) = widgets::split_button(
                ui,
                Some(Icon::Step),
                if d >= 4 { "" } else { "Step" },
                Kind::Secondary,
                32.0,
                &caption,
            );
            self.marks.insert("step".into(), step.rect);
            let n = self.gpu_chunk;
            let mut tip =
                format!("Advance the launch by {} cycle{} (S)", widgets::fmt_sep(n), if n > 1 { "s" } else { "" });
            // The launch overhead: no SG issues before this cycle.
            let pending = self.gpu_first_issue_pending();
            if let Some(first) = pending {
                tip.push_str(&format!("\nLaunching: the first WGs issue at cycle {}", widgets::fmt_sep(first)));
            }
            if step.on_hover_text(tip).clicked() {
                action = Some(1);
            }
            let chev = chev.on_hover_text(format!("Cycles per step ({})", widgets::fmt_sep(self.gpu_chunk)));
            self.marks.insert("step_more".into(), chev.rect);
            egui::Popup::menu(&chev).width(210.0).show(|ui| {
                ui.label(theme::caption("Cycles per step"));
                for n in [1u64, 10, 100, 1_000, 10_000, 100_000] {
                    let l = format!("{} cycle{}", widgets::fmt_sep(n), if n > 1 { "s" } else { "" });
                    if widgets::check_row(ui, &l, self.gpu_chunk == n, "").clicked() {
                        self.set_gpu_chunk(n);
                        ui.close();
                    }
                }
                if let Some(first) = pending {
                    ui.separator();
                    ui.label(theme::caption("Skip the launch overhead"));
                    let l = format!("To first issue: cycle {}", widgets::fmt_sep(first));
                    if widgets::check_row(ui, &l, false, "").clicked() {
                        action = Some(3);
                        ui.close();
                    }
                }
            });
        });
        // The narrowest top bar keeps the speed in the More menu, as on the CPU.
        if d < 4 {
            ui.add_space(4.0);
            self.gpu_speed_picker(ui);
        }
        ui.add_space(4.0);
        let reset = widgets::button_sized(ui, Some(Icon::Reset), "", Kind::Reset, 32.0);
        self.marks.insert("reset".into(), reset.rect);
        if reset.on_hover_text("Restart the launch with fresh buffers (R)").clicked() {
            action = Some(2);
        }
        match action {
            Some(0) => self.gpu_toggle(),
            Some(1) => self.gpu_step(),
            Some(2) => self.gpu_restart(),
            Some(3) => self.gpu_step_to_first_issue(),
            _ => {}
        }
    }

    /// The GPU's speed picker, styled like the CPU's.
    fn gpu_speed_picker(&mut self, ui: &mut egui::Ui) {
        let cur = self.gpu_speed;
        let need =
            ui.painter().layout_no_wrap(cur.label().into(), FontId::new(13.0, theme::semibold()), theme::TEXT).size().x
                + 40.0;
        let width = [124.0, 108.0, 108.0, 96.0, 96.0][self.top_density(ui)];
        let resp = picker_button(ui, cur.label(), "SPEED", need.clamp(width, width + 32.0));
        self.marks.insert("speed".into(), resp.rect);
        let mut chosen = None;
        egui::Popup::menu(&resp).width(300.0).show(|ui| {
            ui.label(theme::caption("Launch speed"));
            for sp in worker::GpuSpeed::ALL {
                let r = ui.add(
                    egui::Button::selectable(
                        sp == self.gpu_speed,
                        RichText::new(sp.label()).family(theme::semibold()).color(theme::TEXT),
                    )
                    .min_size(vec2(280.0, 0.0)),
                );
                ui.label(theme::hint(sp.about()));
                if r.clicked() {
                    chosen = Some(sp);
                    ui.close();
                }
            }
        });
        if let Some(sp) = chosen {
            self.set_gpu_speed(sp);
        }
    }

    fn top_density(&self, ui: &egui::Ui) -> usize {
        density_for(ui.ctx().content_rect().width(), self.mode)
    }

    fn more_menu(&mut self, ui: &mut egui::Ui) {
        let d = self.top_density(ui);
        let resp = widgets::button_sized(ui, Some(Icon::Chevron), if d >= 4 { "" } else { "More" }, Kind::Ghost, 32.0)
            .on_hover_text("Files, exports, Compare, About and the keyboard reference");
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
            if ui.add(egui::Button::new("Save configuration...").shortcut_text(crate::session::sc("S"))).clicked() {
                action = 3;
                ui.close();
            }
            if ui.add(egui::Button::new("Load configuration...").shortcut_text(crate::session::sc("L"))).clicked() {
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
            if ui.button("All keyboard shortcuts...").clicked() {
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
            1 => self.open_import(),
            7 => self.open_dialog(),
            2 => {
                if let Some(d) = crate::dialogs::FileDialog::new().pick_folder() {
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
            11 => self.open_settings(crate::settings::Section::Keyboard),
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
                self.cfg_editor.search_ui(ui, "cpu");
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
                        self.set_machine(&p);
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
                self.gpu_editor.search_ui(ui, "gpu");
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
                        if widgets::icon_button(ui, Icon::Open, "Load GPU configuration (JSON/TOML)").clicked() {
                            self.load_config();
                        }
                        if widgets::icon_button(ui, Icon::Save, "Save GPU configuration (JSON/TOML)").clicked() {
                            self.save_config();
                        }
                    });
                });
            }
        }
    }

    /// CPU parameters changed from the preset (the `sim.` run controls aside).
    pub(crate) fn cfg_changed(&self) -> usize {
        crate::config_editor::changed_params(&self.cfg_value, &self.cfg_editor.defaults)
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

    /// Save the machine of the current mode (Cmd+S, the panel's save icon).
    pub(crate) fn save_config(&mut self) {
        let gpu = self.mode == Mode::Gpu;
        let name = if gpu { "gpu_config.json" } else { "simpipe_config.json" };
        let title = if gpu { "Save the GPU configuration" } else { "Save the machine configuration" };
        let Some(p) = crate::dialogs::FileDialog::new()
            .set_title(title)
            .add_filter("JSON", &["json"])
            .add_filter("TOML", &["toml"])
            .set_file_name(name)
            .save_file()
        else {
            return;
        };
        self.save_config_to(&p);
    }

    /// Write the machine of the current mode to `p` (TOML for `.toml`, else
    /// JSON, `.json` added when the name has neither); the path written.
    pub(crate) fn save_config_to(&mut self, p: &Path) -> Option<PathBuf> {
        let p = crate::session::config_save_path(p);
        let toml = simpipe_core::hostpath::has_extension(&p, "toml");
        let text = match self.mode {
            Mode::Cpu => self.cpu_cfg().map(|c| if toml { c.to_toml() } else { c.to_json() }),
            Mode::Gpu => self.gpu_cfg().and_then(|c| {
                if toml {
                    let v = serde_json::to_value(&c).map_err(|e| e.to_string())?;
                    simpipe_core::archlib::tree_to_toml(&v)
                } else {
                    serde_json::to_string_pretty(&c).map_err(|e| e.to_string())
                }
            }),
        };
        let res = text.and_then(|t| std::fs::write(&p, t).map_err(|e| format!("{}: {e}", p.display())));
        match res {
            Ok(()) => {
                self.note_recent(&p, crate::session::RecentKind::Config);
                self.log(Level::Info, format!("configuration saved to {}", p.display()));
                self.toast(Level::Info, format!("Saved {}", crate::session::file_label(&p)));
                Some(p)
            }
            Err(e) => {
                self.log(Level::Error, format!("configuration not saved: {e}"));
                None
            }
        }
    }

    /// Load a CPU or GPU configuration or architecture file (Cmd+L, the
    /// panel's open icon).
    pub(crate) fn load_config(&mut self) {
        let Some(p) = crate::dialogs::FileDialog::new()
            .set_title("Load a configuration")
            .add_filter("Configuration (TOML/JSON)", &["toml", "json", "TOML", "JSON"])
            .pick_file()
        else {
            return;
        };
        self.load_config_path(&p);
    }

    // ---------------------------------------------------------- status bar
    #[cfg(test)]
    pub(crate) fn state_for_test(&self) -> (Color32, &'static str) {
        self.state()
    }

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
        let mut open_error = None;
        ui.horizontal_centered(|ui| {
            let (c, state) = self.state();
            widgets::icon(ui, Icon::Dot, 10.0, c);
            // As wide as the widest state of the mode, so the program name
            // keeps its place when the run pauses or finishes.
            let font = FontId::new(12.5, theme::semibold());
            let states: &[&str] = match self.mode {
                Mode::Cpu => &["Error", "Running", "Finished", "Paused", "No program"],
                Mode::Gpu => &["GPU running", "GPU paused", "GPU finished", "GPU idle"],
            };
            let w = states.iter().map(|t| widgets::text_width(ui, t, font.clone())).fold(0.0, f32::max);
            ui.allocate_ui_with_layout(vec2(w, ui.available_height()), Layout::left_to_right(Align::Center), |ui| {
                ui.set_min_width(w);
                ui.label(RichText::new(state).font(font.clone()).color(c));
            });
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
                        let r = ui
                            .add(
                                egui::Label::new(RichText::new(e).size(12.5).color(theme::ERROR)).sense(Sense::click()),
                            )
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .on_hover_text(format!("{e}\n\nClick to show it in the Events tab"));
                        if r.clicked() {
                            open_error = self.events.last_error();
                        }
                    }
                }
                Mode::Gpu => {
                    ui.label(theme::dim(&self.kernel_name));
                    sep(ui);
                    ui.label(theme::hint(&self.gpu_preset));
                }
            }
            if let Some(h) = &self.prog_hash {
                sep(ui);
                let name = h.path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
                ui.label(theme::hint(format!("Checking {name}  {:.0}%", h.fraction() * 100.0)));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(theme::hint(format!("simpipe {}", simpipe_core::VERSION)));
                if let (Mode::Cpu, Some(s)) = (self.mode, &self.snap) {
                    sep(ui);
                    // A fixed slot (it only grows during a run), so the separator keeps still.
                    let id = egui::Id::unique("kips_slot");
                    let mut slots = widgets::Slots::load(ui, id, s.cycle);
                    let body = egui::TextStyle::Body.resolve(ui.style());
                    let text = format!("{:.0} KIPS host speed", s.stats.kips);
                    let tw = widgets::text_width(ui, "88888 KIPS host speed", body.clone());
                    let w = slots.fit(0, tw, widgets::text_width(ui, &text, body));
                    slots.store(ui, id);
                    ui.allocate_ui_with_layout(
                        vec2(w, ui.available_height()),
                        Layout::right_to_left(Align::Center),
                        |ui| {
                            ui.set_min_width(w);
                            ui.label(theme::hint(text));
                        },
                    );
                }
            });
        });
        if let Some(id) = open_error {
            self.open_event(id);
        }
    }

    /// Always-visible live metrics for the current run (CPU) or launch (GPU).
    /// Every value sits right-aligned in a fixed-width slot (see
    /// [`widgets::Slots`]), so the items after it keep still as the numbers
    /// change; chips that do not fit are left out, with the ones after them.
    fn metrics_strip(&mut self, ui: &mut egui::Ui) {
        let pct = |x: f64| format!("{:.1}%", x * 100.0);
        let progress = match self.mode {
            Mode::Cpu => self.snap.as_ref().map_or(0, |s| s.cycle),
            Mode::Gpu => self.gpu_result.as_ref().map_or(0, |r| r.plan.as_ref().map_or(r.stats.cycles, |p| p.cycle)),
        };
        ui.horizontal_centered(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let id = egui::Id::unique(("metric_slots", self.mode == Mode::Cpu));
            let mut strip = Strip { full: false, slots: widgets::Slots::load(ui, id, progress) };
            match self.mode {
                Mode::Cpu => {
                    let st = self.snap.as_ref().map(|s| &s.stats);
                    // All cores combined (the only core of a single-core run).
                    let core = self.snap.as_ref().map(|s| &s.all_cores);
                    let ipc = st.map(|s| s.ipc);
                    strip.chip(
                        ui,
                        0,
                        "IPC",
                        ipc.map(fmt_ipc),
                        T_IPC,
                        theme::ACCENT,
                        "Committed instructions per cycle",
                    );
                    strip.chip(
                        ui,
                        1,
                        "CPI",
                        core.map(|c| format!("{:.3}", c.cpi)),
                        T_CPI,
                        theme::TEXT,
                        "Cycles per instruction",
                    );
                    strip.chip(
                        ui,
                        2,
                        "Cycles",
                        st.map(|s| widgets::fmt_count(s.cycles)),
                        T_COUNT,
                        theme::TEXT,
                        "Simulated cycles",
                    );
                    strip.chip(
                        ui,
                        3,
                        "Insts",
                        st.map(|s| widgets::fmt_count(s.insts)),
                        T_COUNT,
                        theme::TEXT,
                        "Committed instructions",
                    );
                    let mpki = core.map(|c| c.branch_mpki);
                    let mpki_c = if mpki.unwrap_or(0.0) > 5.0 { theme::WARN } else { theme::TEXT };
                    strip.chip(
                        ui,
                        4,
                        "Branch MPKI",
                        mpki.map(|v| format!("{v:.2}")),
                        T_MPKI,
                        mpki_c,
                        "Branch mispredictions per 1000 instructions",
                    );
                    strip.chip(
                        ui,
                        5,
                        "Pred. acc.",
                        core.map(|c| pct(c.bpred.accuracy())),
                        T_PCT,
                        theme::TEXT,
                        "Branch prediction accuracy",
                    );
                    let l1 = st.and_then(|s| s.level_miss_rate("l1d"));
                    let l1_c = if l1.unwrap_or(0.0) > 0.10 { theme::WARN } else { theme::TEXT };
                    strip.chip(ui, 6, "L1D miss", l1.map(pct), T_PCT, l1_c, "L1 data cache miss rate");
                    strip.chip(
                        ui,
                        7,
                        "L2 miss",
                        st.and_then(|s| s.level_miss_rate("l2")).map(pct),
                        T_PCT,
                        theme::TEXT,
                        "L2 cache miss rate (of L2 accesses)",
                    );
                    strip.chip(
                        ui,
                        8,
                        "Load lat.",
                        core.map(|c| fmt_latency(c.avg_load_latency)),
                        T_LAT,
                        theme::TEXT,
                        "Average load latency",
                    );
                    if core.map(|c| c.avg_rob_occupancy > 0.0).unwrap_or(false) {
                        strip.chip(
                            ui,
                            9,
                            "ROB occ.",
                            core.map(|c| format!("{:.0}", c.avg_rob_occupancy)),
                            T_ROB,
                            theme::TEXT,
                            "Average reorder-buffer occupancy",
                        );
                    }
                    if let Some(c) = core {
                        let slots = c.topdown.slots.max(1) as f64;
                        strip.chip(
                            ui,
                            10,
                            "Retiring",
                            Some(pct(c.topdown.retiring as f64 / slots)),
                            T_PCT,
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
                    strip.chip(
                        ui,
                        0,
                        "IPC",
                        st.map(|s| format!("{:.2}", s.ipc)),
                        T_GPU_IPC,
                        theme::ACCENT,
                        if mimd {
                            "Thread instructions issued per cycle (all CUs)"
                        } else {
                            "SG instructions per cycle (all CUs)"
                        },
                    );
                    strip.chip(
                        ui,
                        1,
                        "Cycles",
                        st.map(|s| widgets::fmt_count(s.cycles)),
                        T_COUNT,
                        theme::TEXT,
                        "Kernel cycles",
                    );
                    strip.chip(
                        ui,
                        2,
                        if mimd { "Issued" } else { "SG insts" },
                        st.map(|s| widgets::fmt_count(s.warp_insts)),
                        T_COUNT,
                        theme::TEXT,
                        if mimd {
                            "Instructions issued by the MIMD cores"
                        } else {
                            "Sub-Group (SG) instructions issued"
                        },
                    );
                    strip.chip(
                        ui,
                        3,
                        "Occupancy",
                        st.map(|s| pct(s.achieved_occupancy)),
                        T_PCT,
                        theme::TEXT,
                        "Achieved occupancy (average active SGs / maximum)",
                    );
                    if mimd {
                        strip.chip(
                            ui,
                            4,
                            "Core util.",
                            st.map(|s| pct(s.issue_utilization)),
                            T_PCT,
                            theme::TEXT,
                            "Issue slots of the MIMD cores that issued an instruction",
                        );
                    } else {
                        strip.chip(
                            ui,
                            4,
                            "SIMD eff.",
                            st.map(|s| pct(s.simd_efficiency)),
                            T_PCT,
                            theme::TEXT,
                            "Average active lanes per SG instruction",
                        );
                    }
                    strip.chip(
                        ui,
                        5,
                        "Coalescing",
                        st.map(|s| pct(s.coalescing_efficiency)),
                        T_PCT,
                        theme::TEXT,
                        "Requested bytes / transferred bytes",
                    );
                    strip.chip(
                        ui,
                        6,
                        "L1 hit",
                        st.map(|s| pct(s.l1_hit_rate)),
                        T_PCT,
                        theme::TEXT,
                        "L1 data cache hit rate",
                    );
                    strip.chip(
                        ui,
                        7,
                        "L2 hit",
                        st.map(|s| pct(s.l2_hit_rate)),
                        T_PCT,
                        theme::TEXT,
                        "L2 cache hit rate",
                    );
                }
            }
            strip.slots.store(ui, id);
        });
    }

    fn toasts(&mut self, ctx: &egui::Context) {
        self.toasts.retain(|t| t.born.elapsed().as_secs_f32() < 6.0);
        // Exported images show the app, not its notifications.
        if self.toasts.is_empty() || self.export.busy() {
            return;
        }
        let mut dismiss = None;
        let mut open = None;
        let mut rects = Vec::new();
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
                    let mut closed = false;
                    let frame = egui::Frame::new()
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
                                    closed = true;
                                }
                            });
                        });
                    rects.push((i, frame.response.rect));
                    // A toast of an event opens it in the Events tab.
                    if let Some(id) = t.event {
                        let r = ui.interact(frame.response.rect, ui.scope_id().with(("toast", i)), Sense::click());
                        let r =
                            r.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Show in the Events tab");
                        if r.clicked() && !closed {
                            open = Some((i, id));
                        }
                    }
                    ui.add_space(8.0);
                }
            });
        for (i, r) in rects {
            self.marks.insert(format!("toast:{i}"), r);
        }
        if let Some(i) = dismiss {
            self.toasts.remove(i);
        } else if let Some((i, id)) = open {
            self.toasts.remove(i);
            self.open_event(id);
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
        // The Events tab carries a badge with the warnings and errors not seen yet.
        let badge = self.events.badge().filter(|_| self.tab != Tab::Events);
        let badge_w = badge.as_ref().map_or(0.0, |(t, _)| crate::events::badge_width(ui, t) + 6.0);
        let widths: Vec<f32> = tabs
            .iter()
            .map(|t| {
                let w = ui.painter().layout_no_wrap(t.label().to_string(), font.clone(), theme::TEXT).size().x;
                w + if *t == Tab::Events { badge_w } else { 0.0 }
            })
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
            match (&badge, t) {
                (Some((text, bc)), Tab::Events) => {
                    // The label and its badge, centred together.
                    let lr = ui.painter().text(
                        r.center() - vec2(badge_w / 2.0, 2.0),
                        Align2::CENTER_CENTER,
                        t.label(),
                        font.clone(),
                        c,
                    );
                    crate::events::paint_badge(ui.painter(), pos2(lr.right() + 6.0, lr.center().y), text, *bc);
                }
                _ => {
                    ui.painter().text(r.center() - vec2(0.0, 2.0), Align2::CENTER_CENTER, t.label(), font.clone(), c);
                }
            }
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
            // A badge of a tab in the menu shows on the menu's button.
            if let (Some((_, bc)), true) = (&badge, hidden.contains(&Tab::Events)) {
                let at = pill.right_top() + vec2(-3.0, 3.0);
                ui.painter().circle(at, 3.5, *bc, Stroke::new(1.5, theme::BG));
            }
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
            let ax = ui.ctx().animate_value_with_time(id.with("x"), r.left(), theme::motion(0.18));
            let aw = ui.ctx().animate_value_with_time(id.with("w"), r.width(), theme::motion(0.18));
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
                    BannerField::num("", format!("{:.1}", self.elapsed_run()), " s").like("888.8"),
                    BannerField::num("", widgets::fmt_sep(s.cycle), " cycles").like(T_SEP),
                    BannerField::num("", widgets::fmt_sep(st.insts), " instructions").like(T_SEP),
                    BannerField::num("IPC ", fmt_ipc(st.ipc), "").like(T_IPC),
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
                        // Paused, the numbers do not change: the sentence
                        // flows (fixed slots are for a running banner).
                        BannerField::num("cycle ", widgets::fmt_sep(s.cycle), ""),
                        BannerField::num("", widgets::fmt_sep(st.insts), " instructions"),
                        BannerField::num("IPC ", fmt_ipc(st.ipc), ""),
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
            let gpu_home = self.mode == Mode::Gpu;
            let (title, intro, button, formats) = if gpu_home {
                (
                    "Simulate a GPU kernel in seconds",
                    "Pick a kernel below. It opens in the Kernel tab with its launch ready; Launch runs it and the GPU \
                     views fill in: occupancy, the CU pipelines, memory traffic and the timeline.",
                    "Open GPU kernel...",
                    "SIMT assembly, OpenCL C, SPIR-V or a launch plan. You can also drop a file here.",
                )
            } else {
                (
                    "Simulate a processor in seconds",
                    "Pick a program below. It loads, starts running at a watchable speed, and every view fills in live: \
                     the pipeline diagram, top-down analysis, caches and branch prediction.",
                    "Open program...",
                    "ELF (RISC-V or x86-64), RISC-V assembly, a checkpoint or a gem5 trace. You can also drop a file here.",
                )
            };
            ui.label(RichText::new(title).family(theme::semibold()).size(26.0).color(theme::TEXT));
            ui.label(RichText::new(intro).size(14.5).color(theme::TEXT_2));
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if widgets::button_sized(ui, Some(Icon::Open), button, Kind::Primary, 34.0).clicked() {
                    open = true;
                }
                ui.add(egui::Label::new(theme::hint(formats)).wrap());
            });
            ui.add_space(16.0);
            let gpu = self.mode == Mode::Gpu;
            let all = self.catalog.clone();
            for g in Group::ALL {
                // x86-64 builds of the benchmarks stay in the menu, but for CoreMark and Dhrystone.
                let items: Vec<Entry> = catalog::for_mode(&all, gpu, g)
                    .into_iter()
                    .filter(|e| !(g == Group::Benchmark && e.isa != "RISC-V" && e.title != "CoreMark" && e.title != "Dhrystone 2.1"))
                    .filter(|e| !(g == Group::Parallel && e.isa != "RISC-V"))
                    .cloned()
                    .collect();
                if items.is_empty() {
                    continue;
                }
                ui.label(theme::caption(g.title()));
                if g == Group::Benchmark {
                    ui.label(theme::hint("CoreMark, Dhrystone and Embench-IoT, prebuilt as static Linux binaries (sources in examples/third_party)."));
                }
                if g == Group::Parallel {
                    ui.label(theme::hint("One process, several threads: starting one turns on multithreaded simulation with a core per thread."));
                }
                if g == Group::Mine {
                    ui.label(theme::hint("Programs you imported with a description. Right-click one to edit or remove it."));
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
                            let r = example_card(ui, e, cw).on_hover_ui(|ui| catalog::tooltip_ui(ui, &all, e));
                            self.marks.insert(format!("card:{}:{}", e.title, e.isa), r.rect);
                            self.saved_row_menu(&r, e);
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
            self.launch_entry(&e, self.session.settings.autorun);
            if !e.is_gpu() {
                self.tab = if to_pipeline { Tab::Pipeline } else { Tab::Dashboard };
            }
        }
        if open {
            self.open_import();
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
                let mut d = if self.wizard.gpu {
                    crate::dialogs::FileDialog::new()
                        .set_title("Choose a GPU kernel to import")
                        .add_filter("GPU kernel or launch plan", &["simt", "cl", "spv", "toml"])
                        .add_filter("Any file", &["*"])
                } else {
                    crate::dialogs::FileDialog::new()
                        .set_title("Choose a program to import")
                        .add_filter(
                            "All supported",
                            &["s", "S", "asm", "o", "elf", "csv", "rv64", "x86", "bin", "ckpt"],
                        )
                        .add_filter("Executables, objects and checkpoints", &["*"])
                        .add_filter("RISC-V assembly", &["s", "S", "asm"])
                        .add_filter("gem5 CSV trace", &["csv"])
                };
                if let Some(dir) = &self.wizard.last_dir {
                    d = d.set_directory(dir);
                }
                if let Some(p) = d.pick_file() {
                    self.wizard.set_file(&p);
                    self.wizard.go(1, true);
                }
            }
            WizardAction::BrowseStdin => {
                let mut d = crate::dialogs::FileDialog::new().set_title("Choose the program's standard input");
                if let Some(dir) = &self.wizard.last_dir {
                    d = d.set_directory(dir);
                }
                if let Some(p) = d.pick_file() {
                    self.wizard.stdin = p.display().to_string();
                }
            }
            WizardAction::BrowseDir => {
                let mut d = crate::dialogs::FileDialog::new().set_title("Choose a directory of gem5 traces");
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

    /// Load what the wizard configured, and optionally start it; save it
    /// into "Your programs" when asked.
    pub(crate) fn wizard_apply(&mut self, run: bool) {
        let (Some(src), Some(ins)) = (self.wizard.source.clone(), self.wizard.inspection.clone()) else { return };
        self.drop_entry_overrides();
        let file_name = src.name();
        let name = match self.wizard.name.trim() {
            "" => file_name.clone(),
            n => n.to_string(),
        };
        let spec = match self.wizard.run_spec() {
            Ok(s) => s,
            Err(e) => return self.toast(Level::Error, e),
        };
        if ins.kind.is_gpu() {
            let ImportSource::File(path) = &src else { return };
            self.ocl.opening(crate::opencl_ui::Reopen::Path(path.to_path_buf()));
            match crate::programs::load_gpu_file(path, None) {
                Ok(mut g) => {
                    let gp = self.wizard.gpu_preset.clone();
                    if gp != self.gpu_preset && g.preset.is_none() {
                        self.set_gpu_preset(&gp);
                    }
                    g.name = name.clone();
                    self.open_gpu_program(g);
                    self.tab = Tab::Launch;
                    self.note_recent(path, crate::session::RecentKind::Program);
                    let saved = self.wizard.save.then(|| self.save_from_wizard()).flatten();
                    if run && self.kernel.is_ok() {
                        self.launch_gpu();
                        self.tab = Tab::GpuDashboard;
                    }
                    self.wizard.close();
                    self.toast(Level::Info, imported_note(&name, saved.is_some()));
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
                self.arch_file = None;
                self.cfg_editor.defaults = serde_json::to_value(&c).unwrap_or_default();
                self.cfg_value = serde_json::to_value(ui_cpu_defaults(c)).unwrap_or_default();
            }
        }
        let w = &self.wizard;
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
        // argv[0] is the file's name (as the CLI gives it), whatever the
        // program is called in the menu.
        let mut args = vec![file_name.clone()];
        args.extend(w.argv());
        let small = w.dry_insts().map(|n| n <= 2_000_000).unwrap_or(ins.kind == ImportKind::Asm);
        let source = match &src {
            ImportSource::Pasted(t) => {
                Source::Program { prog: Program::RiscvAsm(t.clone()), name: name.clone(), args, io: spec }
            }
            ImportSource::File(p) if ins.kind == ImportKind::Trace => {
                Source::Trace { path: p.to_string_lossy().into_owned() }
            }
            ImportSource::File(p) => match Program::from_file(&p.to_string_lossy()) {
                Ok(prog) => Source::Program { prog, name: name.clone(), args, io: spec },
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
        let saved = self.wizard.save.then(|| self.save_from_wizard()).flatten();
        self.wizard.close();
        self.set_speed(if watch { crate::wizard::WATCH_SPEED } else { 0 });
        let note = imported_note(&name, saved.is_some());
        if run && sampling {
            if self.start(Start::Sampled) {
                self.tab = Tab::Dashboard;
                self.toast(Level::Info, format!("Sampling {name}: the estimate appears when the run completes"));
            }
        } else if run {
            if !self.start(Start::Run) {
                return;
            }
            self.tab = if small && watch { Tab::Pipeline } else { Tab::Dashboard };
            self.toast(Level::Info, if saved.is_some() { note } else { format!("Running {name}") });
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

/// The toast after an import.
fn imported_note(name: &str, saved: bool) -> String {
    if saved {
        format!("Imported {name}; saved to Your programs")
    } else {
        format!("Imported {name}")
    }
}

pub(crate) const YOSSI_URL: &str = "https://www.linkedin.com/in/yossi-eni-b2aa96133/";

pub(crate) const CITE_APA: &str =
    "Leon, D., & Eni, Y. (2026). simpipe: A Fast, Flexible and Accurate CPU/GPU Micro-architecture \
                        Simulator (Version 0.1.9) [Computer software]. https://github.com/leondavi/simpipe";

pub(crate) const CITE_BIBTEX: &str = "@software{leon_simpipe_2026,
  author  = {Leon, David and Eni, Yossi},
  title   = {simpipe: A Fast, Flexible and Accurate {CPU/GPU}
             Micro-architecture Simulator},
  year    = {2026},
  version = {0.1.9},
  url     = {https://github.com/leondavi/simpipe},
  license = {GPL-3.0-or-later}
}";

pub(crate) fn gpu_preset_desc(n: &str) -> String {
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

// --------------------------------------------------------- live statistics
// Templates of the widest realistic value of each live statistic, which size
// its fixed-width slot (the values are monospace, so digits do not jitter).
/// CPU IPC: up to 88.888 (64 four-wide cores stay below it).
pub(crate) const T_IPC: &str = "88.888";
/// CPI: up to 88.888 (a run stalled on memory early on may widen it once).
pub(crate) const T_CPI: &str = "88.888";
/// Counts in [`widgets::fmt_count`]: up to 999.99M, or 999.99G.
pub(crate) const T_COUNT: &str = "888.88M";
pub(crate) const T_PCT: &str = "100.0%";
pub(crate) const T_MPKI: &str = "888.88";
pub(crate) const T_LAT: &str = "888.8 cyc";
pub(crate) const T_ROB: &str = "8888";
/// GPU IPC: up to 888.88 (all CUs).
pub(crate) const T_GPU_IPC: &str = "888.88";
/// Cycles with thousands separators: up to 9,999,999 (longer runs widen it once).
pub(crate) const T_SEP: &str = "8,888,888";

/// Font size of the metrics strip's values.
const STRIP_VALUE: f32 = 13.0;

fn fmt_ipc(v: f64) -> String {
    format!("{v:.3}")
}

fn fmt_latency(v: f64) -> String {
    format!("{v:.1} cyc")
}

/// Width of a stat pill's value `text`.
fn pill_w(ui: &egui::Ui, text: &str) -> f32 {
    widgets::text_width(ui, text, FontId::monospace(widgets::PILL_VALUE_FONT))
}

/// Width of a metrics-strip value `text`.
fn strip_w(ui: &egui::Ui, text: &str) -> f32 {
    widgets::text_width(ui, text, FontId::monospace(STRIP_VALUE))
}

/// The metrics strip being laid out: its fixed slots, and whether it is full.
struct Strip {
    full: bool,
    slots: widgets::Slots,
}

impl Strip {
    /// A caption and its value in slot `i`, right-aligned in a fixed width
    /// sized from `template`. A chip that does not fit is left out, with
    /// the ones after it (never overlapping).
    #[allow(clippy::too_many_arguments)]
    fn chip(
        &mut self,
        ui: &mut egui::Ui,
        i: usize,
        label: &str,
        value: Option<String>,
        template: &str,
        color: Color32,
        tip: &str,
    ) {
        let v = value.unwrap_or_else(|| "-".to_string());
        let cap = theme::caption(label);
        let cap_w = egui::WidgetText::from(cap.clone())
            .into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Body)
            .size()
            .x;
        let (tw, vw) = (strip_w(ui, template), strip_w(ui, &v));
        let need = cap_w + self.slots.need(i, tw, vw) + ui.spacing().item_spacing.x * 2.0;
        self.full |= ui.available_width() < need;
        if self.full {
            return;
        }
        let w = self.slots.fit(i, tw, vw);
        ui.label(cap).on_hover_text(tip);
        widgets::fixed_slot(ui, w, |ui| {
            ui.label(RichText::new(&v).monospace().size(STRIP_VALUE).color(color)).on_hover_text(tip);
        });
        ui.add_space(14.0);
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
/// The CPU transport (step unit, speed) is wider than the GPU one, so the
/// CPU bar tightens at larger widths.
fn density_for(w: f32, mode: Mode) -> usize {
    let steps: [f32; 4] = match mode {
        Mode::Cpu => TOP_STEPS_CPU,
        Mode::Gpu => TOP_STEPS_GPU,
    };
    steps.iter().position(|&s| w >= s).unwrap_or(4)
}

/// The narrowest window (points) of top-bar densities 0 to 3: the widest
/// transport of each density (Run again, the longest speed name) fits with
/// the group spacing before the Settings button and the More menu
/// (`the_more_menu_keeps_clear_of_the_transport`).
const TOP_STEPS_CPU: [f32; 4] = [1356.0, 1280.0, 1092.0, 972.0];
const TOP_STEPS_GPU: [f32; 4] = [1280.0, 1160.0, 1072.0, 924.0];

/// The space between groups of the top bar (and the least between the
/// transport and the More menu) at density `d`.
fn top_group_gap(d: usize) -> f32 {
    if d < 3 {
        14.0
    } else {
        6.0
    }
}

/// A field-like button: caption on top, value below, chevron on the right.
pub(crate) fn picker_button(ui: &mut egui::Ui, value: &str, caption: &str, width: f32) -> egui::Response {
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
        "SIMT" | "OpenCL" | "SPIR-V" | "plan" => theme::ACCENT_2,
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
    // One line of the description, cut at a word with an ellipsis.
    let mut job = egui::text::LayoutJob::single_section(
        e.about.clone(),
        egui::TextFormat::simple(FontId::proportional(11.5), theme::TEXT_3),
    );
    job.wrap = egui::text::TextWrapping {
        max_width: w - 20.0,
        max_rows: 1,
        break_anywhere: false,
        overflow_character: Some('\u{2026}'),
    };
    let g = ui.fonts_mut(|f| f.layout_job(job));
    p.galley(r.left_bottom() + vec2(10.0, -5.0 - g.size().y), g, theme::TEXT_3);
    let g = ui.painter().layout_no_wrap(e.isa.to_string(), FontId::new(10.5, theme::semibold()), isa_color(e.isa));
    p.galley(pos2(r.right() - g.size().x - 10.0, r.top() + 8.0), g, isa_color(e.isa));
    resp
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.drain_events();
        self.arch_ingest();
        self.drive_shots(&ctx);
        // Marks from the previous frame drive the scripted demo cursor.
        self.drive_video(&ctx);
        self.marks.clear();
        self.session_frame(&ctx);
        self.compare_poll();
        self.hash_poll(&ctx);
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
                let tab = self.tab;
                if self.py_tab_note(ui, tab) {
                    return;
                }
                match self.tab {
                    Tab::Home => self.home(ui),
                    Tab::Dashboard => self.dashboard(ui),
                    Tab::Pipeline => self.pipeline_tab(ui),
                    Tab::Code => self.code_tab(ui),
                    Tab::Registers => self.registers_tab(ui),
                    Tab::Memory => self.memory_tab(ui),
                    Tab::Console => self.console_tab(ui),
                    Tab::Events => self.events_tab(ui),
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
        self.python_sheet(&ctx);
        self.python_trust_sheet(&ctx);
        self.opencl_sheet(&ctx);
        self.import_sheet(&ctx);
        self.programs_sheets(&ctx);
        self.launch_issue_sheet(&ctx);
        let act = self.wizard.show(&ctx);
        self.wizard_action(act);
        if std::mem::take(&mut self.wizard.opencl_setup) {
            self.ocl.reopen = Some(crate::opencl_ui::Reopen::Wizard);
            self.ocl_needed();
        }
        self.toasts(&ctx);
        if self.running || self.gpu_busy || self.sweep.running || self.compare.busy() || !self.reg_changed.is_empty() {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        self.save_session(storage);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.shutdown();
    }

    fn persist_egui_memory(&self) -> bool {
        !self.session.capture
    }
}

impl App {
    /// Stop the background work before the process ends. Threads that only
    /// compute end with the process; a run in the Python environment and
    /// the Python-mode installer own child processes, so they are stopped
    /// (their children killed, a half-made environment removed) first. Takes
    /// at most a few seconds, and nothing when nothing runs.
    pub(crate) fn shutdown(&mut self) {
        self.sweep.cancel();
        self.compare_stop(None);
        if let Some(h) = &self.prog_hash {
            h.cancel();
        }
        if let Some(d) = &self.wizard.dry {
            d.cancel();
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let asked = self.worker.tx.send(worker::Cmd::Shutdown(tx)).is_ok();
        self.py_shutdown(worker::SHUTDOWN_WAIT);
        self.ocl_shutdown(worker::SHUTDOWN_WAIT);
        if asked {
            let _ = rx.recv_timeout(worker::SHUTDOWN_WAIT + std::time::Duration::from_secs(1));
        }
    }
}

/// Whether a GPU event of launch `epoch` belongs to the current launch.
pub(crate) fn gpu_event_current(busy: bool, current: u64, epoch: u64) -> bool {
    busy && epoch == current
}

/// One item of the status banner: a number shown in a fixed-width slot, or plain text.
struct BannerField {
    pre: &'static str,
    value: String,
    post: &'static str,
    numeric: bool,
    /// The widest realistic value, which sizes the slot of a live number.
    template: &'static str,
}

impl BannerField {
    fn num(pre: &'static str, value: String, post: &'static str) -> Self {
        BannerField { pre, value, post, numeric: true, template: "" }
    }
    fn text(value: String) -> Self {
        BannerField { pre: "", value, post: "", numeric: false, template: "" }
    }
    /// A live number whose slot starts as wide as `template`.
    fn like(self, template: &'static str) -> Self {
        BannerField { template, ..self }
    }
}

/// Slot widths remembered between frames so the banner text never shifts.
#[derive(Clone, Default)]
struct BannerSlots {
    title: String,
    cycle: u64,
    widths: Vec<f32>,
}

/// The tooltip of a menu row, beside the menu (on its right, or on its left
/// near the screen's right edge) and level with the row, so it never covers
/// the rows below. `menu_x` is the menu's horizontal extent; `always` shows
/// it without hover (keyboard focus).
fn beside_menu(row: &egui::Response, menu_x: egui::Rangef, always: bool) -> egui::Tooltip<'static> {
    const SIDES: [egui::RectAlign; 1] = [egui::RectAlign::LEFT_START];
    let mut t = if always { egui::Tooltip::for_widget(row) } else { egui::Tooltip::for_enabled(row) };
    let anchor = Rect::from_x_y_ranges(menu_x, row.rect.y_range());
    t.popup = t.popup.anchor(anchor).align(egui::RectAlign::RIGHT_START).align_alternatives(&SIDES).gap(6.0);
    t
}

/// Lay out the banner fields. Numbers use the monospace font. Live numbers
/// (with a template) sit right-aligned in slots that only grow, so labels and
/// separators keep their place while the values change; the slots reset when
/// the banner state changes or the run restarts. Other numbers take their own
/// width, so a still banner reads as one sentence.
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
        if f.template.is_empty() {
            slots.widths[i] = 0.0;
        } else {
            slots.widths[i] = slots.widths[i].max(widgets::text_width(ui, f.template, mono.clone()));
        }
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

    /// The live statistics sit in fixed slots sized from templates: every
    /// realistic value fits its slot, so the bars keep still as values change.
    #[test]
    fn stat_slots_fit_every_realistic_value() {
        let ctx = egui::Context::default();
        theme::apply(&ctx);
        ctx.run_ui(RawInput::default(), |_| {}).textures_delta.clear();
        let mut out = ctx.run_ui(RawInput::default(), |ui| {
            let check = |what: &str, template: &str, values: Vec<String>| {
                for (w, f) in [(strip_w as fn(&egui::Ui, &str) -> f32, "strip"), (pill_w, "pill")] {
                    let slot = w(ui, template);
                    for v in &values {
                        assert!(w(ui, v) <= slot + 0.01, "{what} ({f}): {v:?} is wider than the slot of {template:?}");
                    }
                }
            };
            let f = |xs: &[f64], fmt: fn(f64) -> String| xs.iter().map(|&x| fmt(x)).collect::<Vec<_>>();
            check("IPC", T_IPC, f(&[0.0, 0.5, 4.0, 9.999, 63.999], fmt_ipc));
            check("CPI", T_CPI, f(&[0.25, 1.0, 12.5, 99.999], |x| format!("{x:.3}")));
            let counts = [0u64, 7, 9_999, 10_000, 999_949, 1_000_000, 123_456_789, 999_994_999, 999_994_999_999];
            check("count", T_COUNT, counts.iter().map(|&n| widgets::fmt_count(n)).collect());
            check("percentage", T_PCT, f(&[0.0, 0.0004, 0.5, 0.9999, 1.0], |x| format!("{:.1}%", x * 100.0)));
            check("MPKI", T_MPKI, f(&[0.0, 5.5, 99.99, 999.99], |x| format!("{x:.2}")));
            check("load latency", T_LAT, f(&[0.0, 4.0, 250.5, 999.94], fmt_latency));
            check("ROB occupancy", T_ROB, f(&[0.0, 56.0, 512.0, 9_999.0], |x| format!("{x:.0}")));
            check("GPU IPC", T_GPU_IPC, f(&[0.0, 1.83, 55.48, 999.99], |x| format!("{x:.2}")));
            let cycles = [0u64, 1_329, 1_463_078, 9_999_999];
            check("cycles", T_SEP, cycles.iter().map(|&n| widgets::fmt_sep(n)).collect());
            check("elapsed", "888.8", f(&[0.0, 12.3, 999.9], |x| format!("{x:.1}")));
            // A slot only grows during a run, and starts over with a new one.
            let id = egui::Id::unique("slots_test");
            let mut s = widgets::Slots::load(ui, id, 10);
            assert_eq!(s.fit(0, 50.0, 20.0), 50.0);
            assert_eq!(s.fit(0, 50.0, 70.0), 70.0, "a longer value widens the slot");
            s.store(ui, id);
            let mut s = widgets::Slots::load(ui, id, 20);
            assert_eq!(s.fit(0, 50.0, 20.0), 70.0, "it stays wide during the run");
            s.store(ui, id);
            let mut s = widgets::Slots::load(ui, id, 5);
            assert_eq!(s.fit(0, 50.0, 20.0), 50.0, "a new run starts over");
        });
        out.textures_delta.clear();
    }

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

    /// Drain the worker's events until the launch shows cycle `want` (or 20
    /// seconds pass); returns the cycle shown.
    fn wait_gpu_cycle(app: &mut App, want: u64) -> u64 {
        let deadline = Instant::now() + std::time::Duration::from_secs(20);
        loop {
            app.drain_events();
            let c = app.gpu_result.as_ref().map(|r| r.stats.cycles);
            if c == Some(want) || Instant::now() > deadline {
                return c.unwrap_or(u64::MAX);
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// saxpy.simt with the arguments its `.params` line declares: buffers
    /// x and y, scalars n and a.
    fn load_saxpy(app: &mut App) {
        app.kernel_src = include_str!("../../../examples/gpu/saxpy.simt").to_string();
        app.buffers = vec![
            BufSpec { ty: BufType::F32, count: 4096, init: "iota".into() },
            BufSpec { ty: BufType::F32, count: 4096, init: "ones".into() },
        ];
        app.scalars = "4096 2.0".into();
    }

    /// With one cycle per step, every Step advances exactly one cycle: from
    /// no launch, after a restart, and after running and pausing.
    #[test]
    fn gpu_step_with_one_cycle_per_step() {
        let (mut app, _ctx) = app();
        app.mode = Mode::Gpu;
        load_saxpy(&mut app);
        app.set_gpu_chunk(1);
        // Step from nothing: a paused launch at 0, then exactly 1 cycle.
        app.gpu_step();
        assert!(app.gpu_busy && app.gpu_started && !app.gpu_running);
        assert_eq!(wait_gpu_cycle(&mut app, 1), 1, "first step");
        for k in 2..=5u64 {
            app.gpu_step();
            assert_eq!(wait_gpu_cycle(&mut app, k), k, "step {k}");
        }
        // Reset: a fresh launch at cycle 0, offering Launch.
        app.gpu_restart();
        assert!(app.gpu_busy && !app.gpu_started && !app.gpu_running);
        assert_eq!(wait_gpu_cycle(&mut app, 0), 0, "restart shows cycle 0");
        app.gpu_step();
        assert_eq!(wait_gpu_cycle(&mut app, 1), 1, "first step after restart");
        // Run, pause, then step: one more cycle after the pause point.
        app.set_gpu_speed(worker::GpuSpeed::Watch);
        app.gpu_toggle();
        assert!(app.gpu_running);
        std::thread::sleep(std::time::Duration::from_millis(350));
        app.gpu_toggle();
        assert!(!app.gpu_running);
        std::thread::sleep(std::time::Duration::from_millis(300));
        app.drain_events();
        let at = app.gpu_result.as_ref().unwrap().stats.cycles;
        assert!(at > 1, "Watch speed advanced ({at})");
        assert!(!app.gpu_running, "paused after the pause snapshot");
        app.gpu_step();
        assert_eq!(wait_gpu_cycle(&mut app, at + 1), at + 1, "step after pause from {at}");
    }

    /// Until the first WGs issue (kernel launch plus WG launch latency) the
    /// app says the launch is starting, and the Step menu's entry jumps
    /// there in one step, keeping the chosen cycles per step.
    #[test]
    fn gpu_launch_overhead_is_announced_and_skippable() {
        let (mut app, _ctx) = app();
        app.mode = Mode::Gpu;
        load_saxpy(&mut app);
        assert_eq!(app.gpu_first_issue_pending(), None, "no launch");
        app.set_gpu_chunk(1);
        app.gpu_step();
        assert_eq!(wait_gpu_cycle(&mut app, 1), 1);
        let cfg = app.gpu_cfg().unwrap();
        let first = (cfg.kernel_launch_latency + cfg.block_launch_latency) as u64;
        assert_eq!(app.gpu_first_issue_pending(), Some(first));
        app.gpu_step_to_first_issue();
        assert_eq!(wait_gpu_cycle(&mut app, first), first);
        assert_eq!(app.gpu_first_issue_pending(), None, "the first WGs issue now");
        assert_eq!(app.gpu_chunk, 1);
        app.gpu_step();
        assert_eq!(wait_gpu_cycle(&mut app, first + 1), first + 1, "one cycle per step again");
        let issued = app.gpu_result.as_ref().unwrap().stats.warp_insts;
        assert!(issued > 0, "SGs issue from cycle {first}");
    }

    #[test]
    fn a_restarted_gpu_launch_waits_at_cycle_0_and_offers_launch() {
        let (mut app, _ctx) = app();
        app.mode = Mode::Gpu;
        app.launch_gpu_with(true);
        assert!(app.gpu_busy && app.gpu_started);
        app.gpu_restart();
        // A fresh launch is prepared but nobody ran or stepped it yet: the
        // transport offers "Launch", not "Resume".
        assert!(app.gpu_busy, "the restart prepares a launch at cycle 0");
        assert!(!app.gpu_started && !app.gpu_running);
        app.gpu_toggle();
        assert!(app.gpu_started && app.gpu_running);
        app.gpu_toggle();
        assert!(app.gpu_started && !app.gpu_running, "pausing a started launch offers Resume");
    }

    #[test]
    fn a_launch_assembles_an_edited_kernel() {
        let (mut app, _ctx) = app();
        app.mode = Mode::Gpu;
        app.kernel_src = include_str!("../../../examples/gpu/saxpy.simt").to_string();
        assert_ne!(app.kernel_src, app.gpu_assembled_src);
        // saxpy takes x, y, n, a.
        app.buffers.truncate(2);
        app.scalars = "4096 2.0".into();
        app.launch_gpu_with(false);
        assert_eq!(app.kernel.as_ref().map(|k| k.name.as_str()), Ok("saxpy"));
        assert_eq!(app.kernel_src, app.gpu_assembled_src);
        assert!(app.gpu_busy && !app.gpu_started);
        app.gpu_restart();
        // A source with an error launches nothing.
        let (mut app, _ctx) = self::app();
        app.mode = Mode::Gpu;
        app.kernel_src = ".kernel broken\n    not_an_instruction r0\n".to_string();
        app.launch_gpu_with(true);
        assert!(app.kernel.is_err() && !app.gpu_busy);
    }

    /// One frame of the whole app in a window of `size` points.
    fn frame(app: &mut App, ctx: &egui::Context, size: Vec2, events: Vec<Event>) {
        let input = RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)), events, ..Default::default() };
        let mut f = eframe::Frame::_new_kittest();
        // The textures (the font atlas) have no renderer here: drop them
        // explicitly, as epaint asks in builds with debug assertions.
        let mut out = ctx.run_ui(input, |ui| eframe::App::ui(app, ui, &mut f));
        out.textures_delta.clear();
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
        for mode in [Mode::Cpu, Mode::Gpu] {
            assert_eq!(density_for(1600.0, mode), 0);
            assert_eq!(density_for(1100.0, mode), 2);
            assert_eq!(density_for(800.0, mode), 4);
            let d: Vec<usize> = (700..2000).step_by(10).map(|w| density_for(w as f32, mode)).collect();
            assert!(d.windows(2).all(|p| p[0] >= p[1]), "density never grows with the width");
        }
        assert_eq!(density_for(1280.0, Mode::Cpu), 1);
        assert_eq!(density_for(1280.0, Mode::Gpu), 0);
        assert_eq!(density_for(940.0, Mode::Gpu), 3);
    }

    /// The transport's last button (reset) and the More menu keep the bar's
    /// group spacing at every width and density, in both modes, with the
    /// widest labels (Run again, the longest speed).
    #[test]
    fn the_more_menu_keeps_clear_of_the_transport() {
        let (mut a, ctx) = app();
        let size = vec2(1600.0, 900.0);
        a.load_demo(0);
        a.toggle_run();
        until(&mut a, &ctx, size, |a| a.snap.as_ref().is_some_and(|s| s.done));
        let longest = (0..SPEEDS.len()).max_by_key(|&i| SPEEDS[i].label.len()).unwrap();
        a.select_speed(longest);
        let mut worst = Vec::new();
        for mode in [Mode::Cpu, Mode::Gpu] {
            a.mode = mode;
            a.tab = if mode == Mode::Cpu { Tab::Dashboard } else { Tab::GpuDashboard };
            for w in (720..=1920).step_by(4) {
                let size = vec2(w as f32, 800.0);
                frame(&mut a, &ctx, size, vec![]);
                frame(&mut a, &ctx, size, vec![]);
                // Settings is the leftmost control of the right-hand group.
                let (reset, more, gear) = (a.marks["reset"], a.marks["more"], a.marks["settings"]);
                let d = density_for(w as f32, mode);
                assert!(
                    gear.right() <= more.left() + 0.01 && gear.right() > more.left() - 3.0,
                    "Settings sits beside More: {mode:?} {w}: {gear:?} {more:?}"
                );
                assert!(more.right() <= w as f32 + 0.5, "More stays in the window at {w}");
                let gap = gear.left() - reset.right();
                if gap + 0.5 < top_group_gap(d) {
                    worst.push(format!("{mode:?} {w} d{d}: gap {gap:.1}"));
                }
            }
        }
        assert!(worst.is_empty(), "Settings and More crowd the transport:\n{}", worst.join("\n"));
    }
}
