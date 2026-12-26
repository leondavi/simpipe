//! Settings > Python components: the opt-in, its consent sheet, the
//! install flow (on a worker thread, with progress and cancel), and turning
//! the mode off with an offer to remove the environment.
//!
//! Nothing here runs unless the user ticks the box: the app reads one small
//! state file when the Settings window opens, and starts no process.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use eframe::egui::{self, pos2, vec2, CornerRadius, Margin, Rect, RichText, Sense, Stroke};
use simpipe_core::pymode::{self, EnableOpts, FindError, PyModeState, Step, SystemPython};

use crate::app::{App, Level};
use crate::theme;
use crate::widgets::{self, Icon, Kind};

impl App {
    /// Screenshot mode: put Settings > Python components into state `k` of
    /// [`crate::shots::PY_SHOTS`] with sample data (nothing is installed).
    pub(crate) fn py_shot_state(&mut self, k: usize) {
        let root = std::path::Path::new(if cfg!(windows) {
            r"C:\Users\you\AppData\Local\simpipe-python"
        } else if cfg!(target_os = "macos") {
            "/Users/you/Library/Application Support/simpipe/python"
        } else {
            "/home/you/.local/share/simpipe/python"
        });
        let env = root.join(format!("env-{}", pymode::VERSION));
        let found = SystemPython { path: PathBuf::from("/opt/homebrew/bin/python3.12"), version: "3.12.8".into() };
        let installed = PyModeState {
            enabled: true,
            env: env.to_string_lossy().into_owned(),
            simpipe_version: pymode::VERSION.into(),
            python_version: "3.12.8".into(),
            base_python: found.path.to_string_lossy().into_owned(),
            torch: false,
            created: 0,
            env_bytes: 61_400_000,
        };
        self.py.refreshed = true;
        self.py.scroll_to = true;
        self.py.shown_root = Some(root.to_path_buf());
        self.py.torch = false;
        self.py.state = PyModeState::default();
        self.session.settings.python_components = false;
        let shot = crate::shots::PY_SHOTS[k];
        if k >= 7 {
            self.py_shot_machine(shot, &installed);
            return;
        }
        self.py.sheet = match shot {
            "consent" => Some(Sheet::Consent { found, update: None }),
            "installing" => Some(Sheet::Installing {
                phases: vec![Phase::Find, Phase::Venv, Phase::Install],
                current: Phase::Install,
                line: "Downloading numpy-2.2.1-cp312-cp312-macosx_14_0_arm64.whl (5.1 MB)".into(),
                torch: false,
            }),
            "installed" => {
                self.py.state = installed.clone();
                self.session.settings.python_components = true;
                Some(Sheet::Installed(installed))
            }
            "on" => {
                self.py.state = installed;
                self.session.settings.python_components = true;
                None
            }
            "error" => Some(Sheet::Failed(format!(
                "no simpipe {v} wheels are published yet for this Python; use `simpipe python enable --wheel FILE` \
                 (pip said:\nERROR: Could not find a version that satisfies the requirement simpipe=={v}\nERROR: No \
                 matching distribution found for simpipe=={v})",
                v = pymode::VERSION
            ))),
            "nopython" => Some(Sheet::NoPython(FindError {
                candidates: vec![
                    ("/usr/local/bin/python3".into(), "Python 3.8.18 is too old (3.9 or newer is needed)".into()),
                    ("python3".into(), "cannot run \"python3\": No such file or directory".into()),
                ],
                hints: pymode::find_hints(),
            })),
            _ => None,
        };
    }
}

impl App {
    /// Screenshot mode: the machine picker, the trust sheet and a machine
    /// with Python components (`shot` of [`crate::shots::PY_SHOTS`]).
    fn py_shot_machine(&mut self, shot: &str, installed: &PyModeState) {
        use crate::machine_picker::PickEntry;
        use simpipe_core::archlib::{ArchKind, ArchSource};
        let unit = serde_json::json!({
            "name": "mac", "slot": 0, "impl": "python:mymac:MacArray", "path": "/Users/you/accel/mymac",
            "count": 1, "latency": 4, "pipelined": true, "interval": 1
        });
        let units =
            vec![("mac".to_string(), "python:mymac:MacArray".to_string(), "/Users/you/accel/mymac".to_string())];
        if !shot.starts_with("picker") {
            self.py.close_popups = true;
        }
        self.picker.tip_for = None;
        self.picker.scroll_to_user = false;
        self.picker.import = None;
        self.py.untrusted = None;
        match shot {
            "picker-long" => {
                // Many user architectures, long names and descriptions:
                // the list scrolls, names end in an ellipsis.
                let mut v = Vec::new();
                for i in 0..28 {
                    v.push(PickEntry {
                        name: if i % 5 == 0 {
                            format!("lab-{i:02}-out-of-order-wide-issue-with-matrix-engine-and-big-caches")
                        } else {
                            format!("lab-{i:02}-machine")
                        },
                        description: if i % 3 == 0 {
                            "A long description that runs over more than one line of the picker, to check that it \
                             wraps neatly below its name"
                                .into()
                        } else {
                            format!("Variant {i} of the lab machine")
                        },
                        kind: ArchKind::Cpu,
                        source: ArchSource::User,
                        path: Some(PathBuf::from(format!(
                            "/Users/you/Library/Application Support/simpipe/architectures/lab-{i:02}.toml"
                        ))),
                        custom: i % 4 == 1,
                        needs_python: if i % 7 == 2 { vec!["mme (python:mme:MatrixEngine)".into()] } else { vec![] },
                        error: None,
                    });
                }
                self.picker.entries = v;
                self.picker.scroll_to_user = true;
                self.picker.scroll_to_library = false;
                self.picker_open_shot = true;
            }
            "picker" => {
                self.picker.tip_for = Some("mac-soc-py".into());
                self.picker.scroll_to_library = true;
                // Python mode off: the Python entries are dimmed.
                let e = |name: &str, desc: &str, src, custom, py: &[&str], err: Option<&str>| PickEntry {
                    name: name.into(),
                    description: desc.into(),
                    kind: ArchKind::Cpu,
                    source: src,
                    path: None,
                    custom,
                    needs_python: py.iter().map(|s| s.to_string()).collect(),
                    error: err.map(String::from),
                };
                self.picker.entries = vec![
                    e(
                        "teaching-5stage",
                        "The classroom pipeline: scalar in-order, small L1s",
                        ArchSource::Library,
                        false,
                        &[],
                        None,
                    ),
                    e(
                        "edge-dual",
                        "Two dual-issue in-order cores, shared 512 KiB cache, LPDDR5",
                        ArchSource::Library,
                        false,
                        &[],
                        None,
                    ),
                    e(
                        "mac-soc",
                        "Dual-issue in-order core with a 4x4 int8 MAC array",
                        ArchSource::Library,
                        true,
                        &[],
                        None,
                    ),
                    e(
                        "mac-soc-py",
                        "The MAC array written in Python",
                        ArchSource::Library,
                        true,
                        &["mac (python:simpipe.hw.examples:MacArray)"],
                        None,
                    ),
                    e(
                        "my-accelerator",
                        "Out-of-order core with my matrix engine",
                        ArchSource::User,
                        true,
                        &["mme (python:mme:MatrixEngine)"],
                        None,
                    ),
                    e(
                        "lab-machine",
                        "",
                        ArchSource::User,
                        false,
                        &[],
                        Some("unknown key `ooo.rob_sise` (did you mean `ooo.rob_size`?)"),
                    ),
                ];
                self.picker_open_shot = true;
            }
            "import" => {
                // A downloaded architecture with a Python component: the
                // sample file and component folder live in a temporary
                // directory (nothing is installed).
                let dir = std::env::temp_dir().join("simpipe-shot-import");
                let comp = dir.join("mymac");
                let _ = std::fs::create_dir_all(&comp);
                let _ = std::fs::write(comp.join("__init__.py"), "");
                let file = dir.join("my-accelerator.toml");
                let _ = std::fs::write(
                    &file,
                    "preset = \"inorder-dual\"\n\n[arch]\nname = \"my-accelerator\"\n\
                     description = \"A dual-issue core with a MAC array\"\n\n[[custom.units]]\nname = \"mac\"\n\
                     slot = 0\nimpl = \"python:mymac:MacArray\"\npath = \"mymac\"\nlatency = 4\n",
                );
                match simpipe_core::archlib::plan_install(&file, None) {
                    Ok(plan) => self.picker.import = Some(plan),
                    Err(e) => self.log(Level::Error, e),
                }
            }
            "trust" => {
                self.py.state = installed.clone();
                self.session.settings.python_components = true;
                self.arch_file = Some(PathBuf::from("/Users/you/Downloads/my-accelerator.toml"));
                self.py.untrusted = Some(units);
            }
            _ => {
                // A machine with a Python component, its latest run on the
                // Dashboard, or a view that needs the live engine.
                self.py.state = installed.clone();
                self.session.settings.python_components = true;
                let units = if shot == "arch" {
                    // A built-in MAC array beside the Python unit.
                    let mac = serde_json::json!({
                        "name": "mac", "slot": 1, "impl": "builtin:mac_array", "count": 1, "latency": 4,
                        "pipelined": true, "interval": 1
                    });
                    let mut py = unit.clone();
                    py["name"] = "mme".into();
                    py["count"] = 2.into();
                    serde_json::json!([mac, py])
                } else {
                    serde_json::json!([unit])
                };
                if let Some(c) = self.cfg_value.get_mut("custom") {
                    c["units"] = units;
                }
                if shot == "arch" {
                    // The Architecture tab shows the applied machine: one
                    // core, so its custom units are drawn in full.
                    self.cfg_value["cores"] = 1.into();
                    self.apply_config();
                }
                self.tab = match shot {
                    "pipeline" => crate::app::Tab::Pipeline,
                    "arch" => crate::app::Tab::Architecture,
                    _ => crate::app::Tab::Dashboard,
                };
            }
        }
    }
}

/// The steps of an install, as the sheet's checklist shows them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Find,
    Venv,
    Install,
    Torch,
    Verify,
}

impl Phase {
    fn label(self) -> String {
        match self {
            Phase::Find => "Find Python".into(),
            Phase::Venv => "Create the environment".into(),
            Phase::Install => format!("Install simpipe {} and NumPy", pymode::VERSION),
            Phase::Torch => "Install PyTorch (CPU)".into(),
            Phase::Verify => "Verify".into(),
        }
    }
}

/// What the sheet shows.
pub enum Sheet {
    /// Probing for a system Python (a thread).
    Searching,
    /// What will be installed; Install or Cancel. `update`: the environment
    /// holds another simpipe version.
    Consent { found: SystemPython, update: Option<(String, String)> },
    /// No usable Python.
    NoPython(FindError),
    /// Installing: the phases seen so far and the last pip line.
    Installing { phases: Vec<Phase>, current: Phase, line: String, torch: bool },
    /// Done.
    Installed(PyModeState),
    /// Failed or cancelled; nothing was installed.
    Failed(String),
}

enum Msg {
    Found(Result<SystemPython, FindError>),
    Step(Step),
    Finished(Result<PyModeState, String>),
}

/// Python-mode state of the app.
pub struct PyUi {
    /// The state file, read when Settings opens and after every change.
    pub state: PyModeState,
    pub sheet: Option<Sheet>,
    /// Install PyTorch too (the consent sheet's tick box).
    pub torch: bool,
    rx: Option<mpsc::Receiver<Msg>>,
    cancel: Arc<AtomicBool>,
    /// The install thread (it owns pip's child processes).
    install: Option<std::thread::JoinHandle<()>>,
    /// The Settings window was just opened: refresh the state.
    pub refreshed: bool,
    /// Screenshot mode: scroll Settings to this section.
    pub scroll_to: bool,
    pub opened: Option<Instant>,
    /// Screenshot mode: the environments folder shown instead of the real one.
    pub shown_root: Option<PathBuf>,
    /// Python units waiting for the user's trust (the per-file sheet).
    pub untrusted: Option<Vec<(String, String, String)>>,
    /// Units the user trusted for this session (a machine not from a file).
    pub session_trust: Vec<(String, String, String)>,
    /// Start the enable flow on the next frame.
    pub pending_enable: bool,
    /// Screenshot mode: close open popups on the next frame.
    pub close_popups: bool,
}

impl Default for PyUi {
    fn default() -> Self {
        PyUi {
            state: PyModeState::default(),
            sheet: None,
            torch: false,
            rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            install: None,
            refreshed: false,
            scroll_to: false,
            opened: None,
            shown_root: None,
            untrusted: None,
            session_trust: Vec::new(),
            pending_enable: false,
            close_popups: false,
        }
    }
}

impl PyUi {
    /// Whether a find or install thread is running.
    pub fn busy(&self) -> bool {
        self.rx.is_some()
    }
}

fn mb(bytes: u64) -> String {
    format!("{:.0} MB", bytes as f64 / 1e6)
}

impl App {
    /// Read the Python-mode state file (cheap; no process).
    pub(crate) fn py_refresh(&mut self) {
        if self.session.capture {
            return;
        }
        self.py.state = pymode::state();
        self.session.settings.python_components = self.py.state.enabled;
    }

    /// Start looking for a system Python, then show the consent sheet.
    pub(crate) fn py_begin_enable(&mut self, ctx: &egui::Context) {
        if self.py.busy() {
            return;
        }
        self.py.sheet = Some(Sheet::Searching);
        self.py.opened = Some(Instant::now());
        let hint = Some(self.session.settings.python_path.clone()).filter(|p| !p.is_empty()).map(PathBuf::from);
        let (tx, rx) = mpsc::channel();
        self.py.rx = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let r = pymode::find_system_python(hint.as_deref());
            let _ = tx.send(Msg::Found(r));
            ctx.request_repaint();
        });
    }

    /// Run the install on a worker thread.
    fn py_install(&mut self, ctx: &egui::Context, python: PathBuf, upgrade: bool) {
        let torch = self.py.torch;
        self.py.sheet =
            Some(Sheet::Installing { phases: vec![Phase::Find], current: Phase::Find, line: String::new(), torch });
        self.py.cancel = Arc::new(AtomicBool::new(false));
        let cancel = self.py.cancel.clone();
        let (tx, rx) = mpsc::channel();
        self.py.rx = Some(rx);
        let ctx = ctx.clone();
        self.py.install = Some(std::thread::spawn(move || {
            let o = EnableOpts { python: Some(python), torch, upgrade, ..Default::default() };
            let tx2 = tx.clone();
            let c2 = ctx.clone();
            let r = pymode::enable(
                &o,
                &mut |s| {
                    let _ = tx2.send(Msg::Step(s));
                    c2.request_repaint();
                },
                &cancel,
            );
            let _ = tx.send(Msg::Finished(r));
            ctx.request_repaint();
        }));
    }

    /// The app is closing: cancel an install in progress and wait (at most
    /// `wait`) until it has stopped pip and removed the half-made
    /// environment, so no installer process outlives the app.
    pub(crate) fn py_shutdown(&mut self, wait: std::time::Duration) {
        let Some(h) = self.py.install.take() else { return };
        self.py.cancel.store(true, Ordering::Relaxed);
        let t0 = Instant::now();
        while !h.is_finished() && t0.elapsed() < wait {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    /// Turn the mode off at once (the environment stays).
    fn py_disable(&mut self) {
        match pymode::disable(false) {
            Ok(()) => self.log(Level::Info, "Python components are off"),
            Err(e) => self.log(Level::Error, e),
        }
        self.py_refresh();
    }

    fn py_remove(&mut self) {
        let freed = self.py.state.env_bytes;
        match pymode::disable(true) {
            Ok(()) => self.toast(Level::Info, format!("Python environment removed ({} freed)", mb(freed))),
            Err(e) => self.log(Level::Error, e),
        }
        self.py_refresh();
    }

    /// Messages from the find/install thread.
    fn py_poll(&mut self) {
        let Some(rx) = &self.py.rx else { return };
        let mut done = false;
        let mut finished = None;
        let mut msgs = Vec::new();
        let gone = loop {
            match rx.try_recv() {
                Ok(m) => msgs.push(m),
                Err(mpsc::TryRecvError::Empty) => break false,
                Err(mpsc::TryRecvError::Disconnected) => break true,
            }
        };
        // The thread ended without its last message: it panicked.
        if gone && !msgs.iter().any(|m| matches!(m, Msg::Found(_) | Msg::Finished(_))) {
            msgs.push(Msg::Finished(Err(
                "internal error: the Python setup stopped unexpectedly; nothing was installed".into(),
            )));
        }
        for m in msgs {
            match m {
                Msg::Found(Ok(found)) => {
                    let update = pymode::needs_upgrade();
                    self.py.sheet = Some(Sheet::Consent { found, update });
                    done = true;
                }
                Msg::Found(Err(e)) => {
                    self.py.sheet = Some(Sheet::NoPython(e));
                    done = true;
                }
                Msg::Step(s) => {
                    if let Some(Sheet::Installing { phases, current, line, .. }) = &mut self.py.sheet {
                        let p = match s {
                            Step::FindPython => Some(Phase::Find),
                            Step::CreateVenv => Some(Phase::Venv),
                            Step::Install { line: l } => {
                                *line = l;
                                Some(Phase::Install)
                            }
                            Step::InstallTorch { line: l } => {
                                *line = l;
                                Some(Phase::Torch)
                            }
                            Step::Verify => Some(Phase::Verify),
                            Step::Done => None,
                        };
                        if let Some(p) = p {
                            if !phases.contains(&p) {
                                phases.push(p);
                            }
                            *current = p;
                        }
                    }
                }
                Msg::Finished(r) => finished = Some(r),
            }
        }
        if let Some(r) = finished {
            done = true;
            match r {
                Ok(s) => {
                    self.log(
                        Level::Info,
                        format!("Python components are on: Python {}, environment {}", s.python_version, s.env),
                    );
                    self.py.sheet = Some(Sheet::Installed(s));
                }
                Err(e) => self.py.sheet = Some(Sheet::Failed(e)),
            }
            self.py_refresh();
        }
        if done {
            self.py.rx = None;
        }
    }

    /// The Python components section of the Settings window.
    pub(crate) fn python_settings_section(&mut self, ui: &mut egui::Ui) {
        if !self.py.refreshed {
            self.py.refreshed = true;
            self.py_refresh();
        }
        let r = ui.label(theme::caption("Python components"));
        if self.py.scroll_to {
            r.scroll_to_me(Some(egui::Align::TOP));
            self.py.scroll_to = false;
        }
        let mut on = self.session.settings.python_components;
        let resp = ui.checkbox(&mut on, "Python components (development mode)");
        ui.label(theme::hint(
            "Run custom hardware components written in Python. Slower simulation; installs a private Python \
             environment on first use.",
        ));
        if resp.changed() {
            if on {
                if self.py.state.simpipe_version == pymode::VERSION && self.py.state.python().is_some() {
                    // The environment is there: switch it on.
                    match pymode::enable(&EnableOpts::default(), &mut |_| {}, &AtomicBool::new(false)) {
                        Ok(_) => self.log(Level::Info, "Python components are on"),
                        Err(e) => self.log(Level::Error, e),
                    }
                    self.py_refresh();
                } else {
                    self.py_begin_enable(ui.ctx());
                }
            } else {
                self.py_disable();
            }
        }
        let s = self.py.state.clone();
        if s.enabled && s.simpipe_version != pymode::VERSION && !s.simpipe_version.is_empty() {
            ui.horizontal_wrapped(|ui| {
                widgets::icon(ui, Icon::Warn, 14.0, theme::WARN);
                ui.label(
                    RichText::new(format!(
                        "The environment was set up for simpipe {}; this is {}.",
                        s.simpipe_version,
                        pymode::VERSION
                    ))
                    .color(theme::WARN),
                );
                if widgets::button(ui, None, "Update", Kind::Primary).clicked() {
                    self.py_begin_enable(ui.ctx());
                }
            });
        } else if s.enabled && (s.python().is_some() || self.session.capture) {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                widgets::stat_pill(ui, "Python", &s.python_version, theme::TEXT);
                widgets::stat_pill(ui, "simpipe", &s.simpipe_version, theme::TEXT);
                widgets::stat_pill(
                    ui,
                    "PyTorch",
                    if s.torch { "yes" } else { "no" },
                    if s.torch { theme::SUCCESS } else { theme::TEXT_2 },
                );
                widgets::stat_pill(ui, "Size", &mb(s.env_bytes), theme::TEXT);
            });
            ui.label(theme::hint(format!("Environment: {}", s.env)));
            ui.horizontal(|ui| {
                if !s.torch && widgets::button(ui, None, "Add PyTorch", Kind::Secondary).clicked() {
                    self.py.torch = true;
                    self.py_begin_enable(ui.ctx());
                }
                if widgets::button(ui, Some(Icon::Open), "Open folder", Kind::Ghost).clicked() {
                    open_in_file_manager(&pymode::python_root());
                }
            });
        } else if s.enabled {
            ui.label(
                RichText::new("Its environment is missing: tick the box again to reinstall it.").color(theme::WARN),
            );
        } else if !s.env.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.label(theme::hint(format!("The Python environment is kept ({}).", mb(s.env_bytes))));
                if widgets::button(
                    ui,
                    None,
                    &format!("Remove the Python environment (frees {})", mb(s.env_bytes)),
                    Kind::Secondary,
                )
                .clicked()
                {
                    self.py_remove();
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            let path = self.session.settings.python_path.clone();
            ui.label(theme::hint(if path.is_empty() {
                "Interpreter: found automatically".to_string()
            } else {
                format!("Interpreter: {path}")
            }));
            if widgets::button(ui, None, "Choose interpreter...", Kind::Ghost).clicked() {
                self.py_choose_interpreter();
            }
            if !path.is_empty() && widgets::button(ui, None, "Automatic", Kind::Ghost).clicked() {
                self.session.settings.python_path.clear();
            }
        });
    }

    fn py_choose_interpreter(&mut self) {
        if self.session.capture {
            return;
        }
        if let Some(p) = crate::dialogs::FileDialog::new().set_title("Choose a Python interpreter").pick_file() {
            self.session.settings.python_path = p.to_string_lossy().into_owned();
        }
    }

    /// The consent / install sheet, above Settings.
    pub(crate) fn python_sheet(&mut self, ctx: &egui::Context) {
        if std::mem::take(&mut self.py.close_popups) {
            egui::Popup::close_all(ctx);
        }
        if std::mem::take(&mut self.py.pending_enable) {
            self.py_begin_enable(ctx);
        }
        self.py_poll();
        if self.py.sheet.is_none() {
            return;
        }
        if matches!(self.py.sheet, Some(Sheet::Searching | Sheet::Installing { .. })) {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
        let title = match &self.py.sheet {
            Some(Sheet::Consent { update: Some(_), .. }) => "Update Python components",
            Some(Sheet::Installing { .. }) => "Installing Python components",
            Some(Sheet::Installed(_)) => "Python components are on",
            Some(Sheet::Failed(_)) | Some(Sheet::NoPython(_)) => "Python components",
            _ => "Turn on Python components",
        };
        let mut action: Option<SheetAction> = None;
        let width = 540.0f32.min(ctx.content_rect().width() - 80.0).max(300.0);
        let busy = matches!(self.py.sheet, Some(Sheet::Installing { .. }));
        let resp = sheet_modal(ctx, "python-sheet", title, width, |ui| {
            action = self.python_sheet_body(ui);
        });
        // Escape or a click outside closes it, except while installing.
        if resp.should_close() && !busy && action.is_none() && !matches!(self.py.sheet, Some(Sheet::Searching)) {
            action = Some(SheetAction::Close);
        }
        if let Some(a) = action {
            self.py_sheet_action(ctx, a);
        }
    }

    fn py_sheet_action(&mut self, ctx: &egui::Context, a: SheetAction) {
        match a {
            SheetAction::Close => {
                self.py.sheet = None;
                self.py.torch = false;
                self.py_refresh();
            }
            SheetAction::Cancel => {
                self.py.cancel.store(true, Ordering::Relaxed);
            }
            SheetAction::Install(python, upgrade) => self.py_install(ctx, python, upgrade),
            SheetAction::Retry => self.py_begin_enable(ctx),
            SheetAction::Choose => {
                self.py_choose_interpreter();
                if !self.session.settings.python_path.is_empty() {
                    self.py_begin_enable(ctx);
                }
            }
        }
    }

    fn python_sheet_body(&mut self, ui: &mut egui::Ui) -> Option<SheetAction> {
        let mut act = None;
        match &self.py.sheet {
            Some(Sheet::Searching) => {
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().size(16.0).color(theme::ACCENT));
                    ui.label(theme::dim("Looking for Python on this computer..."));
                });
                ui.add_space(6.0);
                buttons_right(ui, |ui| {
                    if widgets::button(ui, None, "Cancel", Kind::Secondary).clicked() {
                        act = Some(SheetAction::Close);
                    }
                });
            }
            Some(Sheet::Consent { found, update }) => {
                warning_card(
                    ui,
                    &[
                        "Components written in Python run inside the simulation. Expect 1.2x to several times slower \
                     runs, depending on how often programs call them.",
                        "Only run architectures you trust: a component runs Python code.",
                    ],
                );
                ui.add_space(10.0);
                if let Some((env, bin)) = update {
                    ui.label(theme::dim(format!(
                        "The environment was set up for simpipe {env}. Updating installs simpipe {bin} beside it, \
                         then removes the old one."
                    )));
                    ui.add_space(6.0);
                }
                ui.label(theme::caption("What will be installed"));
                let root = self.py.shown_root.clone().unwrap_or_else(pymode::python_root);
                let loc = root.join(format!("env-{}", pymode::VERSION));
                let font = egui::FontId::proportional(13.5);
                let label_w = ["Interpreter", "Location", "Source", "Size"]
                    .iter()
                    .map(|l| ui.painter().layout_no_wrap(l.to_string(), font.clone(), theme::TEXT_3).size().x)
                    .fold(0.0f32, f32::max);
                egui::Grid::new("py-consent").num_columns(2).spacing([16.0, 6.0]).min_col_width(label_w + 2.0).show(
                    ui,
                    |ui| {
                        row(
                            ui,
                            "Interpreter",
                            &format!("Python {}", found.version),
                            Some(&found.path.display().to_string()),
                        );
                        row(ui, "Location", &loc.display().to_string(), None);
                        row(
                            ui,
                            "Source",
                            &format!("GitHub release v{} (simpipe and NumPy)", pymode::VERSION),
                            Some(&pymode::release_assets_url(pymode::VERSION)),
                        );
                        let (lo, hi) = pymode::TORCH_SIZE_MB;
                        let size = if self.py.torch {
                            format!("about {} MB, plus {lo} to {hi} MB for PyTorch", pymode::BASE_SIZE_MB)
                        } else {
                            format!("about {} MB", pymode::BASE_SIZE_MB)
                        };
                        row(ui, "Size", &size, None);
                    },
                );
                ui.add_space(4.0);
                ui.label(theme::hint("pip uses your pip configuration (proxies, mirrors)."));
                ui.add_space(8.0);
                let (lo, hi) = pymode::TORCH_SIZE_MB;
                ui.checkbox(&mut self.py.torch, format!("Also install PyTorch (CPU, about {lo} to {hi} MB)"));
                ui.add_space(10.0);
                let (exe, upd) = (found.path.clone(), update.is_some());
                buttons_right(ui, |ui| {
                    let label = if upd { "Update" } else { "Install" };
                    if widgets::button(ui, None, label, Kind::Primary).clicked() {
                        act = Some(SheetAction::Install(exe.clone(), upd));
                    }
                    if widgets::button(ui, None, "Cancel", Kind::Secondary).clicked() {
                        act = Some(SheetAction::Close);
                    }
                });
            }
            Some(Sheet::NoPython(e)) => {
                status_line(ui, Icon::Warn, theme::WARN, "No usable Python was found");
                ui.label(theme::dim("Python components need Python 3.9 or newer (64-bit, standard build)."));
                ui.add_space(6.0);
                for h in e.hints.iter().filter(|h| !h.starts_with("Or name an interpreter")) {
                    ui.label(theme::hint(h.replace("`", "")));
                }
                ui.hyperlink_to("python.org/downloads", "https://www.python.org/downloads/");
                if !e.candidates.is_empty() {
                    ui.add_space(6.0);
                    egui::CollapsingHeader::new(theme::hint(format!("{} interpreters tried", e.candidates.len())))
                        .id_salt("py-tried")
                        .show(ui, |ui| {
                            for (c, why) in &e.candidates {
                                ui.label(
                                    RichText::new(format!("{c}: {why}")).monospace().size(11.5).color(theme::TEXT_3),
                                );
                            }
                        });
                }
                ui.add_space(10.0);
                buttons_right(ui, |ui| {
                    if widgets::button(ui, None, "Choose interpreter...", Kind::Primary).clicked() {
                        act = Some(SheetAction::Choose);
                    }
                    if widgets::button(ui, None, "Close", Kind::Secondary).clicked() {
                        act = Some(SheetAction::Close);
                    }
                });
            }
            Some(Sheet::Installing { phases, current, line, torch }) => {
                let mut all = vec![Phase::Find, Phase::Venv, Phase::Install];
                if *torch {
                    all.push(Phase::Torch);
                }
                all.push(Phase::Verify);
                for p in &all {
                    let state = if p == current {
                        Check::Current
                    } else if phases.contains(p) {
                        Check::Done
                    } else {
                        Check::Pending
                    };
                    check_line(ui, &p.label(), state);
                }
                ui.add_space(8.0);
                indeterminate_bar(ui);
                ui.add_space(4.0);
                let l: String = line.chars().take(110).collect();
                ui.label(
                    RichText::new(if l.is_empty() { " ".into() } else { l })
                        .monospace()
                        .size(11.5)
                        .color(theme::TEXT_3),
                );
                ui.add_space(8.0);
                let cancelling = self.py.cancel.load(Ordering::Relaxed);
                buttons_right(ui, |ui| {
                    ui.add_enabled_ui(!cancelling, |ui| {
                        if widgets::button(
                            ui,
                            None,
                            if cancelling { "Cancelling..." } else { "Cancel" },
                            Kind::Secondary,
                        )
                        .clicked()
                        {
                            act = Some(SheetAction::Cancel);
                        }
                    });
                });
            }
            Some(Sheet::Installed(s)) => {
                status_line(ui, Icon::Check, theme::SUCCESS, "Python components are ready");
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    widgets::stat_pill(ui, "Python", &s.python_version, theme::TEXT);
                    widgets::stat_pill(ui, "simpipe", &s.simpipe_version, theme::TEXT);
                    widgets::stat_pill(
                        ui,
                        "PyTorch",
                        if s.torch { "yes" } else { "no" },
                        if s.torch { theme::SUCCESS } else { theme::TEXT_2 },
                    );
                    widgets::stat_pill(ui, "Size", &mb(s.env_bytes), theme::TEXT);
                });
                if self.py.torch && !s.torch {
                    ui.label(
                        RichText::new(
                            "PyTorch could not be installed; the rest is ready. See the log for pip's message.",
                        )
                        .color(theme::WARN),
                    );
                }
                ui.label(theme::hint(
                    "Architectures with Python components now run from the machine picker. They run in this \
                     environment, at full speed: pausing and stepping are not available for them.",
                ));
                ui.add_space(10.0);
                buttons_right(ui, |ui| {
                    if widgets::button(ui, None, "Done", Kind::Primary).clicked() {
                        act = Some(SheetAction::Close);
                    }
                });
            }
            Some(Sheet::Failed(msg)) => {
                let cancelled = msg == pymode::CANCELLED;
                status_line(
                    ui,
                    Icon::Warn,
                    if cancelled { theme::WARN } else { theme::ERROR },
                    if cancelled { "Cancelled" } else { "The installation failed" },
                );
                ui.label(theme::dim("Nothing was installed."));
                if !cancelled {
                    ui.add_space(6.0);
                    egui::Frame::new()
                        .fill(theme::BG)
                        .stroke(Stroke::new(1.0, theme::BORDER))
                        .corner_radius(6)
                        .inner_margin(Margin::same(10))
                        .show(ui, |ui| {
                            egui::ScrollArea::vertical().max_height(160.0).show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.label(RichText::new(msg).monospace().size(11.5).color(theme::TEXT_2));
                            });
                        });
                }
                ui.add_space(10.0);
                buttons_right(ui, |ui| {
                    if widgets::button(ui, None, "Try again", Kind::Primary).clicked() {
                        act = Some(SheetAction::Retry);
                    }
                    if widgets::button(ui, None, "Close", Kind::Secondary).clicked() {
                        act = Some(SheetAction::Close);
                    }
                });
            }
            None => {}
        }
        act
    }
}

enum SheetAction {
    Close,
    Cancel,
    Install(PathBuf, bool),
    Retry,
    Choose,
}

#[derive(Clone, Copy, PartialEq)]
enum Check {
    Done,
    Current,
    Pending,
}

/// A focused dialog over a dimmed window (as the import wizard): the
/// dialog frame, a title row and a rule, then `body`.
pub(crate) fn sheet_modal(
    ctx: &egui::Context,
    id: &str,
    title: &str,
    width: f32,
    body: impl FnOnce(&mut egui::Ui),
) -> egui::ModalResponse<()> {
    egui::Modal::new(egui::Id::unique(("simpipe-sheet", id)))
        .backdrop_color(egui::Color32::from_black_alpha(160))
        .frame(theme::dialog_frame())
        .show(ctx, |ui| {
            ui.set_width(width);
            ui.vertical_centered(|ui| {
                ui.label(RichText::new(title).family(theme::semibold()).size(15.0).color(theme::TEXT));
            });
            ui.add_space(6.0);
            ui.separator();
            ui.add_space(8.0);
            body(ui);
        })
}

/// The Python units `(name, impl, path)` of an architecture in a framed
/// list: unit name, module and class, and the directory it is imported from.
pub(crate) fn python_code_list(ui: &mut egui::Ui, units: &[(String, String, String)]) {
    egui::Frame::new()
        .fill(theme::BG)
        .stroke(Stroke::new(1.0, theme::BORDER))
        .corner_radius(6)
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            for (name, imp, path) in units {
                let module = imp.strip_prefix("python:").unwrap_or(imp);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(name).family(theme::semibold()).color(theme::TEXT));
                    ui.label(RichText::new(module).monospace().color(theme::ACCENT));
                });
                if !path.is_empty() {
                    ui.label(RichText::new(path).monospace().size(11.5).color(theme::TEXT_3));
                }
            }
        });
}

/// Buttons laid out from the right edge (primary first, so it is rightmost).
pub(crate) fn buttons_right(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    let w = ui.available_width();
    ui.allocate_ui_with_layout(vec2(w, 30.0), egui::Layout::right_to_left(egui::Align::Center), add);
}

/// The performance and trust warning: an amber-edged card.
pub(crate) fn warning_card(ui: &mut egui::Ui, lines: &[&str]) {
    egui::Frame::new()
        .fill(theme::mix(theme::CARD, theme::WARN, 0.07))
        .stroke(Stroke::new(1.0, theme::mix(theme::BORDER, theme::WARN, 0.45)))
        .corner_radius(8)
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_top(|ui| {
                widgets::icon(ui, Icon::Warn, 16.0, theme::WARN);
                ui.vertical(|ui| {
                    for (i, l) in lines.iter().enumerate() {
                        let t = RichText::new(*l).color(if i == 0 { theme::TEXT } else { theme::TEXT_2 });
                        ui.label(t);
                    }
                });
            });
        });
}

/// A label / value row of the consent grid, with an optional hint below the value.
fn row(ui: &mut egui::Ui, label: &str, value: &str, sub: Option<&str>) {
    ui.vertical(|ui| ui.add(egui::Label::new(theme::hint(label)).wrap_mode(egui::TextWrapMode::Extend)));
    ui.vertical(|ui| {
        ui.label(RichText::new(value).color(theme::TEXT));
        if let Some(s) = sub {
            ui.label(RichText::new(s).monospace().size(11.0).color(theme::TEXT_3));
        }
    });
    ui.end_row();
}

fn status_line(ui: &mut egui::Ui, icon: Icon, color: egui::Color32, text: &str) {
    ui.horizontal(|ui| {
        widgets::icon(ui, icon, 16.0, color);
        ui.label(theme::h(text));
    });
}

/// One checklist row: done (check), current (spinner) or pending (dot).
fn check_line(ui: &mut egui::Ui, label: &str, state: Check) {
    ui.horizontal(|ui| {
        let (r, _) = ui.allocate_exact_size(vec2(16.0, 18.0), Sense::hover());
        match state {
            Check::Done => widgets::paint_icon(ui.painter(), r.shrink(1.0), Icon::Check, theme::SUCCESS),
            Check::Current => {
                egui::Spinner::new().size(13.0).color(theme::ACCENT).paint_at(ui, r.shrink(1.5));
            }
            Check::Pending => {
                ui.painter().circle_stroke(r.center(), 4.0, Stroke::new(1.2, theme::TEXT_3));
            }
        }
        let c = match state {
            Check::Done => theme::TEXT_2,
            Check::Current => theme::TEXT,
            Check::Pending => theme::TEXT_3,
        };
        ui.label(RichText::new(label).color(c));
    });
}

/// A thin progress track with a sliding segment (the install has no
/// reliable percentage).
fn indeterminate_bar(ui: &mut egui::Ui) {
    let w = ui.available_width();
    let (r, _) = ui.allocate_exact_size(vec2(w, 6.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(r, CornerRadius::same(3), theme::BG);
    let t = ui.input(|i| i.time) as f32;
    let seg = w * 0.28;
    let x = ((t * 0.55).fract() * (w + seg)) - seg;
    let s =
        Rect::from_min_max(pos2(r.left() + x.max(0.0), r.top()), pos2((r.left() + x + seg).min(r.right()), r.bottom()));
    if s.width() > 0.0 {
        p.rect_filled(s, CornerRadius::same(3), theme::ACCENT_FILL);
    }
}

/// Show a folder in the system file manager (created first if missing).
pub(crate) fn open_in_file_manager(dir: &std::path::Path) {
    let _ = std::fs::create_dir_all(dir);
    let prog = if cfg!(target_os = "macos") {
        "open"
    } else if cfg!(windows) {
        "explorer"
    } else {
        "xdg-open"
    };
    if let Ok(mut child) = pymode::util::command(std::path::Path::new(prog)).arg(dir).spawn() {
        // Reap it when it exits (it returns at once), so no zombie stays.
        std::thread::spawn(move || {
            let _ = child.wait();
        });
    }
}

// ------------------------------------------------------------ delegated runs

/// The Python units `(name, impl, path)` of a CPU configuration tree, as
/// [`simpipe_core::ext::python_units`] finds them (the heterogeneous GPU's
/// included). A tree that can declare none (no `python:` entry in
/// `custom.units`, no `custom_units` override in `gpu.set`) is not parsed,
/// so this is cheap enough for every frame of an ordinary machine.
pub fn tree_python_units(cfg: &serde_json::Value) -> Result<Vec<simpipe_core::ext::PythonUnit>, String> {
    let cpu = cfg.pointer("/custom/units").and_then(|u| u.as_array()).is_some_and(|l| {
        l.iter().any(|u| u.get("impl").and_then(|i| i.as_str()).is_some_and(|i| i.starts_with("python:")))
    });
    // Only a `custom_units...` key can add GPU units (its value is parsed
    // JSON, so the key is what is checked); anything that is not a string
    // is left to the parser.
    let gpu = cfg.pointer("/gpu/set").and_then(|s| s.as_array()).is_some_and(|set| {
        set.iter().any(|kv| match kv.as_str() {
            Some(kv) => kv.split_once('=').is_some_and(|(k, _)| k.trim().split('.').next() == Some("custom_units")),
            None => true,
        })
    });
    if !cpu && !gpu {
        return Ok(Vec::new());
    }
    let c: simpipe_core::config::SimConfig =
        serde_json::from_value(cfg.clone()).map_err(|e| format!("invalid configuration: {e}"))?;
    simpipe_core::ext::python_units(&c).map_err(|e| e.to_string())
}

/// A centred note for views a delegated run cannot show.
pub(crate) fn empty_note(ui: &mut egui::Ui, title: &str, msg: &str) {
    ui.add_space(70.0);
    ui.vertical_centered(|ui| {
        widgets::icon(ui, Icon::Terminal, 34.0, theme::TEXT_3);
        ui.add_space(8.0);
        ui.label(theme::h1(title));
        ui.add_space(2.0);
        let w = ui.available_width().min(560.0);
        ui.allocate_ui_with_layout(vec2(w, 0.0), egui::Layout::top_down(egui::Align::Center), |ui| {
            ui.label(theme::dim(msg));
        });
    });
}

impl App {
    /// The CPU machine has Python components (its runs are delegated).
    /// A configuration whose units cannot be read counts as one, so that
    /// [`App::py_gate`] reports why.
    pub(crate) fn py_machine(&self) -> bool {
        tree_python_units(&self.cfg_value).map_or(true, |u| !u.is_empty())
    }

    /// The views a delegated CPU run shows as a note: `true` if `tab` was
    /// drawn here.
    pub(crate) fn py_tab_note(&mut self, ui: &mut egui::Ui, tab: crate::app::Tab) -> bool {
        use crate::app::Tab;
        if self.mode != crate::app::Mode::Cpu || !self.py_machine() {
            return false;
        }
        match tab {
            Tab::Pipeline | Tab::Cores | Tab::Registers | Tab::Memory => {
                empty_note(
                    ui,
                    "Runs in the Python environment",
                    "This view needs the live engine, which is not available for architectures with Python \
                     components. Use the Python API (Simulator.pipeview, cores, regs, read_mem) for it.",
                );
                true
            }
            Tab::Sweep | Tab::Compare => {
                empty_note(
                    ui,
                    "Not available for Python components",
                    "Sweep architectures with Python components from Python: Arch.sweep(...). Runs in parallel \
                     would compete for one Python interpreter.",
                );
                true
            }
            _ => false,
        }
    }

    /// Before a delegated run: Python mode on and current, and the
    /// architecture's Python code trusted. Shows what is missing and
    /// returns false otherwise.
    pub(crate) fn py_gate(&mut self) -> bool {
        let units = match tree_python_units(&self.cfg_value) {
            Ok(u) => u,
            Err(e) => {
                self.toast(Level::Error, &e);
                return false;
            }
        };
        if units.is_empty() || self.session.capture {
            return true;
        }
        self.py_refresh();
        if !self.py.state.enabled || self.py.state.python().is_none() {
            self.toast(
                Level::Warn,
                "This machine has Python components: turn on Python components in Settings to run it.",
            );
            self.session.settings_open = true;
            self.py.scroll_to = true;
            return false;
        }
        if pymode::needs_upgrade().is_some() {
            self.session.settings_open = true;
            self.py.scroll_to = true;
            // The update sheet starts on the next frame (it needs the context).
            self.py.pending_enable = true;
            return false;
        }
        match pymode::is_trusted(&units, self.arch_file.as_deref()) {
            pymode::Trust::Trusted => true,
            pymode::Trust::Untrusted(_) if self.py.session_trust == units => true,
            pymode::Trust::Untrusted(u) => {
                self.py.untrusted = Some(u);
                false
            }
        }
    }

    /// The sheet for running an architecture whose Python code is not
    /// trusted yet.
    pub(crate) fn python_trust_sheet(&mut self, ctx: &egui::Context) {
        let Some(units) = self.py.untrusted.clone() else { return };
        let mut act = None;
        let width = 520.0f32.min(ctx.content_rect().width() - 80.0).max(300.0);
        let resp = sheet_modal(ctx, "python-trust", "Run Python code?", width, |ui| {
            warning_card(
                ui,
                &[
                    "This architecture runs Python code on your computer when it simulates.",
                    "Run it only if you trust where it came from.",
                ],
            );
            ui.add_space(10.0);
            ui.label(theme::caption("Python code it will run"));
            python_code_list(ui, &units);
            ui.add_space(4.0);
            let file = self.arch_file.as_ref().map(|f| f.display().to_string());
            ui.label(theme::hint(match &file {
                Some(f) => format!("From {f}. Your choice is remembered until the file changes."),
                None => "Your choice is remembered until you quit simpipe.".to_string(),
            }));
            ui.add_space(10.0);
            buttons_right(ui, |ui| {
                if widgets::button(ui, None, "Run this architecture's Python code", Kind::Primary).clicked() {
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
                self.py.untrusted = None;
                let remembered = match self.arch_file.clone() {
                    Some(f) if !self.session.capture => pymode::trust_file(&f).is_ok(),
                    _ => false,
                };
                if !remembered {
                    self.py.session_trust = units;
                }
                self.resume_start();
            }
            Some(false) => {
                self.py.untrusted = None;
                self.pending_start = None;
            }
            None => {}
        }
    }
}
