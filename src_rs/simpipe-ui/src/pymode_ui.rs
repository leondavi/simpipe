//! Settings > Python components: the opt-in switch, the status of the
//! environment, and the guided install sheet (what will be installed, the
//! steps with live progress, then success or a failure with its likely
//! cause and fixes), plus turning the mode off.
//!
//! Nothing here runs unless the user turns the switch on and confirms: the
//! app reads one small state file when the Settings window opens, and
//! starts no process. The install runs on a worker thread; its progress is
//! followed by [`crate::pyflow::Progress`].

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use eframe::egui::{self, pos2, vec2, CornerRadius, FontId, Margin, Rect, RichText, Sense, Stroke, StrokeKind};
use simpipe_core::pymode::{self, EnableOpts, FindError, PyModeState, Step, SystemPython};

use crate::app::{App, Level};
use crate::pyflow::{self, Failure, Packages, Phase, Progress, StepState};
use crate::theme;
use crate::widgets::{self, Icon, Kind};

impl App {
    /// Screenshot mode: put Settings > Python components into state `k` of
    /// [`crate::shots::PY_SHOTS`] (or an extra state, see
    /// [`crate::shots::PY_EXTRA_SHOTS`]) with sample data (nothing is
    /// installed).
    pub(crate) fn py_shot_state(&mut self, k: usize) {
        let shot = crate::shots::PY_SHOTS[k];
        self.py_shot_named(shot);
    }

    pub(crate) fn py_shot_named(&mut self, shot: &str) {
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
        let pkgs = Packages { numpy: Some("2.2.1".into()), torch: None };
        self.py.refreshed = true;
        self.py.scroll_to = true;
        self.py.shown_root = Some(root.to_path_buf());
        self.py.torch = false;
        self.py.details = false;
        self.py.state = PyModeState::default();
        self.py.pkgs = Some((installed.env.clone(), pkgs.clone()));
        self.session.settings.python_components = false;
        // The sample install: three steps done, pip downloading.
        let sample = |torch: bool| {
            let mut p = Progress::new(torch);
            for s in [
                Step::FindPython,
                Step::CreateVenv,
                Step::Install { line: format!("installing simpipe[components]=={}", pymode::VERSION) },
                Step::Install { line: "Collecting numpy>=1.22".into() },
                Step::Install { line: "  Downloading numpy-2.2.1-cp312-cp312-macosx_14_0_arm64.whl (5.1 MB)".into() },
                Step::Install {
                    line: format!("  Downloading simpipe-{}-cp39-abi3-macosx_11_0_arm64.whl (8.4 MB)", pymode::VERSION),
                },
            ] {
                p.apply(&s);
            }
            p
        };
        let fail = |msg: &str, p: Option<Progress>| {
            let mut p = p.unwrap_or_else(|| sample(false));
            p.fail();
            let failure = pyflow::classify(msg, &p.log);
            Sheet::Failed { msg: msg.to_string(), failure, progress: Some(p), candidates: Vec::new() }
        };
        self.py.started = Instant::now().checked_sub(std::time::Duration::from_secs(42));
        self.py.sheet = match shot {
            "consent" => Some(Sheet::Consent { found, update: None }),
            "installing" => Some(Sheet::Installing(sample(false))),
            "details" => {
                self.py.details = true;
                Some(Sheet::Installing(sample(true)))
            }
            "installed" => {
                self.py.state = installed.clone();
                self.session.settings.python_components = true;
                let mut p = sample(false);
                p.apply(&Step::Verify);
                p.apply(&Step::Done);
                Some(Sheet::Installed { state: installed.clone(), progress: p, pkgs: pkgs.clone() })
            }
            "on" | "status-update" => {
                let mut s = installed.clone();
                if shot == "status-update" {
                    s.simpipe_version = "0.1.7".into();
                }
                self.py.state = s;
                self.session.settings.python_components = true;
                None
            }
            "turnoff" => {
                self.py.state = installed.clone();
                self.session.settings.python_components = true;
                Some(Sheet::TurnOff { remove: true })
            }
            "error" => Some(fail(
                &format!(
                    "no simpipe {v} wheels are published yet for this Python; use `simpipe python enable --wheel FILE` \
                     (pip said:\nERROR: Could not find a version that satisfies the requirement simpipe=={v}\nERROR: \
                     No matching distribution found for simpipe=={v})",
                    v = pymode::VERSION
                ),
                None,
            )),
            "network" => Some(fail(
                "pip could not install simpipe (exit status: 1):\nWARNING: Retrying (Retry(total=4)) after connection \
                 broken by 'NewConnectionError: Failed to establish a new connection: [Errno 8] nodename nor servname \
                 provided, or not known'\nERROR: Could not find a version that satisfies the requirement simpipe",
                None,
            )),
            "proxy" => Some(fail(
                "pip could not install simpipe (exit status: 1):\nWARNING: Retrying after connection broken by \
                 'ProxyError('Cannot connect to proxy.', OSError('Tunnel connection failed: 407 Proxy Authentication \
                 Required'))'",
                None,
            )),
            "disk" => Some(fail(
                "pip could not install simpipe (exit status: 1):\nERROR: Could not install packages due to an \
                 OSError: [Errno 28] No space left on device",
                None,
            )),
            "cancelled" => Some(fail(pymode::CANCELLED, None)),
            "nopython" => Some(Sheet::Failed {
                msg: "no usable Python 3.9 or newer (64-bit, with venv) was found".into(),
                failure: Failure::NoPython,
                progress: None,
                candidates: vec![
                    ("/usr/local/bin/python3".into(), "Python 3.8.18 is too old (3.9 or newer is needed)".into()),
                    ("python3".into(), "cannot run \"python3\": No such file or directory".into()),
                ],
            }),
            "off" => None,
            other => {
                self.py_shot_machine(other, &installed);
                None
            }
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

/// What the sheet shows.
pub enum Sheet {
    /// Probing for a system Python (a thread).
    Searching,
    /// What will be installed; Install or Cancel. `update`: the environment
    /// holds another simpipe version.
    Consent { found: SystemPython, update: Option<(String, String)> },
    /// Installing: the steps and pip's output.
    Installing(Progress),
    /// Done.
    Installed { state: PyModeState, progress: Progress, pkgs: Packages },
    /// Failed or cancelled; nothing was installed. `candidates`: the
    /// interpreters tried, when no Python was found.
    Failed { msg: String, failure: Failure, progress: Option<Progress>, candidates: Vec<(String, String)> },
    /// Turning the mode off: also remove the environment?
    TurnOff { remove: bool },
}

pub(crate) enum Msg {
    Found(Result<SystemPython, FindError>),
    Step(Step),
    Finished(Result<(PyModeState, Packages), String>),
}

/// An install as asked (kept for Retry).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Request {
    pub python: Option<PathBuf>,
    pub upgrade: bool,
    pub wheel: Option<PathBuf>,
}

/// Tests: the backend replaced, so no thread, process or file is touched.
#[cfg(test)]
#[derive(Default)]
pub struct Fake {
    /// The sender of the messages a real thread would send.
    pub tx: Option<mpsc::Sender<Msg>>,
    /// What was asked of the backend, in order.
    pub calls: Vec<String>,
    /// The state file's content.
    pub state: PyModeState,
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
    /// Show Settings > Python components (Settings opens there).
    pub scroll_to: bool,
    /// When the install started (the elapsed time).
    pub started: Option<Instant>,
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
    /// The last install asked for (Retry repeats it).
    pub last: Option<Request>,
    /// The sheet's details (pip's output) are shown.
    pub details: bool,
    /// The packages of the environment (by its path), once read.
    pub pkgs: Option<(String, Packages)>,
    pkgs_rx: Option<mpsc::Receiver<(String, Packages)>>,
    #[cfg(test)]
    pub fake: Option<Fake>,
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
            started: None,
            shown_root: None,
            untrusted: None,
            session_trust: Vec::new(),
            pending_enable: false,
            close_popups: false,
            last: None,
            details: false,
            pkgs: None,
            pkgs_rx: None,
            #[cfg(test)]
            fake: None,
        }
    }
}

impl PyUi {
    /// Whether a find or install thread is running.
    pub fn busy(&self) -> bool {
        self.rx.is_some()
    }

    /// Whether the switch is working (searching, installing).
    pub fn working(&self) -> bool {
        matches!(self.sheet, Some(Sheet::Searching | Sheet::Installing(_)))
    }

    /// Whether a cancel was asked and the install is stopping.
    pub fn cancelling(&self) -> bool {
        self.cancel.load(Ordering::Relaxed) && self.busy()
    }
}

fn mb(bytes: u64) -> String {
    format!("{:.0} MB", bytes as f64 / 1e6)
}

/// The latest lines of an install's output, for the Events tab.
fn log_tail(p: &Progress, n: usize) -> String {
    let k = p.log.len().saturating_sub(n);
    p.log[k..].join("\n")
}

impl App {
    // ------------------------------------------------------------- backend
    // Every call that touches the disk or starts a process goes through
    // these, so tests replace them (`PyUi::fake`).

    fn py_backend_state(&mut self) -> PyModeState {
        #[cfg(test)]
        if let Some(f) = &mut self.py.fake {
            f.calls.push("state".into());
            return f.state.clone();
        }
        pymode::state()
    }

    fn py_backend_disable(&mut self, remove: bool) -> Result<(), String> {
        #[cfg(test)]
        if let Some(f) = &mut self.py.fake {
            f.calls.push(format!("disable(remove={remove})"));
            f.state.enabled = false;
            if remove {
                f.state = PyModeState::default();
            }
            return Ok(());
        }
        pymode::disable(remove)
    }

    /// Switch on an environment that is there already.
    fn py_backend_switch_on(&mut self) -> Result<PyModeState, String> {
        #[cfg(test)]
        if let Some(f) = &mut self.py.fake {
            f.calls.push("switch-on".into());
            f.state.enabled = true;
            return Ok(f.state.clone());
        }
        pymode::enable(&EnableOpts::default(), &mut |_| {}, &AtomicBool::new(false))
    }

    /// Tests: a channel stands in for the thread; true if it did.
    #[allow(unused_variables)]
    fn py_fake_thread(&mut self, what: &str) -> bool {
        #[cfg(test)]
        if let Some(f) = &mut self.py.fake {
            let (tx, rx) = mpsc::channel();
            f.tx = Some(tx);
            f.calls.push(what.to_string());
            self.py.rx = Some(rx);
            return true;
        }
        false
    }

    /// Read the Python-mode state file (cheap; no process).
    pub(crate) fn py_refresh(&mut self) {
        if self.session.capture {
            return;
        }
        self.py.state = self.py_backend_state();
        self.session.settings.python_components = self.py.state.enabled;
    }

    // ---------------------------------------------------------------- flow

    /// The switch was flipped.
    pub(crate) fn py_toggle(&mut self, on: bool, ctx: &egui::Context) {
        if self.py.working() {
            return;
        }
        if !on {
            self.py.sheet = Some(Sheet::TurnOff { remove: !self.py.state.env.is_empty() });
            return;
        }
        let s = self.py.state.clone();
        if s.simpipe_version == pymode::VERSION && (s.python().is_some() || self.py.faked()) {
            // The environment is there: switch it on.
            match self.py_backend_switch_on() {
                Ok(_) => self.log(Level::Info, "Python components are on"),
                Err(e) => self.log(Level::Error, e),
            }
            self.py_refresh();
        } else {
            self.py_begin_enable(ctx);
        }
    }

    /// Start looking for a system Python, then show the consent sheet.
    pub(crate) fn py_begin_enable(&mut self, ctx: &egui::Context) {
        if self.py.busy() {
            return;
        }
        self.py.sheet = Some(Sheet::Searching);
        self.py.details = false;
        self.py.cancel = Arc::new(AtomicBool::new(false));
        if self.py_fake_thread("find") {
            return;
        }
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
    fn py_install(&mut self, ctx: &egui::Context, req: Request) {
        if self.py.busy() {
            return;
        }
        let torch = self.py.torch;
        self.py.last = Some(req.clone());
        self.py.sheet = Some(Sheet::Installing(Progress::new(torch)));
        self.py.started = Some(Instant::now());
        self.py.cancel = Arc::new(AtomicBool::new(false));
        if self.py_fake_thread(&format!("install(torch={torch}, upgrade={}, wheel={:?})", req.upgrade, req.wheel)) {
            return;
        }
        let cancel = self.py.cancel.clone();
        let (tx, rx) = mpsc::channel();
        self.py.rx = Some(rx);
        let ctx = ctx.clone();
        self.py.install = Some(std::thread::spawn(move || {
            let o =
                EnableOpts { python: req.python, torch, upgrade: req.upgrade, wheel: req.wheel, ..Default::default() };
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
            // What the environment holds, for the success view.
            let r = r.map(|s| {
                let pk = s.python().map(|p| pyflow::probe_packages(&p)).unwrap_or_default();
                (s, pk)
            });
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

    /// Turn the mode off (and remove the environment if asked).
    fn py_turn_off(&mut self, remove: bool) {
        let freed = self.py.state.env_bytes;
        match self.py_backend_disable(remove) {
            Ok(()) if remove && freed > 0 => {
                self.log(Level::Info, format!("Python components are off; environment removed ({} freed)", mb(freed)))
            }
            Ok(()) => self.log(Level::Info, "Python components are off"),
            Err(e) => self.log(Level::Error, e),
        }
        self.py.pkgs = None;
        self.py_refresh();
    }

    /// Messages from the find/install thread.
    pub(crate) fn py_poll(&mut self) {
        if let Some(rx) = &self.py.pkgs_rx {
            if let Ok(p) = rx.try_recv() {
                self.py.pkgs = Some(p);
                self.py.pkgs_rx = None;
            }
        }
        let Some(rx) = &self.py.rx else { return };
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
        let mut done = false;
        for m in msgs {
            match m {
                Msg::Found(Ok(found)) => {
                    let update = if !self.py.faked() { pymode::needs_upgrade() } else { None };
                    self.py.sheet = Some(Sheet::Consent { found, update });
                    done = true;
                }
                Msg::Found(Err(e)) => {
                    self.py.sheet = Some(Sheet::Failed {
                        msg: e.to_string(),
                        failure: Failure::NoPython,
                        progress: None,
                        candidates: e.candidates.clone(),
                    });
                    done = true;
                }
                Msg::Step(s) => {
                    if let Some(Sheet::Installing(p)) = &mut self.py.sheet {
                        p.apply(&s);
                    }
                }
                Msg::Finished(r) => finished = Some(r),
            }
        }
        if let Some(r) = finished {
            done = true;
            let mut progress = match self.py.sheet.take() {
                Some(Sheet::Installing(p)) => p,
                _ => Progress::new(self.py.torch),
            };
            match r {
                Ok((s, pkgs)) => {
                    progress.apply(&Step::Done);
                    let numpy = pkgs.numpy.as_deref().map(|v| format!(", NumPy {v}")).unwrap_or_default();
                    self.log(
                        Level::Info,
                        format!(
                            "Python components are on: Python {}{numpy}, environment {}\n{}",
                            s.python_version,
                            s.env,
                            log_tail(&progress, 200)
                        ),
                    );
                    self.py.pkgs = Some((s.env.clone(), pkgs.clone()));
                    self.py.sheet = Some(Sheet::Installed { state: s, progress, pkgs });
                }
                Err(e) => {
                    progress.fail();
                    let failure = pyflow::classify(&e, &progress.log);
                    if failure == Failure::Cancelled {
                        self.log(Level::Info, "Python components: the install was cancelled; nothing was installed");
                    } else {
                        self.log(
                            Level::Error,
                            format!(
                                "Python components were not installed: {}\n{e}\n{}",
                                failure.title(),
                                log_tail(&progress, 200)
                            ),
                        );
                    }
                    self.py.sheet =
                        Some(Sheet::Failed { msg: e, failure, progress: Some(progress), candidates: Vec::new() });
                }
            }
            self.py_refresh();
        }
        if done {
            self.py.rx = None;
            self.py.install = None;
        }
    }

    /// Read the environment's packages in the background (once per
    /// environment, only while the mode is on).
    fn py_want_packages(&mut self) {
        let env = self.py.state.env.clone();
        if self.session.capture
            || env.is_empty()
            || self.py.pkgs_rx.is_some()
            || self.py.pkgs.as_ref().is_some_and(|(e, _)| *e == env)
            || self.py.faked()
        {
            return;
        }
        let Some(py) = self.py.state.python() else { return };
        let (tx, rx) = mpsc::channel();
        self.py.pkgs_rx = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send((env, pyflow::probe_packages(&py)));
        });
    }

    // ------------------------------------------------------------ Settings

    /// The switch row of Settings > Python components.
    pub(crate) fn python_switch(&mut self, ui: &mut egui::Ui) {
        if !self.py.refreshed {
            self.py.refreshed = true;
            self.py_refresh();
        }
        if std::mem::take(&mut self.py.scroll_to) {
            ui.scroll_to_cursor(Some(egui::Align::TOP));
        }
        let working = self.py.working() || self.py.cancelling();
        let mut on = self.session.settings.python_components || working;
        let state = if working {
            "Setting up"
        } else if on {
            "On"
        } else {
            "Off"
        };
        let resp = widgets::switch_large(ui, &mut on, working);
        self.marks.insert("python:switch".into(), resp.rect);
        ui.label(RichText::new(state).size(12.5).family(theme::semibold()).color(if on {
            theme::SUCCESS
        } else {
            theme::TEXT_3
        }));
        if resp.changed() {
            self.py_toggle(on, ui.ctx());
        }
    }

    /// Settings > Python components > Environment: its status and actions.
    pub(crate) fn python_env_block(&mut self, ui: &mut egui::Ui) {
        let s = self.py.state.clone();
        let present = s.python().is_some() || self.session.capture || self.py.faked();
        if s.enabled {
            self.py_want_packages();
        }
        if s.enabled && present {
            let pk = self.py.pkgs.as_ref().filter(|(e, _)| *e == s.env).map(|(_, p)| p.clone());
            let fact = |ui: &mut egui::Ui, k: &str, v: &str, c: egui::Color32| {
                ui.label(RichText::new(k).size(12.5).color(theme::TEXT_3));
                ui.label(RichText::new(v).size(13.0).family(theme::semibold()).color(c));
                ui.end_row();
            };
            egui::Grid::new("py-status").num_columns(2).spacing([22.0, 7.0]).show(ui, |ui| {
                fact(ui, "Python", &s.python_version, theme::TEXT);
                let numpy = pk.as_ref().map_or("...".to_string(), |p| p.numpy.clone().unwrap_or("missing".into()));
                fact(ui, "NumPy", &numpy, theme::TEXT);
                let torch = match (&pk, s.torch) {
                    (Some(Packages { torch: Some(v), .. }), _) => (v.clone(), theme::TEXT),
                    (_, true) => ("installed".into(), theme::TEXT),
                    _ => ("not installed".into(), theme::TEXT_3),
                };
                fact(ui, "PyTorch", &torch.0, torch.1);
                let ver_c = if s.simpipe_version == pymode::VERSION { theme::TEXT } else { theme::WARN };
                fact(ui, "simpipe", &s.simpipe_version, ver_c);
                fact(ui, "Size", &mb(s.env_bytes), theme::TEXT);
            });
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new(&s.env).monospace().size(11.5).color(theme::TEXT_3));
            });
            ui.add_space(10.0);
            let outdated = s.simpipe_version != pymode::VERSION;
            if outdated {
                ui.horizontal_wrapped(|ui| {
                    widgets::icon(ui, Icon::Warn, 14.0, theme::WARN);
                    ui.label(
                        RichText::new(format!(
                            "Set up for simpipe {}; this is {}. Update it to run Python components.",
                            s.simpipe_version,
                            pymode::VERSION
                        ))
                        .color(theme::WARN),
                    );
                });
                ui.add_space(8.0);
            }
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                if outdated {
                    if widgets::button(ui, Some(Icon::Upload), &format!("Update to {}", pymode::VERSION), Kind::Primary)
                        .clicked()
                    {
                        self.py_begin_enable(ui.ctx());
                    }
                } else if !s.torch
                    && widgets::button(ui, Some(Icon::Plus), "Add PyTorch", Kind::Secondary)
                        .on_hover_text("Install PyTorch (CPU) into the environment")
                        .clicked()
                {
                    self.py.torch = true;
                    self.py_begin_enable(ui.ctx());
                }
                if widgets::button(ui, Some(Icon::Reset), "Repair", Kind::Secondary)
                    .on_hover_text("Build the environment again from scratch (the current one stays until it works)")
                    .clicked()
                {
                    self.py.last = Some(Request { upgrade: true, ..Default::default() });
                    self.py_begin_enable(ui.ctx());
                }
                if widgets::button(ui, Some(Icon::Open), "Open folder", Kind::Ghost).clicked() && !self.session.capture
                {
                    open_in_file_manager(std::path::Path::new(&s.env));
                }
                if widgets::button(ui, Some(Icon::Close), "Remove...", Kind::Ghost)
                    .on_hover_text("Turn Python components off and delete the environment")
                    .clicked()
                {
                    self.py.sheet = Some(Sheet::TurnOff { remove: true });
                }
            });
        } else if s.enabled {
            ui.horizontal_wrapped(|ui| {
                widgets::icon(ui, Icon::Warn, 14.0, theme::WARN);
                ui.label(RichText::new("The environment is missing.").color(theme::WARN));
                if widgets::button(ui, Some(Icon::Reset), "Repair", Kind::Primary).clicked() {
                    self.py_begin_enable(ui.ctx());
                }
            });
        } else if !s.env.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.label(theme::dim(format!(
                    "Kept on disk ({}), so turning the switch on again is instant.",
                    mb(s.env_bytes)
                )));
            });
            ui.add_space(8.0);
            if widgets::button(
                ui,
                Some(Icon::Close),
                &format!("Remove it (frees {})", mb(s.env_bytes)),
                Kind::Secondary,
            )
            .clicked()
            {
                self.py_turn_off(true);
            }
        } else {
            ui.label(theme::dim(format!(
                "Not installed. Turning the switch on shows what will be installed (about {} MB) and asks first.",
                pymode::BASE_SIZE_MB
            )));
        }
    }

    /// Settings > Python components > Interpreter.
    pub(crate) fn python_interpreter_control(&mut self, ui: &mut egui::Ui) {
        let path = self.session.settings.python_path.clone();
        if !path.is_empty() && widgets::icon_button(ui, Icon::Close, "Find it automatically again").clicked() {
            self.session.settings.python_path.clear();
        }
        if widgets::button(ui, None, "Choose...", Kind::Secondary).clicked() {
            self.py_choose_interpreter();
        }
        let font = FontId::proportional(12.5);
        let shown = if path.is_empty() { "Found automatically".to_string() } else { path.clone() };
        let (txt, _) = crate::app::elide(ui, &shown, &font, ui.available_width() - 4.0);
        let r =
            ui.label(RichText::new(txt).font(font).color(if path.is_empty() { theme::TEXT_3 } else { theme::TEXT }));
        if !path.is_empty() {
            r.on_hover_text(path);
        }
    }

    fn py_choose_interpreter(&mut self) {
        if self.session.capture {
            return;
        }
        if let Some(p) = crate::dialogs::FileDialog::new().set_title("Choose a Python interpreter").pick_file() {
            self.session.settings.python_path = p.to_string_lossy().into_owned();
        }
    }

    fn py_choose_wheel(&mut self) -> Option<PathBuf> {
        if self.session.capture {
            return None;
        }
        crate::dialogs::FileDialog::new()
            .set_title("Choose a simpipe wheel file")
            .add_filter("Python wheel", &["whl"])
            .pick_file()
    }

    // --------------------------------------------------------------- sheet

    /// The guided install sheet (and the turn-off confirmation), above
    /// Settings.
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
        if self.py.working() {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
        let title = match &self.py.sheet {
            Some(Sheet::Consent { update: Some(_), .. }) => "Update Python components",
            Some(Sheet::Installing(_)) => "Setting up Python components",
            Some(Sheet::Installed { .. }) => "Python components",
            Some(Sheet::Failed { .. }) => "Python components",
            Some(Sheet::TurnOff { .. }) => "Turn off Python components?",
            _ => "Turn on Python components",
        };
        let mut action: Option<SheetAction> = None;
        let width = 560.0f32.min(ctx.content_rect().width() - 80.0).max(320.0);
        let busy = self.py.working();
        let resp = sheet_modal(ctx, "python-sheet", title, width, |ui| {
            action = self.python_sheet_body(ui);
        });
        // Escape or a click outside closes it, except while working.
        if resp.should_close() && !busy && action.is_none() {
            action = Some(SheetAction::Close);
        }
        if let Some(a) = action {
            self.py_sheet_action(ctx, a);
        }
    }

    pub(crate) fn py_sheet_action(&mut self, ctx: &egui::Context, a: SheetAction) {
        match a {
            SheetAction::Close => {
                if matches!(self.py.sheet, Some(Sheet::Searching)) {
                    // The search thread ends on its own; its answer is dropped.
                    self.py.rx = None;
                }
                self.py.sheet = None;
                self.py.torch = false;
                self.py.details = false;
                self.py_refresh();
            }
            SheetAction::Cancel => self.py.cancel.store(true, Ordering::Relaxed),
            SheetAction::Install(req) => self.py_install(ctx, req),
            SheetAction::Retry(failure) => match (&self.py.last, failure) {
                (Some(req), f) if f != Failure::NoPython => {
                    let req = req.clone();
                    self.py_install(ctx, req);
                }
                _ => self.py_begin_enable(ctx),
            },
            SheetAction::Choose => {
                self.py_choose_interpreter();
                if !self.session.settings.python_path.is_empty() {
                    self.py_begin_enable(ctx);
                }
            }
            SheetAction::Wheel => {
                if let Some(w) = self.py_choose_wheel() {
                    let python = self.py.last.as_ref().and_then(|r| r.python.clone());
                    self.py_install(ctx, Request { python, upgrade: false, wheel: Some(w) });
                }
            }
            SheetAction::TurnOff(remove) => {
                self.py.sheet = None;
                self.py_turn_off(remove);
            }
            SheetAction::TryExample => {
                self.py.sheet = None;
                self.session.settings_open = false;
                self.set_arch("mac-soc-py", None);
                self.tab = crate::app::Tab::Home;
                self.toast(Level::Info, "mac-soc-py is the machine: pick a program to run it");
            }
            SheetAction::Copy(text) => {
                ctx.copy_text(text);
                self.toast(Level::Info, "Details copied to the clipboard");
            }
        }
    }

    fn python_sheet_body(&mut self, ui: &mut egui::Ui) -> Option<SheetAction> {
        let mut act = None;
        match &self.py.sheet {
            Some(Sheet::Searching) => {
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.add(egui::Spinner::new().size(16.0).color(theme::ACCENT));
                    ui.label(theme::dim("Looking for Python 3.9 or newer on this computer..."));
                });
                ui.add_space(14.0);
                buttons_right(ui, |ui| {
                    if widgets::button(ui, None, "Cancel", Kind::Secondary).clicked() {
                        act = Some(SheetAction::Close);
                    }
                });
            }
            Some(Sheet::Consent { found, update }) => {
                let (found, update) = (found.clone(), update.clone());
                act = self.consent_body(ui, &found, update.as_ref());
            }
            Some(Sheet::Installing(p)) => {
                let p = p.clone();
                act = self.installing_body(ui, &p);
            }
            Some(Sheet::Installed { state, progress, pkgs }) => {
                let (state, progress, pkgs) = (state.clone(), progress.clone(), pkgs.clone());
                act = self.installed_body(ui, &state, &progress, &pkgs);
            }
            Some(Sheet::Failed { msg, failure, progress, candidates }) => {
                let (msg, failure, progress, candidates) =
                    (msg.clone(), *failure, progress.clone(), candidates.clone());
                act = self.failed_body(ui, &msg, failure, progress.as_ref(), &candidates);
            }
            Some(Sheet::TurnOff { remove }) => {
                let mut remove = *remove;
                let s = self.py.state.clone();
                ui.label(theme::dim("Architectures with Python components will not run until you turn this on again."));
                ui.add_space(10.0);
                if !s.env.is_empty() || self.session.capture {
                    ui.checkbox(
                        &mut remove,
                        format!("Also remove the Python environment (frees {})", mb(s.env_bytes.max(1))),
                    );
                    ui.label(theme::hint("Keeping it makes turning on again instant."));
                }
                if let Some(Sheet::TurnOff { remove: r }) = &mut self.py.sheet {
                    *r = remove;
                }
                ui.add_space(14.0);
                buttons_right(ui, |ui| {
                    let label = if remove { "Turn off and remove" } else { "Turn off" };
                    let ok = widgets::button(ui, None, label, Kind::Reset);
                    self.marks.insert("python:turnoff".into(), ok.rect);
                    if ok.clicked() {
                        act = Some(SheetAction::TurnOff(remove));
                    }
                    if widgets::button(ui, None, "Cancel", Kind::Secondary).clicked() {
                        act = Some(SheetAction::Close);
                    }
                });
            }
            None => {}
        }
        act
    }

    fn consent_body(
        &mut self,
        ui: &mut egui::Ui,
        found: &SystemPython,
        update: Option<&(String, String)>,
    ) -> Option<SheetAction> {
        let mut act = None;
        if let Some((env, bin)) = update {
            ui.label(theme::dim(format!(
                "The environment was set up for simpipe {env}. Updating installs simpipe {bin} beside it, then \
                 removes the old one."
            )));
            ui.add_space(10.0);
        }
        ui.label(theme::caption("simpipe will set up"));
        ui.add_space(8.0);
        let root = self.py.shown_root.clone().unwrap_or_else(pymode::python_root);
        let loc = root.join(format!("env-{}", pymode::VERSION));
        let (lo, hi) = pymode::TORCH_SIZE_MB;
        egui::Frame::new()
            .fill(theme::BG)
            .stroke(Stroke::new(1.0, theme::BORDER))
            .corner_radius(10)
            .inner_margin(Margin::symmetric(14, 12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing.y = 10.0;
                plan_row(
                    ui,
                    Icon::Code,
                    &format!("Python {}", found.version),
                    &format!("Found at {}", found.path.display()),
                );
                plan_row(
                    ui,
                    Icon::Open,
                    "A private environment",
                    &format!("In {}. Nothing else on this computer changes.", loc.display()),
                );
                plan_row(
                    ui,
                    Icon::Upload,
                    &format!("simpipe {} components and NumPy", pymode::VERSION),
                    &format!("About {} MB, from the simpipe v{} release", pymode::BASE_SIZE_MB, pymode::VERSION),
                );
                ui.horizontal(|ui| {
                    ui.add_space(4.0);
                    let r = ui.checkbox(&mut self.py.torch, "");
                    self.marks.insert("python:torch".into(), r.rect);
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        ui.label(RichText::new("PyTorch (CPU), optional").family(theme::semibold()).color(theme::TEXT));
                        ui.label(
                            RichText::new(format!("{lo} to {hi} MB more, for components written with PyTorch"))
                                .size(12.0)
                                .color(theme::TEXT_3),
                        );
                    });
                });
            });
        ui.add_space(8.0);
        let total = if self.py.torch {
            format!("In all: about {} to {} MB", pymode::BASE_SIZE_MB + lo, pymode::BASE_SIZE_MB + hi)
        } else {
            format!("In all: about {} MB", pymode::BASE_SIZE_MB)
        };
        ui.horizontal(|ui| {
            ui.label(theme::hint("pip uses your pip configuration (proxies, mirrors)."));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(total).size(12.5).family(theme::semibold()).color(theme::TEXT_2));
            });
        });
        ui.add_space(10.0);
        warning_card(
            ui,
            &[
                "Simulations with Python components run slower: from 1.2x to several times, depending on how often \
                 programs call them.",
                "Only run architectures you trust: a component runs Python code.",
            ],
        );
        ui.add_space(14.0);
        let exe = found.path.clone();
        let upd = update.is_some();
        ui.horizontal(|ui| {
            if widgets::button(ui, None, "Install from a wheel file...", Kind::Ghost)
                .on_hover_text("Offline: install simpipe from a .whl file you downloaded")
                .clicked()
            {
                act = Some(SheetAction::Wheel);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let label = if upd { "Update" } else { "Install" };
                let ok = widgets::button(ui, None, label, Kind::Primary);
                self.marks.insert("python:install".into(), ok.rect);
                if ok.clicked() {
                    let upgrade = upd || self.py.last.as_ref().is_some_and(|r| r.upgrade);
                    act = Some(SheetAction::Install(Request { python: Some(exe.clone()), upgrade, wheel: None }));
                }
                if widgets::button(ui, None, "Cancel", Kind::Secondary).clicked() {
                    act = Some(SheetAction::Close);
                }
            });
        });
        act
    }

    fn installing_body(&mut self, ui: &mut egui::Ui, p: &Progress) -> Option<SheetAction> {
        let mut act = None;
        for ph in p.phases() {
            let detail = match (ph, p.state(ph)) {
                (Phase::Install, StepState::Current | StepState::Done) if p.downloaded > 0 => {
                    format!("{:.1} MB downloaded", p.downloaded as f64 / 1e6)
                }
                (Phase::Torch, StepState::Warned) => "not installed".to_string(),
                _ => String::new(),
            };
            step_row(ui, &ph.label(), p.state(ph), &detail);
        }
        ui.add_space(12.0);
        progress_bar(ui, p.fraction());
        ui.add_space(6.0);
        let elapsed = self.py.started.map_or(0, |t| t.elapsed().as_secs());
        ui.horizontal(|ui| {
            ui.label(RichText::new(p.step_text()).size(12.0).color(theme::TEXT_2));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{}:{:02} elapsed", elapsed / 60, elapsed % 60))
                        .size(12.0)
                        .color(theme::TEXT_3),
                );
            });
        });
        ui.add_space(4.0);
        let l = if p.last.is_empty() { " ".to_string() } else { p.last.clone() };
        let font = FontId::monospace(11.5);
        let (txt, _) = crate::app::elide(ui, &l, &font, ui.available_width());
        ui.label(RichText::new(txt).font(font).color(theme::TEXT_3));
        ui.add_space(8.0);
        if let Some(a) = self.details_view(ui, &p.log_text()) {
            act = Some(a);
        }
        ui.add_space(12.0);
        let cancelling = self.py.cancel.load(Ordering::Relaxed);
        ui.horizontal(|ui| {
            ui.label(theme::hint(if cancelling {
                "Stopping pip and removing what was installed so far..."
            } else {
                "Cancel at any time: nothing is left behind."
            }));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_enabled_ui(!cancelling, |ui| {
                    let c =
                        widgets::button(ui, None, if cancelling { "Cancelling..." } else { "Cancel" }, Kind::Secondary);
                    self.marks.insert("python:cancel".into(), c.rect);
                    if c.clicked() {
                        act = Some(SheetAction::Cancel);
                    }
                });
            });
        });
        act
    }

    fn installed_body(
        &mut self,
        ui: &mut egui::Ui,
        s: &PyModeState,
        p: &Progress,
        pkgs: &Packages,
    ) -> Option<SheetAction> {
        let mut act = None;
        ui.add_space(6.0);
        ui.vertical_centered(|ui| {
            status_disc(ui, Icon::Check, theme::SUCCESS);
            ui.add_space(10.0);
            ui.label(RichText::new("Python components are on").size(17.0).family(theme::semibold()).color(theme::TEXT));
            ui.add_space(4.0);
            let mut what = Vec::new();
            if let Some(v) = &pkgs.numpy {
                what.push(format!("NumPy {v}"));
            }
            if let Some(v) = &pkgs.torch {
                what.push(format!("PyTorch {v}"));
            }
            what.push(format!("Python {}", s.python_version));
            ui.label(theme::dim(format!("{}, in {}.", what.join(", "), mb(s.env_bytes))));
        });
        ui.add_space(12.0);
        if let Some(why) = &p.torch_error {
            ui.horizontal_wrapped(|ui| {
                widgets::icon(ui, Icon::Warn, 14.0, theme::WARN);
                ui.label(RichText::new("PyTorch could not be installed; everything else is ready.").color(theme::WARN));
            });
            ui.label(RichText::new(why).monospace().size(11.0).color(theme::TEXT_3));
            ui.add_space(6.0);
        }
        ui.label(theme::hint(
            "Architectures with Python components now run from the machine picker. They run in this environment at \
             full speed: pausing and stepping are not available for them.",
        ));
        ui.add_space(8.0);
        if !p.log.is_empty() {
            if let Some(a) = self.details_view(ui, &p.log_text()) {
                act = Some(a);
            }
            ui.add_space(8.0);
        }
        ui.add_space(4.0);
        buttons_right(ui, |ui| {
            let t = widgets::button(ui, Some(Icon::ArrowRight), "Try an example", Kind::Primary)
                .on_hover_text("Load mac-soc-py: an SoC with a MAC array written in Python");
            self.marks.insert("python:try".into(), t.rect);
            if t.clicked() {
                act = Some(SheetAction::TryExample);
            }
            if widgets::button(ui, None, "Done", Kind::Secondary).clicked() {
                act = Some(SheetAction::Close);
            }
        });
        act
    }

    fn failed_body(
        &mut self,
        ui: &mut egui::Ui,
        msg: &str,
        f: Failure,
        p: Option<&Progress>,
        candidates: &[(String, String)],
    ) -> Option<SheetAction> {
        let mut act = None;
        let cancelled = f == Failure::Cancelled;
        ui.horizontal(|ui| {
            status_disc(
                ui,
                if cancelled { Icon::Info } else { Icon::Warn },
                if cancelled { theme::TEXT_2 } else { theme::ERROR },
            );
            ui.add_space(4.0);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 3.0;
                ui.label(RichText::new(f.title()).size(15.5).family(theme::semibold()).color(theme::TEXT));
                ui.label(theme::dim(f.cause()));
            });
        });
        ui.add_space(12.0);
        if let Some(p) = p.filter(|p| !p.reached.is_empty() && !cancelled) {
            for ph in p.phases() {
                step_row(ui, &ph.label(), p.state(ph), "");
            }
            ui.add_space(10.0);
        }
        ui.label(theme::caption(if cancelled { "Next" } else { "What to try" }));
        ui.add_space(6.0);
        for fix in f.fixes() {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let (r, _) = ui.allocate_exact_size(vec2(8.0, 18.0), Sense::hover());
                ui.painter().circle_filled(pos2(r.center().x, r.top() + 9.0), 2.5, theme::ACCENT);
                ui.label(RichText::new(*fix).size(13.0).color(theme::TEXT_2));
            });
        }
        if f == Failure::NoPython {
            ui.add_space(4.0);
            ui.hyperlink_to("python.org/downloads", "https://www.python.org/downloads/");
        }
        if f.offers_interpreter() || f.offers_wheel() {
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if f.offers_interpreter() && widgets::button(ui, None, "Choose Python...", Kind::Secondary).clicked() {
                    act = Some(SheetAction::Choose);
                }
                if f.offers_wheel()
                    && widgets::button(ui, None, "Install from a wheel file...", Kind::Secondary).clicked()
                {
                    act = Some(SheetAction::Wheel);
                }
            });
        }
        if !candidates.is_empty() {
            ui.add_space(8.0);
            egui::CollapsingHeader::new(theme::hint(format!("{} interpreters tried", candidates.len())))
                .id_salt("py-tried")
                .show(ui, |ui| {
                    for (c, why) in candidates {
                        ui.label(RichText::new(format!("{c}: {why}")).monospace().size(11.5).color(theme::TEXT_3));
                    }
                });
        }
        let details = match p {
            Some(p) if !p.log.is_empty() => format!("{msg}\n\n{}", p.log_text()),
            _ => msg.to_string(),
        };
        if !cancelled {
            ui.add_space(10.0);
            if let Some(a) = self.details_view(ui, &details) {
                act = Some(a);
            }
        }
        ui.add_space(14.0);
        ui.horizontal(|ui| {
            if !cancelled && widgets::button(ui, Some(Icon::Copy), "Copy details", Kind::Ghost).clicked() {
                act = Some(SheetAction::Copy(details.clone()));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let r = widgets::button(ui, Some(Icon::Reset), "Retry", Kind::Primary);
                self.marks.insert("python:retry".into(), r.rect);
                if r.clicked() {
                    act = Some(SheetAction::Retry(f));
                }
                if widgets::button(ui, None, "Close", Kind::Secondary).clicked() {
                    act = Some(SheetAction::Close);
                }
            });
        });
        act
    }

    /// "Show details": pip's output, selectable, with Copy.
    fn details_view(&mut self, ui: &mut egui::Ui, text: &str) -> Option<SheetAction> {
        let mut act = None;
        let open = self.py.details;
        let label = if open { "Hide details" } else { "Show details" };
        let r = ui.add(egui::Button::new(RichText::new(label).size(12.5).color(theme::ACCENT)).frame(false));
        let p = ui.painter();
        let chev = Rect::from_center_size(pos2(r.rect.right() + 8.0, r.rect.center().y), vec2(9.0, 9.0));
        if open {
            widgets::paint_icon(p, chev, Icon::Chevron, theme::ACCENT);
        } else {
            widgets::paint_icon(p, chev.translate(vec2(0.0, 0.0)), Icon::ArrowRight, theme::ACCENT);
        }
        if r.clicked() {
            self.py.details = !open;
        }
        if open {
            ui.add_space(6.0);
            egui::Frame::new()
                .fill(theme::BG)
                .stroke(Stroke::new(1.0, theme::BORDER))
                .corner_radius(8)
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    egui::ScrollArea::vertical().max_height(150.0).stick_to_bottom(true).show(ui, |ui| {
                        let mut t = if text.is_empty() { "(no output yet)".to_string() } else { text.to_string() };
                        ui.add(
                            egui::TextEdit::multiline(&mut t)
                                .font(FontId::monospace(11.0))
                                .text_color(theme::TEXT_2)
                                .frame(egui::Frame::NONE)
                                .desired_width(f32::INFINITY)
                                .interactive(true),
                        );
                    });
                });
            ui.add_space(4.0);
            if widgets::button(ui, Some(Icon::Copy), "Copy", Kind::Ghost).clicked() {
                act = Some(SheetAction::Copy(text.to_string()));
            }
        }
        act
    }
}

pub(crate) enum SheetAction {
    Close,
    Cancel,
    Install(Request),
    Retry(Failure),
    Choose,
    Wheel,
    TurnOff(bool),
    TryExample,
    Copy(String),
}

impl PyUi {
    /// Tests: the backend is replaced (see [`Fake`]).
    fn faked(&self) -> bool {
        #[cfg(test)]
        return self.fake.is_some();
        #[cfg(not(test))]
        false
    }
}

/// One line of the consent sheet's plan: an icon tile, a title and a hint.
fn plan_row(ui: &mut egui::Ui, icon: Icon, title: &str, sub: &str) {
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        let (r, _) = ui.allocate_exact_size(vec2(30.0, 30.0), Sense::hover());
        ui.painter().rect_filled(r, CornerRadius::same(7), theme::mix(theme::BG, theme::ACCENT, 0.14));
        widgets::paint_icon(ui.painter(), r.shrink(8.0), icon, theme::ACCENT);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(RichText::new(title).family(theme::semibold()).color(theme::TEXT));
            ui.label(RichText::new(sub).size(12.0).color(theme::TEXT_3));
        });
    });
}

/// A round tile with a status icon.
pub(crate) fn status_disc(ui: &mut egui::Ui, icon: Icon, c: egui::Color32) {
    let (r, _) = ui.allocate_exact_size(vec2(44.0, 44.0), Sense::hover());
    let p = ui.painter();
    p.circle_filled(r.center(), 21.0, theme::mix(theme::CARD, c, 0.16));
    p.circle_stroke(r.center(), 21.0, Stroke::new(1.0, theme::mix(theme::CARD, c, 0.4)));
    widgets::paint_icon(p, Rect::from_center_size(r.center(), vec2(20.0, 20.0)), icon, c);
}

/// One step of the install: its state icon, label and a detail at the right.
pub(crate) fn step_row(ui: &mut egui::Ui, label: &str, state: StepState, detail: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        let (r, _) = ui.allocate_exact_size(vec2(20.0, 26.0), Sense::hover());
        let c = r.center();
        let p = ui.painter();
        match state {
            StepState::Done => {
                p.circle_filled(c, 9.0, theme::mix(theme::CARD, theme::SUCCESS, 0.2));
                widgets::paint_icon(p, Rect::from_center_size(c, vec2(11.0, 11.0)), Icon::Check, theme::SUCCESS);
            }
            StepState::Current => {
                p.circle_stroke(c, 8.0, Stroke::new(2.0, theme::mix(theme::CARD, theme::ACCENT, 0.25)));
                egui::Spinner::new()
                    .size(18.0)
                    .color(theme::ACCENT)
                    .paint_at(ui, Rect::from_center_size(c, vec2(18.0, 18.0)));
            }
            StepState::Pending => {
                p.circle_stroke(c, 7.5, Stroke::new(1.2, theme::BORDER_STRONG));
            }
            StepState::Warned => {
                p.circle_filled(c, 9.0, theme::mix(theme::CARD, theme::WARN, 0.2));
                widgets::paint_icon(p, Rect::from_center_size(c, vec2(11.0, 11.0)), Icon::Warn, theme::WARN);
            }
            StepState::Failed => {
                p.circle_filled(c, 9.0, theme::mix(theme::CARD, theme::ERROR, 0.22));
                widgets::paint_icon(p, Rect::from_center_size(c, vec2(10.0, 10.0)), Icon::Close, theme::ERROR);
            }
        }
        let tc = match state {
            StepState::Current => theme::TEXT,
            StepState::Pending => theme::TEXT_3,
            StepState::Failed => theme::ERROR,
            _ => theme::TEXT_2,
        };
        let font = if state == StepState::Current { theme::semibold() } else { egui::FontFamily::Proportional };
        ui.label(RichText::new(label).size(13.5).family(font).color(tc));
        if !detail.is_empty() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(detail).size(12.0).color(theme::TEXT_3));
            });
        }
    });
}

/// The install's progress: a filled track with a soft moving sheen while
/// it works.
pub(crate) fn progress_bar(ui: &mut egui::Ui, frac: f32) {
    let w = ui.available_width();
    let (r, _) = ui.allocate_exact_size(vec2(w, 8.0), Sense::hover());
    let p = ui.painter();
    p.rect(r, CornerRadius::same(4), theme::BG, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
    let fw = (w * frac.clamp(0.0, 1.0)).max(8.0);
    let fill = Rect::from_min_size(r.min, vec2(fw, r.height()));
    p.rect_filled(fill, CornerRadius::same(4), theme::ACCENT_FILL);
    if frac < 1.0 && !theme::reduced_motion() {
        let t = ui.input(|i| i.time) as f32;
        let seg = (fw * 0.35).min(90.0);
        let x = (t * 0.6).fract() * (fw + seg) - seg;
        let s = Rect::from_min_max(
            pos2(fill.left() + x.max(0.0), fill.top()),
            pos2((fill.left() + x + seg).min(fill.right()), fill.bottom()),
        );
        if s.width() > 0.0 {
            p.rect_filled(s, CornerRadius::same(4), theme::mix(theme::ACCENT_FILL, theme::ACCENT, 0.55));
        }
    }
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
