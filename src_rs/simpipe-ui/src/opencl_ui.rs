//! OpenCL support: the compiler that opens OpenCL C kernels (`.cl`).
//!
//! * Opening a `.cl` kernel without a compiler (the PROGRAM menu, Home,
//!   File > Open, Your programs, the import wizard) shows a sheet with two
//!   ways forward: let simpipe set up a private ziglang (then the kernel
//!   opens and launches), or install it yourself (the command to copy, and
//!   how to point simpipe at it).
//! * Settings > OpenCL support: the switch (consent, then the guided install
//!   with progress, cancel and failures, as Python components), the status
//!   of the compiler in use (with Repair and Remove), and "use a compiler I
//!   have".
//!
//! Nothing installs without the user's consent. The app reads one small
//! state file and, while Settings shows this section, looks for a compiler
//! on a worker thread; the install runs on a worker thread too.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

use eframe::egui::{self, pos2, vec2, CornerRadius, FontId, Margin, RichText, Sense, Stroke};
use simpipe_core::gpu::opencl::CompilerSource;
use simpipe_core::opencl_env::{self, Detected, EnableOpts, OclState};
use simpipe_core::pymode::Step;

use crate::app::{App, Level};
use crate::pyflow::{self, Failure, Phase, Progress, StepState};
use crate::pymode_ui::{buttons_right, sheet_modal};
use crate::theme;
use crate::widgets::{self, Icon, Kind};

/// What to open again once a compiler is there.
#[derive(Clone, Debug)]
pub enum Reopen {
    /// A catalog entry (the PROGRAM menu, Home, Your programs).
    Entry(Box<crate::catalog::Entry>, bool),
    /// A file (File > Open, a drop, a recent file, the import wizard).
    Path(PathBuf),
    /// The import wizard's file: inspect it again.
    Wizard,
}

impl Reopen {
    /// The kernel's file name, for the sheet.
    fn name(&self, a: &App) -> String {
        let p = match self {
            Reopen::Entry(e, _) => return e.title.clone(),
            Reopen::Path(p) => Some(p.clone()),
            Reopen::Wizard => match &a.wizard.source {
                Some(crate::wizard::ImportSource::File(p)) => Some(p.clone()),
                _ => None,
            },
        };
        p.and_then(|p| p.file_name().map(|f| f.to_string_lossy().into_owned())).unwrap_or_else(|| "This kernel".into())
    }
}

/// What the sheet shows.
pub enum OclSheet {
    /// A kernel needs a compiler: install, or do it yourself.
    Needed {
        file: String,
    },
    /// The commands to install it yourself.
    Myself {
        file: Option<String>,
    },
    /// The switch was turned on: what will be installed.
    Consent,
    Installing(Progress),
    Installed {
        state: OclState,
        progress: Progress,
    },
    /// Failed or cancelled; nothing was installed.
    Failed {
        msg: String,
        failure: Failure,
        progress: Option<Progress>,
    },
    /// Turning it off: also remove the environment?
    TurnOff {
        remove: bool,
    },
}

pub(crate) enum OclMsg {
    Step(Step),
    Finished(Result<OclState, String>),
    Detected(Result<Detected, String>),
    /// A compiler the user picked, checked.
    Used(Result<OclState, String>),
}

/// The sheet's actions (also driven by the tests).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum OclAction {
    Close,
    Install,
    Myself,
    Back,
    Cancel,
    Retry,
    /// Pick a compiler with the file dialog.
    ChooseCompiler,
    /// Use this compiler (a clang, a Python with ziglang or a venv folder).
    UsePath(PathBuf),
    ChoosePython,
    CheckAgain,
    TurnOff(bool),
    TryExample,
    Copy(String),
}

/// Tests: the backend replaced, so no thread, process or file is touched.
#[cfg(test)]
#[derive(Default)]
pub struct OclFake {
    pub tx: Option<mpsc::Sender<OclMsg>>,
    pub calls: Vec<String>,
    pub state: OclState,
}

/// OpenCL support's state in the app.
pub struct OclUi {
    /// The state file, read when Settings opens and after every change.
    pub state: OclState,
    pub sheet: Option<OclSheet>,
    rx: Option<mpsc::Receiver<OclMsg>>,
    cancel: Arc<AtomicBool>,
    install: Option<std::thread::JoinHandle<()>>,
    /// The compiler search's answer (`None` until it has run).
    pub detected: Option<Result<Detected, String>>,
    detect_rx: Option<mpsc::Receiver<OclMsg>>,
    /// A "check again" asked from the sheet: reopen when found.
    check_then_reopen: bool,
    /// The Settings window was just opened: refresh.
    pub refreshed: bool,
    /// Show Settings > OpenCL support (Settings opens there).
    pub scroll_to: bool,
    pub started: Option<Instant>,
    /// The kernel being opened (set before each load).
    pub reopen: Option<Reopen>,
    /// Hold `reopen` while a catalog entry opens (it loads through the paths
    /// that would set their own).
    pub hold: bool,
    /// The kernel to open once the install from its sheet succeeds.
    pending: Option<Reopen>,
    /// The details (pip's output) are shown.
    pub details: bool,
    /// When a command was copied, and which (the "Copied" confirmation).
    pub(crate) copied: Option<(String, Instant)>,
    /// The last "use a compiler I have" or "check again" problem.
    pub note: Option<String>,
    /// Screenshot mode: the environments folder shown instead of the real one.
    pub shown_root: Option<PathBuf>,
    #[cfg(test)]
    pub fake: Option<OclFake>,
}

impl Default for OclUi {
    fn default() -> Self {
        OclUi {
            state: OclState::default(),
            sheet: None,
            rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            install: None,
            detected: None,
            detect_rx: None,
            check_then_reopen: false,
            refreshed: false,
            scroll_to: false,
            started: None,
            reopen: None,
            hold: false,
            pending: None,
            details: false,
            copied: None,
            note: None,
            shown_root: None,
            #[cfg(test)]
            fake: None,
        }
    }
}

impl OclUi {
    /// An install or a check is running.
    pub fn busy(&self) -> bool {
        self.rx.is_some()
    }

    pub fn working(&self) -> bool {
        matches!(self.sheet, Some(OclSheet::Installing(_)))
    }

    pub fn cancelling(&self) -> bool {
        self.cancel.load(Ordering::Relaxed) && self.busy()
    }

    fn faked(&self) -> bool {
        #[cfg(test)]
        return self.fake.is_some();
        #[cfg(not(test))]
        false
    }

    /// A compiler simpipe finds by itself (SIMPIPE_CLANG, PATH, a Python
    /// with ziglang), while OpenCL support is off.
    pub fn found_automatically(&self) -> Option<&Detected> {
        match &self.detected {
            Some(Ok(d)) if matches!(d.source, CompilerSource::EnvVar | CompilerSource::Found) => Some(d),
            _ => None,
        }
    }

    /// Whether the switch reads on.
    pub fn on(&self) -> bool {
        (self.state.enabled && (self.state.command().is_some() || self.faked())) || self.found_automatically().is_some()
    }

    /// Remember the kernel being opened (unless a catalog entry holds it).
    pub fn opening(&mut self, r: Reopen) {
        if !self.hold {
            self.reopen = Some(r);
        }
    }

    pub(crate) fn copied_now(&self, text: &str) -> bool {
        self.copied.as_ref().is_some_and(|(t, at)| t == text && at.elapsed().as_secs_f32() < 1.8)
    }
}

fn mb(bytes: u64) -> String {
    format!("{:.0} MB", bytes as f64 / 1e6)
}

/// Failures, in OpenCL support's words.
fn title(f: Failure) -> &'static str {
    match f {
        Failure::NoWheels => "No ziglang for this computer",
        Failure::Other => "The setup did not finish",
        f => f.title(),
    }
}

fn cause(f: Failure) -> &'static str {
    match f {
        Failure::Cancelled => "Nothing was installed, and the partly made environment was removed.",
        Failure::NoPython => "simpipe needs Python 3.9 or newer to set up the compiler, and found none here.",
        Failure::NoWheels => "The package index has no ziglang build for this platform.",
        Failure::Network => "pip could not reach the package index. Nothing was installed.",
        Failure::Proxy => "pip reached the network, but a proxy or an intercepting certificate refused it.",
        Failure::Disk => "There was no room left to finish. Nothing was installed.",
        Failure::Other => "Something stopped the setup. Nothing was installed.",
    }
}

fn fixes(f: Failure) -> &'static [&'static str] {
    match f {
        Failure::Cancelled => &["Start again whenever you like: nothing is left behind."],
        Failure::NoPython => &[
            "Install Python 3.12 from python.org (or your package manager), then try again.",
            "Or choose an interpreter you already have, or a compiler you already have.",
        ],
        Failure::NoWheels => &[
            "Use a clang with the SPIR-V target that you already have.",
            "Precompiled .spv kernels open without a compiler.",
        ],
        Failure::Network => {
            &["Check the internet connection, then try again.", "Or install it yourself later and point simpipe at it."]
        }
        Failure::Proxy => &[
            "Behind a corporate proxy, set HTTPS_PROXY, or run: pip config set global.proxy http://host:port",
            "If your network replaces certificates, point pip at the company's: pip config set global.cert FILE",
        ],
        Failure::Disk => &[
            "Free about 400 MB on the disk of the simpipe home, then try again.",
            "Set SIMPIPE_HOME to put the environment on another disk.",
        ],
        Failure::Other => &["Read the details below, then try again.", "Copy the details to report a problem."],
    }
}

impl App {
    /// Screenshot mode: OpenCL support in state `shot` of
    /// [`crate::shots::OCL_SHOTS`], with sample data (nothing is installed).
    pub(crate) fn ocl_shot_named(&mut self, shot: &str) {
        let root = PathBuf::from(if cfg!(windows) {
            r"C:\Users\you\AppData\Local\simpipe-opencl"
        } else if cfg!(target_os = "macos") {
            "/Users/you/Library/Application Support/simpipe/opencl"
        } else {
            "/home/you/.local/share/simpipe/opencl"
        });
        let env = root.join(format!("env-{}", opencl_env::ZIGLANG_VERSION));
        let installed = OclState {
            enabled: true,
            env: env.to_string_lossy().into_owned(),
            ziglang_version: opencl_env::ZIGLANG_VERSION.into(),
            python_version: "3.12.8".into(),
            base_python: "/opt/homebrew/bin/python3.12".into(),
            created: 0,
            env_bytes: 401_200_000,
            custom: Vec::new(),
        };
        let sample = || {
            let mut p = Progress::opencl();
            for s in [
                Step::FindPython,
                Step::CreateVenv,
                Step::Install { line: format!("installing ziglang=={}", opencl_env::ZIGLANG_VERSION) },
                Step::Install { line: format!("Collecting ziglang=={}", opencl_env::ZIGLANG_VERSION) },
                Step::Install {
                    line: format!(
                        "  Downloading ziglang-{}-py3-none-macosx_13_0_arm64.whl (100.4 MB)",
                        opencl_env::ZIGLANG_VERSION
                    ),
                },
            ] {
                p.apply(&s);
            }
            p
        };
        let fail = |msg: &str| {
            let mut p = sample();
            p.fail();
            let failure = pyflow::classify(msg, &p.log);
            OclSheet::Failed { msg: msg.to_string(), failure, progress: Some(p) }
        };
        let o = &mut self.ocl;
        o.refreshed = true;
        o.scroll_to = true;
        o.shown_root = Some(root.clone());
        o.details = false;
        o.note = None;
        o.copied = None;
        o.state = OclState::default();
        o.detected = Some(Err(opencl_env::missing_message()));
        o.reopen = Some(Reopen::Path(PathBuf::from("examples/gpu/opencl/vector_add.cl")));
        o.started = Instant::now().checked_sub(std::time::Duration::from_secs(37));
        let (install, _) = opencl_env::self_install_commands();
        o.sheet = match shot {
            "needed" => Some(OclSheet::Needed { file: "vector_add.cl".into() }),
            "myself" => Some(OclSheet::Myself { file: Some("vector_add.cl".into()) }),
            "myself-copied" => {
                o.copied = Some((install, Instant::now() + std::time::Duration::from_secs(5)));
                o.note = Some("No compiler found yet. Run the commands above, then check again.".into());
                Some(OclSheet::Myself { file: Some("vector_add.cl".into()) })
            }
            "consent" => Some(OclSheet::Consent),
            "installing" => Some(OclSheet::Installing(sample())),
            "details" => {
                o.details = true;
                Some(OclSheet::Installing(sample()))
            }
            "installed" => {
                o.state = installed.clone();
                let mut p = sample();
                p.apply(&Step::Verify);
                p.apply(&Step::Done);
                Some(OclSheet::Installed { state: installed.clone(), progress: p })
            }
            "on" => {
                o.state = installed.clone();
                o.detected = None;
                None
            }
            "found" => {
                o.detected = Some(Ok(Detected {
                    command: vec!["/usr/local/bin/python3".into(), "-m".into(), "ziglang".into(), "clang".into()],
                    source: CompilerSource::Found,
                    version: Some(opencl_env::ZIGLANG_VERSION.into()),
                    location: Some("/usr/local/lib/python3.12/site-packages/ziglang".into()),
                    bytes: 399_800_000,
                }));
                None
            }
            "chosen" => {
                o.state =
                    OclState { enabled: true, custom: vec!["/opt/llvm-19/bin/clang".into()], ..Default::default() };
                o.detected = Some(Ok(Detected {
                    command: o.state.custom.clone(),
                    source: CompilerSource::Chosen,
                    version: Some("clang version 19.1.7".into()),
                    location: None,
                    bytes: 0,
                }));
                None
            }
            "turnoff" => {
                o.state = installed.clone();
                Some(OclSheet::TurnOff { remove: true })
            }
            "network" => Some(fail(
                "pip could not install ziglang (exit status: 1):\nWARNING: Retrying (Retry(total=4)) after connection \
                 broken by 'NewConnectionError: Failed to establish a new connection: [Errno 8] nodename nor servname \
                 provided, or not known'\nERROR: Could not find a version that satisfies the requirement ziglang",
            )),
            "proxy" => Some(fail(
                "pip could not install ziglang (exit status: 1):\nWARNING: Retrying after connection broken by \
                 'ProxyError('Cannot connect to proxy.', OSError('Tunnel connection failed: 407 Proxy Authentication \
                 Required'))'",
            )),
            "disk" => Some(fail(
                "pip could not install ziglang (exit status: 1):\nERROR: Could not install packages due to an \
                 OSError: [Errno 28] No space left on device",
            )),
            "nowheel" => Some(fail(&format!(
                "no ziglang {v} package is published for this platform (pip said:\nERROR: No matching distribution \
                 found for ziglang=={v})",
                v = opencl_env::ZIGLANG_VERSION
            ))),
            "nopython" => Some(OclSheet::Failed {
                msg: "no usable Python 3.9 or newer (64-bit, with venv) was found".into(),
                failure: Failure::NoPython,
                progress: None,
            }),
            "cancelled" => Some(fail(opencl_env::CANCELLED)),
            _ => None,
        };
    }

    // ------------------------------------------------------------- backend

    fn ocl_backend_state(&mut self) -> OclState {
        #[cfg(test)]
        if let Some(f) = &mut self.ocl.fake {
            return f.state.clone();
        }
        opencl_env::state()
    }

    fn ocl_backend_disable(&mut self, remove: bool) -> Result<(), String> {
        #[cfg(test)]
        if let Some(f) = &mut self.ocl.fake {
            f.calls.push(format!("disable(remove={remove})"));
            f.state.enabled = false;
            if remove {
                f.state = OclState::default();
            }
            return Ok(());
        }
        opencl_env::disable(remove)
    }

    fn ocl_backend_forget_chosen(&mut self) -> Result<OclState, String> {
        #[cfg(test)]
        if let Some(f) = &mut self.ocl.fake {
            f.calls.push("forget-chosen".into());
            f.state.custom.clear();
            f.state.enabled = !f.state.env.is_empty();
            return Ok(f.state.clone());
        }
        opencl_env::forget_chosen()
    }

    /// Switch on an environment that is there already (a quick write).
    fn ocl_backend_switch_on(&mut self) -> Result<OclState, String> {
        #[cfg(test)]
        if let Some(f) = &mut self.ocl.fake {
            f.calls.push("switch-on".into());
            f.state.enabled = true;
            return Ok(f.state.clone());
        }
        opencl_env::enable(&EnableOpts::default(), &mut |_| {}, &AtomicBool::new(false))
    }

    /// Tests: a channel stands in for a thread; true if it did.
    #[allow(unused_variables)]
    fn ocl_fake_thread(&mut self, what: &str, detect: bool) -> bool {
        #[cfg(test)]
        if let Some(f) = &mut self.ocl.fake {
            let (tx, rx) = mpsc::channel();
            f.tx = Some(tx);
            f.calls.push(what.to_string());
            if detect {
                self.ocl.detect_rx = Some(rx);
            } else {
                self.ocl.rx = Some(rx);
            }
            return true;
        }
        false
    }

    /// Read the state file (cheap; no process).
    pub(crate) fn ocl_refresh(&mut self) {
        if self.session.capture {
            return;
        }
        self.ocl.state = self.ocl_backend_state();
    }

    /// Look for a compiler on a worker thread (a few short processes).
    pub(crate) fn ocl_detect(&mut self, ctx: &egui::Context) {
        if self.session.capture || self.ocl.detect_rx.is_some() {
            return;
        }
        if self.ocl_fake_thread("detect", true) {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.ocl.detect_rx = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            simpipe_core::gpu::opencl::forget_compiler();
            let _ = tx.send(OclMsg::Detected(opencl_env::detect()));
            ctx.request_repaint();
        });
    }

    // ---------------------------------------------------------------- flow

    /// A kernel could not open for want of a compiler: offer the two ways.
    pub(crate) fn ocl_needed(&mut self) {
        let file = match self.ocl.reopen.clone() {
            Some(r) => r.name(self),
            None => "This kernel".into(),
        };
        self.ocl.note = None;
        self.ocl.details = false;
        if !self.ocl.working() {
            self.ocl.sheet = Some(OclSheet::Needed { file });
        }
    }

    /// The switch was flipped.
    pub(crate) fn ocl_toggle(&mut self, on: bool) {
        if self.ocl.working() {
            return;
        }
        self.ocl.note = None;
        if !on {
            self.ocl.sheet = Some(OclSheet::TurnOff { remove: !self.ocl.state.env.is_empty() });
            return;
        }
        let s = self.ocl.state.clone();
        if s.ziglang_version == opencl_env::ZIGLANG_VERSION && (s.python().is_some() || self.ocl.faked()) {
            match self.ocl_backend_switch_on() {
                Ok(_) => self.log(Level::Info, "OpenCL support is on"),
                Err(e) => self.log(Level::Error, e),
            }
            self.ocl_after_change();
        } else {
            self.ocl.pending = None;
            self.ocl.sheet = Some(OclSheet::Consent);
        }
    }

    /// The state changed: read it again and look for the compiler again.
    fn ocl_after_change(&mut self) {
        self.ocl_refresh();
        if !self.ocl.faked() {
            simpipe_core::gpu::opencl::forget_compiler();
        }
        self.ocl.detected = None;
    }

    /// Run the install on a worker thread.
    fn ocl_install(&mut self, ctx: &egui::Context, upgrade: bool) {
        if self.ocl.busy() {
            return;
        }
        self.ocl.sheet = Some(OclSheet::Installing(Progress::opencl()));
        self.ocl.started = Some(Instant::now());
        self.ocl.cancel = Arc::new(AtomicBool::new(false));
        self.ocl.details = false;
        if self.ocl_fake_thread(&format!("install(upgrade={upgrade})"), false) {
            return;
        }
        let python = Some(self.session.settings.python_path.clone()).filter(|p| !p.is_empty()).map(PathBuf::from);
        let cancel = self.ocl.cancel.clone();
        let (tx, rx) = mpsc::channel();
        self.ocl.rx = Some(rx);
        let ctx = ctx.clone();
        self.ocl.install = Some(std::thread::spawn(move || {
            let o = EnableOpts { python, upgrade, ..Default::default() };
            let tx2 = tx.clone();
            let c2 = ctx.clone();
            let r = opencl_env::enable(
                &o,
                &mut |s| {
                    let _ = tx2.send(OclMsg::Step(s));
                    c2.request_repaint();
                },
                &cancel,
            );
            let _ = tx.send(OclMsg::Finished(r));
            ctx.request_repaint();
        }));
    }

    /// Check a compiler the user picked, on a worker thread.
    fn ocl_use(&mut self, ctx: &egui::Context, path: PathBuf) {
        if self.ocl.busy() {
            return;
        }
        self.ocl.note = None;
        if self.ocl_fake_thread(&format!("use({})", path.display()), false) {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.ocl.rx = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(OclMsg::Used(opencl_env::use_existing(&path)));
            ctx.request_repaint();
        });
    }

    /// The app is closing: cancel an install and wait (at most `wait`).
    pub(crate) fn ocl_shutdown(&mut self, wait: std::time::Duration) {
        let Some(h) = self.ocl.install.take() else { return };
        self.ocl.cancel.store(true, Ordering::Relaxed);
        let t0 = Instant::now();
        while !h.is_finished() && t0.elapsed() < wait {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }

    fn ocl_turn_off(&mut self, remove: bool) {
        let freed = self.ocl.state.env_bytes;
        match self.ocl_backend_disable(remove) {
            Ok(()) if remove && freed > 0 => {
                self.log(Level::Info, format!("OpenCL support is off; environment removed ({} freed)", mb(freed)))
            }
            Ok(()) => self.log(Level::Info, "OpenCL support is off"),
            Err(e) => self.log(Level::Error, e),
        }
        self.ocl_after_change();
    }

    /// Open the kernel again (after the install or a check), then launch it.
    fn ocl_reopen(&mut self, r: Reopen) {
        #[cfg(test)]
        {
            let call = format!("reopen({})", r.name(self));
            if let Some(f) = &mut self.ocl.fake {
                f.calls.push(call);
            }
        }
        match r {
            Reopen::Entry(e, autorun) => self.launch_entry(&e, autorun),
            Reopen::Path(p) => self.open_path(&p),
            Reopen::Wizard => {
                if let Some(crate::wizard::ImportSource::File(p)) = self.wizard.source.clone() {
                    let name = std::mem::take(&mut self.wizard.name);
                    self.wizard.set_file(&p);
                    if !name.is_empty() {
                        self.wizard.name = name;
                    }
                }
                return;
            }
        }
        // It opened (no new sheet): launch it.
        if self.ocl.sheet.is_none() && self.mode == crate::app::Mode::Gpu && self.kernel.is_ok() && !self.gpu_busy {
            self.launch_gpu();
            self.tab = crate::app::Tab::GpuDashboard;
        }
    }

    /// Messages from the worker threads.
    pub(crate) fn ocl_poll(&mut self) {
        if let Some(rx) = &self.ocl.detect_rx {
            match rx.try_recv() {
                Ok(OclMsg::Detected(r)) => {
                    self.ocl.detect_rx = None;
                    let found = r.is_ok();
                    self.ocl.detected = Some(r);
                    if std::mem::take(&mut self.ocl.check_then_reopen) {
                        if found {
                            self.ocl.sheet = None;
                            if let Some(re) = self.ocl.pending.take() {
                                self.toast(Level::Info, "Found a compiler: opening the kernel");
                                self.ocl_reopen(re);
                            } else {
                                self.toast(Level::Info, "Found a compiler: OpenCL C kernels open now");
                            }
                        } else {
                            self.ocl.note =
                                Some("No compiler found yet. Run the commands above, then check again.".into());
                        }
                    }
                }
                Ok(_) => {}
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => self.ocl.detect_rx = None,
            }
        }
        let Some(rx) = &self.ocl.rx else { return };
        let mut msgs = Vec::new();
        let gone = loop {
            match rx.try_recv() {
                Ok(m) => msgs.push(m),
                Err(mpsc::TryRecvError::Empty) => break false,
                Err(mpsc::TryRecvError::Disconnected) => break true,
            }
        };
        if gone && !msgs.iter().any(|m| matches!(m, OclMsg::Finished(_) | OclMsg::Used(_))) {
            msgs.push(OclMsg::Finished(Err(
                "internal error: the OpenCL setup stopped unexpectedly; nothing was installed".into(),
            )));
        }
        for m in msgs {
            match m {
                OclMsg::Step(s) => {
                    if let Some(OclSheet::Installing(p)) = &mut self.ocl.sheet {
                        p.apply(&s);
                    }
                }
                OclMsg::Finished(r) => {
                    self.ocl.rx = None;
                    self.ocl.install = None;
                    self.ocl_finished(r);
                }
                OclMsg::Used(r) => {
                    self.ocl.rx = None;
                    match r {
                        Ok(s) => {
                            self.log(Level::Info, format!("OpenCL support is on, with {}", s.custom.join(" ")));
                            self.ocl_after_change();
                            self.ocl.sheet = None;
                            match self.ocl.pending.take() {
                                Some(re) => self.ocl_reopen(re),
                                None => self.toast(Level::Info, "OpenCL support is on, with your compiler"),
                            }
                        }
                        Err(e) => {
                            self.log(Level::Warn, format!("OpenCL support: {e}"));
                            self.ocl.note = Some(e);
                        }
                    }
                }
                OclMsg::Detected(_) => {}
            }
        }
    }

    fn ocl_finished(&mut self, r: Result<OclState, String>) {
        let mut progress = match self.ocl.sheet.take() {
            Some(OclSheet::Installing(p)) => p,
            _ => Progress::opencl(),
        };
        match r {
            Ok(s) => {
                progress.apply(&Step::Done);
                self.log(
                    Level::Info,
                    format!(
                        "OpenCL support is on: ziglang {}, {} in {}\n{}",
                        s.ziglang_version,
                        mb(s.env_bytes),
                        s.env,
                        progress.log_text()
                    ),
                );
                self.ocl_after_change();
                match self.ocl.pending.take() {
                    // Opened from a kernel: open it now.
                    Some(re) => {
                        self.toast(Level::Info, "OpenCL support is ready: opening the kernel");
                        self.ocl_reopen(re);
                    }
                    None => self.ocl.sheet = Some(OclSheet::Installed { state: s, progress }),
                }
            }
            Err(e) => {
                progress.fail();
                let failure = pyflow::classify(&e, &progress.log);
                if failure == Failure::Cancelled {
                    self.log(Level::Info, "OpenCL support: the setup was cancelled; nothing was installed");
                } else {
                    self.log(
                        Level::Error,
                        format!("OpenCL support was not set up: {}\n{e}\n{}", title(failure), progress.log_text()),
                    );
                }
                self.ocl.sheet = Some(OclSheet::Failed { msg: e, failure, progress: Some(progress) });
                self.ocl_refresh();
            }
        }
    }

    fn ocl_choose_compiler(&mut self) -> Option<PathBuf> {
        if self.session.capture {
            return None;
        }
        crate::dialogs::FileDialog::new()
            .set_title("Choose a clang, or the Python of an environment with ziglang")
            .pick_file()
    }

    pub(crate) fn ocl_action(&mut self, ctx: &egui::Context, a: OclAction) {
        match a {
            OclAction::Close => {
                self.ocl.sheet = None;
                self.ocl.details = false;
                self.ocl.note = None;
                self.ocl.pending = None;
                self.ocl.check_then_reopen = false;
                self.ocl_refresh();
            }
            OclAction::Install => {
                // From a kernel's sheet: open it once installed.
                if matches!(self.ocl.sheet, Some(OclSheet::Needed { .. } | OclSheet::Myself { .. })) {
                    self.ocl.pending = self.ocl.reopen.clone();
                }
                self.ocl_install(ctx, false);
            }
            OclAction::Retry => {
                let upgrade = !self.ocl.state.env.is_empty();
                self.ocl_install(ctx, upgrade);
            }
            OclAction::Myself => {
                let file = match &self.ocl.sheet {
                    Some(OclSheet::Needed { file }) => Some(file.clone()),
                    _ => None,
                };
                if file.is_some() {
                    self.ocl.pending = self.ocl.reopen.clone();
                }
                self.ocl.note = None;
                self.ocl.sheet = Some(OclSheet::Myself { file });
            }
            OclAction::Back => {
                let file = match &self.ocl.sheet {
                    Some(OclSheet::Myself { file: Some(f) }) => Some(f.clone()),
                    _ => None,
                };
                self.ocl.note = None;
                self.ocl.sheet = Some(match file {
                    Some(file) => OclSheet::Needed { file },
                    None => OclSheet::Consent,
                });
            }
            OclAction::Cancel => self.ocl.cancel.store(true, Ordering::Relaxed),
            OclAction::ChooseCompiler => {
                if let Some(p) = self.ocl_choose_compiler() {
                    self.ocl_action(ctx, OclAction::UsePath(p));
                }
            }
            OclAction::UsePath(p) => {
                if self.ocl.pending.is_none()
                    && matches!(self.ocl.sheet, Some(OclSheet::Needed { .. } | OclSheet::Myself { file: Some(_) }))
                {
                    self.ocl.pending = self.ocl.reopen.clone();
                }
                self.ocl_use(ctx, p);
            }
            OclAction::ChoosePython => {
                if !self.session.capture {
                    if let Some(p) =
                        crate::dialogs::FileDialog::new().set_title("Choose a Python interpreter").pick_file()
                    {
                        self.session.settings.python_path = p.to_string_lossy().into_owned();
                        self.ocl_install(ctx, false);
                    }
                }
            }
            OclAction::CheckAgain => {
                self.ocl.note = None;
                self.ocl.check_then_reopen = true;
                if self.ocl.pending.is_none() {
                    self.ocl.pending = self.ocl.reopen.clone().filter(|_| {
                        matches!(self.ocl.sheet, Some(OclSheet::Myself { file: Some(_) } | OclSheet::Needed { .. }))
                    });
                }
                self.ocl.detect_rx = None;
                self.ocl_detect(ctx);
            }
            OclAction::TurnOff(remove) => {
                self.ocl.sheet = None;
                self.ocl_turn_off(remove);
            }
            OclAction::TryExample => {
                self.ocl.sheet = None;
                self.session.settings_open = false;
                let e = self.catalog.iter().find(|e| e.gpu && e.isa == "OpenCL" && e.title.contains("vector")).cloned();
                if let Some(e) = e.or_else(|| self.catalog.iter().find(|e| e.gpu && e.isa == "OpenCL").cloned()) {
                    self.launch_entry(&e, false);
                    if self.kernel.is_ok() && self.ocl.sheet.is_none() {
                        self.launch_gpu();
                        self.tab = crate::app::Tab::GpuDashboard;
                    }
                }
            }
            OclAction::Copy(text) => {
                ctx.copy_text(text.clone());
                self.ocl.copied = Some((text, Instant::now()));
            }
        }
    }

    // ------------------------------------------------------------ Settings

    /// The switch row of Settings > OpenCL support.
    pub(crate) fn opencl_switch(&mut self, ui: &mut egui::Ui) {
        if !self.ocl.refreshed {
            self.ocl.refreshed = true;
            self.ocl_refresh();
            self.ocl.detected = None;
        }
        if self.ocl.detected.is_none() {
            self.ocl_detect(ui.ctx());
        }
        if std::mem::take(&mut self.ocl.scroll_to) {
            ui.scroll_to_cursor(Some(egui::Align::TOP));
        }
        let working = self.ocl.working() || self.ocl.cancelling();
        let auto = self.ocl.found_automatically().is_some() && !self.ocl.state.enabled;
        // Screenshot mode shows sample states whose files are not there.
        let sample_on = self.session.capture && self.ocl.state.enabled;
        let mut on = self.ocl.on() || sample_on || working;
        let state = if working {
            "Setting up"
        } else if auto {
            "Found"
        } else if on {
            "On"
        } else {
            "Off"
        };
        let resp = ui
            .add_enabled_ui(!auto, |ui| widgets::switch_large(ui, &mut on, working))
            .inner
            .on_disabled_hover_text("simpipe found a compiler on this computer: nothing needs installing");
        self.marks.insert("opencl:switch".into(), resp.rect);
        ui.label(RichText::new(state).size(12.5).family(theme::semibold()).color(if on {
            theme::SUCCESS
        } else {
            theme::TEXT_3
        }));
        if resp.changed() {
            self.ocl_toggle(on);
        }
    }

    /// Settings > OpenCL support > Compiler: its status and actions.
    pub(crate) fn opencl_env_block(&mut self, ui: &mut egui::Ui) {
        let s = self.ocl.state.clone();
        let fact = |ui: &mut egui::Ui, k: &str, v: &str, c: egui::Color32| {
            ui.label(RichText::new(k).size(12.5).color(theme::TEXT_3));
            ui.label(RichText::new(v).size(13.0).family(theme::semibold()).color(c));
            ui.end_row();
        };
        let present = s.command().is_some() || self.session.capture || self.ocl.faked();
        if s.enabled && present && s.custom.is_empty() {
            // simpipe's private environment.
            egui::Grid::new("ocl-status").num_columns(2).spacing([22.0, 7.0]).show(ui, |ui| {
                fact(ui, "ziglang", &s.ziglang_version, theme::TEXT);
                fact(ui, "Python", &s.python_version, theme::TEXT);
                fact(ui, "Size", &mb(s.env_bytes), theme::TEXT);
            });
            ui.add_space(8.0);
            ui.label(RichText::new(&s.env).monospace().size(11.5).color(theme::TEXT_3));
            ui.add_space(10.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let r = widgets::button(ui, Some(Icon::Reset), "Repair", Kind::Secondary)
                    .on_hover_text("Build the environment again (the current one stays until the new one works)");
                self.marks.insert("opencl:repair".into(), r.rect);
                if r.clicked() {
                    let ctx = ui.ctx().clone();
                    self.ocl.pending = None;
                    self.ocl_install(&ctx, true);
                }
                if widgets::button(ui, Some(Icon::Open), "Open folder", Kind::Ghost).clicked() && !self.session.capture
                {
                    crate::pymode_ui::open_in_file_manager(Path::new(&s.env));
                }
                if widgets::button(ui, Some(Icon::Close), "Remove...", Kind::Ghost)
                    .on_hover_text("Turn OpenCL support off and delete the environment")
                    .clicked()
                {
                    self.ocl.sheet = Some(OclSheet::TurnOff { remove: true });
                }
            });
        } else if s.enabled && present {
            // A compiler the user chose.
            let version = match &self.ocl.detected {
                Some(Ok(d)) if d.command == s.custom => d.version.clone().unwrap_or_else(|| "unknown".into()),
                Some(_) => "unknown".into(),
                None => "...".into(),
            };
            egui::Grid::new("ocl-chosen").num_columns(2).spacing([22.0, 7.0]).show(ui, |ui| {
                fact(ui, "From", "Your choice", theme::TEXT);
                fact(ui, "Version", &version, theme::TEXT);
            });
            ui.add_space(8.0);
            ui.label(RichText::new(s.custom.join(" ")).monospace().size(11.5).color(theme::TEXT_3));
        } else if s.enabled {
            ui.horizontal_wrapped(|ui| {
                widgets::icon(ui, Icon::Warn, 14.0, theme::WARN);
                ui.label(RichText::new("The compiler is missing.").color(theme::WARN));
                if widgets::button(ui, Some(Icon::Reset), "Repair", Kind::Primary).clicked() {
                    let ctx = ui.ctx().clone();
                    self.ocl_install(&ctx, true);
                }
            });
        } else if let Some(d) = self.ocl.found_automatically().cloned() {
            ui.horizontal(|ui| {
                widgets::icon(ui, Icon::Check, 14.0, theme::SUCCESS);
                ui.label(
                    RichText::new("Found automatically: nothing needs installing.")
                        .family(theme::semibold())
                        .color(theme::TEXT),
                );
            });
            ui.add_space(8.0);
            let python = d.command.get(1).is_some_and(|a| a == "-m");
            egui::Grid::new("ocl-found").num_columns(2).spacing([22.0, 7.0]).show(ui, |ui| {
                let from = if d.source == CompilerSource::EnvVar { "SIMPIPE_CLANG" } else { "This computer" };
                fact(ui, "From", from, theme::TEXT);
                if let Some(v) = &d.version {
                    fact(ui, if python { "ziglang" } else { "Version" }, v, theme::TEXT);
                }
                if d.bytes > 0 && python {
                    fact(ui, "Size", &mb(d.bytes), theme::TEXT);
                }
            });
            ui.add_space(8.0);
            ui.label(RichText::new(d.command.join(" ")).monospace().size(11.5).color(theme::TEXT_3));
        } else if self.ocl.detected.is_none() && !self.session.capture {
            ui.horizontal(|ui| {
                ui.add(egui::Spinner::new().size(14.0).color(theme::ACCENT));
                ui.label(theme::dim("Looking for a compiler on this computer..."));
            });
        } else {
            notice(ui);
            ui.add_space(6.0);
            if !s.env.is_empty() {
                ui.label(theme::dim(format!(
                    "The environment is kept on disk ({}), so turning the switch on again is instant.",
                    mb(s.env_bytes)
                )));
                ui.add_space(8.0);
                if widgets::button(
                    ui,
                    Some(Icon::Close),
                    &format!("Remove it (frees {})", mb(s.env_bytes)),
                    Kind::Secondary,
                )
                .clicked()
                {
                    self.ocl_turn_off(true);
                }
            } else {
                ui.label(theme::hint(format!(
                    "Turning the switch on shows what will be installed (about {} MB) and asks first.",
                    opencl_env::SIZE_MB
                )));
            }
        }
    }

    /// Settings > OpenCL support > Use your own compiler.
    pub(crate) fn opencl_compiler_control(&mut self, ui: &mut egui::Ui) {
        let custom = self.ocl.state.enabled && !self.ocl.state.custom.is_empty();
        if custom && widgets::icon_button(ui, Icon::Close, "Stop using it").clicked() {
            match self.ocl_backend_forget_chosen() {
                Ok(_) => self.log(Level::Info, "OpenCL support no longer uses your compiler"),
                Err(e) => self.log(Level::Error, e),
            }
            self.ocl_after_change();
        }
        let busy = self.ocl.busy() && !self.ocl.working();
        let r = ui.add_enabled_ui(!busy, |ui| widgets::button(ui, None, "Choose...", Kind::Secondary)).inner;
        self.marks.insert("opencl:choose".into(), r.rect);
        if r.clicked() {
            let ctx = ui.ctx().clone();
            self.ocl_action(&ctx, OclAction::ChooseCompiler);
        }
        let font = FontId::proportional(12.5);
        let shown = if busy {
            "Checking...".to_string()
        } else if custom {
            self.ocl.state.custom.first().cloned().unwrap_or_default()
        } else {
            "None chosen".to_string()
        };
        let (txt, _) = crate::app::elide(ui, &shown, &font, ui.available_width() - 4.0);
        ui.label(RichText::new(txt).font(font).color(if custom { theme::TEXT } else { theme::TEXT_3 }));
    }

    /// Below the compiler control: why a picked compiler was refused.
    pub(crate) fn opencl_note(&mut self, ui: &mut egui::Ui) {
        if let (Some(n), None) = (self.ocl.note.clone(), &self.ocl.sheet) {
            ui.add_space(8.0);
            ui.horizontal_top(|ui| {
                widgets::icon(ui, Icon::Warn, 14.0, theme::WARN);
                ui.add(egui::Label::new(RichText::new(n).size(12.5).color(theme::TEXT_2)).wrap());
            });
        }
    }

    // --------------------------------------------------------------- sheet

    /// The sheet: a kernel's two ways, the install, its result, turning off.
    pub(crate) fn opencl_sheet(&mut self, ctx: &egui::Context) {
        self.ocl_poll();
        if self.ocl.sheet.is_none() {
            return;
        }
        if self.ocl.working() || self.ocl.copied.is_some() || self.ocl.busy() {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
        let title = match &self.ocl.sheet {
            Some(OclSheet::Needed { .. }) => "This kernel needs OpenCL support",
            Some(OclSheet::Myself { .. }) => "Install OpenCL support yourself",
            Some(OclSheet::Consent) => "Turn on OpenCL support",
            Some(OclSheet::Installing(_)) => "Setting up OpenCL support",
            Some(OclSheet::TurnOff { .. }) => "Turn off OpenCL support?",
            _ => "OpenCL support",
        };
        let mut action: Option<OclAction> = None;
        let width = 560.0f32.min(ctx.content_rect().width() - 80.0).max(320.0);
        let busy = self.ocl.working();
        let resp = sheet_modal(ctx, "opencl-sheet", title, width, |ui| {
            action = self.opencl_sheet_body(ui);
        });
        if resp.should_close() && !busy && action.is_none() {
            action = Some(OclAction::Close);
        }
        if let Some(a) = action {
            self.ocl_action(ctx, a);
        }
    }

    fn opencl_sheet_body(&mut self, ui: &mut egui::Ui) -> Option<OclAction> {
        let mut act = None;
        match &self.ocl.sheet {
            Some(OclSheet::Needed { file }) => {
                let file = file.clone();
                act = self.needed_body(ui, &file);
            }
            Some(OclSheet::Myself { file }) => {
                let file = file.clone();
                act = self.myself_body(ui, file.is_some());
            }
            Some(OclSheet::Consent) => act = self.ocl_consent_body(ui),
            Some(OclSheet::Installing(p)) => {
                let p = p.clone();
                act = self.ocl_installing_body(ui, &p);
            }
            Some(OclSheet::Installed { state, progress }) => {
                let (s, p) = (state.clone(), progress.clone());
                act = self.ocl_installed_body(ui, &s, &p);
            }
            Some(OclSheet::Failed { msg, failure, progress }) => {
                let (m, f, p) = (msg.clone(), *failure, progress.clone());
                act = self.ocl_failed_body(ui, &m, f, p.as_ref());
            }
            Some(OclSheet::TurnOff { remove }) => {
                let mut remove = *remove;
                let s = self.ocl.state.clone();
                ui.label(theme::dim(
                    "OpenCL C kernels will not open until you turn this on again. SIMT and precompiled .spv kernels \
                     are not affected.",
                ));
                ui.add_space(10.0);
                if !s.env.is_empty() || self.session.capture {
                    ui.checkbox(&mut remove, format!("Also remove the environment (frees {})", mb(s.env_bytes.max(1))));
                    ui.label(theme::hint("Keeping it makes turning on again instant."));
                }
                if let Some(OclSheet::TurnOff { remove: r }) = &mut self.ocl.sheet {
                    *r = remove;
                }
                ui.add_space(14.0);
                buttons_right(ui, |ui| {
                    let label = if remove { "Turn off and remove" } else { "Turn off" };
                    let ok = widgets::button(ui, None, label, Kind::Reset);
                    self.marks.insert("opencl:turnoff".into(), ok.rect);
                    if ok.clicked() {
                        act = Some(OclAction::TurnOff(remove));
                    }
                    if widgets::button(ui, None, "Cancel", Kind::Secondary).clicked() {
                        act = Some(OclAction::Close);
                    }
                });
            }
            None => {}
        }
        act
    }

    /// What will be installed: the plan card and the size line.
    fn ocl_plan(&mut self, ui: &mut egui::Ui) {
        let root = self.ocl.shown_root.clone().unwrap_or_else(|| opencl_env::Paths::from_env().root);
        let loc = root.join(format!("env-{}", opencl_env::ZIGLANG_VERSION));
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
                    Icon::Upload,
                    &format!("ziglang {}", opencl_env::ZIGLANG_VERSION),
                    "An open-source clang that turns OpenCL C into SPIR-V",
                );
                plan_row(
                    ui,
                    Icon::Open,
                    "A private environment",
                    &format!("In {}. Nothing else on this computer changes.", loc.display()),
                );
                plan_row(
                    ui,
                    Icon::Code,
                    "Python 3.9 or newer",
                    "The one on this computer, used only to create the environment",
                );
                // The size, under a rule: what it takes in all.
                let r = ui.available_rect_before_wrap();
                ui.painter().line_segment(
                    [pos2(r.left(), r.top() + 1.0), pos2(r.right(), r.top() + 1.0)],
                    Stroke::new(1.0, theme::BORDER),
                );
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("In all").size(12.5).color(theme::TEXT_3));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "about {} MB on disk, a {} MB download",
                                opencl_env::SIZE_MB,
                                opencl_env::DOWNLOAD_MB
                            ))
                            .size(12.5)
                            .family(theme::semibold())
                            .color(theme::TEXT_2),
                        );
                    });
                });
            });
        ui.add_space(8.0);
        ui.label(theme::hint("Downloaded from PyPI with your pip settings (proxies, mirrors)."));
    }

    fn needed_body(&mut self, ui: &mut egui::Ui, file: &str) -> Option<OclAction> {
        let mut act = None;
        ui.add_space(2.0);
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;
            hero_tile(ui, Icon::Gpu);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 3.0;
                ui.label(
                    RichText::new(format!("{file} is written in OpenCL C"))
                        .size(15.0)
                        .family(theme::semibold())
                        .color(theme::TEXT),
                );
                ui.add(
                    egui::Label::new(theme::dim(
                        "simpipe turns OpenCL C into SPIR-V with a clang compiler, and there isn't one on this \
                         computer yet. simpipe can set one up for you in a minute or two.",
                    ))
                    .wrap(),
                );
            });
        });
        ui.add_space(14.0);
        self.ocl_plan(ui);
        ui.add_space(16.0);
        ui.horizontal(|ui| {
            let m = widgets::button(ui, None, "I'll install it myself", Kind::Ghost)
                .on_hover_text("Show the commands to copy");
            self.marks.insert("opencl:myself".into(), m.rect);
            if m.clicked() {
                act = Some(OclAction::Myself);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let ok = widgets::button(ui, Some(Icon::Upload), "Install OpenCL support", Kind::Primary);
                self.marks.insert("opencl:install".into(), ok.rect);
                if ok.clicked() {
                    act = Some(OclAction::Install);
                }
                if ui.memory(|m| m.focused().is_none()) {
                    ok.request_focus();
                }
                if widgets::button(ui, None, "Not now", Kind::Secondary).clicked() {
                    act = Some(OclAction::Close);
                }
            });
        });
        act
    }

    fn myself_body(&mut self, ui: &mut egui::Ui, from_kernel: bool) -> Option<OclAction> {
        let mut act = None;
        let (install, point) = opencl_env::self_install_commands();
        ui.add(
            egui::Label::new(theme::dim(format!(
                "Any Python 3.9 or newer works. The package is about {} MB to download.",
                opencl_env::DOWNLOAD_MB
            )))
            .wrap(),
        );
        ui.add_space(12.0);
        step_caption(ui, 1, "Create an environment with ziglang");
        ui.add_space(6.0);
        if let Some(a) = self.code_box(ui, "opencl:copy-install", &install) {
            act = Some(a);
        }
        ui.add_space(14.0);
        step_caption(ui, 2, "Point simpipe at it");
        ui.add_space(6.0);
        if let Some(a) = self.code_box(ui, "opencl:copy-use", &point) {
            act = Some(a);
        }
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            ui.label(theme::hint("Or choose its folder or Python here:"));
            let r = ui.link(RichText::new("Use a compiler I have...").size(12.5));
            self.marks.insert("opencl:use".into(), r.rect);
            if r.clicked() {
                act = Some(OclAction::ChooseCompiler);
            }
        });
        ui.add_space(8.0);
        egui::CollapsingHeader::new(theme::hint("Or set an environment variable")).id_salt("ocl-envvar").show(
            ui,
            |ui| {
                if let Some(a) = self.code_box(ui, "opencl:copy-var", &opencl_env::self_install_clang_var()) {
                    act = Some(a);
                }
            },
        );
        if self.ocl.busy() && !self.ocl.working() || self.ocl.detect_rx.is_some() && self.ocl.check_then_reopen {
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.add(egui::Spinner::new().size(14.0).color(theme::ACCENT));
                ui.label(theme::dim("Checking the compiler..."));
            });
        } else if let Some(n) = self.ocl.note.clone() {
            ui.add_space(8.0);
            ui.horizontal_top(|ui| {
                widgets::icon(ui, Icon::Info, 14.0, theme::WARN);
                ui.add(egui::Label::new(RichText::new(n).size(12.5).color(theme::TEXT_2)).wrap());
            });
        }
        ui.add_space(16.0);
        ui.horizontal(|ui| {
            if widgets::button(ui, Some(Icon::ArrowLeft), "Back", Kind::Ghost).clicked() {
                act = Some(OclAction::Back);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let label = if from_kernel { "Check again and open" } else { "Check again" };
                let c = widgets::button(ui, Some(Icon::Reset), label, Kind::Primary)
                    .on_hover_text("Look for the compiler again");
                self.marks.insert("opencl:check".into(), c.rect);
                if c.clicked() {
                    act = Some(OclAction::CheckAgain);
                }
                if widgets::button(ui, None, "Close", Kind::Secondary).clicked() {
                    act = Some(OclAction::Close);
                }
            });
        });
        act
    }

    /// A command in a framed monospace box with a Copy button that confirms.
    fn code_box(&mut self, ui: &mut egui::Ui, mark: &str, code: &str) -> Option<OclAction> {
        let mut act = None;
        let copied = self.ocl.copied_now(code);
        let edge = if copied { theme::mix(theme::BORDER, theme::SUCCESS, 0.6) } else { theme::BORDER };
        egui::Frame::new()
            .fill(if copied { theme::mix(theme::BG, theme::SUCCESS, 0.05) } else { theme::BG })
            .stroke(Stroke::new(1.0, edge))
            .corner_radius(8)
            .inner_margin(Margin { left: 12, right: 6, top: 6, bottom: 6 })
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    let bw = if copied { 92.0 } else { 78.0 };
                    let tw = (ui.available_width() - bw - 8.0).max(60.0);
                    ui.allocate_ui_with_layout(vec2(tw, 0.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        ui.add(egui::Label::new(RichText::new(code).monospace().size(12.0).color(theme::TEXT)).wrap());
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let r = if copied {
                            widgets::button(ui, Some(Icon::Check), "Copied", Kind::Ghost)
                        } else {
                            widgets::button(ui, Some(Icon::Copy), "Copy", Kind::Secondary)
                        };
                        self.marks.insert(mark.to_string(), r.rect);
                        if r.on_hover_text("Copy to the clipboard").clicked() {
                            act = Some(OclAction::Copy(code.to_string()));
                        }
                    });
                });
            });
        act
    }

    fn ocl_consent_body(&mut self, ui: &mut egui::Ui) -> Option<OclAction> {
        let mut act = None;
        ui.add(
            egui::Label::new(theme::dim(
                "OpenCL C kernels (.cl) are compiled to SPIR-V before they run. simpipe will set up an open-source \
                 compiler for that:",
            ))
            .wrap(),
        );
        ui.add_space(10.0);
        self.ocl_plan(ui);
        ui.add_space(16.0);
        ui.horizontal(|ui| {
            let r = widgets::button(ui, None, "I'll install it myself", Kind::Ghost)
                .on_hover_text("Show the commands to copy, or choose a compiler you have");
            if r.clicked() {
                act = Some(OclAction::Myself);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let ok = widgets::button(ui, None, "Install", Kind::Primary);
                self.marks.insert("opencl:install".into(), ok.rect);
                if ok.clicked() {
                    act = Some(OclAction::Install);
                }
                if widgets::button(ui, None, "Cancel", Kind::Secondary).clicked() {
                    act = Some(OclAction::Close);
                }
            });
        });
        act
    }

    fn ocl_installing_body(&mut self, ui: &mut egui::Ui, p: &Progress) -> Option<OclAction> {
        let mut act = None;
        for ph in p.phases() {
            let detail = match (ph, p.state(ph)) {
                (Phase::Install, StepState::Current | StepState::Done) if p.downloaded > 0 => {
                    format!("{:.1} MB downloaded", p.downloaded as f64 / 1e6)
                }
                _ => String::new(),
            };
            crate::pymode_ui::step_row(ui, &p.label(ph), p.state(ph), &detail);
        }
        ui.add_space(12.0);
        crate::pymode_ui::progress_bar(ui, p.fraction());
        ui.add_space(6.0);
        let elapsed = self.ocl.started.map_or(0, |t| t.elapsed().as_secs());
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
        if let Some(a) = self.ocl_details(ui, &p.log_text()) {
            act = Some(a);
        }
        ui.add_space(12.0);
        let cancelling = self.ocl.cancel.load(Ordering::Relaxed);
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
                    self.marks.insert("opencl:cancel".into(), c.rect);
                    if c.clicked() {
                        act = Some(OclAction::Cancel);
                    }
                });
            });
        });
        act
    }

    fn ocl_installed_body(&mut self, ui: &mut egui::Ui, s: &OclState, p: &Progress) -> Option<OclAction> {
        let mut act = None;
        ui.add_space(6.0);
        ui.vertical_centered(|ui| {
            crate::pymode_ui::status_disc(ui, Icon::Check, theme::SUCCESS);
            ui.add_space(10.0);
            ui.label(RichText::new("OpenCL support is on").size(17.0).family(theme::semibold()).color(theme::TEXT));
            ui.add_space(4.0);
            ui.label(theme::dim(format!("ziglang {}, in {}.", s.ziglang_version, mb(s.env_bytes))));
        });
        ui.add_space(12.0);
        ui.label(theme::hint(
            "OpenCL C kernels (.cl) now compile when you open them, from the PROGRAM menu, Home or File > Open.",
        ));
        ui.add_space(8.0);
        if !p.log.is_empty() {
            if let Some(a) = self.ocl_details(ui, &p.log_text()) {
                act = Some(a);
            }
            ui.add_space(8.0);
        }
        ui.add_space(4.0);
        buttons_right(ui, |ui| {
            let t = widgets::button(ui, Some(Icon::ArrowRight), "Try an example", Kind::Primary)
                .on_hover_text("Open and launch the OpenCL vector_add kernel");
            self.marks.insert("opencl:try".into(), t.rect);
            if t.clicked() {
                act = Some(OclAction::TryExample);
            }
            if widgets::button(ui, None, "Done", Kind::Secondary).clicked() {
                act = Some(OclAction::Close);
            }
        });
        act
    }

    fn ocl_failed_body(&mut self, ui: &mut egui::Ui, msg: &str, f: Failure, p: Option<&Progress>) -> Option<OclAction> {
        let mut act = None;
        let cancelled = f == Failure::Cancelled;
        ui.horizontal(|ui| {
            crate::pymode_ui::status_disc(
                ui,
                if cancelled { Icon::Info } else { Icon::Warn },
                if cancelled { theme::TEXT_2 } else { theme::ERROR },
            );
            ui.add_space(4.0);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 3.0;
                ui.label(RichText::new(title(f)).size(15.5).family(theme::semibold()).color(theme::TEXT));
                ui.add(egui::Label::new(theme::dim(cause(f))).wrap());
            });
        });
        ui.add_space(12.0);
        if let Some(p) = p.filter(|p| !p.reached.is_empty() && !cancelled) {
            for ph in p.phases() {
                crate::pymode_ui::step_row(ui, &p.label(ph), p.state(ph), "");
            }
            ui.add_space(10.0);
        }
        ui.label(theme::caption(if cancelled { "Next" } else { "What to try" }));
        ui.add_space(6.0);
        for fix in fixes(f) {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let (r, _) = ui.allocate_exact_size(vec2(8.0, 18.0), Sense::hover());
                ui.painter().circle_filled(pos2(r.center().x, r.top() + 9.0), 2.5, theme::ACCENT);
                ui.add(egui::Label::new(RichText::new(*fix).size(13.0).color(theme::TEXT_2)).wrap());
            });
        }
        if f == Failure::NoPython {
            ui.add_space(4.0);
            ui.hyperlink_to("python.org/downloads", "https://www.python.org/downloads/");
        }
        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            if f == Failure::NoPython && widgets::button(ui, None, "Choose Python...", Kind::Secondary).clicked() {
                act = Some(OclAction::ChoosePython);
            }
            let r = widgets::button(ui, None, "Use a compiler I have...", Kind::Secondary);
            self.marks.insert("opencl:use".into(), r.rect);
            if r.clicked() {
                act = Some(OclAction::ChooseCompiler);
            }
            if widgets::button(ui, None, "I'll install it myself", Kind::Ghost).clicked() {
                act = Some(OclAction::Myself);
            }
        });
        if let Some(n) = self.ocl.note.clone() {
            ui.add_space(6.0);
            ui.horizontal_top(|ui| {
                widgets::icon(ui, Icon::Warn, 14.0, theme::WARN);
                ui.add(egui::Label::new(RichText::new(n).size(12.5).color(theme::TEXT_2)).wrap());
            });
        }
        let details = match p {
            Some(p) if !p.log.is_empty() => format!("{msg}\n\n{}", p.log_text()),
            _ => msg.to_string(),
        };
        if !cancelled {
            ui.add_space(10.0);
            if let Some(a) = self.ocl_details(ui, &details) {
                act = Some(a);
            }
        }
        ui.add_space(14.0);
        ui.horizontal(|ui| {
            if !cancelled {
                let copied = self.ocl.copied_now(&details);
                let (ic, label) = if copied { (Icon::Check, "Copied") } else { (Icon::Copy, "Copy details") };
                if widgets::button(ui, Some(ic), label, Kind::Ghost).clicked() {
                    act = Some(OclAction::Copy(details.clone()));
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let r = widgets::button(ui, Some(Icon::Reset), "Retry", Kind::Primary);
                self.marks.insert("opencl:retry".into(), r.rect);
                if r.clicked() {
                    act = Some(OclAction::Retry);
                }
                if widgets::button(ui, None, "Close", Kind::Secondary).clicked() {
                    act = Some(OclAction::Close);
                }
            });
        });
        act
    }

    /// "Show details": pip's output, selectable, with Copy.
    fn ocl_details(&mut self, ui: &mut egui::Ui, text: &str) -> Option<OclAction> {
        let mut act = None;
        let open = self.ocl.details;
        let label = if open { "Hide details" } else { "Show details" };
        let r = ui.add(egui::Button::new(RichText::new(label).size(12.5).color(theme::ACCENT)).frame(false));
        let chev = egui::Rect::from_center_size(pos2(r.rect.right() + 8.0, r.rect.center().y), vec2(9.0, 9.0));
        widgets::paint_icon(ui.painter(), chev, if open { Icon::Chevron } else { Icon::ArrowRight }, theme::ACCENT);
        if r.clicked() {
            self.ocl.details = !open;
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
            let copied = self.ocl.copied_now(text);
            let (ic, label) = if copied { (Icon::Check, "Copied") } else { (Icon::Copy, "Copy") };
            if widgets::button(ui, Some(ic), label, Kind::Ghost).clicked() {
                act = Some(OclAction::Copy(text.to_string()));
            }
        }
        act
    }
}

/// The notice shown while OpenCL support is off and nothing was found.
fn notice(ui: &mut egui::Ui) {
    egui::Frame::new()
        .fill(theme::mix(theme::CARD, theme::WARN, 0.07))
        .stroke(Stroke::new(1.0, theme::mix(theme::BORDER, theme::WARN, 0.45)))
        .corner_radius(8)
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_top(|ui| {
                widgets::icon(ui, Icon::Warn, 15.0, theme::WARN);
                ui.add(
                    egui::Label::new(
                        RichText::new("OpenCL support needs a compiler: install it to open .cl kernels.")
                            .color(theme::TEXT),
                    )
                    .wrap(),
                );
            });
        });
}

/// One line of the plan: an icon tile, a title and a hint.
fn plan_row(ui: &mut egui::Ui, icon: Icon, title: &str, sub: &str) {
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 12.0;
        let (r, _) = ui.allocate_exact_size(vec2(30.0, 30.0), Sense::hover());
        ui.painter().rect_filled(r, CornerRadius::same(7), theme::mix(theme::BG, theme::ACCENT, 0.14));
        widgets::paint_icon(ui.painter(), r.shrink(8.0), icon, theme::ACCENT);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(RichText::new(title).family(theme::semibold()).color(theme::TEXT));
            ui.add(egui::Label::new(RichText::new(sub).size(12.0).color(theme::TEXT_3)).wrap());
        });
    });
}

/// The kernel sheet's leading tile.
fn hero_tile(ui: &mut egui::Ui, icon: Icon) {
    let (r, _) = ui.allocate_exact_size(vec2(44.0, 44.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(r, CornerRadius::same(11), theme::mix(theme::CARD, theme::ACCENT, 0.16));
    p.rect_stroke(
        r,
        CornerRadius::same(11),
        Stroke::new(1.0, theme::mix(theme::CARD, theme::ACCENT, 0.4)),
        egui::StrokeKind::Inside,
    );
    widgets::paint_icon(p, r.shrink(12.0), icon, theme::ACCENT);
}

/// "1  Create an environment": a numbered caption.
fn step_caption(ui: &mut egui::Ui, n: u32, text: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        let (r, _) = ui.allocate_exact_size(vec2(20.0, 20.0), Sense::hover());
        let p = ui.painter();
        p.circle_filled(r.center(), 10.0, theme::mix(theme::CARD, theme::ACCENT, 0.18));
        p.text(
            r.center(),
            egui::Align2::CENTER_CENTER,
            n.to_string(),
            FontId::new(11.5, theme::semibold()),
            theme::ACCENT,
        );
        ui.label(RichText::new(text).family(theme::semibold()).color(theme::TEXT));
    });
}
