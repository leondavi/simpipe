//! The Python components install, as the app follows it: its steps and
//! progress (from the engine's [`Step`] reports and pip's output lines), the
//! output kept for the details view, and what a failure most likely means.
//!
//! Pure state, without threads or windows, so the flow is tested headless;
//! `pymode_ui.rs` draws it and runs the install.

use simpipe_core::pymode::{self, Step};

/// The steps of an install, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Find,
    Venv,
    Install,
    Torch,
    Verify,
}

impl Phase {
    pub fn label(self) -> String {
        match self {
            Phase::Find => "Find Python".into(),
            Phase::Venv => "Create the private environment".into(),
            Phase::Install => format!("Install simpipe {} components and NumPy", pymode::VERSION),
            Phase::Torch => "Install PyTorch (CPU)".into(),
            Phase::Verify => "Verify".into(),
        }
    }

    /// The share of the whole install the step usually takes (for the
    /// progress bar; downloads dominate).
    fn weight(self) -> f32 {
        match self {
            Phase::Find => 0.04,
            Phase::Venv => 0.12,
            Phase::Install => 0.66,
            Phase::Torch => 1.2,
            Phase::Verify => 0.18,
        }
    }
}

/// How a step stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepState {
    Pending,
    Current,
    Done,
    /// Done with a problem that did not stop the install (PyTorch).
    Warned,
    Failed,
}

/// Output lines kept for the details view.
pub const LOG_MAX: usize = 4000;

/// A running (or finished) install.
#[derive(Clone, Debug, PartialEq)]
pub struct Progress {
    pub torch: bool,
    /// The OpenCL support install (ziglang) rather than Python components.
    pub opencl: bool,
    /// Steps reached, in order; the last is the current one.
    pub reached: Vec<Phase>,
    /// The install finished (every reached step is done).
    pub finished: bool,
    /// The step the install failed in, if it did.
    pub failed_at: Option<Phase>,
    /// pip's last line.
    pub last: String,
    /// Every line, for the details view (the latest [`LOG_MAX`]).
    pub log: Vec<String>,
    /// Bytes of the downloads pip announced.
    pub downloaded: u64,
    /// How far the current pip step is, 0..1, from its milestones.
    stage: f32,
    /// Why PyTorch was not installed (the base install stands).
    pub torch_error: Option<String>,
}

impl Progress {
    pub fn new(torch: bool) -> Self {
        Progress {
            torch,
            opencl: false,
            reached: Vec::new(),
            finished: false,
            failed_at: None,
            last: String::new(),
            log: Vec::new(),
            downloaded: 0,
            stage: 0.0,
            torch_error: None,
        }
    }

    /// The OpenCL support install: ziglang into its own environment.
    pub fn opencl() -> Self {
        Progress { opencl: true, ..Progress::new(false) }
    }

    /// The label of step `p` for this install.
    pub fn label(&self, p: Phase) -> String {
        if !self.opencl {
            return p.label();
        }
        match p {
            Phase::Install => format!("Install ziglang {}", simpipe_core::opencl_env::ZIGLANG_VERSION),
            Phase::Verify => "Compile a test kernel".into(),
            p => p.label(),
        }
    }

    /// The steps this install runs.
    pub fn phases(&self) -> Vec<Phase> {
        let mut v = vec![Phase::Find, Phase::Venv, Phase::Install];
        if self.torch {
            v.push(Phase::Torch);
        }
        v.push(Phase::Verify);
        v
    }

    pub fn current(&self) -> Option<Phase> {
        if self.finished {
            None
        } else {
            self.reached.last().copied()
        }
    }

    fn enter(&mut self, p: Phase) {
        if self.reached.last() != Some(&p) {
            if !self.reached.contains(&p) {
                self.reached.push(p);
            }
            self.stage = 0.0;
        }
    }

    fn line(&mut self, l: &str) {
        let l = l.trim_end();
        if l.trim().is_empty() {
            return;
        }
        if self.log.len() >= LOG_MAX {
            self.log.remove(0);
        }
        self.log.push(l.to_string());
        self.last = l.trim().to_string();
        if let Some(b) = download_size(l) {
            self.downloaded += b;
        }
        // pip's milestones: resolving, downloading, installing, done.
        let t = l.trim_start();
        let at = if t.starts_with("Collecting") || t.starts_with("Looking in") {
            0.1
        } else if t.starts_with("Downloading") || t.starts_with("Using cached") {
            (self.stage + 0.08).clamp(0.2, 0.7)
        } else if t.starts_with("Installing collected packages") {
            0.8
        } else if t.starts_with("Successfully installed") {
            1.0
        } else {
            self.stage
        };
        self.stage = self.stage.max(at);
    }

    /// Take a report of the engine.
    pub fn apply(&mut self, s: &Step) {
        match s {
            Step::FindPython => self.enter(Phase::Find),
            Step::CreateVenv => self.enter(Phase::Venv),
            Step::Install { line } => {
                self.enter(Phase::Install);
                self.line(line);
            }
            Step::InstallTorch { line } => {
                self.enter(Phase::Torch);
                if let Some(why) = line.strip_prefix("error: PyTorch was not installed: ") {
                    self.torch_error = Some(why.to_string());
                }
                self.line(line);
            }
            Step::Verify => self.enter(Phase::Verify),
            Step::Done => self.finished = true,
        }
    }

    /// The install stopped with an error in the current step.
    pub fn fail(&mut self) {
        self.failed_at = self.reached.last().copied().or(Some(Phase::Find));
    }

    pub fn state(&self, p: Phase) -> StepState {
        if self.failed_at == Some(p) {
            return StepState::Failed;
        }
        if p == Phase::Torch && self.torch_error.is_some() {
            return StepState::Warned;
        }
        if !self.reached.contains(&p) {
            // A step that was skipped (the environment was there) is done
            // once a later one is reached.
            let later = self.phases().iter().skip_while(|q| **q != p).skip(1).any(|q| self.reached.contains(q));
            return if later || self.finished { StepState::Done } else { StepState::Pending };
        }
        if self.current() == Some(p) && self.failed_at.is_none() {
            StepState::Current
        } else {
            StepState::Done
        }
    }

    /// How far the whole install is, 0..1 (steps weighted by their usual
    /// share, the current one by pip's milestones).
    pub fn fraction(&self) -> f32 {
        if self.finished {
            return 1.0;
        }
        let ph = self.phases();
        let total: f32 = ph.iter().map(|p| p.weight()).sum();
        let mut got = 0.0;
        for p in &ph {
            match self.state(*p) {
                StepState::Done | StepState::Warned => got += p.weight(),
                StepState::Current => got += p.weight() * self.stage.min(0.95),
                _ => {}
            }
        }
        (got / total).clamp(0.0, 1.0)
    }

    /// "Step 3 of 5".
    pub fn step_text(&self) -> String {
        let ph = self.phases();
        let k = self.current().and_then(|c| ph.iter().position(|p| *p == c)).map_or(ph.len(), |i| i + 1);
        format!("Step {k} of {}", ph.len())
    }

    /// The log as text (for Copy details and the Events tab).
    pub fn log_text(&self) -> String {
        self.log.join("\n")
    }
}

/// The size of a download pip announces: `Downloading x.whl (5.1 MB)`.
pub fn download_size(line: &str) -> Option<u64> {
    let t = line.trim_start();
    if !t.starts_with("Downloading") {
        return None;
    }
    let open = t.rfind('(')?;
    let inner = t[open + 1..].trim_end().strip_suffix(')')?;
    let (num, unit) = inner.trim().split_once(' ')?;
    let v: f64 = num.parse().ok()?;
    let k = match unit.trim() {
        "B" | "bytes" => 1.0,
        "kB" | "KB" => 1e3,
        "MB" => 1e6,
        "GB" => 1e9,
        _ => return None,
    };
    Some((v * k) as u64)
}

/// What a failed install most likely ran into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    Cancelled,
    /// No Python 3.9 or newer.
    NoPython,
    /// No simpipe wheel for this Python or platform.
    NoWheels,
    /// pip could not reach the network.
    Network,
    /// A proxy or an intercepting certificate.
    Proxy,
    /// The disk is full.
    Disk,
    Other,
}

/// The likely cause of the error `msg` (with the install's output `log`).
pub fn classify(msg: &str, log: &[String]) -> Failure {
    if msg == pymode::CANCELLED || msg.starts_with("cancelled") {
        return Failure::Cancelled;
    }
    let text = format!("{msg}\n{}", log.join("\n")).to_lowercase();
    let any = |pats: &[&str]| pats.iter().any(|p| text.contains(p));
    if any(&["no space left on device", "errno 28", "not enough space on the disk", "disk quota exceeded", "errno 122"])
    {
        Failure::Disk
    } else if any(&[
        "proxyerror",
        "proxy authentication",
        "cannot connect to proxy",
        "407 proxy",
        "certificate_verify_failed",
        "ssl: certificate",
        "sslerror",
        "self signed certificate",
        "self-signed certificate",
    ]) {
        Failure::Proxy
    } else if any(&[
        "failed to establish a new connection",
        "name or service not known",
        "nodename nor servname",
        "temporary failure in name resolution",
        "getaddrinfo failed",
        "network is unreachable",
        "max retries exceeded",
        "connection refused",
        "connectionerror",
        "read timed out",
        "could not fetch url",
    ]) {
        Failure::Network
    } else if any(&[
        "wheels are published yet",
        "no matching distribution found for simpipe",
        "package is published for this platform",
        "no matching distribution found for ziglang",
    ]) {
        Failure::NoWheels
    } else if any(&["no usable python", "python 3.9 or newer", "is too old", "no python"]) {
        Failure::NoPython
    } else {
        Failure::Other
    }
}

impl Failure {
    pub fn title(self) -> &'static str {
        match self {
            Failure::Cancelled => "Installation cancelled",
            Failure::NoPython => "Python 3.9 or newer is needed",
            Failure::NoWheels => "No simpipe components for this Python yet",
            Failure::Network => "The download could not start",
            Failure::Proxy => "A proxy or certificate blocked the download",
            Failure::Disk => "The disk is full",
            Failure::Other => "The installation failed",
        }
    }

    /// One line: what happened.
    pub fn cause(self) -> &'static str {
        match self {
            Failure::Cancelled => "Nothing was installed, and the partly made environment was removed.",
            Failure::NoPython => "simpipe found no Python 3.9 or newer (64-bit, standard build) on this computer.",
            Failure::NoWheels => "The release has no simpipe wheel for this Python version or platform.",
            Failure::Network => "pip could not reach the release server. Nothing was installed.",
            Failure::Proxy => "pip reached the network, but a proxy or an intercepting certificate refused it.",
            Failure::Disk => "There was no room left to finish. Nothing was installed.",
            Failure::Other => "pip stopped with an error. Nothing was installed.",
        }
    }

    /// What to try.
    pub fn fixes(self) -> &'static [&'static str] {
        match self {
            Failure::Cancelled => &["Start again whenever you like: nothing is left behind."],
            Failure::NoPython => &[
                "Install Python 3.12 from python.org (or your package manager), then try again.",
                "Or choose an interpreter you already have.",
            ],
            Failure::NoWheels => &[
                "Use another Python version (3.9 to 3.13), or",
                "install from a simpipe wheel file you downloaded (python enable --wheel).",
            ],
            Failure::Network => &[
                "Check the internet connection, then try again.",
                "Offline? Install from a simpipe wheel file you downloaded.",
            ],
            Failure::Proxy => &[
                "Behind a corporate proxy, set HTTPS_PROXY, or run: pip config set global.proxy http://host:port",
                "If your network replaces certificates, point pip at the company's: pip config set global.cert FILE",
            ],
            Failure::Disk => &[
                "Free some space (about 60 MB, more with PyTorch) on the disk of the simpipe home, then try again.",
                "Set SIMPIPE_HOME to put the environment on another disk.",
            ],
            Failure::Other => &["Read the details below, then try again.", "Copy the details to report a problem."],
        }
    }

    /// Whether a local wheel file is a likely way out.
    pub fn offers_wheel(self) -> bool {
        matches!(self, Failure::Network | Failure::NoWheels | Failure::Proxy)
    }

    /// Whether choosing another interpreter is a likely way out.
    pub fn offers_interpreter(self) -> bool {
        matches!(self, Failure::NoPython | Failure::NoWheels)
    }
}

/// Packages of an environment, for the status view.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Packages {
    pub numpy: Option<String>,
    pub torch: Option<String>,
}

impl Packages {
    /// From the probe's lines: `numpy 2.2.1`, `torch -`.
    pub fn parse(out: &str) -> Packages {
        let mut p = Packages::default();
        for l in out.lines() {
            let mut it = l.split_whitespace();
            let (Some(n), Some(v)) = (it.next(), it.next()) else { continue };
            let v = (v != "-").then(|| v.to_string());
            match n {
                "numpy" => p.numpy = v,
                "torch" => p.torch = v,
                _ => {}
            }
        }
        p
    }
}

/// The probe that lists the packages (no import: it reads their metadata).
pub const PACKAGES_PROBE: &str = "import importlib.metadata as m\nfor n in ('numpy', 'torch'):\n    try:\n        print(n, m.version(n))\n    except Exception:\n        print(n, '-')\n";

/// Read an environment's package versions (a short child process).
pub fn probe_packages(python: &std::path::Path) -> Packages {
    use std::sync::atomic::AtomicBool;
    let mut cmd = pymode::util::command(python);
    cmd.args(["-I", "-c", PACKAGES_PROBE]);
    let mut out = String::new();
    let r = pymode::util::run_lines(&mut cmd, std::time::Duration::from_secs(20), &AtomicBool::new(false), &mut |l| {
        if let pymode::util::Line::Out(s) = l {
            out.push_str(s);
            out.push('\n');
        }
    });
    match r {
        Ok(Ok(st)) if st.success() => Packages::parse(&out),
        _ => Packages::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(p: &mut Progress, steps: &[Step]) {
        for s in steps {
            p.apply(s);
        }
    }

    #[test]
    fn steps_advance_with_the_engine_reports() {
        let mut p = Progress::new(false);
        assert_eq!(p.phases(), [Phase::Find, Phase::Venv, Phase::Install, Phase::Verify]);
        assert!(p.phases().iter().all(|ph| p.state(*ph) == StepState::Pending));
        assert_eq!(p.fraction(), 0.0);
        run(&mut p, &[Step::FindPython, Step::CreateVenv]);
        assert_eq!(p.state(Phase::Find), StepState::Done);
        assert_eq!(p.state(Phase::Venv), StepState::Current);
        assert_eq!(p.step_text(), "Step 2 of 4");
        let f1 = p.fraction();
        run(
            &mut p,
            &[
                Step::Install { line: "installing simpipe[components]==0.1.9".into() },
                Step::Install { line: "Collecting numpy".into() },
                Step::Install { line: "  Downloading numpy-2.2.1-cp312-cp312-macosx_14_0_arm64.whl (5.1 MB)".into() },
                Step::Install { line: "  Downloading simpipe-0.1.9-cp39-abi3-macosx_11_0_arm64.whl (812 kB)".into() },
            ],
        );
        let f2 = p.fraction();
        assert!(f2 > f1, "pip's milestones move the bar: {f1} -> {f2}");
        assert_eq!(p.downloaded, 5_100_000 + 812_000);
        run(&mut p, &[Step::Install { line: "Successfully installed numpy-2.2.1 simpipe-0.1.9".into() }]);
        assert!(p.fraction() > f2);
        run(&mut p, &[Step::Verify, Step::Done]);
        assert!(p.phases().iter().all(|ph| p.state(*ph) == StepState::Done));
        assert_eq!(p.fraction(), 1.0);
        assert_eq!(p.log.len(), 5, "every pip line is kept for the details");
        assert!(p.log_text().contains("Successfully installed"));
    }

    #[test]
    fn a_pytorch_failure_warns_and_the_install_goes_on() {
        let mut p = Progress::new(true);
        run(
            &mut p,
            &[
                Step::FindPython,
                Step::CreateVenv,
                Step::Install { line: "x".into() },
                Step::InstallTorch { line: "installing PyTorch (CPU)".into() },
                Step::InstallTorch { line: "error: PyTorch was not installed: ERROR: No matching distribution".into() },
                Step::Verify,
            ],
        );
        assert_eq!(p.state(Phase::Torch), StepState::Warned);
        assert_eq!(p.torch_error.as_deref(), Some("ERROR: No matching distribution"));
        assert_eq!(p.state(Phase::Verify), StepState::Current);
    }

    #[test]
    fn a_failure_marks_its_step() {
        let mut p = Progress::new(false);
        run(&mut p, &[Step::FindPython, Step::CreateVenv, Step::Install { line: "Collecting simpipe".into() }]);
        p.fail();
        assert_eq!(p.state(Phase::Install), StepState::Failed);
        assert_eq!(p.state(Phase::Venv), StepState::Done);
        assert_eq!(p.state(Phase::Verify), StepState::Pending);
        // A failure before the first report is the search.
        let mut q = Progress::new(false);
        q.fail();
        assert_eq!(q.state(Phase::Find), StepState::Failed);
    }

    #[test]
    fn switching_on_an_existing_environment_skips_to_done() {
        let mut p = Progress::new(false);
        run(&mut p, &[Step::Done]);
        assert!(p.phases().iter().all(|ph| p.state(*ph) == StepState::Done));
    }

    #[test]
    fn the_log_is_bounded() {
        let mut p = Progress::new(false);
        for i in 0..LOG_MAX + 10 {
            p.apply(&Step::Install { line: format!("line {i}") });
        }
        assert_eq!(p.log.len(), LOG_MAX);
        assert_eq!(p.log[0], "line 10");
    }

    #[test]
    fn download_sizes_parse() {
        assert_eq!(download_size("  Downloading a.whl (5.1 MB)"), Some(5_100_000));
        assert_eq!(download_size("Downloading b.whl (812 kB)"), Some(812_000));
        assert_eq!(download_size("Downloading c.whl (1.2 GB)"), Some(1_200_000_000));
        assert_eq!(download_size("Collecting numpy"), None);
        assert_eq!(download_size("Downloading d.whl"), None);
    }

    #[test]
    fn failures_are_classified_by_their_likely_cause() {
        let c = |m: &str| classify(m, &[]);
        assert_eq!(c(pymode::CANCELLED), Failure::Cancelled);
        assert_eq!(
            c("pip could not install simpipe (exit status: 1):\nOSError: [Errno 28] No space left on device"),
            Failure::Disk
        );
        assert_eq!(
            c("pip could not install simpipe:\nWARNING: Retrying ... ProxyError('Cannot connect to proxy.')"),
            Failure::Proxy
        );
        assert_eq!(c("SSLError(SSLCertVerificationError(1, '[SSL: CERTIFICATE_VERIFY_FAILED]'))"), Failure::Proxy);
        assert_eq!(
            c("pip could not install simpipe:\nERROR: Could not fetch URL https://github.com/...: Max retries exceeded \
               (Caused by NewConnectionError('Failed to establish a new connection: [Errno 8] nodename nor servname'))"),
            Failure::Network
        );
        assert_eq!(
            c("no simpipe 0.1.9 wheels are published yet for this Python; use `simpipe python enable --wheel FILE`"),
            Failure::NoWheels
        );
        assert_eq!(c("no usable Python 3.9 or newer was found"), Failure::NoPython);
        assert_eq!(c("the new environment does not import simpipe and NumPy"), Failure::Other);
        // The output can tell when the message does not.
        assert_eq!(
            classify("pip could not install simpipe", &["ERROR: [Errno 28] No space left".into()]),
            Failure::Disk
        );
        for f in [Failure::NoPython, Failure::NoWheels, Failure::Network, Failure::Proxy, Failure::Disk, Failure::Other]
        {
            assert!(!f.fixes().is_empty() && !f.title().is_empty() && !f.cause().is_empty());
        }
        assert!(Failure::Network.offers_wheel() && Failure::NoPython.offers_interpreter());
        assert!(!Failure::Disk.offers_wheel());
    }

    #[test]
    fn packages_parse_from_the_probe() {
        let p = Packages::parse("numpy 2.2.1\ntorch -\n");
        assert_eq!(p, Packages { numpy: Some("2.2.1".into()), torch: None });
        assert_eq!(Packages::parse("garbage").numpy, None);
    }
}
