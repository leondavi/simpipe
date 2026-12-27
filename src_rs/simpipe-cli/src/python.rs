//! `simpipe python`: turn Python mode (Python components) on and off.

use std::io::{BufRead, IsTerminal};
use std::path::PathBuf;
use std::process::ExitCode;

use simpipe_core::pymode::{self, EnableOpts, Step};
use simpipe_core::SimError;

#[derive(clap::Subcommand)]
pub enum PythonCmd {
    /// Turn Python mode on: create a private Python environment and install
    /// the simpipe Python package of this exact version (with NumPy, and
    /// optionally PyTorch) from the GitHub release.
    ///
    /// Architectures with custom hardware components written in Python
    /// then run from `simpipe run` / `simpipe gpu` (slower than Rust-only
    /// architectures). Nothing is installed until you confirm.
    Enable {
        /// Also install PyTorch (CPU build, about 250 to 800 MB).
        #[arg(long)]
        torch: bool,
        /// System Python to create the environment from (default: search).
        #[arg(long, value_name = "PATH")]
        python: Option<PathBuf>,
        /// Do not ask for confirmation (needed without a terminal).
        #[arg(short, long)]
        yes: bool,
        /// Rebuild the environment, for example after updating simpipe.
        #[arg(long)]
        upgrade: bool,
        /// Install this simpipe wheel instead of the release's (development builds).
        #[arg(long, value_name = "FILE")]
        wheel: Option<PathBuf>,
        /// Extra place for pip to find wheels (a folder or URL; repeatable).
        /// Replaces the GitHub release URL.
        #[arg(long = "find-links", value_name = "DIR|URL")]
        find_links: Vec<String>,
        /// Do not use the package index (offline; with --wheel / --find-links).
        #[arg(long)]
        no_index: bool,
    },
    /// Show whether Python mode is on, and where its files are.
    Status {
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Turn Python mode off (architectures with Python components are then refused).
    Disable {
        /// Also delete the Python environment.
        #[arg(long)]
        remove: bool,
        /// Do not ask for confirmation (needed without a terminal).
        #[arg(short, long)]
        yes: bool,
    },
}

fn mb(bytes: u64) -> String {
    format!("{:.0} MB", bytes as f64 / 1e6)
}

/// Ask a yes/no question on the terminal; `default` on an empty answer.
pub fn confirm(question: &str, default: bool) -> bool {
    err!("{question} {} ", if default { "[Y/n]" } else { "[y/N]" });
    let mut line = String::new();
    if std::io::stdin().lock().read_line(&mut line).is_err() {
        return false;
    }
    match line.trim().to_ascii_lowercase().as_str() {
        "" => default,
        "y" | "yes" => true,
        _ => false,
    }
}

pub fn interactive() -> bool {
    std::io::stdin().is_terminal() && std::io::stderr().is_terminal()
}

/// Print enable's progress as step lines on stderr.
pub fn progress_printer(torch: bool) -> impl FnMut(Step) {
    let total = 4;
    move |s: Step| match s {
        Step::FindPython => errln!("[1/{total}] Finding Python"),
        Step::CreateVenv => errln!("[2/{total}] Creating the environment"),
        Step::Install { line } => {
            if line.starts_with("installing ") {
                errln!("[3/{total}] Installing simpipe {}", pymode::VERSION);
            } else {
                errln!("      {line}");
            }
        }
        Step::InstallTorch { line } => {
            if line == "installing PyTorch (CPU)" {
                errln!("[+] Installing PyTorch (CPU)");
            } else if let Some(why) = line.strip_prefix("error: ") {
                errln!("warning: {why}");
            } else if torch {
                errln!("      {line}");
            }
        }
        Step::Verify => errln!("[4/{total}] Verifying"),
        Step::Done => {}
    }
}

/// Run `pymode::enable` with progress lines. Ctrl-C (or SIGTERM, SIGHUP)
/// cancels it: its child processes are stopped and the half-made
/// environment is removed. Returns the result and, after such an interrupt,
/// the exit status to end with (when it stopped the step).
fn enable_interruptible(o: &EnableOpts) -> (Result<pymode::PyModeState, String>, Option<u8>) {
    let mut progress = progress_printer(o.torch);
    let guard = crate::interrupt::Guard::install();
    let r = pymode::enable(o, &mut progress, &crate::interrupt::CANCEL);
    let status = guard.exit_status();
    (r, status)
}

/// `simpipe python enable` for other commands (the version-mismatch prompt).
pub fn enable_now(o: &EnableOpts) -> Result<pymode::PyModeState, SimError> {
    let (r, interrupted) = enable_interruptible(o);
    if let (Some(code), Err(_)) = (interrupted, &r) {
        errln!("simpipe: interrupted; nothing was installed");
        std::process::exit(code.into());
    }
    r.map_err(SimError::Config)
}

pub fn run(cmd: PythonCmd) -> Result<ExitCode, SimError> {
    match cmd {
        PythonCmd::Enable { torch, python, yes, upgrade, wheel, find_links, no_index } => {
            let mut o = EnableOpts { python, torch, wheel, find_links, no_index, upgrade };
            let s = pymode::state();
            let ready = s.simpipe_version == pymode::VERSION
                && s.python().is_some()
                && !o.upgrade
                && o.wheel.is_none()
                && o.find_links.is_empty();
            if !(ready && (!o.torch || s.torch)) {
                // Something will be installed: say what, and ask.
                let sys = match pymode::find_system_python(o.python.as_deref()) {
                    Ok(sys) => sys,
                    Err(e) => {
                        err!("simpipe: {e}");
                        return Ok(ExitCode::from(2));
                    }
                };
                errln!("Python mode installs a private Python environment for components written in Python.");
                if !ready {
                    errln!("  Python:    {} ({})", sys.path.display(), sys.version);
                    errln!("  Location:  {}", pymode::python_root().join(format!("env-{}", pymode::VERSION)).display());
                    let source = match (&o.wheel, o.find_links.is_empty()) {
                        (Some(w), _) => w.display().to_string(),
                        (None, false) => o.find_links.join(", "),
                        (None, true) => pymode::release_assets_url(pymode::VERSION),
                    };
                    errln!("  Installs:  simpipe {} with NumPy, from {source}", pymode::VERSION);
                }
                let (lo, hi) = pymode::TORCH_SIZE_MB;
                let size = match (ready, o.torch) {
                    (false, false) => format!("about {} MB", pymode::BASE_SIZE_MB),
                    (false, true) => {
                        format!("about {} MB, plus {lo} to {hi} MB for PyTorch", pymode::BASE_SIZE_MB)
                    }
                    (true, _) => format!("{lo} to {hi} MB for PyTorch"),
                };
                if o.torch {
                    errln!("  PyTorch:   yes (CPU build)");
                }
                errln!("  Size:      {size}");
                errln!("  pip uses your pip configuration (proxies, mirrors).");
                if !yes {
                    if !interactive() {
                        return Err(SimError::Config(
                            "`simpipe python enable` installs software: confirm with --yes when there is no terminal"
                                .into(),
                        ));
                    }
                    if !confirm("Install?", true) {
                        errln!("Nothing was installed.");
                        return Ok(ExitCode::from(1));
                    }
                }
                o.python = Some(sys.path);
            }
            let (r, interrupted) = enable_interruptible(&o);
            if let (Some(code), Err(_)) = (interrupted, &r) {
                errln!("simpipe: interrupted; nothing was installed");
                return Ok(ExitCode::from(code));
            }
            match r {
                Ok(s) => {
                    errln!(
                        "Python mode is on: simpipe {}, Python {}{}, {} in {}",
                        s.simpipe_version,
                        s.python_version,
                        if s.torch { ", PyTorch" } else { "" },
                        mb(s.env_bytes),
                        s.env
                    );
                    if torch && !s.torch {
                        errln!("PyTorch was not installed; run `simpipe python enable --torch` to try again.");
                    }
                    Ok(ExitCode::SUCCESS)
                }
                Err(e) => {
                    errln!("simpipe: {e}");
                    if !e.contains("nothing was installed") && !e.contains("another simpipe") {
                        errln!("Nothing was installed.");
                    }
                    Ok(ExitCode::from(2))
                }
            }
        }
        PythonCmd::Status { json } => {
            let s = pymode::state();
            let p = pymode::Paths::from_env();
            let healthy = s.python().is_some();
            let upgrade = pymode::needs_upgrade();
            if json {
                let mut v = serde_json::to_value(&s).unwrap();
                let o = v.as_object_mut().unwrap();
                o.insert("home".into(), p.home.to_string_lossy().into());
                o.insert("python_root".into(), p.python_root.to_string_lossy().into());
                o.insert("architectures".into(), p.architectures().to_string_lossy().into());
                o.insert("python".into(), s.python().map(|x| x.to_string_lossy().into_owned()).into());
                o.insert("binary_version".into(), pymode::VERSION.into());
                o.insert("needs_upgrade".into(), upgrade.is_some().into());
                outln!("{}", serde_json::to_string_pretty(&v).unwrap());
                return Ok(ExitCode::SUCCESS);
            }
            let on = match (s.enabled, healthy) {
                (true, true) => "on",
                (true, false) => "on, but its environment is missing (run `simpipe python enable`)",
                (false, _) => "off",
            };
            outln!("Python mode:    {on}");
            if !s.env.is_empty() {
                outln!("Environment:    {}", s.env);
                outln!(
                    "Versions:       simpipe {}, Python {} (from {})",
                    s.simpipe_version,
                    s.python_version,
                    s.base_python
                );
                outln!("PyTorch:        {}", if s.torch { "installed" } else { "not installed" });
                outln!("Size:           {}", mb(s.env_bytes));
            }
            if let Some((env, bin)) = upgrade {
                outln!("Update needed:  {}", pymode::upgrade_message(&env, &bin));
            }
            outln!("Architectures:  {}", p.architectures().display());
            outln!("Environments:   {}", p.python_root.display());
            Ok(ExitCode::SUCCESS)
        }
        PythonCmd::Disable { remove, yes } => {
            let s = pymode::state();
            if remove && !s.env.is_empty() && !yes {
                if !interactive() {
                    return Err(SimError::Config(
                        "`simpipe python disable --remove` deletes the Python environment: confirm with --yes when \
                         there is no terminal"
                            .into(),
                    ));
                }
                if !confirm(&format!("Delete the Python environment ({}, {})?", s.env, mb(s.env_bytes)), false) {
                    return Ok(ExitCode::from(1));
                }
            }
            pymode::disable(remove).map_err(SimError::Config)?;
            if remove {
                errln!(
                    "Python mode is off and its environment was removed. Your architectures stay in {}",
                    pymode::Paths::from_env().architectures().display()
                );
            } else {
                errln!("Python mode is off (its environment stays; `--remove` deletes it).");
            }
            Ok(ExitCode::SUCCESS)
        }
    }
}
