//! `simpipe opencl`: set up, show and remove OpenCL support (the clang that
//! compiles OpenCL C kernels to SPIR-V).

use std::path::PathBuf;
use std::process::ExitCode;

use simpipe_core::gpu::opencl::{self as ocl, CompilerSource};
use simpipe_core::opencl_env::{self, EnableOpts};
use simpipe_core::pymode::Step;
use simpipe_core::SimError;

use crate::python::{confirm, interactive};

#[derive(clap::Subcommand)]
pub enum OpenclCmd {
    /// Turn OpenCL support on: create a private Python environment with the
    /// open-source ziglang package (a clang with the SPIR-V backend), so
    /// `.cl` kernels compile. Nothing is installed until you confirm.
    ///
    /// With `--use`, record a compiler you already have instead (a clang with
    /// the SPIR-V target, a Python with ziglang, or a virtual environment
    /// folder); nothing is installed.
    Enable {
        /// Use this compiler: a virtual environment folder with ziglang, a
        /// Python interpreter with ziglang, or a clang executable.
        #[arg(long = "use", value_name = "PATH", conflicts_with_all = ["python", "upgrade", "find_links", "no_index"])]
        use_path: Option<PathBuf>,
        /// System Python to create the environment from (default: search).
        #[arg(long, value_name = "PATH")]
        python: Option<PathBuf>,
        /// Do not ask for confirmation (needed without a terminal).
        #[arg(short, long)]
        yes: bool,
        /// Rebuild the environment (repairs a broken one).
        #[arg(long)]
        upgrade: bool,
        /// Extra place for pip to find the ziglang wheel (a folder or URL;
        /// repeatable).
        #[arg(long = "find-links", value_name = "DIR|URL")]
        find_links: Vec<String>,
        /// Do not use the package index (offline; with --find-links).
        #[arg(long)]
        no_index: bool,
    },
    /// Show which OpenCL C compiler simpipe uses, and where it came from.
    Status {
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Turn OpenCL support off (simpipe then uses only SIMPIPE_CLANG or a
    /// compiler it finds by itself).
    Disable {
        /// Also delete the environment (and forget a compiler chosen with --use).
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

fn source_text(s: CompilerSource) -> &'static str {
    match s {
        CompilerSource::EnvVar => "SIMPIPE_CLANG",
        CompilerSource::Managed => "OpenCL support (simpipe's private environment)",
        CompilerSource::Chosen => "OpenCL support (the compiler you chose)",
        CompilerSource::Found => "found automatically",
    }
}

fn source_key(s: CompilerSource) -> &'static str {
    match s {
        CompilerSource::EnvVar => "env",
        CompilerSource::Managed => "managed",
        CompilerSource::Chosen => "chosen",
        CompilerSource::Found => "found",
    }
}

fn progress_printer() -> impl FnMut(Step) {
    let total = 4;
    move |s: Step| match s {
        Step::FindPython => errln!("[1/{total}] Finding Python"),
        Step::CreateVenv => errln!("[2/{total}] Creating the environment"),
        Step::Install { line } => {
            if line.starts_with("installing ") {
                errln!("[3/{total}] Installing ziglang {}", opencl_env::ZIGLANG_VERSION);
            } else {
                errln!("      {line}");
            }
        }
        Step::InstallTorch { .. } => {}
        Step::Verify => errln!("[4/{total}] Compiling a test kernel"),
        Step::Done => {}
    }
}

pub fn run(cmd: OpenclCmd) -> Result<ExitCode, SimError> {
    match cmd {
        OpenclCmd::Enable { use_path: Some(path), .. } => match opencl_env::use_existing(&path) {
            Ok(s) => {
                errln!("OpenCL support is on, with {}", s.custom.join(" "));
                Ok(ExitCode::SUCCESS)
            }
            Err(e) => {
                errln!("simpipe: {e}");
                Ok(ExitCode::from(2))
            }
        },
        OpenclCmd::Enable { use_path: None, python, yes, upgrade, find_links, no_index } => {
            let mut o = EnableOpts { python, find_links, no_index, upgrade };
            let s = opencl_env::state();
            let ready = !upgrade && s.ziglang_version == opencl_env::ZIGLANG_VERSION && s.python().is_some();
            if !ready {
                if let (Ok(c), false) = (ocl::locate(), upgrade) {
                    if matches!(c.source, CompilerSource::EnvVar | CompilerSource::Found) {
                        errln!(
                            "simpipe already finds a compiler ({}): {}. Installing a private one anyway.",
                            source_text(c.source),
                            c.command.join(" ")
                        );
                    }
                }
                let sys = match simpipe_core::pymode::find_system_python(o.python.as_deref()) {
                    Ok(sys) => sys,
                    Err(e) => {
                        err!("simpipe: {e}");
                        return Ok(ExitCode::from(2));
                    }
                };
                let p = opencl_env::Paths::from_env();
                errln!("OpenCL support installs a private Python environment with ziglang, whose clang compiles");
                errln!("OpenCL C kernels to SPIR-V.");
                errln!("  Python:    {} ({})", sys.path.display(), sys.version);
                errln!("  Location:  {}", p.env_dir().display());
                let source =
                    if o.find_links.is_empty() { "the Python package index".into() } else { o.find_links.join(", ") };
                errln!("  Installs:  ziglang {} from {source}", opencl_env::ZIGLANG_VERSION);
                errln!(
                    "  Size:      about {} MB to download, {} MB on disk",
                    opencl_env::DOWNLOAD_MB,
                    opencl_env::SIZE_MB
                );
                errln!("  pip uses your pip configuration (proxies, mirrors).");
                if !yes {
                    if !interactive() {
                        return Err(SimError::Config(
                            "`simpipe opencl enable` installs software: confirm with --yes when there is no terminal"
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
            let mut progress = progress_printer();
            let guard = crate::interrupt::Guard::install();
            let r = opencl_env::enable(&o, &mut progress, &crate::interrupt::CANCEL);
            if let (Some(code), Err(_)) = (guard.exit_status(), &r) {
                errln!("simpipe: interrupted; nothing was installed");
                return Ok(ExitCode::from(code));
            }
            match r {
                Ok(s) => {
                    errln!("OpenCL support is on: ziglang {}, {} in {}", s.ziglang_version, mb(s.env_bytes), s.env);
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
        OpenclCmd::Status { json } => {
            let s = opencl_env::state();
            let p = opencl_env::Paths::from_env();
            let found = opencl_env::detect();
            if json {
                let mut v = serde_json::to_value(&s).unwrap();
                let o = v.as_object_mut().unwrap();
                o.insert("home".into(), p.home.to_string_lossy().into());
                o.insert("root".into(), p.root.to_string_lossy().into());
                let (compiler, source, version, error) = match &found {
                    Ok(d) => (
                        serde_json::json!(d.command),
                        serde_json::json!(source_key(d.source)),
                        serde_json::json!(d.version),
                        serde_json::Value::Null,
                    ),
                    Err(e) => (
                        serde_json::Value::Null,
                        serde_json::Value::Null,
                        serde_json::Value::Null,
                        serde_json::json!(e),
                    ),
                };
                o.insert("compiler".into(), compiler);
                o.insert("source".into(), source);
                o.insert("version".into(), version);
                o.insert("error".into(), error);
                outln!("{}", serde_json::to_string_pretty(&v).unwrap());
                return Ok(ExitCode::SUCCESS);
            }
            let on = match (s.enabled, s.command().is_some()) {
                (true, true) => "on",
                (true, false) => "on, but its environment is missing (run `simpipe opencl enable --upgrade`)",
                (false, _) => "off",
            };
            outln!("OpenCL support: {on}");
            if !s.env.is_empty() {
                outln!("Environment:    {}", s.env);
                outln!("Versions:       ziglang {}, Python {}", s.ziglang_version, s.python_version);
                outln!("Size:           {}", mb(s.env_bytes));
            }
            if !s.custom.is_empty() {
                outln!("Chosen:         {}", s.custom.join(" "));
            }
            match found {
                Ok(d) => {
                    outln!("Compiler:       {}", d.command.join(" "));
                    outln!("From:           {}", source_text(d.source));
                    if let Some(v) = d.version {
                        outln!("Version:        {v}");
                    }
                }
                Err(e) => {
                    outln!("Compiler:       none");
                    outln!("");
                    outln!("{e}");
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        OpenclCmd::Disable { remove, yes } => {
            let s = opencl_env::state();
            if remove && !s.env.is_empty() && !yes {
                if !interactive() {
                    return Err(SimError::Config(
                        "`simpipe opencl disable --remove` deletes the environment: confirm with --yes when there is \
                         no terminal"
                            .into(),
                    ));
                }
                if !confirm(&format!("Delete the OpenCL environment ({}, {})?", s.env, mb(s.env_bytes)), false) {
                    return Ok(ExitCode::from(1));
                }
            }
            opencl_env::disable(remove).map_err(SimError::Config)?;
            if remove {
                errln!("OpenCL support is off and its environment was removed.");
            } else if s.env.is_empty() {
                errln!("OpenCL support is off.");
            } else {
                errln!("OpenCL support is off (its environment stays; `--remove` deletes it).");
            }
            Ok(ExitCode::SUCCESS)
        }
    }
}
