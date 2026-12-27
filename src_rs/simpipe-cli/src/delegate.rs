//! Running architectures with Python components: the gate (Python mode on,
//! environment current, code trusted) and delegation of `run` and `gpu` to
//! the managed Python environment (`python -m simpipe delegate`).
//!
//! Normal architectures never reach this module beyond
//! [`cpu_python_units`] / [`gpu_python_units`], a scan of the configured
//! custom units: no Python, no process, no file access.

use std::io::IsTerminal;
use std::path::Path;
use std::process::ExitCode;

use simpipe_core::config::SimConfig;
use simpipe_core::gpu;
use simpipe_core::pymode::{
    self, util, DelegateEvent, DelegateKind, DelegateMode, DelegateProgram, DelegateRequest, Trust,
};
use simpipe_core::stats::SimStats;
use simpipe_core::SimError;

/// `(unit name, impl, absolute path)` of each Python unit.
pub type Units = Vec<(String, String, String)>;

/// The Python units of a CPU configuration (empty for most): those of
/// `custom.units` and of the heterogeneous GPU (`gpu.set`), see
/// [`simpipe_core::ext::python_units`].
pub fn cpu_python_units(c: &SimConfig) -> Result<Units, SimError> {
    simpipe_core::ext::python_units(c)
}

/// The Python units of a GPU configuration.
pub fn gpu_python_units(g: &gpu::GpuConfig) -> Units {
    simpipe_core::ext::python_gpu_units(g)
}

/// The refusal for flags that need the live engine.
pub fn live_only(flag: &str) -> SimError {
    SimError::Config(format!(
        "{flag} is not available for architectures with Python components (they run in the Python environment); \
         use the Python API"
    ))
}

/// The refusal of a command that never runs Python components: it
/// simulates in this process, so Python mode cannot help.
pub fn no_python_command(cmd: &str) -> SimError {
    let alt = match cmd {
        "sweep" => {
            "run each configuration with `simpipe run PROGRAM -c ARCH` in Python mode, or sweep it with \
                    the Python API (`simpipe.sweep`)"
        }
        _ => {
            "run the program with `simpipe run PROGRAM -c ARCH` (kernels with `simpipe gpu`) in Python mode, or \
              use the Python API"
        }
    };
    SimError::Config(format!(
        "`simpipe {cmd}` does not support architectures with Python components (it simulates in this process, \
         without the Python environment): {alt}"
    ))
}

/// The gate (§4.5): Python mode on, its environment current, and the
/// units trusted (`--allow-python`, the simpipe package, or an installed
/// architecture file).
pub fn gate(units: &Units, arch_file: Option<&Path>, allow_python: bool) -> Result<(), SimError> {
    let s = pymode::state();
    if !s.enabled {
        return Err(SimError::Config(pymode::off_message(units)));
    }
    if let Some((env, bin)) = pymode::needs_upgrade() {
        let tty = std::io::stdin().is_terminal() && std::io::stderr().is_terminal();
        if !tty
            || !crate::python::confirm(
                &format!("Python mode was set up for simpipe {env}; update it to {bin} now?"),
                true,
            )
        {
            return Err(SimError::Config(pymode::upgrade_message(&env, &bin)));
        }
        crate::python::enable_now(&pymode::EnableOpts { upgrade: true, ..Default::default() })?;
    } else if s.python().is_none() {
        return Err(SimError::Config(
            "Python mode is on, but its environment is missing: run `simpipe python enable`".into(),
        ));
    }
    if !allow_python {
        if let Trust::Untrusted(u) = pymode::is_trusted(units, arch_file) {
            return Err(SimError::Config(pymode::untrusted_message(&u)));
        }
    }
    Ok(())
}

/// Guest files of `--file` and `--mount` as guest path -> absolute host path.
fn host_files(io: &crate::IoArgs) -> Result<std::collections::BTreeMap<String, String>, SimError> {
    let abs = |p: &str| {
        std::fs::canonicalize(p)
            .map(|p| p.to_string_lossy().into_owned())
            .map_err(|e| SimError::Load(format!("{p}: {e}")))
    };
    let mut files = std::collections::BTreeMap::new();
    for kv in &io.files {
        let (g, h) =
            kv.split_once('=').ok_or_else(|| SimError::Config(format!("--file expects GUEST=HOST, got `{kv}`")))?;
        files.insert(g.to_string(), abs(h)?);
    }
    for kv in &io.mounts {
        let (guest, host) =
            kv.split_once('=').ok_or_else(|| SimError::Config(format!("--mount expects GUEST=HOST, got `{kv}`")))?;
        for (rel, path) in crate::mount_files(host)? {
            files.insert(format!("{}/{rel}", guest.trim_end_matches('/')), abs(&path.to_string_lossy())?);
        }
    }
    Ok(files)
}

/// A program argument as the child should open it: an absolute host path
/// (bundled names resolved here, as for local runs).
fn program_path(program: &str) -> Result<String, SimError> {
    let p = if Path::new(program).exists() {
        std::path::PathBuf::from(program)
    } else {
        simpipe_core::examples::resolve(program).ok_or_else(|| SimError::Load(format!("{program}: no such file")))?
    };
    std::fs::canonicalize(&p)
        .map(|p| p.to_string_lossy().into_owned())
        .map_err(|e| SimError::Load(format!("{}: {e}", p.display())))
}

/// Forward the child's events to the terminal: guest output (with
/// `--echo`), warnings and its stderr.
fn printer(echo: bool, to_stdout: bool) -> impl FnMut(DelegateEvent) {
    move |ev| match ev {
        DelegateEvent::Stdout { b64 } if echo => {
            let bytes = util::b64_decode(&b64).unwrap_or_default();
            crate::say(to_stdout, &String::from_utf8_lossy(&bytes));
        }
        DelegateEvent::Warning { category, message } => errln!("warning: {category}: {message}"),
        DelegateEvent::Log { line } => errln!("python: {line}"),
        _ => {}
    }
}

/// The outcome of [`delegate_interruptibly`].
enum Delegated {
    Done(Result<pymode::DelegateResult, SimError>),
    /// Stopped by Ctrl-C (or SIGTERM, SIGHUP): the exit status to report.
    Interrupted(ExitCode),
}

/// Run `req` in the Python environment. The child does not get the
/// console's Ctrl-C: the first interrupt sends it the protocol's cancel
/// (it stops at its next step and ends), and it is killed if it has not
/// ended after a short grace period; a second interrupt ends simpipe at
/// once (the child then sees the end of its standard input and exits).
fn delegate_interruptibly(req: &pymode::DelegateRequest, on: &mut dyn FnMut(DelegateEvent)) -> Delegated {
    let guard = crate::interrupt::Guard::install();
    let res = pymode::delegate(req, on, &crate::interrupt::CANCEL);
    match guard.exit_status() {
        Some(code) => {
            errln!("simpipe: interrupted");
            Delegated::Interrupted(ExitCode::from(code))
        }
        None => Delegated::Done(res),
    }
}

/// `v` (statistics from the Python environment) with `schema_version`,
/// which an environment of the same simpipe version sends already.
fn with_schema_version(mut v: serde_json::Value) -> serde_json::Value {
    if let Some(m) = v.as_object_mut() {
        m.entry("schema_version").or_insert(simpipe_core::stats::SCHEMA_VERSION.into());
    }
    v
}

/// The `python_components` section of the statistics, as text.
fn components_report(v: &serde_json::Value) -> String {
    let Some(map) = v.get("python_components").and_then(|m| m.as_object()).filter(|m| !m.is_empty()) else {
        return String::new();
    };
    let mut s = String::from("--- Python components (host time; not part of the simulated results)\n");
    for (name, info) in map {
        match info.as_object() {
            Some(o) => {
                let fields: Vec<String> = o
                    .iter()
                    .filter(|(_, v)| v.is_number() || v.is_string() || v.is_boolean())
                    .map(|(k, v)| format!("{k}={}", v.as_str().map(String::from).unwrap_or_else(|| v.to_string())))
                    .collect();
                s.push_str(&format!("  {name}: {}\n", fields.join(" ")));
            }
            None => s.push_str(&format!("  {name}: {info}\n")),
        }
    }
    s
}

/// Options of a delegated `simpipe run`.
pub struct CpuRun<'a> {
    /// The Python units the gate checked: the only ones the child imports.
    pub units: Units,
    pub program: &'a str,
    pub argv: Vec<String>,
    pub io: &'a crate::IoArgs,
    pub json: Option<String>,
    pub echo: bool,
    pub quiet: bool,
    pub energy: bool,
}

/// `simpipe run` of a configuration with Python units, in the Python environment.
pub fn run_cpu(c: SimConfig, r: CpuRun) -> Result<ExitCode, SimError> {
    let to_stdout = crate::is_stdout(&r.json);
    // Load errors are reported here, before Python starts.
    crate::load_program(r.program)?;
    let mut req = DelegateRequest {
        kind: DelegateKind::Cpu,
        mode: DelegateMode::Run,
        allow_python: true,
        python_units: r.units.clone(),
        config: serde_json::to_value(&c).map_err(|e| SimError::Other(e.to_string()))?,
        args: r.argv,
        env: r.io.env.clone(),
        files: host_files(r.io)?,
        max_insts: c.sim.max_insts,
        max_cycles: c.sim.max_cycles,
        out_dir: r.io.out_dir.as_ref().map(|d| {
            std::fs::create_dir_all(d).ok();
            std::fs::canonicalize(d).map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| d.clone())
        }),
        progress_ms: 1000,
        ..Default::default()
    };
    req.program = DelegateProgram::Path { path: program_path(r.program)? };
    if let Some(p) = &r.io.stdin {
        req.stdin_b64 = util::b64_encode(&crate::read_guest_input(Path::new(p))?);
    }
    let res = match delegate_interruptibly(&req, &mut printer(r.echo, to_stdout)) {
        Delegated::Done(res) => res?,
        Delegated::Interrupted(code) => return Ok(code),
    };
    if res.stats.is_null() {
        return Err(SimError::Other("the Python environment sent no statistics".into()));
    }
    let value = res.stats.clone();
    let mut stats: SimStats = serde_json::from_value(value.clone())
        .map_err(|e| SimError::Other(format!("statistics from the Python environment: {e}")))?;
    let mut cmd: Vec<String> = std::env::args_os().map(|a| a.to_string_lossy().into_owned()).collect();
    if let Some(a0) = cmd.first_mut() {
        *a0 = "simpipe".into();
    }
    stats.meta.command = cmd;
    if !r.echo && !r.quiet {
        crate::print_output_to(to_stdout, &String::from_utf8_lossy(&res.stdout));
    }
    if r.quiet {
        crate::say(
            to_stdout,
            &format!(
                "{}: cycles={} insts={} ipc={:.4} kips={:.0}\n",
                stats.config_name, stats.cycles, stats.insts, stats.ipc, stats.kips
            ),
        );
    } else {
        errln!("[simpipe] ran in the Python environment (Python {}, NumPy {})", res.python, res.numpy);
        err!("{}", stats.report_with(false));
        if let Some(g) = &stats.gpu {
            err!("{}", crate::gpu_run_report(g));
        }
        err!("{}", components_report(&value));
    }
    if r.energy {
        err!("{}", stats.energy.report());
    }
    crate::warn_about_run(&stats);
    if let Some(path) = &r.json {
        // The statistics as sent (with `python_components`).
        let mut v = value;
        if let Some(m) = v.get_mut("meta") {
            m["command"] = serde_json::to_value(&stats.meta.command).unwrap();
        }
        crate::write_output(path, &serde_json::to_string_pretty(&with_schema_version(v)).unwrap())?;
    }
    if let Some(dir) = &r.io.out_dir {
        if !r.quiet {
            errln!("{} guest files written to {dir}", res.written.len());
        }
    }
    Ok(crate::exit_code(stats.exit_code))
}

/// Options of a delegated `simpipe gpu`.
pub struct GpuRun<'a> {
    /// The Python units the gate checked: the only ones the child imports.
    pub units: Units,
    pub kernel: &'a str,
    pub kernel_name: Option<String>,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    /// `(type, count, initial contents)` of each `--buffer`, initialized
    /// here (empty contents: all zero).
    pub buffers: Vec<(String, usize, Vec<u8>)>,
    pub scalars: Vec<u32>,
    /// The kernel's parameters, bound to the buffers and scalars (see
    /// `gpu::Kernel::bind`).
    pub args: Vec<gpu::ArgRef>,
    pub show: usize,
    pub json: Option<String>,
    pub profile: Option<usize>,
    pub energy: bool,
    pub cooperative: bool,
}

/// `simpipe gpu` of a configuration with Python units, in the Python environment.
pub fn run_gpu(g: gpu::GpuConfig, r: GpuRun) -> Result<ExitCode, SimError> {
    let to_err = crate::is_stdout(&r.json);
    let mut plan = pymode::GpuPlan::default();
    for (_, n, bytes) in &r.buffers {
        plan.buffers.push(pymode::PlanBuffer {
            bytes: 4 * *n as u64,
            init_b64: util::b64_encode(bytes),
            download: r.show > 0,
        });
    }
    for a in &r.args {
        plan.params.push(match *a {
            gpu::ArgRef::Buffer(i) => pymode::PlanParam::Buffer { buffer: i },
            gpu::ArgRef::Scalar(i) => pymode::PlanParam::U32 { u32: r.scalars[i] },
        });
    }
    let kernel = std::fs::canonicalize(r.kernel)
        .map(|p| p.to_string_lossy().into_owned())
        .map_err(|e| SimError::Load(format!("{}: {e}", r.kernel)))?;
    let req = DelegateRequest {
        kind: DelegateKind::Gpu,
        mode: DelegateMode::Run,
        allow_python: true,
        python_units: r.units.clone(),
        config: serde_json::to_value(&g).map_err(|e| SimError::Other(e.to_string()))?,
        progress_ms: 1000,
        gpu: Some(pymode::DelegateGpu {
            kernel: pymode::DelegateKernel::Path { path: kernel },
            name: r.kernel_name,
            grid: r.grid,
            block: r.block,
            cooperative: r.cooperative,
            plan,
        }),
        ..Default::default()
    };
    let res = match delegate_interruptibly(&req, &mut printer(false, false)) {
        Delegated::Done(res) => res?,
        Delegated::Interrupted(code) => return Ok(code),
    };
    if res.stats.is_null() {
        return Err(SimError::Other("the Python environment sent no statistics".into()));
    }
    let value = res.stats.clone();
    let st: gpu::LaunchStats = serde_json::from_value(value.clone())
        .map_err(|e| SimError::Other(format!("statistics from the Python environment: {e}")))?;
    crate::say(to_err, &format!("{}\n", st.summary()));
    if let Some(n) = r.profile {
        crate::say(to_err, &format!("{}\n", st.profile_report(n)));
    }
    if r.energy {
        crate::say(to_err, &st.energy.report());
    }
    for (i, (ty, n, _)) in r.buffers.iter().enumerate() {
        let n = *n;
        let m = r.show.min(n);
        if m == 0 {
            continue;
        }
        let data = res.buffer(i);
        let words: Vec<u32> =
            data.chunks_exact(4).take(m).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let text: Vec<String> = words
            .iter()
            .map(|&w| match ty.as_str() {
                "f32" => format!("{}", f32::from_bits(w)),
                "i32" => (w as i32).to_string(),
                _ => w.to_string(),
            })
            .collect();
        crate::say(
            to_err,
            &format!("buffer {i} ({ty}[{n}]): [{}{}]\n", text.join(", "), if m < n { ", ..." } else { "" }),
        );
    }
    let comp = components_report(&value);
    if !comp.is_empty() {
        err!("{comp}");
    }
    if let Some(p) = &r.json {
        crate::write_output(p, &serde_json::to_string_pretty(&with_schema_version(value)).unwrap())?;
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_configurations_have_no_python_units() {
        assert!(cpu_python_units(&simpipe_core::config::preset("ooo-medium").unwrap()).unwrap().is_empty());
        assert!(gpu_python_units(&gpu::preset("edu-small").unwrap()).is_empty());
    }

    #[test]
    fn components_section_lists_each_unit() {
        let v = serde_json::json!({"python_components": {"mac": {"calls": 12, "mean_us": 2.5, "hist": [1, 2]}}});
        let s = components_report(&v);
        assert!(s.contains("mac: calls=12 mean_us=2.5"), "{s}");
        assert!(components_report(&serde_json::json!({})).is_empty());
    }
}
