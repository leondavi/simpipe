//! Python bindings for simpipe (`simpipe._core`).
//!
//! The binding layer is intentionally thin: configuration and statistics
//! cross the boundary as JSON so the Python package (`src_py/simpipe`) can
//! offer an idiomatic API on top. Long-running calls release the GIL, so
//! sweeps parallelize across threads.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use simpipe_core::config::{self, SimConfig};
use simpipe_core::gpu;
use simpipe_core::isa::run_functional;
use simpipe_core::meta::file_name;
use simpipe_core::sim::{Program, RunIo, Simulation};
use simpipe_core::SimError;

mod stepped;

fn err(e: SimError) -> PyErr {
    match e {
        SimError::Config(_) | SimError::Asm(_) | SimError::Load(_) => PyValueError::new_err(e.to_string()),
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

fn parse_cfg(json: &str) -> PyResult<SimConfig> {
    let v: serde_json::Value = serde_json::from_str(json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    SimConfig::from_partial(v).map_err(err)
}

fn make_program(
    path: Option<&str>,
    asm: Option<&str>,
    elf: Option<&[u8]>,
    x86_code: Option<&[u8]>,
    csv: Option<&str>,
) -> PyResult<Program> {
    let n = [path.is_some(), asm.is_some(), elf.is_some(), x86_code.is_some(), csv.is_some()]
        .iter()
        .filter(|b| **b)
        .count();
    if n != 1 {
        return Err(PyValueError::new_err("give exactly one of path=, asm=, elf=, x86_code=, csv="));
    }
    Ok(if let Some(p) = path {
        // A bundled program by name (`coremark`, `dep_chain.s`) when no such
        // file exists here.
        match simpipe_core::examples::resolve(p).filter(|_| !std::path::Path::new(p).exists()) {
            Some(b) => Program::from_file(&b.to_string_lossy()).map_err(err)?,
            None => Program::from_file(p).map_err(err)?,
        }
    } else if let Some(a) = asm {
        Program::RiscvAsm(a.to_string())
    } else if let Some(e) = elf {
        Program::Elf(e.to_vec())
    } else if let Some(c) = x86_code {
        Program::X86Code(c.to_vec())
    } else {
        Program::Gem5Csv(csv.unwrap().to_string())
    })
}

/// The guest's argv: `args` as given, or else just the program's file name
/// (never its directory, so results do not depend on where it lives).
fn guest_argv(args: Option<Vec<String>>, path: Option<&str>) -> Vec<String> {
    match args {
        Some(a) if !a.is_empty() => a,
        _ => vec![path.map(file_name).unwrap_or_else(|| "prog".into())],
    }
}

/// A CPU simulation (one or more cores running a program).
#[pyclass(module = "simpipe._core", name = "Simulation")]
struct Simulation_ {
    inner: Mutex<Simulation>,
}

#[pymethods]
impl Simulation_ {
    /// Build a simulation from a complete or partial configuration (JSON)
    /// and exactly one program source (or a legacy trace path).
    #[new]
    #[pyo3(signature = (config_json, path=None, asm=None, elf=None, x86_code=None, csv=None, args=None, trace_path=None, trace_max=0, stdin=None, env=None, files=None, checkpoint=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        config_json: &str,
        path: Option<&str>,
        asm: Option<&str>,
        elf: Option<&[u8]>,
        x86_code: Option<&[u8]>,
        csv: Option<&str>,
        args: Option<Vec<String>>,
        trace_path: Option<&str>,
        trace_max: usize,
        stdin: Option<Vec<u8>>,
        env: Option<Vec<String>>,
        files: Option<BTreeMap<String, Vec<u8>>>,
        checkpoint: Option<&[u8]>,
    ) -> PyResult<Self> {
        let cfg = parse_cfg(config_json)?;
        let sim = if let Some(data) = checkpoint {
            if path.is_some() || asm.is_some() || elf.is_some() || x86_code.is_some() || csv.is_some() {
                return Err(PyValueError::new_err("give either a program or checkpoint=, not both"));
            }
            let prog = Program::Checkpoint(simpipe_core::checkpoint::Checkpoint::from_bytes(data).map_err(err)?);
            let io = RunIo { env: env.unwrap_or_default(), stdin: stdin.unwrap_or_default(), files: Vec::new() };
            if files.is_some_and(|f| !f.is_empty()) {
                return Err(PyValueError::new_err("a checkpoint carries its own files"));
            }
            py.detach(move || Simulation::new_io(cfg, std::slice::from_ref(&prog), &[], &io)).map_err(err)?
        } else if let Some(tp) = trace_path {
            let tp = tp.to_string();
            py.detach(move || Simulation::from_trace_path(cfg, &tp, trace_max)).map_err(err)?
        } else {
            let prog = make_program(path, asm, elf, x86_code, csv)?;
            let argv = guest_argv(args, path);
            let files = files.unwrap_or_default().into_iter().collect();
            let io = RunIo { env: env.unwrap_or_default(), stdin: stdin.unwrap_or_default(), files };
            let mut sim =
                py.detach(move || Simulation::new_io(cfg, std::slice::from_ref(&prog), &argv, &io)).map_err(err)?;
            if let (Some(p), Some(m)) = (path, sim.meta.programs.first_mut()) {
                m.name = file_name(p);
            }
            sim
        };
        Ok(Simulation_ { inner: Mutex::new(sim) })
    }

    /// Advance at most `cycles` cycles; returns True while not finished.
    fn step(&self, py: Python<'_>, cycles: u64) -> PyResult<bool> {
        py.detach(|| self.inner.lock().unwrap().step(cycles)).map_err(err)
    }

    /// Run to completion; returns statistics as JSON.
    fn run(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.inner.lock().unwrap().run().map(|s| s.to_json())).map_err(err)
    }

    /// SMARTS-style sampled run (uses `sim.sampling`); returns JSON.
    fn run_sampled(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.inner.lock().unwrap().run_sampled().map(|s| serde_json::to_string(&s).unwrap())).map_err(err)
    }

    /// Statistics snapshot as JSON.
    fn stats(&self) -> String {
        self.inner.lock().unwrap().stats().to_json()
    }

    /// Human-readable report.
    fn report(&self) -> String {
        self.inner.lock().unwrap().stats().report()
    }

    /// Program output (standard output and error) of thread 0 of core 0.
    fn output(&self) -> String {
        self.inner.lock().unwrap().output()
    }

    /// Architectural registers of a hardware thread as (name, value) pairs.
    #[pyo3(signature = (core=0, thread=0))]
    fn regs(&self, core: usize, thread: usize) -> Vec<(String, u64)> {
        self.inner.lock().unwrap().regs(core, thread).into_iter().map(|r| (r.name, r.value)).collect()
    }

    /// Current PC of a hardware thread.
    #[pyo3(signature = (core=0, thread=0))]
    fn pc(&self, core: usize, thread: usize) -> u64 {
        self.inner.lock().unwrap().pc(core, thread)
    }

    /// Disassemble `n` instructions from `pc` as (address, text) pairs.
    #[pyo3(signature = (pc, n=16))]
    fn disasm(&self, pc: u64, n: usize) -> Vec<(u64, String)> {
        self.inner.lock().unwrap().disasm(pc, n)
    }

    /// Recorded pipeline window as JSON (list of records).
    #[pyo3(signature = (core=0))]
    fn pipeview(&self, core: usize) -> String {
        serde_json::to_string(&self.inner.lock().unwrap().pipeview(core)).unwrap()
    }

    /// Kanata (Konata viewer) log of the recorded pipeline window.
    #[pyo3(signature = (core=0))]
    fn kanata(&self, core: usize) -> String {
        self.inner.lock().unwrap().kanata(core)
    }

    /// Program symbols as {name: address}.
    fn symbols<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (a, n) in self.inner.lock().unwrap().symbols.iter() {
            d.set_item(n, a)?;
        }
        Ok(d)
    }

    /// Cycles simulated so far.
    #[getter]
    fn cycle(&self) -> u64 {
        self.inner.lock().unwrap().now
    }

    /// The simulation finished (or stopped).
    #[getter]
    fn done(&self) -> bool {
        self.inner.lock().unwrap().is_done()
    }

    /// Instructions committed so far, over all hardware threads.
    #[getter]
    fn committed(&self) -> u64 {
        self.inner.lock().unwrap().committed_insts()
    }

    /// The complete configuration (JSON).
    fn config_json(&self) -> String {
        self.inner.lock().unwrap().cfg.to_json()
    }

    /// Read `n` bytes of a hardware thread's guest memory at `addr`; costs
    /// no simulated time. Memory never written reads as zero.
    #[pyo3(signature = (addr, n, core=0, thread=0))]
    fn read_mem<'py>(
        &self,
        py: Python<'py>,
        addr: u64,
        n: usize,
        core: usize,
        thread: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let mut buf = vec![0u8; n];
        self.inner.lock().unwrap().read_mem(core, thread, addr, &mut buf).map_err(err)?;
        Ok(PyBytes::new(py, &buf))
    }

    /// Write bytes into a hardware thread's guest memory at `addr`; costs
    /// no simulated time.
    #[pyo3(signature = (addr, data, core=0, thread=0))]
    fn write_mem(&self, addr: u64, data: &[u8], core: usize, thread: usize) -> PyResult<()> {
        self.inner.lock().unwrap().write_mem(core, thread, addr, data).map_err(err)
    }

    /// Number of simulated cores.
    #[getter]
    fn num_cores(&self) -> usize {
        self.inner.lock().unwrap().num_cores()
    }
    /// Files the program of a hardware thread created or changed in its
    /// guest file system: {guest path: contents}.
    #[pyo3(signature = (core=0, thread=0))]
    fn written_files<'py>(&self, py: Python<'py>, core: usize, thread: usize) -> PyResult<Bound<'py, PyDict>> {
        files_dict(py, &self.inner.lock().unwrap().written_files_of(core, thread))
    }

    /// Write those files under the host directory `out_dir`, each at its
    /// guest path; returns how many were written.
    #[pyo3(signature = (out_dir, core=0, thread=0))]
    fn write_files(&self, out_dir: &str, core: usize, thread: usize) -> PyResult<usize> {
        let files = self.inner.lock().unwrap().written_files_of(core, thread);
        simpipe_core::guestfs::write_tree(std::path::Path::new(out_dir), &files).map_err(err)
    }
}

/// {guest path: contents} as a Python dict of bytes.
fn files_dict<'py>(py: Python<'py>, files: &[(String, Vec<u8>)]) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (path, data) in files {
        d.set_item(path, PyBytes::new(py, data))?;
    }
    Ok(d)
}

/// Run a program functionally (no timing). Returns (instructions, exit_code, output).
/// With `out_dir`, the files the program created or changed are written there.
#[pyfunction(name = "run_functional")]
#[pyo3(signature = (path=None, asm=None, elf=None, x86_code=None, max_insts=u64::MAX, args=None, stdin=None, env=None, files=None, out_dir=None))]
#[allow(clippy::too_many_arguments)]
fn run_functional_(
    py: Python<'_>,
    path: Option<&str>,
    asm: Option<&str>,
    elf: Option<&[u8]>,
    x86_code: Option<&[u8]>,
    max_insts: u64,
    args: Option<Vec<String>>,
    stdin: Option<Vec<u8>>,
    env: Option<Vec<String>>,
    files: Option<BTreeMap<String, Vec<u8>>>,
    out_dir: Option<String>,
) -> PyResult<(u64, Option<i64>, String)> {
    let prog = make_program(path, asm, elf, x86_code, None)?;
    let argv = guest_argv(args, path);
    py.detach(move || {
        let files = files.unwrap_or_default().into_iter().collect();
        let io = RunIo { env: env.unwrap_or_default(), stdin: stdin.unwrap_or_default(), files };
        let (mut fe, _) = prog.frontend_io(&argv, &io, false)?;
        let n = run_functional(fe.as_mut(), max_insts)?;
        if let Some(dir) = out_dir {
            simpipe_core::guestfs::write_tree(std::path::Path::new(&dir), &fe.written_files())?;
        }
        Ok((n, fe.exit_code(), String::from_utf8_lossy(fe.output()).into_owned()))
    })
    .map_err(err)
}

/// Run a program functionally and save its architectural state at each
/// position of `at` (instruction counts or "roi"). Returns the checkpoint
/// files' contents, in the order of `at`.
#[pyfunction]
#[pyo3(signature = (at, path=None, asm=None, elf=None, x86_code=None, args=None, stdin=None, env=None, files=None, vlen=128, line_bytes=64))]
#[allow(clippy::too_many_arguments)]
fn checkpoint<'py>(
    py: Python<'py>,
    at: Vec<String>,
    path: Option<&str>,
    asm: Option<&str>,
    elf: Option<&[u8]>,
    x86_code: Option<&[u8]>,
    args: Option<Vec<String>>,
    stdin: Option<Vec<u8>>,
    env: Option<Vec<String>>,
    files: Option<BTreeMap<String, Vec<u8>>>,
    vlen: u32,
    line_bytes: u32,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    use simpipe_core::checkpoint::{take_checkpoints, CkptAt};
    let prog = make_program(path, asm, elf, x86_code, None)?;
    let argv = guest_argv(args, path);
    let at = at.iter().map(|a| CkptAt::parse(a)).collect::<Result<Vec<_>, _>>().map_err(err)?;
    let files = files.unwrap_or_default().into_iter().collect();
    let io = RunIo { env: env.unwrap_or_default(), stdin: stdin.unwrap_or_default(), files };
    let data = py
        .detach(move || {
            let (mut fe, syms) = prog.frontend_io(&argv, &io, false)?;
            simpipe_core::checkpoint::set_machine(fe.as_mut(), vlen, line_bytes)?;
            let mut meta = prog.meta();
            meta.name = path.map(file_name).unwrap_or_default();
            let c = take_checkpoints(fe.as_mut(), &syms, &meta, &argv, &at)?;
            Ok(c.iter().map(|c| c.to_bytes()).collect::<Vec<_>>())
        })
        .map_err(err)?;
    Ok(data.iter().map(|d| PyBytes::new(py, d)).collect())
}

/// SimPoint basic-block vectors of a functional run: (the .bb text,
/// instructions, intervals, blocks).
#[pyfunction]
#[pyo3(signature = (interval, path=None, asm=None, elf=None, x86_code=None, max_insts=u64::MAX, args=None, stdin=None, env=None, files=None))]
#[allow(clippy::too_many_arguments)]
fn bbv(
    py: Python<'_>,
    interval: u64,
    path: Option<&str>,
    asm: Option<&str>,
    elf: Option<&[u8]>,
    x86_code: Option<&[u8]>,
    max_insts: u64,
    args: Option<Vec<String>>,
    stdin: Option<Vec<u8>>,
    env: Option<Vec<String>>,
    files: Option<BTreeMap<String, Vec<u8>>>,
) -> PyResult<(String, u64, u64, u64)> {
    let prog = make_program(path, asm, elf, x86_code, None)?;
    let argv = guest_argv(args, path);
    py.detach(move || {
        let files = files.unwrap_or_default().into_iter().collect();
        let io = RunIo { env: env.unwrap_or_default(), stdin: stdin.unwrap_or_default(), files };
        let (mut fe, _) = prog.frontend_io(&argv, &io, false)?;
        let mut out = Vec::new();
        let s = simpipe_core::bbv::run_bbv(fe.as_mut(), interval, max_insts, &mut out)?;
        Ok((String::from_utf8(out).unwrap_or_default(), s.insts, s.intervals, s.blocks))
    })
    .map_err(err)
}

/// Save one checkpoint per SimPoint simulation point into `out_dir`, with
/// the plan `simpoints.json` (`simpoints`/`weights`: the SimPoint files'
/// text). Returns the plan as JSON.
#[pyfunction]
#[pyo3(signature = (simpoints, weights, interval, out_dir, warmup=0, path=None, asm=None, elf=None, x86_code=None, args=None, stdin=None, env=None, files=None, vlen=128, line_bytes=64))]
#[allow(clippy::too_many_arguments)]
fn checkpoint_simpoints(
    py: Python<'_>,
    simpoints: &str,
    weights: &str,
    interval: u64,
    out_dir: &str,
    warmup: u64,
    path: Option<&str>,
    asm: Option<&str>,
    elf: Option<&[u8]>,
    x86_code: Option<&[u8]>,
    args: Option<Vec<String>>,
    stdin: Option<Vec<u8>>,
    env: Option<Vec<String>>,
    files: Option<BTreeMap<String, Vec<u8>>>,
    vlen: u32,
    line_bytes: u32,
) -> PyResult<String> {
    use simpipe_core::simpoint::{parse_simpoints, save_plan, SimpointPlan};
    let prog = make_program(path, asm, elf, x86_code, None)?;
    let argv = guest_argv(args, path);
    let plan = SimpointPlan::new(&parse_simpoints(simpoints, weights).map_err(err)?, interval, warmup).map_err(err)?;
    let files = files.unwrap_or_default().into_iter().collect();
    let io = RunIo { env: env.unwrap_or_default(), stdin: stdin.unwrap_or_default(), files };
    py.detach(move || {
        let (mut fe, syms) = prog.frontend_io(&argv, &io, false)?;
        simpipe_core::checkpoint::set_machine(fe.as_mut(), vlen, line_bytes)?;
        let mut meta = prog.meta();
        meta.name = path.map(file_name).unwrap_or_default();
        save_plan(fe.as_mut(), &syms, &meta, &argv, &plan, std::path::Path::new(out_dir))?;
        Ok(plan.to_json())
    })
    .map_err(err)
}

/// Simulate the points of a SimPoint checkpoint directory under a
/// configuration and combine them; returns the results as JSON.
#[pyfunction]
#[pyo3(signature = (out_dir, config_json, jobs=0))]
fn run_simpoints(py: Python<'_>, out_dir: &str, config_json: &str, jobs: usize) -> PyResult<String> {
    let cfg = parse_cfg(config_json)?;
    let jobs = if jobs == 0 { simpipe_core::par::available_threads() } else { jobs };
    py.detach(move || simpipe_core::simpoint::run_plan(std::path::Path::new(out_dir), &cfg, jobs))
        .map(|r| serde_json::to_string(&r).unwrap())
        .map_err(err)
}

/// Assemble RISC-V source. Returns a dict with `sections` [(addr, bytes, exec)], `symbols`, `entry`.
#[pyfunction]
fn assemble_riscv<'py>(py: Python<'py>, src: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = simpipe_core::isa::riscv::asm::assemble(src).map_err(err)?;
    let d = PyDict::new(py);
    let secs: Vec<(u64, Bound<'py, PyBytes>, bool)> =
        p.sections.iter().map(|(a, b, x)| (*a, PyBytes::new(py, b), *x)).collect();
    d.set_item("sections", secs)?;
    d.set_item("symbols", p.symbols.clone())?;
    d.set_item("entry", p.entry)?;
    Ok(d)
}

/// Disassemble one RISC-V instruction word.
#[pyfunction]
#[pyo3(signature = (word, pc=0))]
fn disasm_riscv(word: u32, pc: u64) -> String {
    let i = simpipe_core::isa::riscv::decode::decode(word);
    simpipe_core::isa::riscv::disasm::disasm(&i, pc)
}

/// The CPU presets as (name, description) pairs.
#[pyfunction]
fn presets() -> Vec<(String, String)> {
    config::PRESETS.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
}

/// DRAM technology presets as `(name, description)` pairs.
#[pyfunction]
fn dram_presets() -> Vec<(String, String)> {
    simpipe_core::mem::DRAM_PRESETS.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
}

/// Load DRAM preset `name` into a DRAM configuration object (JSON); returns
/// the updated object. `core_ghz` is the core clock (CPU `freq_ghz`, GPU
/// `clock_ghz`).
#[pyfunction]
fn apply_dram_preset(dram_json: &str, name: &str, core_ghz: f64) -> PyResult<String> {
    let mut d: simpipe_core::mem::DramConfig =
        serde_json::from_str(dram_json).map_err(|e| PyValueError::new_err(format!("dram: {e}")))?;
    d.apply_preset(name, core_ghz).map_err(PyValueError::new_err)?;
    Ok(serde_json::to_string(&d).unwrap())
}

/// The complete configuration of a CPU preset (JSON).
#[pyfunction]
fn preset_config(name: &str) -> PyResult<String> {
    config::preset(name).map(|c| c.to_json()).ok_or_else(|| PyValueError::new_err(format!("unknown preset `{name}`")))
}

/// Validate/normalize a (partial) configuration; returns the full JSON.
#[pyfunction]
fn normalize_config(json: &str) -> PyResult<String> {
    let c = parse_cfg(json)?;
    c.validate().map_err(err)?;
    Ok(c.to_json())
}

/// A complete CPU configuration (JSON) as TOML, in the form the TOML
/// readers accept (removed cache levels as `false`).
#[pyfunction]
fn config_to_toml(json: &str) -> PyResult<String> {
    Ok(parse_cfg(json)?.to_toml())
}

/// A GPU configuration (JSON) as TOML.
#[pyfunction]
fn gpu_config_to_toml(json: &str) -> PyResult<String> {
    let c: gpu::GpuConfig =
        serde_json::from_str(json).map_err(|e| PyValueError::new_err(format!("GPU configuration: {e}")))?;
    toml::to_string_pretty(&c).map_err(|e| PyValueError::new_err(format!("GPU configuration: {e}")))
}

/// The GPU preset names.
#[pyfunction]
fn gpu_presets() -> Vec<String> {
    gpu::PRESETS.iter().map(|s| s.to_string()).collect()
}

/// The complete configuration of a GPU preset (JSON).
#[pyfunction]
fn gpu_preset_config(name: &str) -> PyResult<String> {
    gpu::preset(name)
        .map(|c| serde_json::to_string_pretty(&c).unwrap())
        .ok_or_else(|| PyValueError::new_err(format!("unknown GPU preset `{name}`")))
}

/// An assembled SIMT kernel.
#[pyclass(module = "simpipe._core", name = "Kernel")]
struct Kernel_ {
    k: gpu::Kernel,
    src: String,
}

#[pymethods]
impl Kernel_ {
    /// Assemble a kernel from SIMT assembly source.
    #[new]
    fn new(src: &str) -> PyResult<Self> {
        Ok(Kernel_ { k: gpu::Gpu::assemble(src).map_err(err)?, src: src.to_string() })
    }
    /// Compile an OpenCL C kernel (via SPIR-V) to SIMT.
    #[staticmethod]
    #[pyo3(signature = (src, name=None))]
    fn from_opencl(py: Python<'_>, src: &str, name: Option<&str>) -> PyResult<Self> {
        let (src, name) = (src.to_string(), name.map(str::to_string));
        let text = py.detach(move || gpu::opencl::to_simt(&src, name.as_deref())).map_err(err)?;
        Ok(Kernel_ { k: gpu::Gpu::assemble(&text).map_err(err)?, src: text })
    }
    /// Translate a SPIR-V module (OpenCL kernel) to SIMT.
    #[staticmethod]
    #[pyo3(signature = (data, name=None))]
    fn from_spirv(data: &[u8], name: Option<&str>) -> PyResult<Self> {
        let text = gpu::spirv::to_simt(data, name).map_err(err)?;
        Ok(Kernel_ { k: gpu::Gpu::assemble(&text).map_err(err)?, src: text })
    }
    /// Load `.simt`, `.cl` or `.spv` from a file.
    #[staticmethod]
    #[pyo3(signature = (path, name=None))]
    fn from_file(py: Python<'_>, path: &str, name: Option<&str>) -> PyResult<Self> {
        let (path, name) = (path.to_string(), name.map(str::to_string));
        let (k, src) = py.detach(move || gpu::Kernel::from_file(&path, name.as_deref())).map_err(err)?;
        Ok(Kernel_ { k, src })
    }
    /// The SIMT assembly source of this kernel (translated, for OpenCL/SPIR-V).
    #[getter]
    fn simt_source(&self) -> String {
        self.src.clone()
    }
    /// The kernel's name.
    #[getter]
    fn name(&self) -> String {
        self.k.name.clone()
    }
    /// Registers per thread.
    #[getter]
    fn regs_used(&self) -> u32 {
        self.k.regs_used
    }
    /// Local memory per WG in bytes.
    #[getter]
    fn shared_bytes(&self) -> u64 {
        self.k.shared_bytes as u64
    }
    /// Number of SIMT instructions.
    #[getter]
    fn num_instructions(&self) -> usize {
        self.k.instrs.len()
    }
    /// Listing with the automatically computed reconvergence points.
    fn disasm(&self) -> String {
        self.k.disasm()
    }
    fn __repr__(&self) -> String {
        format!("Kernel(name={:?}, instructions={}, regs={})", self.k.name, self.k.instrs.len(), self.k.regs_used)
    }
}

/// A simulated SIMT GPU device: global memory and the timing model.
///
/// While a stepped launch ([`Gpu_::begin_launch`]) is in progress the device
/// belongs to it, and the other methods raise until it is finished or
/// abandoned.
#[pyclass(module = "simpipe._core", name = "Gpu")]
struct Gpu_ {
    g: Arc<Mutex<Option<gpu::Gpu>>>,
}

impl Gpu_ {
    /// Run `f` on the device, or raise while a stepped launch holds it.
    fn with<R>(&self, f: impl FnOnce(&mut gpu::Gpu) -> R) -> PyResult<R> {
        match self.g.lock().unwrap().as_mut() {
            Some(g) => Ok(f(g)),
            None => Err(PyRuntimeError::new_err(
                "a stepped launch is in progress on this device: finish() or abandon() it first",
            )),
        }
    }
}

#[pymethods]
impl Gpu_ {
    /// A device with the given complete GPU configuration (JSON).
    #[new]
    fn new(config_json: &str) -> PyResult<Self> {
        let cfg: gpu::GpuConfig =
            serde_json::from_str(config_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Gpu_ { g: Arc::new(Mutex::new(Some(gpu::Gpu::new(cfg).map_err(err)?))) })
    }
    /// Allocate `bytes` of global memory; returns the device address.
    fn alloc(&self, bytes: u64) -> PyResult<u64> {
        self.with(|g| g.try_alloc(bytes))?.map_err(err)
    }
    /// Free every allocation (the memory contents stay until reused).
    fn free_all(&self) -> PyResult<()> {
        self.with(|g| g.free_all())
    }
    /// Write raw bytes at device address `addr`.
    fn write(&self, addr: u64, data: &[u8]) -> PyResult<()> {
        self.with(|g| g.write(addr, data))
    }
    /// Read `n` raw bytes at device address `addr`.
    fn read<'py>(&self, py: Python<'py>, addr: u64, n: usize) -> PyResult<Bound<'py, PyBytes>> {
        let mut buf = vec![0u8; n];
        self.with(|g| g.read(addr, &mut buf))?;
        Ok(PyBytes::new(py, &buf))
    }
    /// Write 32-bit floats at `addr`.
    fn write_f32(&self, addr: u64, v: Vec<f32>) -> PyResult<()> {
        self.with(|g| g.write_f32s(addr, &v))
    }
    /// Write unsigned 32-bit integers at `addr`.
    fn write_u32(&self, addr: u64, v: Vec<u32>) -> PyResult<()> {
        self.with(|g| g.write_u32s(addr, &v))
    }
    /// Write signed 32-bit integers at `addr`.
    fn write_i32(&self, addr: u64, v: Vec<i32>) -> PyResult<()> {
        self.with(|g| g.write_i32s(addr, &v))
    }
    /// Read `n` 32-bit floats at `addr`.
    fn read_f32(&self, addr: u64, n: usize) -> PyResult<Vec<f32>> {
        self.with(|g| g.read_f32s(addr, n))
    }
    /// Read `n` unsigned 32-bit integers at `addr`.
    fn read_u32(&self, addr: u64, n: usize) -> PyResult<Vec<u32>> {
        self.with(|g| g.read_u32s(addr, n))
    }
    /// Read `n` signed 32-bit integers at `addr`.
    fn read_i32(&self, addr: u64, n: usize) -> PyResult<Vec<i32>> {
        self.with(|g| g.read_i32s(addr, n))
    }
    /// Occupancy of a kernel: (WGs per CU, limiter, fraction).
    fn occupancy(&self, kernel: &Kernel_, block: (u32, u32, u32)) -> PyResult<(u32, String, f64)> {
        self.with(|g| g.occupancy(&kernel.k, [block.0, block.1, block.2]))?.map_err(err)
    }
    /// Launch a kernel; returns statistics as JSON.
    fn launch(
        &self,
        py: Python<'_>,
        kernel: &Kernel_,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: Vec<u32>,
    ) -> PyResult<String> {
        let k = kernel.k.clone();
        py.detach(|| {
            self.with(|g| {
                g.launch(&k, [grid.0, grid.1, grid.2], [block.0, block.1, block.2], &params).map(|s| s.to_json())
            })
        })?
        .map_err(err)
    }
    /// Start a launch that advances in steps (see `GpuLaunch`). The device
    /// belongs to the launch until it is finished or abandoned.
    fn begin_launch(
        &self,
        kernel: &Kernel_,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: Vec<u32>,
    ) -> PyResult<GpuLaunch_> {
        let dev = self
            .g
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("a stepped launch is already in progress on this device"))?;
        match stepped::Launch::begin(
            dev,
            kernel.k.clone(),
            [grid.0, grid.1, grid.2],
            [block.0, block.1, block.2],
            params,
        ) {
            Ok(l) => Ok(GpuLaunch_ { launch: Mutex::new(Some(l)), home: self.g.clone() }),
            Err(failed) => {
                let (dev, e) = *failed;
                *self.g.lock().unwrap() = Some(dev);
                Err(err(e))
            }
        }
    }
    /// Statistics of the last finished launch (JSON), if any.
    fn last_stats(&self) -> PyResult<Option<String>> {
        self.with(|g| g.last_stats.as_ref().map(|s| s.to_json()))
    }
    /// Whether a stepped launch holds the device.
    #[getter]
    fn busy(&self) -> bool {
        self.g.lock().unwrap().is_none()
    }
    /// The device configuration (JSON).
    fn config_json(&self) -> PyResult<String> {
        self.with(|g| serde_json::to_string_pretty(&g.cfg).unwrap())
    }
    /// Cycles of a copy of `bytes` on the idle host link.
    fn copy_cycles(&self, bytes: u64) -> PyResult<u64> {
        self.with(|g| g.copy_cycles(bytes))
    }
    /// Run a plan given as a JSON list of commands (`op`: upload, download,
    /// launch, record, wait; uploads name an entry of `blobs`, launches one
    /// of `kernels`). Returns (result JSON, downloaded data in plan order).
    fn run_plan<'py>(
        &self,
        py: Python<'py>,
        commands: &str,
        blobs: Vec<Vec<u8>>,
        kernels: Vec<PyRef<'py, Kernel_>>,
    ) -> PyResult<(String, Vec<Bound<'py, PyBytes>>)> {
        let cmds: Vec<serde_json::Value> =
            serde_json::from_str(commands).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let ks: Vec<gpu::Kernel> = kernels.iter().map(|k| k.k.clone()).collect();
        let bad = |m: &str| PyValueError::new_err(format!("plan command: {m}"));
        let mut plan = gpu::stream::Plan::new();
        for c in &cmds {
            let u =
                |k: &str| c.get(k).and_then(|v| v.as_u64()).ok_or_else(|| bad(&format!("`{k}` must be an integer")));
            let st = u("stream")? as u32;
            let s = |k: &str| c.get(k).and_then(|v| v.as_str()).ok_or_else(|| bad(&format!("`{k}` must be a string")));
            let d3 = |k: &str| -> PyResult<[u32; 3]> {
                let v: Vec<u32> = serde_json::from_value(c.get(k).cloned().unwrap_or_default())
                    .map_err(|_| bad(&format!("`{k}` must be three integers")))?;
                v.try_into().map_err(|_| bad(&format!("`{k}` must be three integers")))
            };
            match s("op")? {
                "upload" => {
                    let b = blobs.get(u("blob")? as usize).ok_or_else(|| bad("no such blob"))?;
                    plan.upload(st, u("addr")?, b);
                }
                "download" => {
                    plan.download(st, u("addr")?, u("len")?);
                }
                "launch" => {
                    let k = ks.get(u("kernel")? as usize).ok_or_else(|| bad("no such kernel"))?;
                    let params: Vec<u32> = serde_json::from_value(c.get("params").cloned().unwrap_or_default())
                        .map_err(|_| bad("`params` must be a list of 32-bit integers"))?;
                    plan.launch(st, k, d3("grid")?, d3("block")?, &params);
                }
                "record" => {
                    plan.record(st, s("event")?);
                }
                "wait" => {
                    plan.wait(st, s("event")?);
                }
                o => return Err(bad(&format!("unknown op `{o}`"))),
            }
        }
        let r = py.detach(|| self.with(|g| g.run_plan(&plan)))?.map_err(err)?;
        let data = r.downloads.iter().map(|d| PyBytes::new(py, d)).collect();
        Ok((r.to_json(), data))
    }
    /// Run a TOML launch plan file. Returns (result JSON, downloaded data in
    /// plan order, buffers as JSON: name, type, count, addr).
    fn run_plan_file<'py>(&self, py: Python<'py>, path: &str) -> PyResult<(String, Vec<Bound<'py, PyBytes>>, String)> {
        let pf = gpu::plan::PlanFile::load(path).map_err(err)?;
        let (r, bufs) = py.detach(|| self.with(|g| pf.run(g)))?.map_err(err)?;
        let data = r.downloads.iter().map(|d| PyBytes::new(py, d)).collect();
        let b: Vec<serde_json::Value> = bufs
            .iter()
            .map(|b| serde_json::json!({"name": b.name, "type": b.elem.name(), "count": b.count, "addr": b.addr}))
            .collect();
        Ok((r.to_json(), data, serde_json::Value::Array(b).to_string()))
    }
}

/// A GPU launch in progress, advanced with `step(cycles)`. Running it to
/// the end in steps of any size gives exactly the results of `Gpu.launch`.
#[pyclass(module = "simpipe._core", name = "GpuLaunch")]
struct GpuLaunch_ {
    launch: Mutex<Option<stepped::Launch>>,
    /// The device's slot, where the device goes back when the launch ends.
    home: Arc<Mutex<Option<gpu::Gpu>>>,
}

impl GpuLaunch_ {
    fn with<R>(&self, f: impl FnOnce(&mut stepped::Launch) -> R) -> PyResult<R> {
        match self.launch.lock().unwrap().as_mut() {
            Some(l) => Ok(f(l)),
            None => Err(PyRuntimeError::new_err("this launch is over (finished or abandoned)")),
        }
    }
}

#[pymethods]
impl GpuLaunch_ {
    /// Advance at most `cycles` cycles; returns True while unfinished.
    fn step(&self, py: Python<'_>, cycles: u64) -> PyResult<bool> {
        py.detach(|| self.with(|l| l.run().step(cycles)))?.map_err(err)
    }
    /// Cycles simulated so far.
    #[getter]
    fn cycle(&self) -> PyResult<u64> {
        self.with(|l| l.run().cycle())
    }
    /// The launch ended (successfully or with an error), or is over.
    #[getter]
    fn done(&self) -> bool {
        self.launch.lock().unwrap().as_mut().is_none_or(|l| l.run().is_done())
    }
    /// Statistics of the cycles simulated so far (JSON).
    fn stats(&self) -> PyResult<String> {
        self.with(|l| l.run().stats().to_json())
    }
    /// `n` 32-bit words of global memory at `addr`, as written so far.
    fn read_u32(&self, addr: u64, n: usize) -> PyResult<Vec<u32>> {
        self.with(|l| l.run().read_u32s(addr, n))
    }
    /// Run to the end; returns the final statistics (JSON), exactly those of
    /// `Gpu.launch`, and gives the device back.
    fn finish(&self, py: Python<'_>) -> PyResult<String> {
        let l = self
            .launch
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("this launch is over (finished or abandoned)"))?;
        let (dev, res) = py.detach(move || l.finish());
        *self.home.lock().unwrap() = Some(dev);
        res.map(|s| s.to_json()).map_err(err)
    }
    /// Stop the launch where it is and give the device back (global memory
    /// keeps what the launch wrote so far). Does nothing if it is over.
    fn abandon(&self) {
        if let Some(l) = self.launch.lock().unwrap().take() {
            *self.home.lock().unwrap() = Some(l.abandon());
        }
    }
}

impl Drop for GpuLaunch_ {
    fn drop(&mut self) {
        self.abandon();
    }
}

/// Whether a SPIR-V capable clang for OpenCL C was found.
#[pyfunction]
fn opencl_available() -> bool {
    gpu::opencl::compiler_available()
}

/// The simpipe version.
#[pyfunction]
fn version() -> &'static str {
    simpipe_core::VERSION
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Simulation_>()?;
    m.add_class::<Kernel_>()?;
    m.add_class::<Gpu_>()?;
    m.add_class::<GpuLaunch_>()?;
    m.add_function(wrap_pyfunction!(run_functional_, m)?)?;
    m.add_function(wrap_pyfunction!(checkpoint, m)?)?;
    m.add_function(wrap_pyfunction!(bbv, m)?)?;
    m.add_function(wrap_pyfunction!(checkpoint_simpoints, m)?)?;
    m.add_function(wrap_pyfunction!(run_simpoints, m)?)?;
    m.add_function(wrap_pyfunction!(assemble_riscv, m)?)?;
    m.add_function(wrap_pyfunction!(disasm_riscv, m)?)?;
    m.add_function(wrap_pyfunction!(presets, m)?)?;
    m.add_function(wrap_pyfunction!(preset_config, m)?)?;
    m.add_function(wrap_pyfunction!(dram_presets, m)?)?;
    m.add_function(wrap_pyfunction!(apply_dram_preset, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_config, m)?)?;
    m.add_function(wrap_pyfunction!(config_to_toml, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_config_to_toml, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_presets, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_preset_config, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(opencl_available, m)?)?;
    Ok(())
}
