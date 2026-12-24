//! Python bindings for simpipe (`simpipe._core`).
//!
//! The binding layer is intentionally thin: configuration and statistics
//! cross the boundary as JSON so the Python package (`src_py/simpipe`) can
//! offer an idiomatic API on top. Long-running calls release the GIL, so
//! sweeps parallelize across threads.

use std::collections::BTreeMap;
use std::sync::Mutex;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use simpipe_core::config::{self, SimConfig};
use simpipe_core::gpu;
use simpipe_core::isa::run_functional;
use simpipe_core::meta::file_name;
use simpipe_core::sim::{Program, RunIo, Simulation};
use simpipe_core::SimError;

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
    #[new]
    #[pyo3(signature = (config_json, path=None, asm=None, elf=None, x86_code=None, csv=None, args=None, trace_path=None, trace_max=0, stdin=None, env=None, files=None))]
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
    ) -> PyResult<Self> {
        let cfg = parse_cfg(config_json)?;
        let sim = if let Some(tp) = trace_path {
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

    fn output(&self) -> String {
        self.inner.lock().unwrap().output()
    }

    #[pyo3(signature = (core=0, thread=0))]
    fn regs(&self, core: usize, thread: usize) -> Vec<(String, u64)> {
        self.inner.lock().unwrap().regs(core, thread).into_iter().map(|r| (r.name, r.value)).collect()
    }

    #[pyo3(signature = (core=0, thread=0))]
    fn pc(&self, core: usize, thread: usize) -> u64 {
        self.inner.lock().unwrap().pc(core, thread)
    }

    #[pyo3(signature = (pc, n=16))]
    fn disasm(&self, pc: u64, n: usize) -> Vec<(u64, String)> {
        self.inner.lock().unwrap().disasm(pc, n)
    }

    /// Recorded pipeline window as JSON (list of records).
    #[pyo3(signature = (core=0))]
    fn pipeview(&self, core: usize) -> String {
        serde_json::to_string(&self.inner.lock().unwrap().pipeview(core)).unwrap()
    }

    #[pyo3(signature = (core=0))]
    fn kanata(&self, core: usize) -> String {
        self.inner.lock().unwrap().kanata(core)
    }

    fn symbols<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (a, n) in self.inner.lock().unwrap().symbols.iter() {
            d.set_item(n, a)?;
        }
        Ok(d)
    }

    #[getter]
    fn cycle(&self) -> u64 {
        self.inner.lock().unwrap().now
    }

    #[getter]
    fn done(&self) -> bool {
        self.inner.lock().unwrap().is_done()
    }

    #[getter]
    fn committed(&self) -> u64 {
        self.inner.lock().unwrap().committed_insts()
    }

    fn config_json(&self) -> String {
        self.inner.lock().unwrap().cfg.to_json()
    }
}

/// Run a program functionally (no timing). Returns (instructions, exit_code, output).
#[pyfunction(name = "run_functional")]
#[pyo3(signature = (path=None, asm=None, elf=None, x86_code=None, max_insts=u64::MAX, args=None, stdin=None, env=None, files=None))]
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
) -> PyResult<(u64, Option<i64>, String)> {
    let prog = make_program(path, asm, elf, x86_code, None)?;
    let argv = guest_argv(args, path);
    py.detach(move || {
        let files = files.unwrap_or_default().into_iter().collect();
        let io = RunIo { env: env.unwrap_or_default(), stdin: stdin.unwrap_or_default(), files };
        let (mut fe, _) = prog.frontend_io(&argv, &io, false)?;
        let n = run_functional(fe.as_mut(), max_insts)?;
        Ok((n, fe.exit_code(), String::from_utf8_lossy(fe.output()).into_owned()))
    })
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

#[pyfunction]
fn presets() -> Vec<(String, String)> {
    config::PRESETS.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
}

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

#[pyfunction]
fn gpu_presets() -> Vec<String> {
    gpu::PRESETS.iter().map(|s| s.to_string()).collect()
}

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
    #[getter]
    fn name(&self) -> String {
        self.k.name.clone()
    }
    #[getter]
    fn regs_used(&self) -> u32 {
        self.k.regs_used
    }
    #[getter]
    fn shared_bytes(&self) -> u64 {
        self.k.shared_bytes as u64
    }
    #[getter]
    fn num_instructions(&self) -> usize {
        self.k.instrs.len()
    }
    fn disasm(&self) -> String {
        self.k.disasm()
    }
    fn __repr__(&self) -> String {
        format!("Kernel(name={:?}, instructions={}, regs={})", self.k.name, self.k.instrs.len(), self.k.regs_used)
    }
}

/// A simulated SIMT GPU device.
#[pyclass(module = "simpipe._core", name = "Gpu")]
struct Gpu_ {
    g: Mutex<gpu::Gpu>,
}

#[pymethods]
impl Gpu_ {
    #[new]
    fn new(config_json: &str) -> PyResult<Self> {
        let cfg: gpu::GpuConfig =
            serde_json::from_str(config_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Gpu_ { g: Mutex::new(gpu::Gpu::new(cfg).map_err(err)?) })
    }
    fn alloc(&self, bytes: u64) -> PyResult<u64> {
        self.g.lock().unwrap().try_alloc(bytes).map_err(err)
    }
    fn free_all(&self) {
        self.g.lock().unwrap().free_all()
    }
    fn write(&self, addr: u64, data: &[u8]) {
        self.g.lock().unwrap().write(addr, data)
    }
    fn read<'py>(&self, py: Python<'py>, addr: u64, n: usize) -> Bound<'py, PyBytes> {
        let mut buf = vec![0u8; n];
        self.g.lock().unwrap().read(addr, &mut buf);
        PyBytes::new(py, &buf)
    }
    fn write_f32(&self, addr: u64, v: Vec<f32>) {
        self.g.lock().unwrap().write_f32s(addr, &v)
    }
    fn write_u32(&self, addr: u64, v: Vec<u32>) {
        self.g.lock().unwrap().write_u32s(addr, &v)
    }
    fn write_i32(&self, addr: u64, v: Vec<i32>) {
        self.g.lock().unwrap().write_i32s(addr, &v)
    }
    fn read_f32(&self, addr: u64, n: usize) -> Vec<f32> {
        self.g.lock().unwrap().read_f32s(addr, n)
    }
    fn read_u32(&self, addr: u64, n: usize) -> Vec<u32> {
        self.g.lock().unwrap().read_u32s(addr, n)
    }
    fn read_i32(&self, addr: u64, n: usize) -> Vec<i32> {
        self.g.lock().unwrap().read_i32s(addr, n)
    }
    /// Occupancy of a kernel: (WGs per CU, limiter, fraction).
    fn occupancy(&self, kernel: &Kernel_, block: (u32, u32, u32)) -> PyResult<(u32, String, f64)> {
        self.g.lock().unwrap().occupancy(&kernel.k, [block.0, block.1, block.2]).map_err(err)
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
            self.g
                .lock()
                .unwrap()
                .launch(&k, [grid.0, grid.1, grid.2], [block.0, block.1, block.2], &params)
                .map(|s| s.to_json())
        })
        .map_err(err)
    }
    fn config_json(&self) -> String {
        serde_json::to_string_pretty(&self.g.lock().unwrap().cfg).unwrap()
    }
}

/// Whether a SPIR-V capable clang for OpenCL C was found.
#[pyfunction]
fn opencl_available() -> bool {
    gpu::opencl::compiler_available()
}

#[pyfunction]
fn version() -> &'static str {
    simpipe_core::VERSION
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Simulation_>()?;
    m.add_class::<Kernel_>()?;
    m.add_class::<Gpu_>()?;
    m.add_function(wrap_pyfunction!(run_functional_, m)?)?;
    m.add_function(wrap_pyfunction!(assemble_riscv, m)?)?;
    m.add_function(wrap_pyfunction!(disasm_riscv, m)?)?;
    m.add_function(wrap_pyfunction!(presets, m)?)?;
    m.add_function(wrap_pyfunction!(preset_config, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_config, m)?)?;
    m.add_function(wrap_pyfunction!(config_to_toml, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_config_to_toml, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_presets, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_preset_config, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(opencl_available, m)?)?;
    Ok(())
}
