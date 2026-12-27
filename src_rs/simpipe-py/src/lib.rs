//! Python bindings for simpipe (`simpipe._core`).
//!
//! The binding layer is intentionally thin: configuration and statistics
//! cross the boundary as JSON so the Python package (`src_py/simpipe`) can
//! offer an idiomatic API on top. Long-running calls release the GIL, so
//! sweeps parallelize across threads.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use pyo3::exceptions::{PyKeyboardInterrupt, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use simpipe_core::config::{self, SimConfig};
use simpipe_core::gpu;
use simpipe_core::isa::run_functional;
use simpipe_core::meta::file_name;
use simpipe_core::pace::Pacer;
use simpipe_core::sim::{Program, RunIo, Simulation};
use simpipe_core::SimError;

mod arch;
mod figure;
mod hw;
mod legacy;
mod stepped;

fn err(e: SimError) -> PyErr {
    match e {
        SimError::Config(_) | SimError::Asm(_) | SimError::Load(_) => PyValueError::new_err(e.to_string()),
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

/// Most bytes one call reads into a new buffer (guest or device memory,
/// plan downloads): larger reads raise `ValueError` instead of exhausting
/// the host's memory. Read in pieces for more.
const MAX_TRANSFER: u64 = 1 << 30;
/// Device addresses are 32-bit: every access lies below 4 GiB.
const DEVICE_SPACE: u64 = 1 << 32;
/// Most instructions one `disasm` call lists.
const MAX_DISASM: usize = 1 << 20;
/// Most in-flight instructions per core and recent PCs per hardware thread
/// one `cores` call returns.
const MAX_CORES_WINDOW: usize = 1 << 16;

/// The address spaces a range must fit in.
#[derive(Clone, Copy)]
enum Space {
    /// A CPU program's 64-bit address space.
    Guest,
    /// A device's 32-bit address space.
    Device,
}

/// `bytes` at `addr` as a buffer size: an error when the range runs past
/// the end of `space` or, for a read into a new buffer (`read`), when it is
/// larger than [`MAX_TRANSFER`].
fn range(what: &str, addr: u64, bytes: u64, space: Space, read: bool) -> PyResult<usize> {
    if read && bytes > MAX_TRANSFER {
        return Err(PyValueError::new_err(format!(
            "{what}: {bytes} bytes is more than one call reads (at most {MAX_TRANSFER}); read in pieces"
        )));
    }
    // The range may end at the very end of the space, but not wrap past it.
    let (fits, name) = match space {
        Space::Guest => (bytes == 0 || addr.checked_add(bytes - 1).is_some(), "the 64-bit address space"),
        Space::Device => {
            (addr.checked_add(bytes).is_some_and(|e| e <= DEVICE_SPACE), "the 32-bit device address space")
        }
    };
    if !fits {
        return Err(PyValueError::new_err(format!("{what}: {bytes} bytes at 0x{addr:x} run past the end of {name}")));
    }
    usize::try_from(bytes).map_err(|_| PyValueError::new_err(format!("{what}: {bytes} bytes is too large")))
}

/// [`range`] for `n` elements of `size` bytes.
fn elems(what: &str, addr: u64, n: usize, size: u64, space: Space, read: bool) -> PyResult<usize> {
    let bytes = (n as u64)
        .checked_mul(size)
        .ok_or_else(|| PyValueError::new_err(format!("{what}: {n} elements is too many")))?;
    range(what, addr, bytes, space, read)
}

/// A `stop` callback for paced runs (`run_plan_paced`): checks for
/// signals (Ctrl-C), taking the GIL briefly, and keeps the error it raised
/// in `pending`.
fn signal_check(pending: &mut Option<PyErr>) -> impl FnMut() -> bool + '_ {
    move || match Python::attach(|py| py.check_signals()) {
        Ok(()) => false,
        Err(e) => {
            *pending = Some(e);
            true
        }
    }
}

/// The error of a paced run that `signal_check` stopped.
fn stopped(pending: Option<PyErr>) -> PyErr {
    pending.unwrap_or_else(|| PyKeyboardInterrupt::new_err("the run was interrupted"))
}

/// A lock whose holder panicked leaves the object unusable.
fn poisoned() -> PyErr {
    PyRuntimeError::new_err("this object is unusable after an internal error in an earlier call")
}

/// Lock `m`. Call it with the GIL released (inside `Python::detach`), so a
/// thread waiting for the lock never blocks the interpreter. A Python
/// component that calls back into the simulator from inside its own call
/// gets an error instead of a deadlock (the thread already holds the lock);
/// another thread waits as usual.
fn lock<T>(m: &Mutex<T>) -> PyResult<MutexGuard<'_, T>> {
    if let Some(name) = hw::in_call() {
        return Err(hw::reentry_error(name));
    }
    m.lock().map_err(|_| poisoned())
}

/// The core's view of a `simpipe.hw` provider (None: no Python units).
/// `sg_size` is the SG size of the GPU its units run on.
fn units(hw: Option<Bound<'_, PyAny>>, sg_size: u32) -> simpipe_core::ext::Units {
    simpipe_core::ext::Units(
        hw.map(|o| Arc::new(hw::PyUnitProvider::new(o.unbind(), sg_size)) as Arc<dyn simpipe_core::ext::UnitProvider>),
    )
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
        // An existing file is taken as given, without looking for the
        // examples.
        let bundled = if std::path::Path::new(p).exists() { None } else { simpipe_core::examples::resolve(p) };
        match bundled {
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
    /// Set by `interrupt()` (from any thread, without the lock); `run()`
    /// checks it between steps.
    interrupt: AtomicBool,
    /// Calls waiting for the lock: a long run or step lets them through
    /// between its steps (the lock alone would let it take itself back).
    waiters: AtomicUsize,
}

#[pymethods]
impl Simulation_ {
    /// Build a simulation from a complete or partial configuration (JSON)
    /// and exactly one program source (or a legacy trace path).
    #[new]
    #[pyo3(signature = (config_json, path=None, asm=None, elf=None, x86_code=None, csv=None, args=None, trace_path=None, trace_max=0, stdin=None, env=None, files=None, checkpoint=None, hw=None))]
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
        hw: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let cfg = parse_cfg(config_json)?;
        // The SG size of a heterogeneous GPU (for `"sg"` port dimensions).
        let sg = cfg.gpu.gpu_config().ok().flatten().map_or(32, |g| g.warp_size);
        let units = units(hw, sg);
        let sim = if let Some(data) = checkpoint {
            if path.is_some() || asm.is_some() || elf.is_some() || x86_code.is_some() || csv.is_some() {
                return Err(PyValueError::new_err("give either a program or checkpoint=, not both"));
            }
            let prog = Program::Checkpoint(simpipe_core::checkpoint::Checkpoint::from_bytes(data).map_err(err)?);
            let io = RunIo { env: env.unwrap_or_default(), stdin: stdin.unwrap_or_default(), files: Vec::new(), units };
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
            let io = RunIo { env: env.unwrap_or_default(), stdin: stdin.unwrap_or_default(), files, units };
            let mut sim =
                py.detach(move || Simulation::new_io(cfg, std::slice::from_ref(&prog), &argv, &io)).map_err(err)?;
            if let (Some(p), Some(m)) = (path, sim.meta.programs.first_mut()) {
                m.name = file_name(p);
            }
            sim
        };
        Ok(Simulation_ { inner: Mutex::new(sim), interrupt: AtomicBool::new(false), waiters: AtomicUsize::new(0) })
    }

    /// Advance at most `cycles` cycles; returns True while not finished.
    /// A long step runs in pieces of about 50 ms of host time, each under
    /// the lock with the GIL released; Ctrl-C between them raises
    /// `KeyboardInterrupt`, leaving the simulation where it stopped (the
    /// results do not depend on the pieces).
    fn step(&self, py: Python<'_>, cycles: u64) -> PyResult<bool> {
        let mut left = cycles;
        let mut pace = Pacer::cpu();
        loop {
            let n = left.min(pace.cycles());
            let t0 = Instant::now();
            let more = self.with_step(py, |s| s.step(n))?.map_err(err)?;
            pace.took(t0.elapsed());
            left -= n;
            if !more || left == 0 {
                return Ok(more);
            }
            py.check_signals()?;
        }
    }

    /// Run to completion; returns statistics as JSON. The run goes in steps
    /// of about 50 ms of host time, each under the lock with the GIL
    /// released (so other threads can look at the simulation in between).
    /// Ctrl-C (SIGINT) or `interrupt()` between steps raises
    /// `KeyboardInterrupt`, leaving the simulation where it stopped; the
    /// results do not depend on the steps.
    fn run(&self, py: Python<'_>) -> PyResult<String> {
        let mut pace = Pacer::cpu();
        loop {
            let n = pace.cycles();
            let t0 = Instant::now();
            let more = self.with_step(py, |s| s.run_step_for(n))?.map_err(err)?;
            pace.took(t0.elapsed());
            if !more {
                break;
            }
            if self.interrupt.swap(false, Ordering::Relaxed) {
                return Err(PyKeyboardInterrupt::new_err("the run was interrupted"));
            }
            py.check_signals()?;
        }
        self.with(py, |s| s.stats().to_json())
    }

    /// Make the `run()` in progress (or the next one) stop with
    /// `KeyboardInterrupt`, as Ctrl-C does; callable from any thread (Ctrl-C
    /// itself reaches only the main thread's runs). The simulation stays
    /// where it stopped.
    fn interrupt(&self) {
        self.interrupt.store(true, Ordering::Relaxed);
    }

    /// SMARTS-style sampled run (uses `sim.sampling`); returns JSON.
    fn run_sampled(&self, py: Python<'_>) -> PyResult<String> {
        self.with(py, |s| s.run_sampled().map(|s| s.to_json()).map_err(err))?
    }

    /// Statistics snapshot as JSON.
    fn stats(&self, py: Python<'_>) -> PyResult<String> {
        self.with(py, |s| s.stats().to_json())
    }

    /// Human-readable report.
    fn report(&self, py: Python<'_>) -> PyResult<String> {
        self.with(py, |s| s.stats().report())
    }

    /// Program output (standard output and error) of thread 0 of core 0.
    /// Long output keeps its first and last 8 MiB with a note in between.
    fn output(&self, py: Python<'_>) -> PyResult<String> {
        self.with(py, |s| s.output())
    }

    /// Architectural registers of a hardware thread as (name, value) pairs.
    #[pyo3(signature = (core=0, thread=0))]
    fn regs(&self, py: Python<'_>, core: usize, thread: usize) -> PyResult<Vec<(String, u64)>> {
        self.with(py, |s| {
            s.check_thread(core, thread).map_err(err)?;
            Ok(s.regs(core, thread).into_iter().map(|r| (r.name, r.value)).collect())
        })?
    }

    /// Current PC of a hardware thread.
    #[pyo3(signature = (core=0, thread=0))]
    fn pc(&self, py: Python<'_>, core: usize, thread: usize) -> PyResult<u64> {
        self.with(py, |s| {
            s.check_thread(core, thread).map_err(err)?;
            Ok(s.pc(core, thread))
        })?
    }

    /// Every hardware context and software thread right now as JSON (see
    /// `Simulation::thread_snapshot`).
    fn thread_snapshot(&self, py: Python<'_>) -> PyResult<String> {
        self.with(py, |s| serde_json::to_string(&s.thread_snapshot()).unwrap_or_default())
    }

    /// Disassemble `n` instructions from `pc` as (address, text) pairs.
    #[pyo3(signature = (pc, n=16))]
    fn disasm(&self, py: Python<'_>, pc: u64, n: usize) -> PyResult<Vec<(u64, String)>> {
        if n > MAX_DISASM {
            return Err(PyValueError::new_err(format!(
                "disasm: {n} instructions is more than one call lists (at most {MAX_DISASM})"
            )));
        }
        self.with(py, |s| s.disasm(pc, n))
    }

    /// Recorded pipeline window as JSON (list of records).
    #[pyo3(signature = (core=0))]
    fn pipeview(&self, py: Python<'_>, core: usize) -> PyResult<String> {
        self.with(py, |s| {
            s.check_core(core).map_err(err)?;
            Ok(serde_json::to_string(&s.pipeview(core)).unwrap())
        })?
    }

    /// Kanata (Konata viewer) log of the recorded pipeline window.
    #[pyo3(signature = (core=0))]
    fn kanata(&self, py: Python<'_>, core: usize) -> PyResult<String> {
        self.with(py, |s| {
            s.check_core(core).map_err(err)?;
            Ok(s.kanata(core))
        })?
    }

    /// Every core and thread right now as JSON (`simpipe_core::cores`):
    /// `window` oldest in-flight instructions per core, `trail` recent PCs
    /// per hardware thread, stack and thread pointers with `registers`, and
    /// per-core energy with `energy` (which computes the statistics).
    #[pyo3(signature = (window=8, trail=16, registers=true, energy=false))]
    fn cores(&self, py: Python<'_>, window: usize, trail: usize, registers: bool, energy: bool) -> PyResult<String> {
        if window > MAX_CORES_WINDOW || trail > MAX_CORES_WINDOW {
            return Err(PyValueError::new_err(format!(
                "cores: window and trail are at most {MAX_CORES_WINDOW} (got {window} and {trail})"
            )));
        }
        self.with(py, |sim| {
            let q = simpipe_core::cores::CoresQuery { window, trail, registers };
            let mut s = sim.cores_snapshot_with(&q);
            if energy {
                let st = sim.stats();
                s.attach_energy(&st.energy);
            }
            serde_json::to_string(&s).unwrap()
        })
    }

    /// Program symbols as {name: address}.
    fn symbols<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let syms: Vec<(u64, String)> = self.with(py, |s| s.symbols.iter().map(|(a, n)| (*a, n.clone())).collect())?;
        let d = PyDict::new(py);
        for (a, n) in syms {
            d.set_item(n, a)?;
        }
        Ok(d)
    }

    /// Cycles simulated so far.
    #[getter]
    fn cycle(&self, py: Python<'_>) -> PyResult<u64> {
        self.with(py, |s| s.now)
    }

    /// The simulation finished (or stopped).
    #[getter]
    fn done(&self, py: Python<'_>) -> PyResult<bool> {
        self.with(py, |s| s.is_done())
    }

    /// Instructions committed so far, over all hardware threads.
    #[getter]
    fn committed(&self, py: Python<'_>) -> PyResult<u64> {
        self.with(py, |s| s.committed_insts())
    }

    /// The complete configuration (JSON).
    fn config_json(&self, py: Python<'_>) -> PyResult<String> {
        self.with(py, |s| s.cfg.to_json())
    }

    /// Read `n` bytes of a hardware thread's guest memory at `addr`; costs
    /// no simulated time. Memory never written reads as zero. At most 1 GiB
    /// per call.
    #[pyo3(signature = (addr, n, core=0, thread=0))]
    fn read_mem<'py>(
        &self,
        py: Python<'py>,
        addr: u64,
        n: usize,
        core: usize,
        thread: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let len = range("read_mem", addr, n as u64, Space::Guest, true)?;
        let buf = self.with(py, |s| {
            s.check_thread(core, thread).map_err(err)?;
            let mut buf = vec![0u8; len];
            s.read_mem(core, thread, addr, &mut buf).map_err(err)?;
            Ok::<_, PyErr>(buf)
        })??;
        Ok(PyBytes::new(py, &buf))
    }

    /// Write bytes into a hardware thread's guest memory at `addr`; costs
    /// no simulated time.
    #[pyo3(signature = (addr, data, core=0, thread=0))]
    fn write_mem(&self, py: Python<'_>, addr: u64, data: &[u8], core: usize, thread: usize) -> PyResult<()> {
        range("write_mem", addr, data.len() as u64, Space::Guest, false)?;
        self.with(py, |s| s.write_mem(core, thread, addr, data).map_err(err))?
    }

    /// Number of simulated cores.
    #[getter]
    fn num_cores(&self, py: Python<'_>) -> PyResult<usize> {
        self.with(py, |s| s.num_cores())
    }
    /// Files the program of a hardware thread created or changed in its
    /// guest file system: {guest path: contents}.
    #[pyo3(signature = (core=0, thread=0))]
    fn written_files<'py>(&self, py: Python<'py>, core: usize, thread: usize) -> PyResult<Bound<'py, PyDict>> {
        let files = self.with(py, |s| {
            s.check_thread(core, thread).map_err(err)?;
            Ok::<_, PyErr>(s.written_files_of(core, thread))
        })??;
        files_dict(py, &files)
    }

    /// Write those files under the host directory `out_dir`, each at its
    /// guest path; returns how many were written.
    #[pyo3(signature = (out_dir, core=0, thread=0))]
    fn write_files(&self, py: Python<'_>, out_dir: &str, core: usize, thread: usize) -> PyResult<usize> {
        let out_dir = out_dir.to_string();
        let w = self.with(py, |s| {
            s.check_thread(core, thread).map_err(err)?;
            let files = s.written_files_of(core, thread);
            simpipe_core::guestfs::write_tree_report(std::path::Path::new(&out_dir), &files).map_err(err)
        })??;
        warn_renamed(py, &w)
    }
}

/// A `UserWarning` for each guest file written under another name than its
/// guest path (one the host does not allow, such as `CON` or `a:b` on
/// Windows); returns how many files were written.
fn warn_renamed(py: Python<'_>, w: &simpipe_core::guestfs::WrittenTree) -> PyResult<usize> {
    for (guest, host) in &w.renamed {
        let msg = format!("guest file {guest} written as {} (its name is not usable on this host)", host.display());
        let msg = std::ffi::CString::new(msg.replace('\0', "")).unwrap_or_default();
        PyErr::warn(py, &py.get_type::<pyo3::exceptions::PyUserWarning>(), &msg, 2)?;
    }
    Ok(w.count)
}

impl Simulation_ {
    /// Run `f` on the simulation. The GIL is released while waiting for the
    /// lock and while `f` runs, so other Python threads keep running.
    fn with<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut Simulation) -> R + Send) -> PyResult<R> {
        py.detach(|| {
            self.waiters.fetch_add(1, Ordering::SeqCst);
            let guard = lock(&self.inner);
            self.waiters.fetch_sub(1, Ordering::SeqCst);
            guard.map(|mut s| f(&mut s))
        })
    }

    /// [`Simulation_::with`] for one step of a long run or step: calls
    /// waiting for the lock go first (for at most a few milliseconds), so a
    /// thread that reads the simulation while it runs waits for one step at
    /// most.
    fn with_step<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut Simulation) -> R + Send) -> PyResult<R> {
        py.detach(|| {
            let t0 = Instant::now();
            while self.waiters.load(Ordering::SeqCst) > 0 && t0.elapsed() < std::time::Duration::from_millis(20) {
                std::thread::yield_now();
            }
            lock(&self.inner).map(|mut s| f(&mut s))
        })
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

/// Instructions a functional run executes between two checks for Ctrl-C.
const FUNCTIONAL_CHUNK: u64 = 50_000_000;

/// A Python error (an interrupt) or a simulator error, inside `detach`.
struct Interrupted(PyErr);

impl From<SimError> for Interrupted {
    fn from(e: SimError) -> Self {
        Interrupted(err(e))
    }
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
    let (n, code, out, written) = py
        .detach(move || {
            let files = files.unwrap_or_default().into_iter().collect();
            let io = RunIo {
                env: env.unwrap_or_default(),
                stdin: stdin.unwrap_or_default(),
                files,
                units: Default::default(),
            };
            let (mut fe, _) = prog.frontend_io(&argv, &io, false)?;
            // In chunks, with a check for Ctrl-C between them (the GIL is
            // taken briefly); the result does not depend on the chunking.
            let mut n = 0u64;
            while n < max_insts {
                let want = (max_insts - n).min(FUNCTIONAL_CHUNK);
                let done = run_functional(fe.as_mut(), want)?;
                n += done;
                if done < want || fe.exit_code().is_some() {
                    break;
                }
                Python::attach(|py| py.check_signals()).map_err(Interrupted)?;
            }
            let written = match out_dir {
                Some(dir) => {
                    Some(simpipe_core::guestfs::write_tree_report(std::path::Path::new(&dir), &fe.written_files())?)
                }
                None => None,
            };
            Ok::<_, Interrupted>((n, fe.exit_code(), String::from_utf8_lossy(fe.output()).into_owned(), written))
        })
        .map_err(|e| e.0)?;
    if let Some(w) = &written {
        warn_renamed(py, w)?;
    }
    Ok((n, code, out))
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
    let io = RunIo { env: env.unwrap_or_default(), stdin: stdin.unwrap_or_default(), files, units: Default::default() };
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
        let io =
            RunIo { env: env.unwrap_or_default(), stdin: stdin.unwrap_or_default(), files, units: Default::default() };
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
    let io = RunIo { env: env.unwrap_or_default(), stdin: stdin.unwrap_or_default(), files, units: Default::default() };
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

/// The default configuration (JSON) of prefetcher `kind`, or None for a
/// kind that is not registered.
#[pyfunction]
fn prefetcher_default(kind: &str) -> Option<String> {
    simpipe_core::mem::prefetch::default_of(kind).map(|p| serde_json::to_string(&p).expect("a prefetcher serializes"))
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
    /// The kind of every parameter (`"buffer"` or `"scalar"`) when the
    /// kernel declares them (`.params`; OpenCL and SPIR-V kernels), else
    /// empty.
    #[getter]
    fn param_kinds(&self) -> Vec<&'static str> {
        self.k
            .param_kinds
            .iter()
            .map(|k| match k {
                gpu::ParamKind::Buffer => "buffer",
                gpu::ParamKind::Scalar => "scalar",
            })
            .collect()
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
    /// Run `f` on the device, or raise while a stepped launch holds it. The
    /// GIL is released while waiting for the device and while `f` runs.
    fn with<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut gpu::Gpu) -> R + Send) -> PyResult<R> {
        py.detach(|| match lock(&self.g)?.as_mut() {
            Some(g) => Ok(f(g)),
            None => Err(PyRuntimeError::new_err(
                "a stepped launch is in progress on this device: finish() or abandon() it first",
            )),
        })
    }
}

#[pymethods]
impl Gpu_ {
    /// A device with the given complete GPU configuration (JSON).
    #[new]
    #[pyo3(signature = (config_json, hw=None))]
    fn new(config_json: &str, hw: Option<Bound<'_, PyAny>>) -> PyResult<Self> {
        let cfg: gpu::GpuConfig =
            serde_json::from_str(config_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let units = units(hw, cfg.warp_size);
        Ok(Gpu_ { g: Arc::new(Mutex::new(Some(gpu::Gpu::with_units(cfg, units).map_err(err)?))) })
    }
    /// Allocate `bytes` of global memory; returns the device address.
    fn alloc(&self, py: Python<'_>, bytes: u64) -> PyResult<u64> {
        self.with(py, |g| g.try_alloc(bytes))?.map_err(err)
    }
    /// Free every allocation (the memory contents stay until reused).
    fn free_all(&self, py: Python<'_>) -> PyResult<()> {
        self.with(py, |g| g.free_all())
    }
    /// Write raw bytes at device address `addr`.
    fn write(&self, py: Python<'_>, addr: u64, data: &[u8]) -> PyResult<()> {
        range("write", addr, data.len() as u64, Space::Device, false)?;
        self.with(py, |g| g.write(addr, data))
    }
    /// Read `n` raw bytes at device address `addr` (at most 1 GiB per call).
    fn read<'py>(&self, py: Python<'py>, addr: u64, n: usize) -> PyResult<Bound<'py, PyBytes>> {
        let len = range("read", addr, n as u64, Space::Device, true)?;
        let buf = self.with(py, |g| {
            let mut buf = vec![0u8; len];
            g.read(addr, &mut buf);
            buf
        })?;
        Ok(PyBytes::new(py, &buf))
    }
    /// Write 32-bit floats at `addr`.
    fn write_f32(&self, py: Python<'_>, addr: u64, v: Vec<f32>) -> PyResult<()> {
        elems("write_f32", addr, v.len(), 4, Space::Device, false)?;
        self.with(py, |g| g.write_f32s(addr, &v))
    }
    /// Write unsigned 32-bit integers at `addr`.
    fn write_u32(&self, py: Python<'_>, addr: u64, v: Vec<u32>) -> PyResult<()> {
        elems("write_u32", addr, v.len(), 4, Space::Device, false)?;
        self.with(py, |g| g.write_u32s(addr, &v))
    }
    /// Write signed 32-bit integers at `addr`.
    fn write_i32(&self, py: Python<'_>, addr: u64, v: Vec<i32>) -> PyResult<()> {
        elems("write_i32", addr, v.len(), 4, Space::Device, false)?;
        self.with(py, |g| g.write_i32s(addr, &v))
    }
    /// Read `n` 32-bit floats at `addr`.
    fn read_f32(&self, py: Python<'_>, addr: u64, n: usize) -> PyResult<Vec<f32>> {
        elems("read_f32", addr, n, 4, Space::Device, true)?;
        self.with(py, |g| g.read_f32s(addr, n))
    }
    /// Read `n` unsigned 32-bit integers at `addr`.
    fn read_u32(&self, py: Python<'_>, addr: u64, n: usize) -> PyResult<Vec<u32>> {
        elems("read_u32", addr, n, 4, Space::Device, true)?;
        self.with(py, |g| g.read_u32s(addr, n))
    }
    /// Read `n` signed 32-bit integers at `addr`.
    fn read_i32(&self, py: Python<'_>, addr: u64, n: usize) -> PyResult<Vec<i32>> {
        elems("read_i32", addr, n, 4, Space::Device, true)?;
        self.with(py, |g| g.read_i32s(addr, n))
    }
    /// Occupancy of a kernel: (WGs per CU, limiter, fraction).
    fn occupancy(&self, py: Python<'_>, kernel: &Kernel_, block: (u32, u32, u32)) -> PyResult<(u32, String, f64)> {
        let k = &kernel.k;
        self.with(py, |g| g.occupancy(k, [block.0, block.1, block.2]))?.map_err(err)
    }
    /// Launch a kernel (cooperatively: every WG resident at once, so it
    /// may use `grid.sync`); returns statistics as JSON.
    #[pyo3(signature = (kernel, grid, block, params, cooperative=false))]
    fn launch(
        &self,
        py: Python<'_>,
        kernel: &Kernel_,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: Vec<u32>,
        cooperative: bool,
    ) -> PyResult<String> {
        let k = &kernel.k;
        let (gr, bl) = ([grid.0, grid.1, grid.2], [block.0, block.1, block.2]);
        self.with(py, |g| {
            // `Gpu::launch` in steps of about 50 ms of host time (the same
            // results), with a check for Ctrl-C between them. An interrupt
            // abandons the launch: memory keeps what it wrote so far.
            let mut run = if cooperative {
                g.begin_launch_cooperative(k, gr, bl, &params)
            } else {
                g.begin_launch(k, gr, bl, &params)
            }
            .map_err(err)?;
            let mut pace = Pacer::gpu();
            loop {
                let t0 = Instant::now();
                if !run.step(pace.cycles()).map_err(err)? {
                    break;
                }
                pace.took(t0.elapsed());
                Python::attach(|py| py.check_signals())?;
            }
            run.finish().map(|s| s.to_json()).map_err(err)
        })?
    }
    /// Start a launch that advances in steps (see `GpuLaunch`). The device
    /// belongs to the launch until it is finished or abandoned.
    fn begin_launch(
        &self,
        py: Python<'_>,
        kernel: &Kernel_,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: Vec<u32>,
    ) -> PyResult<GpuLaunch_> {
        let k = kernel.k.clone();
        let launch = py.detach(|| {
            let dev = lock(&self.g)?
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("a stepped launch is already in progress on this device"))?;
            match stepped::Launch::begin(dev, k, [grid.0, grid.1, grid.2], [block.0, block.1, block.2], params) {
                Ok(l) => Ok(l),
                Err(failed) => {
                    let (dev, e) = *failed;
                    *lock(&self.g)? = Some(dev);
                    Err(err(e))
                }
            }
        })?;
        Ok(GpuLaunch_ { launch: Mutex::new(Some(launch)), home: self.g.clone() })
    }
    /// Statistics of the last finished launch (JSON), if any.
    fn last_stats(&self, py: Python<'_>) -> PyResult<Option<String>> {
        self.with(py, |g| g.last_stats.as_ref().map(|s| s.to_json()))
    }
    /// Whether a stepped launch holds the device.
    #[getter]
    fn busy(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| Ok(lock(&self.g)?.is_none()))
    }
    /// The device configuration (JSON).
    fn config_json(&self, py: Python<'_>) -> PyResult<String> {
        self.with(py, |g| serde_json::to_string_pretty(&g.cfg).unwrap())
    }
    /// Cycles of a copy of `bytes` on the idle host link.
    fn copy_cycles(&self, py: Python<'_>, bytes: u64) -> PyResult<u64> {
        self.with(py, |g| g.copy_cycles(bytes))
    }
    /// Run a plan given as a JSON list of commands (`op`: upload, download,
    /// launch, record, wait; uploads name an entry of `blobs`, launches one
    /// of `kernels`). Returns (result JSON, downloaded data in plan order).
    /// A plan downloads at most 1 GiB in all.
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
        let mut downloads = 0u64;
        for c in &cmds {
            let u =
                |k: &str| c.get(k).and_then(|v| v.as_u64()).ok_or_else(|| bad(&format!("`{k}` must be an integer")));
            let st = u32::try_from(u("stream")?).map_err(|_| bad("`stream` is out of range"))?;
            let s = |k: &str| c.get(k).and_then(|v| v.as_str()).ok_or_else(|| bad(&format!("`{k}` must be a string")));
            let d3 = |k: &str| -> PyResult<[u32; 3]> {
                let v: Vec<u32> = serde_json::from_value(c.get(k).cloned().unwrap_or_default())
                    .map_err(|_| bad(&format!("`{k}` must be three integers")))?;
                v.try_into().map_err(|_| bad(&format!("`{k}` must be three integers")))
            };
            match s("op")? {
                "upload" => {
                    let b = usize::try_from(u("blob")?)
                        .ok()
                        .and_then(|i| blobs.get(i))
                        .ok_or_else(|| bad("no such blob"))?;
                    let addr = u("addr")?;
                    range("plan upload", addr, b.len() as u64, Space::Device, false)?;
                    plan.upload(st, addr, b);
                }
                "download" => {
                    let (addr, len) = (u("addr")?, u("len")?);
                    range("plan download", addr, len, Space::Device, true)?;
                    downloads = downloads.saturating_add(len);
                    if downloads > MAX_TRANSFER {
                        return Err(bad(&format!(
                            "the downloads add up to more than one call reads ({MAX_TRANSFER} bytes)"
                        )));
                    }
                    plan.download(st, addr, len);
                }
                "launch" => {
                    let k = usize::try_from(u("kernel")?)
                        .ok()
                        .and_then(|i| ks.get(i))
                        .ok_or_else(|| bad("no such kernel"))?;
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
        let r = self.with(py, |g| {
            let mut pending = None;
            let r = g.run_plan_paced(&plan, &mut Pacer::gpu(), &mut signal_check(&mut pending)).map_err(err)?;
            r.ok_or_else(|| stopped(pending))
        })??;
        let data = r.downloads.iter().map(|d| PyBytes::new(py, d)).collect();
        Ok((r.to_json(), data))
    }
    /// Run a TOML launch plan file. Returns (result JSON, downloaded data in
    /// plan order, buffers as JSON: name, type, count, addr).
    fn run_plan_file<'py>(&self, py: Python<'py>, path: &str) -> PyResult<(String, Vec<Bound<'py, PyBytes>>, String)> {
        let pf = gpu::plan::PlanFile::load(path).map_err(err)?;
        let (r, bufs) = self.with(py, |g| {
            let mut pending = None;
            let r = pf.run_paced(g, &mut Pacer::gpu(), &mut signal_check(&mut pending)).map_err(err)?;
            r.ok_or_else(|| stopped(pending))
        })??;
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
    /// Run `f` on the launch, or raise once it is over. The GIL is released
    /// while waiting for the launch and while `f` runs.
    fn with<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut stepped::Launch) -> R + Send) -> PyResult<R> {
        py.detach(|| match lock(&self.launch)?.as_mut() {
            Some(l) => Ok(f(l)),
            None => Err(over()),
        })
    }

    /// Give the device back to its slot; nothing if the launch is over.
    fn give_back(&self) -> PyResult<()> {
        if let Some(l) = lock(&self.launch)?.take() {
            *lock(&self.home)? = Some(l.abandon());
        }
        Ok(())
    }
}

fn over() -> PyErr {
    PyRuntimeError::new_err("this launch is over (finished or abandoned)")
}

#[pymethods]
impl GpuLaunch_ {
    /// Advance at most `cycles` cycles; returns True while unfinished. A
    /// long step runs in pieces of about 50 ms of host time, with a check
    /// for Ctrl-C between them (`KeyboardInterrupt` leaves the launch where
    /// it stopped, to step or finish later).
    fn step(&self, py: Python<'_>, cycles: u64) -> PyResult<bool> {
        self.with(py, |l| {
            let mut left = cycles;
            let mut pace = Pacer::gpu();
            loop {
                let n = left.min(pace.cycles());
                let t0 = Instant::now();
                let more = l.run().step(n).map_err(err)?;
                pace.took(t0.elapsed());
                left -= n;
                if !more || left == 0 {
                    return Ok(more);
                }
                Python::attach(|py| py.check_signals())?;
            }
        })?
    }
    /// Cycles simulated so far.
    #[getter]
    fn cycle(&self, py: Python<'_>) -> PyResult<u64> {
        self.with(py, |l| l.run().cycle())
    }
    /// The launch ended (successfully or with an error), or is over.
    #[getter]
    fn done(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| Ok(lock(&self.launch)?.as_mut().is_none_or(|l| l.run().is_done())))
    }
    /// Statistics of the cycles simulated so far (JSON).
    fn stats(&self, py: Python<'_>) -> PyResult<String> {
        self.with(py, |l| l.run().stats().to_json())
    }
    /// `n` bytes of global memory at `addr`, as written so far (at most 1
    /// GiB per call).
    fn read<'py>(&self, py: Python<'py>, addr: u64, n: usize) -> PyResult<Bound<'py, PyBytes>> {
        let len = range("read", addr, n as u64, Space::Device, true)?;
        let buf = self.with(py, |l| l.run().read_bytes(addr, len))?;
        Ok(PyBytes::new(py, &buf))
    }
    /// `n` 32-bit words of global memory at `addr`, as written so far.
    fn read_u32(&self, py: Python<'_>, addr: u64, n: usize) -> PyResult<Vec<u32>> {
        elems("read_u32", addr, n, 4, Space::Device, true)?;
        self.with(py, |l| l.run().read_u32s(addr, n))
    }
    /// The SGs that wait at a work-group barrier now (JSON list: CU, SG
    /// slot, WG slot, SG index in the WG, barrier id and PC, arrival cycle,
    /// resume cycle once the barrier completed, arrivals and SGs needed).
    fn barrier_waits(&self, py: Python<'_>) -> PyResult<String> {
        self.with(py, |l| serde_json::to_string(&l.run().barrier_waits()).unwrap_or_default())
    }

    /// The compute units at this point (JSON): every CU, with the WGs and
    /// SGs of the CUs in `cus` (all when None).
    #[pyo3(signature = (cus=None))]
    fn cores(&self, py: Python<'_>, cus: Option<Vec<u32>>) -> PyResult<String> {
        self.with(py, |l| match &cus {
            Some(c) => l.run().cores_snapshot_for(c).to_json(),
            None => l.run().cores_snapshot().to_json(),
        })
    }
    /// Run to the end; returns the final statistics (JSON), exactly those of
    /// `Gpu.launch`, and gives the device back. Ctrl-C raises
    /// `KeyboardInterrupt` and leaves the launch where it stopped (call
    /// `finish` again to go on, or `abandon`).
    fn finish(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let mut slot = lock(&self.launch)?;
            let mut pace = Pacer::gpu();
            loop {
                let l = slot.as_mut().ok_or_else(over)?;
                let t0 = Instant::now();
                // An error ends the launch; `finish` below reports it.
                if !l.run().step(pace.cycles()).unwrap_or(false) {
                    break;
                }
                pace.took(t0.elapsed());
                Python::attach(|py| py.check_signals())?;
            }
            let l = slot.take().ok_or_else(over)?;
            drop(slot);
            let (dev, res) = l.finish();
            *lock(&self.home)? = Some(dev);
            res.map(|s| s.to_json()).map_err(err)
        })
    }
    /// Stop the launch where it is and give the device back (global memory
    /// keeps what the launch wrote so far). Does nothing if it is over.
    fn abandon(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.give_back())
    }
}

impl Drop for GpuLaunch_ {
    fn drop(&mut self) {
        let _ = self.give_back();
    }
}

/// Merge a partial GPU configuration (JSON, optionally naming a `preset`)
/// over its preset; the complete configuration as JSON.
#[pyfunction]
fn gpu_normalize_config(json: &str) -> PyResult<String> {
    let v: serde_json::Value = serde_json::from_str(json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cfg = gpu::GpuConfig::from_partial_over(v, "edu-small").map_err(err)?;
    cfg.validate().map_err(err)?;
    Ok(serde_json::to_string(&cfg).expect("a GPU configuration serializes"))
}

/// The Python units `(name, impl, path)` of a configuration (JSON; a GPU
/// configuration when `gpu`): every `python:` unit wherever the
/// configuration declares it, by the engine's one scan (a CPU
/// configuration's `custom.units` and its heterogeneous GPU's `gpu.set`).
#[pyfunction]
#[pyo3(signature = (json, gpu=false))]
fn python_units(json: &str, gpu: bool) -> PyResult<Vec<(String, String, String)>> {
    if gpu {
        let v: serde_json::Value = serde_json::from_str(json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let cfg = gpu::GpuConfig::from_partial_over(v, "edu-small").map_err(err)?;
        return Ok(simpipe_core::ext::python_gpu_units(&cfg));
    }
    simpipe_core::ext::python_units(&parse_cfg(json)?).map_err(err)
}

/// Whether a SPIR-V capable clang for OpenCL C was found.
#[pyfunction]
fn opencl_available() -> bool {
    gpu::opencl::compiler_available()
}

/// The hint for a launch of kernel `name` of `path` whose arguments do not
/// match: the bundled launch plan that holds its inputs, if any.
#[pyfunction]
#[pyo3(signature = (path, name=None))]
fn plan_hint(path: &str, name: Option<&str>) -> Option<String> {
    let file = simpipe_core::examples::resolve_gpu(path).unwrap_or_else(|| path.into());
    gpu::plan::PlanFile::kernel_hint(&file, name)
}

/// The simpipe version.
#[pyfunction]
fn version() -> &'static str {
    simpipe_core::VERSION
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The OpenCL compiler search tries this interpreter's ziglang first (a
    // virtual environment need not be activated).
    if let Ok(exe) = m.py().import("sys").and_then(|s| s.getattr("executable")).and_then(|e| e.extract::<String>()) {
        gpu::opencl::set_python_interpreter(&exe);
    }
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
    m.add_function(wrap_pyfunction!(prefetcher_default, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_config, m)?)?;
    m.add_function(wrap_pyfunction!(config_to_toml, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_config_to_toml, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_presets, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_preset_config, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(opencl_available, m)?)?;
    m.add_function(wrap_pyfunction!(plan_hint, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_normalize_config, m)?)?;
    m.add_function(wrap_pyfunction!(python_units, m)?)?;
    legacy::register(m)?;
    hw::register(m)?;
    arch::register(m)?;
    figure::register(m)?;
    Ok(())
}
