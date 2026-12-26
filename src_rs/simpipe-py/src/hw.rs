//! Python hardware components: the engine side of `simpipe.hw`.
//!
//! [`PyUnitProvider`] implements the core's [`UnitProvider`] with the
//! Python provider object of `simpipe.hw._provider`. Every bound unit keeps
//! the bind plan its Python runtime returns: per op, the ports with their
//! address source, size and a persistent scratch buffer owned by Python (a
//! NumPy `uint8` array; the op sees typed views of the same memory). A call
//!
//! 1. gathers the input ports from guest memory (CPU, row by row through
//!    [`UnitMemory`], so faults, strict memory and self-modifying code
//!    behave as for the core) or from the SG's registers (GPU) into the
//!    scratch buffers;
//! 2. calls the runtime with the thread-local in-call flag set (a component
//!    that calls back into the simulator gets a `RuntimeError`);
//! 3. scatters the output ports back;
//! 4. checks that the component kept no reference to a buffer (reference
//!    counts against their values at binding; on an escape the runtime
//!    warns once and hands over a fresh buffer);
//! 5. times the call into a log2 histogram, warns about slow calls, samples
//!    memory growth, and updates a CRC32 of everything scattered.
//!
//! Every call happens on the thread that entered the engine from Python
//! (Python units force one host thread on the GPU), so re-attaching to the
//! interpreter costs a few tens of nanoseconds.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};

use simpipe_core::ext::{
    CustomUnit, CustomUnitImpl, CxCall, CxReply, GpuCustomUnit, GpuUnitImpl, SgCall, SgReply, UnitMemory, UnitProvider,
};
use simpipe_core::{SimError, SimResult};

thread_local! {
    /// The component whose call is running on this thread, if any.
    static IN_CALL: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// The name of the component whose call runs on this thread (a call back
/// into the simulator from it must fail instead of deadlocking).
pub(crate) fn in_call() -> Option<&'static str> {
    IN_CALL.with(|c| c.get())
}

/// The error of a call back into the simulator from a component.
pub(crate) fn reentry_error(name: &str) -> PyErr {
    PyRuntimeError::new_err(format!(
        "Python component '{name}' called back into the simulator during a component call; use the ctx argument"
    ))
}

/// Marks this thread as inside a call of component `name` until dropped.
struct CallGuard;

impl CallGuard {
    fn new(name: &'static str) -> CallGuard {
        IN_CALL.with(|c| c.set(Some(name)));
        CallGuard
    }
}

impl Drop for CallGuard {
    fn drop(&mut self) {
        IN_CALL.with(|c| c.set(None));
    }
}

// ------------------------------------------------------------------ CRC32

/// Continue the CRC32 (IEEE) `crc` over `data` (`crc` 0 starts one).
fn crc32(crc: u32, data: &[u8]) -> u32 {
    let mut h = crc32fast::Hasher::new_with_initial(crc);
    h.update(data);
    h.finalize()
}

// ------------------------------------------------------------- statistics

/// Host-side figures of one unit: a log2 histogram of call times, the
/// totals and the triggers of the engine-timed checks.
struct Timing {
    hist: [u64; 64],
    calls: u64,
    total_ns: u64,
    max_ns: u64,
    crc: u32,
    bound: Instant,
    slow_ns: u64,
    p99_ns: u64,
    last_mem: Instant,
    p99_warned: bool,
}

impl Timing {
    fn new(slow_ns: u64, p99_ns: u64) -> Timing {
        let now = Instant::now();
        Timing {
            hist: [0; 64],
            calls: 0,
            total_ns: 0,
            max_ns: 0,
            crc: 0,
            bound: now,
            slow_ns,
            p99_ns,
            last_mem: now,
            p99_warned: false,
        }
    }

    fn percentile(&self, q: f64) -> u64 {
        let want = ((self.calls as f64) * q).ceil() as u64;
        let mut seen = 0;
        for (b, &n) in self.hist.iter().enumerate() {
            seen += n;
            if seen >= want.max(1) {
                // The bucket's upper bound, but never above the maximum.
                return (if b >= 63 { u64::MAX } else { (2u64 << b) - 1 }).min(self.max_ns);
            }
        }
        self.max_ns
    }

    fn share(&self) -> f64 {
        let host = self.bound.elapsed().as_nanos().max(1) as f64;
        (self.total_ns as f64 / host).min(1.0)
    }

    /// Record a call of `ns`; then run the checks the engine times.
    fn record(&mut self, py: Python<'_>, rt: &Bound<'_, PyAny>, ns: u64) -> PyResult<()> {
        self.calls += 1;
        self.total_ns += ns;
        self.max_ns = self.max_ns.max(ns);
        self.hist[(64 - ns.max(1).leading_zeros() - 1) as usize] += 1;
        if ns > self.slow_ns {
            rt.call_method1("slow", (ns,))?;
        }
        let n = self.calls;
        if !self.p99_warned && (n == 1000 || (n > 1000 && n.is_multiple_of(16384))) {
            let p = self.percentile(0.99);
            if p > self.p99_ns {
                self.p99_warned = true;
                rt.call_method1("p99", (p, self.share()))?;
            }
        }
        if n.is_multiple_of(4096) && self.last_mem.elapsed().as_secs() >= 1 {
            self.last_mem = Instant::now();
            rt.call_method0("sample_memory")?;
        }
        let _ = py;
        Ok(())
    }

    fn engine_part(&self) -> serde_json::Value {
        serde_json::json!({
            "calls": self.calls,
            "total_ns": self.total_ns,
            "p50_ns": if self.calls == 0 { 0 } else { self.percentile(0.5) },
            "p99_ns": if self.calls == 0 { 0 } else { self.percentile(0.99) },
            "max_ns": self.max_ns,
            "share_of_host_time": self.share(),
            "crc32": self.crc,
        })
    }
}

/// The summary of a unit for `stats["python_components"]`.
fn summary(rt: &Py<PyAny>, t: &Timing) -> Option<serde_json::Value> {
    Python::attach(|py| -> PyResult<Option<serde_json::Value>> {
        let part = t.engine_part().to_string();
        let json = py.import("json")?;
        let d = json.call_method1("loads", (part,))?;
        let s = rt.bind(py).call_method1("summary", (d,))?;
        let text: String = json.call_method1("dumps", (s,))?.extract()?;
        Ok(serde_json::from_str(&text).ok())
    })
    .unwrap_or(None)
}

// ------------------------------------------------------------ the buffers

/// A scratch buffer of a port: Python owns it (the array is never resized
/// and lives as long as `arr`); the engine writes and reads it through
/// `ptr` while it holds the GIL.
struct Scratch {
    arr: Py<PyArray1<u8>>,
    /// The typed view the op sees (for the escape check).
    view: Py<PyAny>,
    ptr: *mut u8,
    len: usize,
    /// Reference counts of `arr` and `view` with no call running.
    rc: (isize, isize),
}

// SAFETY: `ptr` points into the array that `arr` keeps alive; it is only
// dereferenced with the GIL held, by the thread running the call.
unsafe impl Send for Scratch {}

impl Scratch {
    fn new(base: &Bound<'_, PyAny>, view: &Bound<'_, PyAny>, want: usize) -> PyResult<Scratch> {
        let arr = base
            .cast::<PyArray1<u8>>()
            .map_err(|_| PyRuntimeError::new_err("simpipe.hw: a scratch buffer must be a 1-D uint8 array"))?;
        if !arr.is_c_contiguous() || arr.len() < want {
            return Err(PyRuntimeError::new_err("simpipe.hw: a scratch buffer is not contiguous or too small"));
        }
        let ptr = arr.data();
        Ok(Scratch { arr: arr.clone().unbind(), view: view.clone().unbind(), ptr, len: arr.len(), rc: (0, 0) })
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: see the type; no other reference to the array's data is
        // alive in Rust, and Python code does not run while it is used.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// The reference counts of the buffer and its view (the GIL is held).
    fn counts(&self, _py: Python<'_>) -> (isize, isize) {
        // SAFETY: both objects are alive (we hold references) and the GIL
        // is held, as `_py` shows.
        unsafe { (pyo3::ffi::Py_REFCNT(self.arr.as_ptr()), pyo3::ffi::Py_REFCNT(self.view.as_ptr())) }
    }

    /// Record the reference counts with no call running.
    fn baseline(&mut self, py: Python<'_>) {
        self.rc = self.counts(py);
    }

    fn escaped(&self, py: Python<'_>) -> bool {
        self.counts(py) != self.rc
    }

    /// Take the fresh buffer the runtime made after an escape.
    fn replace(&mut self, py: Python<'_>, fresh: &Bound<'_, PyAny>) -> PyResult<()> {
        let t = fresh.cast::<PyTuple>().map_err(|_| PyRuntimeError::new_err("simpipe.hw: bad escape reply"))?;
        let (base, view) = (t.get_item(0)?, t.get_item(1)?);
        let len = self.len;
        *self = Scratch::new(&base, &view, len)?;
        drop((base, view));
        self.baseline(py);
        Ok(())
    }
}

/// The plan of a guest-memory (CPU) port.
#[derive(Clone, Copy)]
struct PortSpec {
    /// Address source: 0 = rs1, 1 = rs2, 2.. = arg0..arg7.
    at: u8,
    rows: usize,
    row_bytes: usize,
    /// Row stride: None = dense; Ok(n) = constant; Err(source).
    stride: Option<Result<u64, u8>>,
    /// 0 = in, 1 = out, 2 = inout.
    io: u8,
    nbytes: usize,
}

struct CpuPort {
    s: PortSpec,
    buf: Scratch,
}

impl PortSpec {
    fn source(c: &CxCall, s: u8) -> u64 {
        match s {
            0 => c.rs1,
            1 => c.rs2,
            n => c.args[(n - 2) as usize],
        }
    }

    /// The operand's address and row stride for call `c` (a stride of 0
    /// means dense rows, as for the built-in units).
    fn place(&self, c: &CxCall) -> (u64, u64) {
        let stride = match self.stride {
            None => 0,
            Some(Ok(n)) => n,
            Some(Err(s)) => Self::source(c, s),
        };
        (Self::source(c, self.at), if stride == 0 { self.row_bytes as u64 } else { stride })
    }
}

fn fault(name: &str, what: &str, addr: u64) -> String {
    format!("Python component '{name}': memory fault at {addr:#x} while {what}")
}

/// Copy rows of `p` between guest memory at (`addr`, `stride`) and
/// `bytes`; returns the bytes moved.
fn gather(
    mem: &mut dyn UnitMemory,
    p: &PortSpec,
    addr: u64,
    stride: u64,
    bytes: &mut [u8],
    name: &str,
) -> Result<u64, String> {
    let rb = p.row_bytes;
    if stride == rb as u64 {
        mem.read(addr, &mut bytes[..p.nbytes]).map_err(|a| fault(name, "reading a port", a))?;
    } else {
        for r in 0..p.rows {
            let a = addr.wrapping_add(stride.wrapping_mul(r as u64));
            mem.read(a, &mut bytes[r * rb..(r + 1) * rb]).map_err(|a| fault(name, "reading a port", a))?;
        }
    }
    Ok(p.nbytes as u64)
}

fn scatter(
    mem: &mut dyn UnitMemory,
    p: &PortSpec,
    addr: u64,
    stride: u64,
    bytes: &[u8],
    name: &str,
) -> Result<u64, String> {
    let rb = p.row_bytes;
    if stride == rb as u64 {
        mem.write(addr, &bytes[..p.nbytes]).map_err(|a| fault(name, "writing a port", a))?;
    } else {
        for r in 0..p.rows {
            let a = addr.wrapping_add(stride.wrapping_mul(r as u64));
            mem.write(a, &bytes[r * rb..(r + 1) * rb]).map_err(|a| fault(name, "writing a port", a))?;
        }
    }
    Ok(p.nbytes as u64)
}

/// The text of a Python exception raised by a component (the runtime
/// already put the component, op, place, ports and traceback in it).
fn py_error(py: Python<'_>, e: PyErr) -> String {
    let v = e.value(py);
    let ty = v.get_type().qualname().map(|q| q.to_string()).unwrap_or_default();
    let msg = v.str().map(|s| s.to_string()).unwrap_or_default();
    if ty == "ComponentError" {
        msg
    } else {
        format!("{ty}: {msg}")
    }
}

/// The guest memory of the call in progress, for `ctx.read` / `ctx.write`.
#[pyclass(module = "simpipe._core", name = "_UnitMemory")]
struct MemPort {
    ptr: Mutex<Option<MemPtr>>,
}

struct MemPtr(*mut (dyn UnitMemory + 'static));
// SAFETY: set only for the duration of a call, on the thread running it
// (with the GIL held); see `CpuUnitPy::with_mem`.
unsafe impl Send for MemPtr {}

#[pymethods]
impl MemPort {
    fn read<'py>(&self, py: Python<'py>, addr: u64, n: usize) -> PyResult<Bound<'py, PyBytes>> {
        if n > 1 << 30 {
            return Err(PyRuntimeError::new_err("ctx.read: at most 1 GiB per call"));
        }
        let g = self.ptr.lock().map_err(|_| PyRuntimeError::new_err("ctx.read: poisoned"))?;
        let p = g.as_ref().ok_or_else(|| PyRuntimeError::new_err("ctx.read is only valid during the call"))?;
        let mut buf = vec![0u8; n];
        // SAFETY: the pointer is valid while it is set (see `MemPtr`).
        unsafe { (*p.0).read(addr, &mut buf) }
            .map_err(|a| PyRuntimeError::new_err(format!("ctx.read: memory fault at {a:#x}")))?;
        Ok(PyBytes::new(py, &buf))
    }

    fn write(&self, addr: u64, data: &[u8]) -> PyResult<()> {
        let g = self.ptr.lock().map_err(|_| PyRuntimeError::new_err("ctx.write: poisoned"))?;
        let p = g.as_ref().ok_or_else(|| PyRuntimeError::new_err("ctx.write is only valid during the call"))?;
        // SAFETY: as in `read`.
        unsafe { (*p.0).write(addr, data) }
            .map_err(|a| PyRuntimeError::new_err(format!("ctx.write: memory fault at {a:#x}")))
    }
}

// --------------------------------------------------------------- CPU unit

struct CpuOp {
    queue: usize,
    ports: Vec<CpuPort>,
}

/// One hardware thread's batch of a queued op.
#[derive(Default)]
struct Batch {
    /// Per port, the batch buffer (`queue` operands).
    bufs: Vec<Scratch>,
    /// Calls collected, and per call the (address, stride) of each port.
    places: Vec<Vec<(u64, u64)>>,
}

/// A CPU unit bound to a Python component instance (one per core).
struct CpuUnitPy {
    name: &'static str,
    rt: Py<PyAny>,
    call: Py<PyAny>,
    call_batch: Py<PyAny>,
    escaped: Py<PyAny>,
    args: Scratch,
    mem: Py<MemPort>,
    ops: Vec<Option<CpuOp>>,
    /// [hart][func] batches of queued ops.
    batches: Vec<HashMap<u8, Batch>>,
    t: Timing,
}

/// Leak a unit name: names are few and live as long as the process uses
/// them in error messages and the in-call flag.
fn leak(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

fn plan_err(e: PyErr, py: Python<'_>, unit: &str) -> SimError {
    SimError::Component { unit: unit.to_string(), pc: 0, message: py_error(py, e) }
}

impl CpuUnitPy {
    fn bind(py: Python<'_>, provider: &Py<PyAny>, u: &CustomUnit, core: u32) -> PyResult<CpuUnitPy> {
        let json = serde_json::to_string(u).unwrap_or_default();
        let rt = provider.bind(py).call_method1("bind", ("cpu", json, core, 0u32))?;
        let settings = rt.call_method0("settings")?;
        let get = |k: &str| -> PyResult<u64> { settings.get_item(k)?.extract() };
        let mut ops: Vec<Option<CpuOp>> = (0..128).map(|_| None).collect();
        for item in rt.call_method0("plan")?.try_iter()? {
            let item = item?;
            let (func, queue, ports): (u8, usize, Vec<Bound<'_, PyAny>>) = item.extract()?;
            let mut v = Vec::new();
            for p in ports {
                let (at, rows, row_bytes, sk, sv, io): (u8, usize, usize, u8, u64, u8) = (
                    p.get_item(0)?.extract()?,
                    p.get_item(1)?.extract()?,
                    p.get_item(2)?.extract()?,
                    p.get_item(3)?.extract()?,
                    p.get_item(4)?.extract()?,
                    p.get_item(5)?.extract()?,
                );
                let stride = match sk {
                    0 => None,
                    1 => Some(Ok(sv)),
                    _ => Some(Err(sv as u8)),
                };
                let nbytes = rows * row_bytes;
                let buf = Scratch::new(&p.get_item(6)?, &p.get_item(7)?, nbytes)?;
                v.push(CpuPort { s: PortSpec { at, rows, row_bytes, stride, io, nbytes }, buf });
            }
            ops[func as usize] = Some(CpuOp { queue, ports: v });
        }
        let args_arr = rt.getattr("args_base")?;
        let args = Scratch::new(&args_arr, &args_arr, 64)?;
        let mem = Py::new(py, MemPort { ptr: Mutex::new(None) })?;
        rt.setattr("mem", mem.clone_ref(py))?;
        let name = leak(&settings.get_item("name")?.extract::<String>()?);
        let mut unit = CpuUnitPy {
            name,
            call: rt.getattr("call")?.unbind(),
            call_batch: rt.getattr("call_batch")?.unbind(),
            escaped: rt.getattr("escaped")?.unbind(),
            rt: rt.unbind(),
            args,
            mem,
            ops,
            batches: Vec::new(),
            t: Timing::new(get("slow_ns")?, get("p99_ns")?),
        };
        for op in unit.ops.iter_mut().flatten() {
            for p in &mut op.ports {
                p.buf.baseline(py);
            }
        }
        Ok(unit)
    }

    /// Run `f` with `mem` reachable from `ctx.read` / `ctx.write`.
    fn with_mem<R>(&self, py: Python<'_>, mem: &mut dyn UnitMemory, f: impl FnOnce() -> R) -> R {
        // SAFETY: only the lifetime is erased; the pointer is cleared below
        // before `mem`'s borrow ends, also on a panic (the guard).
        let p: *mut (dyn UnitMemory + 'static) = unsafe { std::mem::transmute(mem as *mut dyn UnitMemory) };
        let port = self.mem.bind(py).borrow();
        struct Clear<'a>(&'a Mutex<Option<MemPtr>>);
        impl Drop for Clear<'_> {
            fn drop(&mut self) {
                if let Ok(mut g) = self.0.lock() {
                    *g = None;
                }
            }
        }
        if let Ok(mut g) = port.ptr.lock() {
            *g = Some(MemPtr(p));
        }
        let _clear = Clear(&port.ptr);
        f()
    }

    /// Check the ports of op `func` (or its batch buffers of `hart`) for
    /// references the component kept, and swap escaped buffers.
    fn check_escapes(&mut self, py: Python<'_>, func: u8, hart: Option<u32>) -> PyResult<()> {
        let n = match hart {
            None => self.ops[func as usize].as_ref().map_or(0, |o| o.ports.len()),
            Some(h) => self.batches[h as usize].get(&func).map_or(0, |b| b.bufs.len()),
        };
        for i in 0..n {
            let esc = match hart {
                None => self.ops[func as usize].as_ref().unwrap().ports[i].buf.escaped(py),
                Some(h) => self.batches[h as usize][&func].bufs[i].escaped(py),
            };
            if esc {
                let fresh = self.escaped.bind(py).call1((func, i, hart.map_or(-1i64, |h| h as i64)))?;
                match hart {
                    None => self.ops[func as usize].as_mut().unwrap().ports[i].buf.replace(py, &fresh)?,
                    Some(h) => self.batches[h as usize].get_mut(&func).unwrap().bufs[i].replace(py, &fresh)?,
                }
            }
        }
        Ok(())
    }

    /// Run the collected calls of queued op `func` of `hart` and scatter
    /// their outputs.
    fn run_batch(&mut self, py: Python<'_>, func: u8, hart: u32, mem: &mut dyn UnitMemory) -> Result<(), String> {
        let k = self.batches[hart as usize].get(&func).map_or(0, |b| b.places.len());
        if k == 0 {
            return Ok(());
        }
        let t0 = Instant::now();
        let r = {
            let _g = CallGuard::new(self.name);
            self.with_mem(py, mem, || self.call_batch.bind(py).call1((func, k, hart)))
        };
        let ns = t0.elapsed().as_nanos() as u64;
        if let Err(e) = r {
            // The batch is dropped: its calls failed.
            if let Some(b) = self.batches[hart as usize].get_mut(&func) {
                b.places.clear();
            }
            return Err(py_error(py, e));
        }
        let name = self.name;
        let op = self.ops[func as usize].as_ref().expect("queued op");
        let b = self.batches[hart as usize].get_mut(&func).expect("batch");
        let mut crc = self.t.crc;
        for (slot, places) in b.places.iter().enumerate() {
            for (i, p) in op.ports.iter().enumerate() {
                if p.s.io == 0 {
                    continue;
                }
                let (addr, stride) = places[i];
                let bytes = &b.bufs[i].bytes()[slot * p.s.nbytes..(slot + 1) * p.s.nbytes];
                scatter(mem, &p.s, addr, stride, bytes, name)?;
                crc = crc32(crc, bytes);
            }
        }
        b.places.clear();
        self.t.crc = crc;
        self.check_escapes(py, func, Some(hart)).map_err(|e| py_error(py, e))?;
        self.t.record(py, self.rt.bind(py), ns).map_err(|e| py_error(py, e))
    }

    fn flush_hart(&mut self, py: Python<'_>, hart: u32, mem: &mut dyn UnitMemory) -> Result<(), String> {
        if (hart as usize) >= self.batches.len() {
            return Ok(());
        }
        let mut funcs: Vec<u8> =
            self.batches[hart as usize].iter().filter(|(_, b)| !b.places.is_empty()).map(|(f, _)| *f).collect();
        funcs.sort_unstable();
        for f in funcs {
            self.run_batch(py, f, hart, mem)?;
        }
        Ok(())
    }

    fn enqueue(&mut self, py: Python<'_>, c: &CxCall, mem: &mut dyn UnitMemory) -> Result<CxReply, String> {
        let (func, hart) = (c.func, c.hart);
        let h = hart as usize;
        if self.batches.len() <= h {
            self.batches.resize_with(h + 1, HashMap::new);
        }
        if !self.batches[h].contains_key(&func) {
            let bufs = self.rt.bind(py).call_method1("stacked", (func, hart)).map_err(|e| py_error(py, e))?;
            let op = self.ops[func as usize].as_ref().expect("queued op");
            let mut b = Batch::default();
            for (i, item) in bufs.try_iter().map_err(|e| py_error(py, e))?.enumerate() {
                let item = item.map_err(|e| py_error(py, e))?;
                let base = item.get_item(0).map_err(|e| py_error(py, e))?;
                let view = item.get_item(1).map_err(|e| py_error(py, e))?;
                let want = op.ports[i].s.nbytes * op.queue;
                let mut s = Scratch::new(&base, &view, want).map_err(|e| py_error(py, e))?;
                drop((base, view, item));
                s.baseline(py);
                b.bufs.push(s);
            }
            drop(bufs);
            // Baselines again: the reply's references are gone now.
            for s in &mut b.bufs {
                s.baseline(py);
            }
            self.batches[h].insert(func, b);
        }
        let name = self.name;
        let op = self.ops[func as usize].as_ref().expect("queued op");
        let b = self.batches[h].get_mut(&func).expect("batch");
        let slot = b.places.len();
        let mut places = Vec::with_capacity(op.ports.len());
        let mut moved = 0;
        for (i, p) in op.ports.iter().enumerate() {
            let (addr, stride) = p.s.place(c);
            places.push((addr, stride));
            if p.s.io != 1 {
                let bytes = &mut b.bufs[i].bytes()[slot * p.s.nbytes..(slot + 1) * p.s.nbytes];
                moved += gather(mem, &p.s, addr, stride, bytes, name)?;
            } else {
                moved += p.s.nbytes as u64;
            }
        }
        b.places.push(places);
        if b.places.len() >= op.queue {
            self.run_batch(py, func, hart, mem)?;
        }
        Ok(CxReply { rd: 0, mem_bytes: moved, queued: true, ..Default::default() })
    }
}

impl CustomUnitImpl for CpuUnitPy {
    fn call(&mut self, c: &CxCall, mem: &mut dyn UnitMemory) -> Result<CxReply, String> {
        Python::attach(|py| {
            let func = c.func as usize;
            if self.ops.get(func).is_some_and(|o| o.as_ref().is_some_and(|o| o.queue > 0)) {
                return self.enqueue(py, c, mem);
            }
            // A non-queued op completes the hart's queued ones first.
            self.flush_hart(py, c.hart, mem)?;
            let name = self.name;
            let mut moved = 0u64;
            if let Some(op) = self.ops.get_mut(func).and_then(|o| o.as_mut()) {
                for p in op.ports.iter_mut() {
                    if p.s.io != 1 {
                        let (addr, stride) = p.s.place(c);
                        moved += gather(mem, &p.s, addr, stride, p.buf.bytes(), name)?;
                    }
                }
            }
            {
                let a = self.args.bytes();
                for (i, v) in c.args.iter().enumerate() {
                    a[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
                }
            }
            let t0 = Instant::now();
            let r = {
                let _g = CallGuard::new(name);
                self.with_mem(py, mem, || self.call.bind(py).call1((c.func, c.rs1, c.rs2, c.pc, c.hart)))
            };
            let ns = t0.elapsed().as_nanos() as u64;
            let r = r.map_err(|e| py_error(py, e))?;
            // None, an int, or (rd, latency, busy): test the type first
            // (a failed extraction would build an exception).
            let (rd, lat, busy) = if r.is_none() {
                (0u64, -1i64, -1i64)
            } else if r.is_instance_of::<PyTuple>() {
                r.extract::<(u64, i64, i64)>().map_err(|e| py_error(py, e))?
            } else {
                (r.extract::<u64>().map_err(|e| py_error(py, e))?, -1, -1)
            };
            drop(r);
            let mut crc = self.t.crc;
            if let Some(op) = self.ops.get_mut(func).and_then(|o| o.as_mut()) {
                for p in op.ports.iter_mut() {
                    if p.s.io != 0 {
                        let (addr, stride) = p.s.place(c);
                        let n = p.s.nbytes;
                        let bytes: &[u8] = &p.buf.bytes()[..n];
                        moved += scatter(mem, &p.s, addr, stride, bytes, name)?;
                        crc = crc32(crc, bytes);
                    }
                }
            }
            self.t.crc = crc;
            self.check_escapes(py, c.func, None).map_err(|e| py_error(py, e))?;
            self.t.record(py, self.rt.bind(py), ns).map_err(|e| py_error(py, e))?;
            let opt = |v: i64| (v >= 0).then(|| v.min(u32::MAX as i64) as u32);
            Ok(CxReply { rd, latency: opt(lat), busy: opt(busy), mem_bytes: moved, ..Default::default() })
        })
    }

    fn flush(&mut self, hart: u32, mem: &mut dyn UnitMemory) -> Result<(), String> {
        if self.batches.get(hart as usize).is_none_or(|m| m.values().all(|b| b.places.is_empty())) {
            return Ok(());
        }
        Python::attach(|py| self.flush_hart(py, hart, mem))
    }

    fn report(&self) -> Option<serde_json::Value> {
        summary(&self.rt, &self.t)
    }
}

// --------------------------------------------------------------- GPU unit

struct GpuPort {
    /// 0 = dst, 1..=3 = src0..src2.
    at: u8,
    nbytes: usize,
    buf: Scratch,
    name: String,
}

struct GpuOp {
    ports: Vec<GpuPort>,
}

/// A GPU unit's Python runtime, shared by the per-CU handles of a device.
struct GpuShared {
    name: &'static str,
    rt: Py<PyAny>,
    gcall: Py<PyAny>,
    escaped: Py<PyAny>,
    full_sg: bool,
    ops: Vec<Option<GpuOp>>,
    t: Timing,
}

/// The per-CU instance of a Python GPU unit.
struct GpuUnitPy(Arc<Mutex<GpuShared>>);

impl GpuShared {
    fn bind(py: Python<'_>, provider: &Py<PyAny>, u: &GpuCustomUnit, cu: u32, sg_size: u32) -> PyResult<GpuShared> {
        let json = serde_json::to_string(u).unwrap_or_default();
        let rt = provider.bind(py).call_method1("bind", ("gpu", json, cu, sg_size))?;
        let settings = rt.call_method0("settings")?;
        let get = |k: &str| -> PyResult<u64> { settings.get_item(k)?.extract() };
        let mut ops: Vec<Option<GpuOp>> = (0..256).map(|_| None).collect();
        for item in rt.call_method0("plan")?.try_iter()? {
            let item = item?;
            let (func, _queue, ports): (u8, usize, Vec<Bound<'_, PyAny>>) = item.extract()?;
            let mut v = Vec::new();
            for p in ports {
                let (at, nbytes): (u8, usize) = (p.get_item(0)?.extract()?, p.get_item(1)?.extract()?);
                let name: String = p.get_item(5)?.extract()?;
                let buf = Scratch::new(&p.get_item(3)?, &p.get_item(4)?, nbytes)?;
                v.push(GpuPort { at, nbytes, buf, name });
            }
            ops[func as usize] = Some(GpuOp { ports: v });
        }
        let name = leak(&settings.get_item("name")?.extract::<String>()?);
        let full_sg = settings.get_item("full_sg")?.extract()?;
        let t = Timing::new(get("slow_ns")?, get("p99_ns")?);
        let mut s = GpuShared {
            name,
            gcall: rt.getattr("gcall")?.unbind(),
            escaped: rt.getattr("escaped")?.unbind(),
            rt: rt.unbind(),
            full_sg,
            ops,
            t,
        };
        for op in s.ops.iter_mut().flatten() {
            for p in &mut op.ports {
                p.buf.baseline(py);
            }
        }
        Ok(s)
    }
}

fn full_mask(ws: u32) -> u64 {
    if ws >= 64 {
        u64::MAX
    } else {
        (1u64 << ws) - 1
    }
}

impl GpuUnitImpl for GpuUnitPy {
    fn execute(&mut self, c: &SgCall, srcs: [&[u32]; 3], dst: &mut [u32]) -> Result<SgReply, String> {
        let mut s = self.0.lock().map_err(|_| "Python component: poisoned lock".to_string())?;
        let s = &mut *s;
        let ws = c.sg_size;
        let full = full_mask(ws);
        if s.full_sg && c.active & full != full {
            return Err(format!(
                "Python component '{}' needs a full, converged SG, but only {} of {ws} lanes are active \
                 (set full_sg = False in the component to accept partial SGs)",
                s.name,
                (c.active & full).count_ones()
            ));
        }
        Python::attach(|py| {
            let name = s.name;
            let regs = |at: u8| if at == 0 { c.dst_regs } else { c.src_regs[(at - 1) as usize] } as usize;
            if let Some(op) = s.ops.get_mut(c.func as usize).and_then(|o| o.as_mut()) {
                for p in op.ports.iter_mut() {
                    let r = regs(p.at);
                    let want = ws as usize * r * 4;
                    if p.nbytes != want {
                        let operand =
                            if p.at == 0 { "the destination".to_string() } else { format!("source {}", p.at - 1) };
                        return Err(format!(
                            "Python component '{name}': port '{}' is {} bytes; {operand} operand holds {ws} lanes x {r} registers x 4 B = {want} B",
                            p.name, p.nbytes
                        ));
                    }
                    // The destination too: an op may leave words unchanged.
                    let words: &[u32] = if p.at == 0 { dst } else { srcs[(p.at - 1) as usize] };
                    let b = p.buf.bytes();
                    for (i, w) in words.iter().take(want / 4).enumerate() {
                        b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
            }
            let t0 = Instant::now();
            let r = {
                let _g = CallGuard::new(name);
                s.gcall.bind(py).call1((c.func, c.cu, c.sg, c.wg[0], c.wg[1], c.wg[2], c.active, c.pc, ws))
            };
            let ns = t0.elapsed().as_nanos() as u64;
            let r = r.map_err(|e| py_error(py, e))?;
            let (lat, busy) =
                if r.is_none() { (-1i64, -1i64) } else { r.extract::<(i64, i64)>().map_err(|e| py_error(py, e))? };
            drop(r);
            let mut crc = s.t.crc;
            if let Some(op) = s.ops.get_mut(c.func as usize).and_then(|o| o.as_mut()) {
                for p in op.ports.iter_mut().filter(|p| p.at == 0) {
                    let r = regs(0);
                    let b = p.buf.bytes();
                    let word = |i: usize| u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
                    if c.active & full == full {
                        for (i, d) in dst.iter_mut().take(ws as usize * r).enumerate() {
                            *d = word(i);
                        }
                    } else {
                        // Inactive lanes keep their registers.
                        for (lane, d) in dst.chunks_mut(r.max(1)).take(ws as usize).enumerate() {
                            if c.active >> lane & 1 == 1 {
                                for (j, x) in d.iter_mut().enumerate() {
                                    *x = word(lane * r + j);
                                }
                            }
                        }
                    }
                    crc = crc32(crc, &b[..p.nbytes]);
                }
                for i in 0..op.ports.len() {
                    if op.ports[i].buf.escaped(py) {
                        let fresh = s.escaped.bind(py).call1((c.func, i, -1i64)).map_err(|e| py_error(py, e))?;
                        op.ports[i].buf.replace(py, &fresh).map_err(|e| py_error(py, e))?;
                    }
                }
            }
            s.t.crc = crc;
            s.t.record(py, s.rt.bind(py), ns).map_err(|e| py_error(py, e))?;
            let opt = |v: i64| (v >= 0).then(|| v.min(u32::MAX as i64) as u32);
            Ok(SgReply { latency: opt(lat), busy: opt(busy) })
        })
    }

    fn report(&self) -> Option<serde_json::Value> {
        let s = self.0.lock().ok()?;
        summary(&s.rt, &s.t)
    }
}

// --------------------------------------------------------------- provider

/// The core's view of a `simpipe.hw` provider object.
pub(crate) struct PyUnitProvider {
    obj: Py<PyAny>,
    /// GPU runtimes by unit name: one per device, shared by its CUs.
    gpu: Mutex<HashMap<String, Arc<Mutex<GpuShared>>>>,
    /// The device's SG size (for `"sg"` port dimensions).
    sg_size: u32,
}

impl PyUnitProvider {
    pub(crate) fn new(obj: Py<PyAny>, sg_size: u32) -> PyUnitProvider {
        PyUnitProvider { obj, gpu: Mutex::new(HashMap::new()), sg_size }
    }
}

impl UnitProvider for PyUnitProvider {
    fn cpu_unit(&self, u: &CustomUnit, core: u32) -> SimResult<Box<dyn CustomUnitImpl>> {
        if !u.impl_.starts_with("python:") {
            return simpipe_core::ext::builtin_cpu_unit(u, core);
        }
        Python::attach(|py| CpuUnitPy::bind(py, &self.obj, u, core).map_err(|e| plan_err(e, py, &u.name)))
            .map(|x| Box::new(x) as Box<dyn CustomUnitImpl>)
    }

    fn gpu_unit(&self, u: &GpuCustomUnit, cu: u32) -> SimResult<Box<dyn GpuUnitImpl>> {
        if !u.impl_.starts_with("python:") {
            return simpipe_core::ext::builtin_gpu_unit(u, cu);
        }
        let mut cache = self.gpu.lock().map_err(|_| SimError::Other("simpipe.hw: poisoned".into()))?;
        if let Some(s) = cache.get(&u.name) {
            return Ok(Box::new(GpuUnitPy(Arc::clone(s))));
        }
        let shared = Python::attach(|py| {
            GpuShared::bind(py, &self.obj, u, cu, self.sg_size).map_err(|e| plan_err(e, py, &u.name))
        })?;
        let s = Arc::new(Mutex::new(shared));
        cache.insert(u.name.clone(), Arc::clone(&s));
        Ok(Box::new(GpuUnitPy(s)))
    }
}

// ------------------------------------------------- test and benchmark hook

/// A flat guest memory per hardware thread, for [`CpuUnitDriver`].
struct FlatMemory<'a>(&'a mut [u8]);

impl UnitMemory for FlatMemory<'_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), u64> {
        let a = usize::try_from(addr).map_err(|_| addr)?;
        let src = a.checked_add(out.len()).and_then(|e| self.0.get(a..e)).ok_or(addr)?;
        out.copy_from_slice(src);
        Ok(())
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), u64> {
        let a = usize::try_from(addr).map_err(|_| addr)?;
        let dst = a.checked_add(data.len()).and_then(|e| self.0.get_mut(a..e)).ok_or(addr)?;
        dst.copy_from_slice(data);
        Ok(())
    }
}

/// A CPU unit driven directly, with a flat memory per hardware thread, as
/// the engine drives it (the GIL released between calls). For the tests
/// and the benchmark of `simpipe.hw`; not part of the API.
#[pyclass(module = "simpipe._core", name = "_CpuUnitDriver")]
pub(crate) struct CpuUnitDriver {
    unit: Mutex<DriverState>,
}

/// The driven unit and every hardware thread's memory.
type DriverState = (Box<dyn CustomUnitImpl>, Vec<Vec<u8>>);

fn driver_err(e: String) -> PyErr {
    PyRuntimeError::new_err(e)
}

#[pymethods]
impl CpuUnitDriver {
    /// Bind unit `unit_json` (a `custom.units` entry) of core `core` with
    /// `provider`; every hardware thread gets `mem_bytes` of memory.
    #[new]
    #[pyo3(signature = (provider, unit_json, core=0, harts=1, mem_bytes=1 << 20))]
    fn new(provider: Bound<'_, PyAny>, unit_json: &str, core: u32, harts: usize, mem_bytes: usize) -> PyResult<Self> {
        let u: CustomUnit = serde_json::from_str(unit_json).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let p = PyUnitProvider::new(provider.unbind(), 32);
        let unit = p.cpu_unit(&u, core).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(CpuUnitDriver { unit: Mutex::new((unit, vec![vec![0u8; mem_bytes]; harts.max(1)])) })
    }

    /// One call: returns (rd, latency or None, busy or None, mem_bytes).
    #[pyo3(signature = (func, rs1=0, rs2=0, args=None, hart=0, pc=0))]
    #[allow(clippy::too_many_arguments)]
    fn call(
        &self,
        py: Python<'_>,
        func: u8,
        rs1: u64,
        rs2: u64,
        args: Option<Vec<u64>>,
        hart: u32,
        pc: u64,
    ) -> PyResult<(u64, Option<u32>, Option<u32>, u64)> {
        let mut a = [0u64; 8];
        for (d, s) in a.iter_mut().zip(args.unwrap_or_default()) {
            *d = s;
        }
        let c = CxCall { func, rs1, rs2, args: a, core: 0, hart, pc, seq: 0 };
        py.detach(|| {
            let mut g = self.unit.lock().map_err(|_| driver_err("poisoned".into()))?;
            let (unit, mems) = &mut *g;
            let mem = mems.get_mut(hart as usize).ok_or_else(|| driver_err(format!("no hart {hart}")))?;
            let r = unit.call(&c, &mut FlatMemory(mem)).map_err(driver_err)?;
            Ok((r.rd, r.latency, r.busy, r.mem_bytes))
        })
    }

    /// Complete hart `hart`'s queued operations.
    fn flush(&self, py: Python<'_>, hart: u32) -> PyResult<()> {
        py.detach(|| {
            let mut g = self.unit.lock().map_err(|_| driver_err("poisoned".into()))?;
            let (unit, mems) = &mut *g;
            let mem = mems.get_mut(hart as usize).ok_or_else(|| driver_err(format!("no hart {hart}")))?;
            unit.flush(hart, &mut FlatMemory(mem)).map_err(driver_err)
        })
    }

    /// `n` calls of the same operation; returns the host nanoseconds per
    /// call (gather, Python call, scatter, checks).
    #[pyo3(signature = (n, func, rs1=0, rs2=0, args=None, hart=0))]
    #[allow(clippy::too_many_arguments)]
    fn bench(
        &self,
        py: Python<'_>,
        n: u64,
        func: u8,
        rs1: u64,
        rs2: u64,
        args: Option<Vec<u64>>,
        hart: u32,
    ) -> PyResult<f64> {
        let mut a = [0u64; 8];
        for (d, s) in a.iter_mut().zip(args.unwrap_or_default()) {
            *d = s;
        }
        py.detach(|| {
            let mut g = self.unit.lock().map_err(|_| driver_err("poisoned".into()))?;
            let (unit, mems) = &mut *g;
            let mem = mems.get_mut(hart as usize).ok_or_else(|| driver_err(format!("no hart {hart}")))?;
            let t0 = Instant::now();
            for i in 0..n {
                let c = CxCall { func, rs1, rs2, args: a, core: 0, hart, pc: 0, seq: i };
                unit.call(&c, &mut FlatMemory(mem)).map_err(driver_err)?;
            }
            unit.flush(hart, &mut FlatMemory(mem)).map_err(driver_err)?;
            Ok(t0.elapsed().as_nanos() as f64 / n.max(1) as f64)
        })
    }

    /// Bytes of hart `hart`'s memory.
    #[pyo3(signature = (addr, n, hart=0))]
    fn read<'py>(&self, py: Python<'py>, addr: usize, n: usize, hart: usize) -> PyResult<Bound<'py, PyBytes>> {
        let g = self.unit.lock().map_err(|_| driver_err("poisoned".into()))?;
        let m = g.1.get(hart).ok_or_else(|| driver_err(format!("no hart {hart}")))?;
        let b = addr.checked_add(n).and_then(|e| m.get(addr..e)).ok_or_else(|| driver_err("out of range".into()))?;
        Ok(PyBytes::new(py, b))
    }

    /// Write bytes into hart `hart`'s memory.
    #[pyo3(signature = (addr, data, hart=0))]
    fn write(&self, addr: usize, data: &[u8], hart: usize) -> PyResult<()> {
        let mut g = self.unit.lock().map_err(|_| driver_err("poisoned".into()))?;
        let m = g.1.get_mut(hart).ok_or_else(|| driver_err(format!("no hart {hart}")))?;
        let d = addr
            .checked_add(data.len())
            .and_then(|e| m.get_mut(addr..e))
            .ok_or_else(|| driver_err("out of range".into()))?;
        d.copy_from_slice(data);
        Ok(())
    }

    /// The unit's summary for `stats["python_components"]` (JSON), if any.
    fn report(&self, py: Python<'_>) -> PyResult<Option<String>> {
        py.detach(|| {
            let g = self.unit.lock().map_err(|_| driver_err("poisoned".into()))?;
            Ok(g.0.report().map(|v| v.to_string()))
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CpuUnitDriver>()
}
