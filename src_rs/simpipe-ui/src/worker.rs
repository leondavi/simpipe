//! Background simulation worker. The UI thread never touches a
//! `Simulation` directly: it sends [`Cmd`]s and receives [`Event`]s.

use std::collections::BTreeMap;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::thread;
use std::time::{Duration, Instant};

use simpipe_core::config::SimConfig;
use simpipe_core::gpu::{Gpu, GpuConfig, LaunchStats};
use simpipe_core::isa::RegValue;
use simpipe_core::pipeview::PipeRecord;
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;

/// What to simulate on the CPU.
#[derive(Clone, Debug)]
pub enum Source {
    Program { prog: Program, name: String, args: Vec<String> },
    Trace { path: String },
}

impl Source {
    pub fn name(&self) -> String {
        match self {
            Source::Program { name, .. } => name.clone(),
            Source::Trace { path } => {
                std::path::Path::new(path).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or(path.clone())
            }
        }
    }

    pub fn build(&self, cfg: SimConfig) -> Result<Simulation, String> {
        match self {
            Source::Program { prog, args, .. } => Simulation::new(cfg, prog, args).map_err(|e| e.to_string()),
            Source::Trace { path } => Simulation::from_trace_path(cfg, path, 0).map_err(|e| e.to_string()),
        }
    }
}

/// Element type of a GPU buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufType {
    F32,
    U32,
    I32,
}

impl BufType {
    pub const ALL: [BufType; 3] = [BufType::F32, BufType::U32, BufType::I32];
    pub fn name(self) -> &'static str {
        match self {
            BufType::F32 => "f32",
            BufType::U32 => "u32",
            BufType::I32 => "i32",
        }
    }
}

/// A GPU buffer argument: type, element count and initializer
/// (`zero`, `iota`, `rand`, `ones` or a constant).
#[derive(Clone, Debug, PartialEq)]
pub struct BufSpec {
    pub ty: BufType,
    pub count: usize,
    pub init: String,
}

impl BufSpec {
    /// Produce the initial raw 32-bit words. `idx` (the parameter slot)
    /// seeds random initializers so different buffers get different data.
    pub fn initial_words(&self, idx: usize) -> Result<Vec<u32>, String> {
        let mut rng =
            0x1234_5678u32 ^ (self.count as u32).wrapping_mul(2654435761) ^ (idx as u32 + 1).wrapping_mul(0x9E37_79B9);
        let init = self.init.trim().to_lowercase();
        let constant = match init.as_str() {
            "zero" | "iota" | "rand" | "ones" => None,
            other => Some(other.to_string()),
        };
        let mut out = Vec::with_capacity(self.count);
        for i in 0..self.count {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let w = match (&constant, self.ty) {
                (None, t) => match (init.as_str(), t) {
                    ("zero", _) => 0,
                    ("iota", BufType::F32) => (i as f32).to_bits(),
                    ("iota", _) => i as u32,
                    ("ones", BufType::F32) => 1.0f32.to_bits(),
                    ("ones", _) => 1,
                    ("rand", BufType::F32) => ((rng % 10000) as f32 / 10000.0).to_bits(),
                    (_, _) => rng % 1000,
                },
                (Some(c), BufType::F32) => {
                    c.parse::<f32>().map_err(|_| format!("bad f32 initializer `{c}`"))?.to_bits()
                }
                (Some(c), BufType::U32) => c.parse::<u32>().map_err(|_| format!("bad u32 initializer `{c}`"))?,
                (Some(c), BufType::I32) => c.parse::<i32>().map_err(|_| format!("bad i32 initializer `{c}`"))? as u32,
            };
            out.push(w);
        }
        Ok(out)
    }
}

/// Parse a scalar kernel parameter: integer (decimal/hex/negative) or f32 (contains `.` or `e`).
pub fn parse_scalar(s: &str) -> Result<u32, String> {
    let t = s.trim();
    if let Some(h) = t.strip_prefix("0x") {
        return u32::from_str_radix(h, 16).map_err(|_| format!("bad hex scalar `{t}`"));
    }
    if t.contains('.') || t.contains('e') || t.ends_with('f') {
        return t
            .trim_end_matches('f')
            .parse::<f32>()
            .map(|f| f.to_bits())
            .map_err(|_| format!("bad float scalar `{t}`"));
    }
    t.parse::<i64>().map(|v| v as u32).map_err(|_| format!("bad scalar `{t}`"))
}

pub enum Cmd {
    Load {
        source: Source,
        cfg: Box<SimConfig>,
    },
    Run,
    Pause,
    Step(u64),
    Reset,
    /// Target simulated cycles per second (0 = as fast as possible).
    SetSpeed(u64),
    /// Disassembly focus for the Code view (None = follow the PC).
    SetCodeFocus(Option<u64>),
    Kanata,
    GpuLaunch {
        cfg: Box<GpuConfig>,
        source: String,
        grid: [u32; 3],
        block: [u32; 3],
        buffers: Vec<BufSpec>,
        scalars: Vec<u32>,
    },
}

#[derive(Clone)]
pub struct Snapshot {
    pub stats: SimStats,
    pub pipeview: Vec<PipeRecord>,
    pub output: String,
    pub regs: Vec<RegValue>,
    pub pc: u64,
    pub code: Vec<(u64, String)>,
    pub hot: Vec<(u64, String)>,
    pub running: bool,
    pub done: bool,
    pub cycle: u64,
}

pub struct GpuResult {
    pub stats: LaunchStats,
    pub buffers: Vec<(BufSpec, Vec<u32>)>,
}

pub enum Event {
    Loaded {
        name: String,
        symbols: BTreeMap<u64, String>,
    },
    /// A user-facing notice (shown as a toast).
    Notice(String),
    Snapshot(Box<Snapshot>),
    Log(String),
    Error(String),
    Kanata(String),
    GpuDone(Box<GpuResult>),
    GpuError(String),
}

pub struct WorkerHandle {
    pub tx: Sender<Cmd>,
    pub rx: Receiver<Event>,
}

pub fn spawn(repaint: impl Fn() + Send + Sync + 'static) -> WorkerHandle {
    let (tx, crx) = mpsc::channel::<Cmd>();
    let (etx, rx) = mpsc::channel::<Event>();
    thread::Builder::new()
        .name("simpipe-worker".into())
        .spawn(move || Worker::new(etx, std::sync::Arc::new(repaint)).run(crx))
        .expect("spawn worker thread");
    WorkerHandle { tx, rx }
}

type Repaint = std::sync::Arc<dyn Fn() + Send + Sync>;

struct Worker {
    tx: Sender<Event>,
    repaint: Repaint,
    sim: Option<Simulation>,
    source: Option<Source>,
    cfg: Option<SimConfig>,
    running: bool,
    speed: u64,
    focus: Option<u64>,
    last_snapshot: Instant,
    chunk: u64,
}

impl Worker {
    fn repaint_handle(&self) -> impl Fn() + Send + 'static {
        let r = self.repaint.clone();
        move || r()
    }

    fn new(tx: Sender<Event>, repaint: Repaint) -> Self {
        Worker {
            tx,
            repaint,
            sim: None,
            source: None,
            cfg: None,
            running: false,
            speed: 0,
            focus: None,
            last_snapshot: Instant::now(),
            chunk: 20_000,
        }
    }

    fn send(&self, e: Event) {
        let _ = self.tx.send(e);
        (self.repaint)();
    }

    fn run(mut self, rx: Receiver<Cmd>) {
        loop {
            // Block while idle; poll while running.
            let cmd = if self.running {
                match rx.try_recv() {
                    Ok(c) => Some(c),
                    Err(mpsc::TryRecvError::Empty) => None,
                    Err(mpsc::TryRecvError::Disconnected) => return,
                }
            } else {
                match rx.recv_timeout(Duration::from_millis(250)) {
                    Ok(c) => Some(c),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            };
            if let Some(c) = cmd {
                self.handle(c);
                continue;
            }
            if self.running {
                self.advance();
            }
        }
    }

    fn handle(&mut self, c: Cmd) {
        match c {
            Cmd::Load { source, cfg } => {
                self.running = false;
                self.source = Some(source);
                self.cfg = Some(*cfg);
                self.rebuild();
            }
            Cmd::Reset => {
                self.running = false;
                self.rebuild();
            }
            Cmd::Run => {
                // Run after the program finished means "run again".
                if self.sim.as_ref().map(|s| s.is_done()).unwrap_or(true) {
                    self.rebuild();
                }
                if self.sim.is_some() {
                    self.running = true;
                    self.snapshot();
                }
            }
            Cmd::Pause => {
                self.running = false;
                self.snapshot();
            }
            Cmd::Step(n) => {
                self.running = false;
                if self.sim.as_ref().map(|s| s.is_done()).unwrap_or(false) {
                    self.send(Event::Notice("The program has finished. Press Run to run it again.".into()));
                } else {
                    self.step(n);
                }
                self.snapshot();
            }
            Cmd::SetSpeed(s) => self.speed = s,
            Cmd::SetCodeFocus(f) => {
                self.focus = f;
                if !self.running {
                    self.snapshot();
                }
            }
            Cmd::Kanata => {
                if let Some(sim) = self.sim.as_mut() {
                    let k = sim.kanata(0);
                    self.send(Event::Kanata(k));
                }
            }
            Cmd::GpuLaunch { cfg, source, grid, block, buffers, scalars } => {
                // GPU launches run on their own thread so CPU commands stay responsive.
                let tx = self.tx.clone();
                let repaint = self.repaint_handle();
                thread::Builder::new()
                    .name("simpipe-gpu".into())
                    .spawn(move || {
                        let r = gpu_launch(*cfg, &source, grid, block, &buffers, &scalars);
                        let _ = tx.send(match r {
                            Ok(res) => Event::GpuDone(Box::new(res)),
                            Err(e) => Event::GpuError(e),
                        });
                        repaint();
                    })
                    .expect("spawn gpu thread");
            }
        }
    }

    fn rebuild(&mut self) {
        let (Some(src), Some(cfg)) = (self.source.clone(), self.cfg.clone()) else { return };
        let t = Instant::now();
        match src.build(cfg) {
            Ok(sim) => {
                let symbols = sim.symbols.clone();
                self.sim = Some(sim);
                self.send(Event::Loaded { name: src.name(), symbols });
                self.send(Event::Log(format!("loaded {} in {:.0} ms", src.name(), t.elapsed().as_secs_f64() * 1e3)));
                self.snapshot();
            }
            Err(e) => {
                self.sim = None;
                self.send(Event::Error(format!("cannot load {}: {e}", src.name())));
            }
        }
    }

    fn step(&mut self, n: u64) {
        let Some(sim) = self.sim.as_mut() else { return };
        if let Err(e) = sim.step(n) {
            self.running = false;
            self.send(Event::Error(e.to_string()));
        }
    }

    fn advance(&mut self) {
        let target = Duration::from_millis(40);
        let t0 = Instant::now();
        let chunk = if self.speed > 0 { (self.speed / 25).max(1) } else { self.chunk };
        self.step(chunk);
        let dt = t0.elapsed();
        if self.speed == 0 {
            // Adapt the chunk so each slice takes ~40 ms of host time.
            let ratio = target.as_secs_f64() / dt.as_secs_f64().max(1e-5);
            self.chunk = ((self.chunk as f64) * ratio.clamp(0.25, 4.0)).clamp(1_000.0, 50_000_000.0) as u64;
        } else if dt < target {
            thread::sleep(target - dt);
        }
        let done = self.sim.as_ref().map(|s| s.is_done()).unwrap_or(true);
        if done {
            self.running = false;
            if let Some(sim) = self.sim.as_mut() {
                let st = sim.stats();
                self.send(Event::Log(format!(
                    "stopped: {} after {} cycles, {} instructions (IPC {:.3})",
                    st.stop_reason, st.cycles, st.insts, st.ipc
                )));
            }
        }
        if done || self.last_snapshot.elapsed() >= Duration::from_millis(70) {
            self.snapshot();
        }
    }

    fn snapshot(&mut self) {
        let running = self.running;
        let focus = self.focus;
        let Some(sim) = self.sim.as_mut() else { return };
        let stats = sim.stats();
        let pc = sim.pc(0, 0);
        let center = focus.unwrap_or(pc);
        // Start the listing at the enclosing symbol when it is close, so that
        // variable-length encodings stay aligned.
        let start = match sim.symbols.range(..=center).next_back() {
            Some((&a, _)) if center - a <= 96 => a,
            _ => center,
        };
        let code = sim.disasm(start, 48);
        let hot: Vec<(u64, String)> = stats
            .profile
            .iter()
            .take(40)
            .map(|p| (p.pc, sim.disasm(p.pc, 1).first().map(|d| d.1.clone()).unwrap_or_default()))
            .collect();
        let snap = Snapshot {
            cycle: sim.now,
            done: sim.is_done(),
            pipeview: sim.pipeview(0),
            output: sim.output(),
            regs: sim.regs(0, 0),
            pc,
            code,
            hot,
            running,
            stats,
        };
        self.last_snapshot = Instant::now();
        self.send(Event::Snapshot(Box::new(snap)));
    }
}

fn gpu_launch(
    cfg: GpuConfig,
    source: &str,
    grid: [u32; 3],
    block: [u32; 3],
    buffers: &[BufSpec],
    scalars: &[u32],
) -> Result<GpuResult, String> {
    let k = Gpu::assemble(source).map_err(|e| e.to_string())?;
    let mut gpu = Gpu::new(cfg).map_err(|e| e.to_string())?;
    let mut params = Vec::new();
    let mut addrs = Vec::new();
    for (i, b) in buffers.iter().enumerate() {
        let words = b.initial_words(i)?;
        let addr = gpu.alloc(4 * b.count.max(1) as u64);
        gpu.write_u32s(addr, &words);
        params.push(addr as u32);
        addrs.push(addr);
    }
    params.extend_from_slice(scalars);
    let stats = gpu.launch(&k, grid, block, &params).map_err(|e| e.to_string())?;
    let out = buffers.iter().zip(addrs).map(|(b, a)| (b.clone(), gpu.read_u32s(a, b.count.min(1 << 16)))).collect();
    Ok(GpuResult { stats, buffers: out })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_initializers() {
        let b = BufSpec { ty: BufType::F32, count: 4, init: "iota".into() };
        let w = b.initial_words(0).unwrap();
        assert_eq!(w.iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>(), vec![0.0, 1.0, 2.0, 3.0]);
        let b = BufSpec { ty: BufType::I32, count: 3, init: "-7".into() };
        assert_eq!(b.initial_words(0).unwrap(), vec![(-7i32) as u32; 3]);
        let b = BufSpec { ty: BufType::U32, count: 2, init: "ones".into() };
        assert_eq!(b.initial_words(0).unwrap(), vec![1, 1]);
        let b = BufSpec { ty: BufType::F32, count: 100, init: "rand".into() };
        assert!(b.initial_words(0).unwrap().iter().all(|&x| (0.0..1.0).contains(&f32::from_bits(x))));
        assert!(BufSpec { ty: BufType::U32, count: 1, init: "abc".into() }.initial_words(0).is_err());
    }

    #[test]
    fn scalars() {
        assert_eq!(parse_scalar("42").unwrap(), 42);
        assert_eq!(parse_scalar("-1").unwrap(), u32::MAX);
        assert_eq!(parse_scalar("0x10").unwrap(), 16);
        assert_eq!(parse_scalar("2.5").unwrap(), 2.5f32.to_bits());
        assert!(parse_scalar("nope").is_err());
    }

    #[test]
    fn gpu_launch_vector_add() {
        let src = crate::demos::DEMOS.iter().find(|d| d.kind == crate::demos::DemoKind::Simt).unwrap().source;
        let n = 1000;
        let bufs = vec![
            BufSpec { ty: BufType::F32, count: n, init: "iota".into() },
            BufSpec { ty: BufType::F32, count: n, init: "2".into() },
            BufSpec { ty: BufType::F32, count: n, init: "zero".into() },
        ];
        let mut cfg = simpipe_core::gpu::preset("edu-tiny").unwrap();
        cfg.timeline_interval = 100;
        let r = gpu_launch(cfg, src, [8, 1, 1], [128, 1, 1], &bufs, &[n as u32]).unwrap();
        let c = &r.buffers[2].1;
        for (i, &w) in c.iter().enumerate() {
            assert_eq!(f32::from_bits(w), i as f32 + 2.0);
        }
        assert!(!r.stats.timeline.is_empty());
    }

    #[test]
    fn worker_runs_a_program() {
        let h = spawn(|| {});
        let src = Source::Program {
            prog: Program::RiscvAsm(crate::demos::DEMOS[0].source.into()),
            name: "demo".into(),
            args: vec![],
        };
        let mut cfg = simpipe_core::config::preset("ooo-small").unwrap();
        cfg.sim.pipeview_capacity = 64;
        h.tx.send(Cmd::Load { source: src, cfg: Box::new(cfg) }).unwrap();
        h.tx.send(Cmd::Run).unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut finished = false;
        while Instant::now() < deadline {
            if let Ok(Event::Snapshot(s)) = h.rx.recv_timeout(Duration::from_secs(1)) {
                if s.done {
                    assert!(s.stats.ipc > 0.0);
                    assert_eq!(s.pipeview.len(), 64);
                    finished = true;
                    break;
                }
            }
        }
        assert!(finished, "worker did not finish the demo");
    }

    #[test]
    fn random_buffers_differ_per_parameter() {
        let b = BufSpec { ty: BufType::F32, count: 64, init: "rand".into() };
        assert_ne!(b.initial_words(0).unwrap(), b.initial_words(1).unwrap());
    }

    #[test]
    fn run_after_finish_runs_again() {
        let h = spawn(|| {});
        let src = Source::Program {
            prog: Program::RiscvAsm(crate::demos::DEMOS[0].source.into()),
            name: "demo".into(),
            args: vec![],
        };
        let mut cfg = simpipe_core::config::preset("ooo-small").unwrap();
        cfg.sim.pipeview_capacity = 16;
        h.tx.send(Cmd::Load { source: src, cfg: Box::new(cfg) }).unwrap();
        let wait_done = |h: &WorkerHandle| {
            let deadline = Instant::now() + Duration::from_secs(30);
            while Instant::now() < deadline {
                if let Ok(Event::Snapshot(s)) = h.rx.recv_timeout(Duration::from_secs(1)) {
                    if s.done {
                        return Some(s.stats.insts);
                    }
                }
            }
            None
        };
        h.tx.send(Cmd::Run).unwrap();
        let first = wait_done(&h).expect("first run finishes");
        // Running a finished program rebuilds it and runs it again.
        h.tx.send(Cmd::Run).unwrap();
        let second = wait_done(&h).expect("second run finishes");
        assert_eq!(first, second);
    }
}
