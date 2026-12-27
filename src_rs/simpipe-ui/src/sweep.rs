//! Parameter sweeps run on background threads.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;

use simpipe_core::config::SimConfig;

use crate::worker::Source;

#[derive(Clone, Debug)]
pub struct SweepPoint {
    pub value: String,
    pub x: Option<f64>,
    pub ipc: f64,
    pub cycles: u64,
    pub insts: u64,
    pub branch_mpki: f64,
    pub l1d_miss: f64,
    pub l2_miss: f64,
    pub load_latency: f64,
    pub error: Option<String>,
}

pub const METRICS: [&str; 6] = ["IPC", "cycles", "branch MPKI", "L1D miss rate", "L2 miss rate", "avg load latency"];

impl SweepPoint {
    pub fn metric(&self, i: usize) -> f64 {
        match i {
            0 => self.ipc,
            1 => self.cycles as f64,
            2 => self.branch_mpki,
            3 => self.l1d_miss,
            4 => self.l2_miss,
            _ => self.load_latency,
        }
    }
}

pub struct SweepState {
    pub path: String,
    pub values: String,
    pub max_insts: u64,
    pub metric: usize,
    pub metric2: Option<usize>,
    pub running: bool,
    pub total: usize,
    pub results: Vec<Option<SweepPoint>>,
    /// The last sweep was cancelled before every point finished.
    pub cancelled: bool,
    rx: Option<Receiver<(usize, SweepPoint)>>,
    /// Set to stop the sweep's threads.
    cancel: Arc<AtomicBool>,
    /// Sweep threads still running (they stop soon after a cancel).
    live: Arc<AtomicUsize>,
}

impl Default for SweepState {
    fn default() -> Self {
        SweepState {
            path: "ooo.rob_size".into(),
            values: "16, 32, 64, 128, 192, 256, 512".into(),
            max_insts: 2_000_000,
            metric: 0,
            metric2: None,
            running: false,
            total: 0,
            results: Vec::new(),
            cancelled: false,
            rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            live: Arc::new(AtomicUsize::new(0)),
        }
    }
}

/// Split a value list: commas or whitespace; `a..b..step` expands numeric ranges.
pub fn parse_values(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    for tok in s.split([',', ';']).flat_map(|t| t.split_whitespace()).filter(|t| !t.is_empty()) {
        let parts: Vec<&str> = tok.split("..").collect();
        if parts.len() >= 2 {
            if let (Ok(a), Ok(b)) = (parts[0].parse::<i64>(), parts[1].parse::<i64>()) {
                let step = parts.get(2).and_then(|x| x.parse::<i64>().ok()).unwrap_or(1).max(1);
                let mut v = a;
                while v <= b && out.len() < 4096 {
                    out.push(v.to_string());
                    v += step;
                }
                continue;
            }
        }
        out.push(tok.to_string());
    }
    out
}

impl SweepState {
    pub fn start(&mut self, base: SimConfig, source: Source) {
        let values = parse_values(&self.values);
        if values.is_empty() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.total = values.len();
        self.results = vec![None; values.len()];
        self.running = true;
        self.cancelled = false;
        // A fresh flag: threads of a cancelled sweep keep theirs.
        self.cancel = Arc::new(AtomicBool::new(false));
        let path = self.path.clone();
        let max_insts = self.max_insts;
        let values = Arc::new(values);
        let next = Arc::new(AtomicUsize::new(0));
        let threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8).min(values.len());
        let tx = Arc::new(Mutex::new(tx));
        for _ in 0..threads {
            let (values, next, tx, base, source, path) =
                (values.clone(), next.clone(), tx.clone(), base.clone(), source.clone(), path.clone());
            let cancel = self.cancel.clone();
            self.live.fetch_add(1, Ordering::SeqCst);
            let live = LiveThread(self.live.clone());
            thread::spawn(move || {
                let _live = live;
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= values.len() || cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let v = &values[i];
                    let Some(p) = run_point(&base, &source, &path, v, max_insts, &cancel) else { break };
                    if tx.lock().unwrap_or_else(|e| e.into_inner()).send((i, p)).is_err() {
                        break;
                    }
                }
            });
        }
    }

    /// Stop a running sweep: the points done so far stay, the others are
    /// abandoned (their simulations stop within a step).
    pub fn cancel(&mut self) {
        if !self.running {
            return;
        }
        self.poll();
        self.cancel.store(true, Ordering::Relaxed);
        self.running = false;
        self.cancelled = self.results.iter().any(|r| r.is_none());
        self.rx = None;
    }

    /// Sweep threads still running.
    pub fn live_threads(&self) -> usize {
        self.live.load(Ordering::SeqCst)
    }

    pub fn poll(&mut self) {
        let Some(rx) = &self.rx else { return };
        while let Ok((i, p)) = rx.try_recv() {
            if i < self.results.len() {
                self.results[i] = Some(p);
            }
        }
        if self.results.iter().all(|r| r.is_some()) {
            self.running = false;
            self.rx = None;
        }
    }

    pub fn csv(&self) -> String {
        let mut s =
            format!("{},ipc,cycles,insts,branch_mpki,l1d_miss_rate,l2_miss_rate,avg_load_latency,error\n", self.path);
        for p in self.results.iter().flatten() {
            s.push_str(&format!(
                "{},{:.5},{},{},{:.4},{:.5},{:.5},{:.2},{}\n",
                p.value,
                p.ipc,
                p.cycles,
                p.insts,
                p.branch_mpki,
                p.l1d_miss,
                p.l2_miss,
                p.load_latency,
                p.error.clone().unwrap_or_default().replace(',', ";")
            ));
        }
        s
    }
}

/// Counts a sweep thread as live until it ends, however it ends.
struct LiveThread(Arc<AtomicUsize>);

impl Drop for LiveThread {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Build a simulation with `build` and run it to the end, in steps so that
/// setting `cancel` stops it within one; `None` once cancelled. A panic in
/// the simulator fails the run with an error instead of ending the thread
/// (which would leave its caller waiting forever).
pub(crate) fn run_cancellable(
    cancel: &AtomicBool,
    build: impl FnOnce() -> Result<simpipe_core::sim::Simulation, String>,
) -> Option<Result<simpipe_core::stats::SimStats, String>> {
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut sim = build()?;
        while sim.run_step().map_err(|e| e.to_string())? {
            if cancel.load(Ordering::Relaxed) {
                return Err(String::new());
            }
        }
        Ok(sim.stats())
    }))
    .unwrap_or_else(|p| Err(format!("internal error: {}", crate::worker::panic_text(&*p))));
    (!cancel.load(Ordering::Relaxed)).then_some(r)
}

/// Run one point of the sweep; `None` if it was cancelled.
fn run_point(
    base: &SimConfig,
    source: &Source,
    path: &str,
    value: &str,
    max_insts: u64,
    cancel: &AtomicBool,
) -> Option<SweepPoint> {
    let mut pt = SweepPoint {
        value: value.to_string(),
        x: value.parse::<f64>().ok(),
        ipc: 0.0,
        cycles: 0,
        insts: 0,
        branch_mpki: 0.0,
        l1d_miss: 0.0,
        l2_miss: 0.0,
        load_latency: 0.0,
        error: None,
    };
    let mut cfg = base.clone();
    cfg.sim.pipeview_capacity = 0;
    cfg.sim.profile = false;
    cfg.sim.sample_interval = 0;
    cfg.sim.echo_stdout = false;
    if max_insts > 0 {
        cfg.sim.max_insts = max_insts;
    }
    let r = run_cancellable(cancel, || {
        #[cfg(test)]
        if value == tests::PANIC_VALUE {
            panic!("a test panic");
        }
        cfg.set(path, value).map_err(|e| e.to_string())?;
        source.build(cfg)
    })?;
    match r {
        Ok(st) => {
            // Over all cores, like `simpipe sweep`.
            let mr = |n: &str| st.level_miss_rate(n).unwrap_or(0.0);
            pt.ipc = st.ipc;
            pt.cycles = st.cycles;
            pt.insts = st.insts;
            pt.branch_mpki = st.branch_mpki();
            pt.l1d_miss = mr("l1d");
            pt.l2_miss = mr("l2");
            pt.load_latency = st.all_cores().avg_load_latency;
        }
        Err(e) => pt.error = Some(e),
    }
    Some(pt)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cancel stops every thread of a sweep of long runs within moments,
    /// and keeps nothing it did not finish.
    #[test]
    fn a_cancelled_sweep_stops_its_threads() {
        let src = ".text\n_start:\n  li t0, 0\n  li t1, 2000000000\n1:\n  addi t0, t0, 1\n  blt t0, t1, 1b\n  li a7, 93\n  ecall\n";
        let source = Source::Program {
            prog: simpipe_core::sim::Program::RiscvAsm(src.into()),
            name: "long".into(),
            args: vec![],
            io: Default::default(),
        };
        let mut s = SweepState { values: "16, 32, 64, 128".into(), max_insts: 0, ..Default::default() };
        s.start(simpipe_core::config::preset("ooo-small").unwrap(), source);
        assert!(s.running);
        std::thread::sleep(std::time::Duration::from_millis(200));
        s.cancel();
        assert!(!s.running);
        assert!(s.cancelled);
        let t0 = std::time::Instant::now();
        while s.live_threads() > 0 && t0.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(s.live_threads(), 0, "threads still running {:?} after the cancel", t0.elapsed());
        assert!(t0.elapsed() < std::time::Duration::from_secs(5));
        assert!(s.results.iter().all(|r| r.is_none()), "no point of a two-billion-iteration loop finished");
        s.poll();
    }

    /// The sweep value whose point panics (tests only).
    pub(super) const PANIC_VALUE: &str = "panic-in-test";

    /// A point whose run panics fails with an error; the sweep finishes
    /// and its threads end.
    #[test]
    fn a_panicking_point_fails_and_the_sweep_finishes() {
        let source = Source::Program {
            prog: simpipe_core::sim::Program::RiscvAsm(".text\n_start:\n  li a7, 93\n  ecall\n".into()),
            name: "exit".into(),
            args: vec![],
            io: Default::default(),
        };
        let mut s = SweepState { values: format!("32, {PANIC_VALUE}, 64"), ..Default::default() };
        s.start(simpipe_core::config::preset("ooo-small").unwrap(), source);
        let t0 = std::time::Instant::now();
        while s.running && t0.elapsed() < std::time::Duration::from_secs(30) {
            s.poll();
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(!s.running, "the sweep never finished");
        let errs: Vec<_> = s.results.iter().map(|r| r.as_ref().unwrap().error.clone()).collect();
        assert_eq!(errs[0], None);
        assert!(errs[1].as_deref().unwrap_or_default().contains("internal error: a test panic"), "{errs:?}");
        assert_eq!(errs[2], None);
        while s.live_threads() > 0 && t0.elapsed() < std::time::Duration::from_secs(30) {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(s.live_threads(), 0);
    }

    #[test]
    fn value_lists() {
        assert_eq!(parse_values("1, 2,3"), vec!["1", "2", "3"]);
        assert_eq!(parse_values("16..64..16"), vec!["16", "32", "48", "64"]);
        assert_eq!(parse_values("gshare tage"), vec!["gshare", "tage"]);
        assert!(parse_values("").is_empty());
    }
}
