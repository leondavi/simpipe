//! Parameter sweeps run on background threads.

use std::sync::atomic::{AtomicUsize, Ordering};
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
    rx: Option<Receiver<(usize, SweepPoint)>>,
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
            rx: None,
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
        let path = self.path.clone();
        let max_insts = self.max_insts;
        let values = Arc::new(values);
        let next = Arc::new(AtomicUsize::new(0));
        let threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8).min(values.len());
        let tx = Arc::new(Mutex::new(tx));
        for _ in 0..threads {
            let (values, next, tx, base, source, path) =
                (values.clone(), next.clone(), tx.clone(), base.clone(), source.clone(), path.clone());
            thread::spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= values.len() {
                    break;
                }
                let v = &values[i];
                let p = run_point(&base, &source, &path, v, max_insts);
                if tx.lock().unwrap().send((i, p)).is_err() {
                    break;
                }
            });
        }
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

fn run_point(base: &SimConfig, source: &Source, path: &str, value: &str, max_insts: u64) -> SweepPoint {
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
    let r = cfg
        .set(path, value)
        .map_err(|e| e.to_string())
        .and_then(|_| source.build(cfg))
        .and_then(|mut sim| sim.run().map_err(|e| e.to_string()));
    match r {
        Ok(st) => {
            let mr = |n: &str| st.caches.iter().find(|c| c.name.starts_with(n)).map(|c| c.miss_rate).unwrap_or(0.0);
            pt.ipc = st.ipc;
            pt.cycles = st.cycles;
            pt.insts = st.insts;
            pt.branch_mpki = st.cores.first().map(|c| c.branch_mpki).unwrap_or(0.0);
            pt.l1d_miss = mr("l1d");
            pt.l2_miss = mr("l2");
            pt.load_latency = st.cores.first().map(|c| c.avg_load_latency).unwrap_or(0.0);
        }
        Err(e) => pt.error = Some(e),
    }
    pt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_lists() {
        assert_eq!(parse_values("1, 2,3"), vec!["1", "2", "3"]);
        assert_eq!(parse_values("16..64..16"), vec!["16", "32", "48", "64"]);
        assert_eq!(parse_values("gshare tage"), vec!["gshare", "tage"]);
        assert!(parse_values("").is_empty());
    }
}
