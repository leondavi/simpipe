//! One live heat-map view: a scene, its counters history and the smoothed
//! heat, painted at any place and scale. The Architecture tab shows one;
//! the video finale shows a wall of them.

use std::collections::{HashMap, VecDeque};

use eframe::egui::{self, Painter, Rect};
use simpipe_core::config::SimConfig;
use simpipe_core::gpu::{GpuConfig, LaunchStats};
use simpipe_core::stats::SimStats;

use super::draw::{self, Heat, Opts};
use super::heat;
use super::layout_cpu::CpuView;
use super::layout_gpu::GpuView;
use super::metrics::{CpuCtr, CpuEval, GpuCtr, GpuEval, Reading};
use super::model::{Probe, Scene};
use super::power;

/// Seconds of history the live window spans.
pub const LIVE_SPAN: f64 = 0.3;
/// Time constant of the colour smoothing.
const TAU: f32 = 0.18;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum View {
    Cpu(CpuView),
    Gpu(GpuView),
}

#[derive(Clone, Debug, PartialEq)]
struct Key {
    view: View,
    cfg: u64,
    rect: [i32; 4],
}

#[derive(Default)]
pub struct Panel {
    pub scene: Scene,
    key: Option<Key>,
    pub heat: Heat,
    pub targets: Vec<Reading>,
    wire_targets: Vec<f32>,
    cpu_hist: VecDeque<(f64, CpuCtr)>,
    gpu_hist: VecDeque<(f64, GpuCtr)>,
    /// The CPU snapshot last taken in: (run epoch, cycle, instructions).
    cpu_seen: Option<(u64, u64, u64)>,
    /// The GPU statistics last taken in: (launch epoch, cycles).
    gpu_seen: Option<(u64, u64)>,
    /// Window counters behind the current targets.
    pub cpu_win: CpuCtr,
    pub gpu_win: GpuCtr,
    pub regs_per_thread: u32,
    pub window_cycles: u64,
    /// Targets need recomputing (new data, view or window).
    pub dirty: bool,
    /// Cumulative averages instead of the live window.
    pub whole: bool,
    /// Colour blocks by their share of power instead of utilization.
    pub power: bool,
    /// Power mode: energy of every block in the window (J) and the
    /// window's average power (W).
    pub block_energy: Vec<f64>,
    pub power_w: f64,
    /// Power mode: the window's length (s) and total energy (J).
    pub power_secs: f64,
    pub power_total_j: f64,
    /// Animation clock (seconds).
    pub clock: f32,
}

/// Keep the history short: entries older than three live spans (but at
/// least two), and at most 24.
fn trim<T>(hist: &mut VecDeque<(f64, T)>, now: f64) {
    while hist.len() > 2 && now - hist[1].0 > LIVE_SPAN * 3.0 {
        hist.pop_front();
    }
    while hist.len() > 24 {
        hist.pop_front();
    }
}

/// The newest entry of `hist` at least `LIVE_SPAN` older than the last;
/// None when the history is shorter than that (the run or launch is younger
/// than the live span: its window is the whole of it, from its start).
fn live_prev<T>(hist: &VecDeque<(f64, T)>) -> Option<&T> {
    let (t, _) = hist.back()?;
    hist.iter().rev().skip(1).find(|(pt, _)| t - pt >= LIVE_SPAN).map(|(_, c)| c)
}

impl Panel {
    /// Rebuild the scene when the view, configuration or rect changed,
    /// carrying the smoothed heat of blocks that keep their probe.
    pub fn ensure_scene(
        &mut self,
        view: View,
        cfg_hash: u64,
        rect: Rect,
        build: impl FnOnce(egui::Vec2) -> Scene,
    ) -> bool {
        let key = Key {
            view,
            cfg: cfg_hash,
            rect: [rect.left() as i32, rect.top() as i32, rect.width() as i32, rect.height() as i32],
        };
        if self.key.as_ref() == Some(&key) {
            return false;
        }
        let old: HashMap<Probe, f32> =
            self.scene.blocks.iter().zip(&self.heat.block).map(|(b, u)| (b.probe, *u)).collect();
        let mut s = build(rect.size());
        s.translate(rect.min.to_vec2());
        let mut h = Heat::default();
        h.fit(&s);
        for (i, b) in s.blocks.iter().enumerate() {
            h.block[i] = old.get(&b.probe).copied().unwrap_or(0.0);
        }
        self.scene = s;
        self.heat = h;
        self.key = Some(key);
        self.dirty = true;
        true
    }

    /// Take in the CPU snapshot of run `epoch` (a load, reset or applied
    /// configuration starts a new one) seen at `now` (seconds), if it is
    /// new. Called every frame whatever tab is open, so the live window is
    /// ready when the tab opens.
    pub fn push_cpu(&mut self, now: f64, stats: Option<&SimStats>, cycle: u64, epoch: u64) {
        let Some(st) = stats else {
            if !self.cpu_hist.is_empty() || self.cpu_seen.is_some() {
                self.cpu_hist.clear();
                self.cpu_seen = None;
                self.dirty = true;
            }
            return;
        };
        let id = (epoch, cycle, st.insts);
        if self.cpu_seen == Some(id) {
            return;
        }
        let new_run = self.cpu_seen.is_none_or(|s| s.0 != epoch);
        self.cpu_seen = Some(id);
        if new_run {
            self.cpu_hist.clear();
            self.dirty = true;
        }
        match self.cpu_hist.back() {
            // The same cycle again (a repeated snapshot): nothing elapsed.
            Some((_, c)) if c.cycles == st.cycles => return,
            Some((_, c)) if c.cycles > st.cycles => self.cpu_hist.clear(),
            _ => {}
        }
        self.cpu_hist.push_back((now, CpuCtr::from_stats(st)));
        trim(&mut self.cpu_hist, now);
        self.dirty = true;
    }

    /// Take in the statistics of GPU launch `epoch` seen at `now`, if new.
    pub fn push_gpu(&mut self, now: f64, stats: Option<&LaunchStats>, epoch: u64) {
        let Some(st) = stats else {
            if !self.gpu_hist.is_empty() || self.gpu_seen.is_some() {
                self.gpu_hist.clear();
                self.gpu_seen = None;
                self.dirty = true;
            }
            return;
        };
        let id = (epoch, st.cycles);
        if self.gpu_seen == Some(id) {
            return;
        }
        let new_launch = self.gpu_seen.is_none_or(|s| s.0 != epoch);
        self.gpu_seen = Some(id);
        if new_launch {
            self.gpu_hist.clear();
        }
        if self.gpu_hist.back().is_some_and(|(_, c)| c.cycles > st.cycles) {
            self.gpu_hist.clear();
        }
        self.gpu_hist.push_back((now, GpuCtr::from_stats(st)));
        trim(&mut self.gpu_hist, now);
        self.regs_per_thread = st.regs_per_thread;
        self.dirty = true;
    }

    /// Take in a CPU snapshot and recompute the targets (one call).
    pub fn ingest_cpu(&mut self, now: f64, cfg: &SimConfig, stats: Option<&SimStats>, cycle: u64) {
        self.push_cpu(now, stats, cycle, 0);
        self.refresh_cpu(cfg);
    }

    /// Take in GPU statistics and recompute the targets (one call).
    pub fn ingest_gpu(&mut self, now: f64, cfg: &GpuConfig, stats: Option<&LaunchStats>, epoch: u64) {
        self.push_gpu(now, stats, epoch);
        self.refresh_gpu(cfg, stats);
    }

    /// Recompute the CPU targets when new data, the view or the window
    /// changed.
    pub fn refresh_cpu(&mut self, cfg: &SimConfig) {
        if !std::mem::take(&mut self.dirty) {
            return;
        }
        let win = match self.cpu_hist.back() {
            None => CpuCtr::default(),
            Some((_, cur)) if self.whole => cur.clone(),
            Some((_, cur)) => match live_prev(&self.cpu_hist) {
                Some(p) => cur.since(p),
                None => cur.clone(),
            },
        };
        self.window_cycles = win.cycles;
        let e = CpuEval { cfg, w: &win };
        self.targets = self.scene.blocks.iter().map(|b| e.read(b.probe)).collect();
        self.wire_targets = self.scene.wires.iter().map(|w| e.read(w.probe).util).collect();
        (self.power_w, self.power_secs, self.power_total_j) =
            (win.energy.watts(), win.energy.seconds, win.energy.total());
        if self.power {
            (self.targets, self.block_energy) = power::cpu_targets(cfg, &win, &self.scene);
        }
        self.set_figures();
        // The busiest links of the interconnect stand out.
        let top = win.noc.as_ref().map(|n| n.busiest(3)).unwrap_or_default();
        for (e, w) in self.heat.emph.iter_mut().zip(&self.scene.wires) {
            *e = matches!(w.probe, Probe::NocLink(l) if top.iter().any(|x| x.0 == l as usize));
        }
        self.cpu_win = win;
    }

    /// The printed figures are the readings themselves (the colours ease
    /// towards them).
    fn set_figures(&mut self) {
        self.heat.figure.clear();
        self.heat.figure.extend(self.targets.iter().map(|t| t.util));
    }

    /// Recompute the GPU targets (`stats`: the launch's latest statistics,
    /// for the resident SGs of the window).
    pub fn refresh_gpu(&mut self, cfg: &GpuConfig, stats: Option<&LaunchStats>) {
        if !std::mem::take(&mut self.dirty) {
            return;
        }
        let mut win = match self.gpu_hist.back() {
            None => GpuCtr::default(),
            Some((_, cur)) if self.whole => cur.clone(),
            Some((_, cur)) => match live_prev(&self.gpu_hist) {
                Some(p) => cur.since(p),
                None => cur.clone(),
            },
        };
        if let (Some(st), Some((_, cur))) = (stats, self.gpu_hist.back()) {
            let from = if win.cycles == cur.cycles { 0 } else { cur.cycles.saturating_sub(win.cycles) };
            win.set_occupancy(st, from, cur.cycles);
        }
        self.window_cycles = win.cycles;
        let e = GpuEval { cfg, w: &win };
        let rpt = self.regs_per_thread;
        self.targets = self.scene.blocks.iter().map(|b| e.read(b.probe, rpt)).collect();
        self.wire_targets = self.scene.wires.iter().map(|w| e.read(w.probe, rpt).util).collect();
        (self.power_w, self.power_secs, self.power_total_j) =
            (win.energy.watts(), win.energy.seconds, win.energy.total());
        if self.power {
            (self.targets, self.block_energy) = power::gpu_targets(cfg, &win, &self.scene);
        }
        self.set_figures();
        // Compute units with nothing resident are hatched (known only with
        // a timeline).
        let sampled = stats.is_some_and(|s| !s.timeline.is_empty()) && win.cycles > 0;
        for (d, b) in self.heat.idle.iter_mut().zip(&self.scene.blocks) {
            *d = sampled && matches!(b.probe, Probe::Cu(i) if win.cus.get(i as usize).is_some_and(|c| c.active <= 0.0));
        }
        self.gpu_win = win;
    }

    /// Advance the smoothing and the flow animation by `dt` seconds; true
    /// while anything moves.
    pub fn animate(&mut self, dt: f32, running: bool, flow: bool) -> bool {
        self.clock += dt;
        let mut moving = false;
        for (i, t) in self.targets.iter().enumerate() {
            if let Some(v) = self.heat.block.get_mut(i) {
                let n = heat::smooth(*v, t.util, dt, TAU);
                moving |= (n - t.util).abs() > 0.002;
                *v = n;
                // Saturated blocks breathe: keep repainting.
                moving |= n > 0.75 && running;
            }
            if let Some(e) = self.heat.extra.get_mut(i) {
                *e = match (t.extra, *e) {
                    (Some((x, k)), Some((y, _))) => Some((heat::smooth(y, x, dt, TAU), k)),
                    (Some(x), None) => Some(x),
                    (None, _) => None,
                };
            }
        }
        for (i, t) in self.wire_targets.iter().enumerate() {
            if let Some(v) = self.heat.wire.get_mut(i) {
                let n = heat::smooth(*v, *t, dt, TAU);
                moving |= (n - t).abs() > 0.002;
                *v = n;
            }
        }
        if running && flow {
            for (i, ph) in self.heat.phase.iter_mut().enumerate() {
                *ph += dt * draw::flow_speed(self.heat.wire.get(i).copied().unwrap_or(0.0));
            }
            moving = true;
        }
        moving
    }

    /// Paint the die (backdrop and HUD included); `backdrop` is the area
    /// the instrument background covers (at least the canvas).
    pub fn paint(&self, p: &Painter, backdrop: Rect, flow: bool, o: Opts) {
        let s = &self.scene;
        draw::backdrop(p, backdrop, s.die);
        draw::hud(p, s, o.zoom);
        draw::package(p, s);
        draw::regions(p, s);
        draw::wires(p, s, &self.heat, o.hover, o.hover_wire);
        if flow {
            draw::flow(p, s, &self.heat);
        }
        draw::region_captions(p, s, o.zoom);
        draw::blocks(p, s, &self.heat, &Opts { time: self.clock, ..o });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simpipe_core::config::preset;
    use simpipe_core::gpu::SmActivity;
    use simpipe_core::stats::{CoreActivity, CoreStats};

    fn cpu_snap(cycles: u64, rob: u64) -> SimStats {
        let core = CoreStats {
            cycles,
            insts: cycles,
            uops: cycles,
            activity: CoreActivity { rob_occ: rob, ..Default::default() },
            ..Default::default()
        };
        SimStats { cycles, insts: cycles, cores: vec![core], ..Default::default() }
    }

    fn gpu_snap(cycles: u64, busy: u64) -> LaunchStats {
        LaunchStats {
            cycles,
            sm_activity: vec![SmActivity { alu_busy: vec![busy], ..Default::default() }],
            ..Default::default()
        }
    }

    #[test]
    fn a_new_launch_starts_the_history_again() {
        let cfg = simpipe_core::gpu::preset("research-medium").unwrap();
        let mut p = Panel::default();
        p.push_gpu(0.0, Some(&gpu_snap(1000, 1000)), 1);
        p.push_gpu(1.0, Some(&gpu_snap(2000, 2000)), 1);
        // The next launch passes the first one's cycle count: its window
        // is its own (whole so far), not a difference across launches.
        let st = gpu_snap(2500, 100);
        p.push_gpu(2.0, Some(&st), 2);
        p.refresh_gpu(&cfg, Some(&st));
        assert_eq!(p.window_cycles, 2500);
        assert_eq!(p.gpu_win.cus[0].pipes[0], vec![100]);
    }

    #[test]
    fn switching_modes_keeps_each_live_window() {
        let cfg = preset("ooo-medium").unwrap();
        let gcfg = simpipe_core::gpu::preset("research-medium").unwrap();
        let mut p = Panel::default();
        let (a, b) = (cpu_snap(1000, 96_000), cpu_snap(2000, 96_000 + 192_000));
        p.push_cpu(0.0, Some(&a), 1000, 1);
        p.push_cpu(1.0, Some(&b), 2000, 1);
        p.refresh_cpu(&cfg);
        assert_eq!(p.window_cycles, 1000);
        // The GPU mode takes in its statistics; back in the CPU mode the
        // same snapshot is not taken in again (which made a 0-cycle window).
        let g = gpu_snap(500, 10);
        p.push_gpu(2.0, Some(&g), 1);
        p.refresh_gpu(&gcfg, Some(&g));
        p.push_cpu(3.0, Some(&b), 2000, 1);
        p.dirty = true;
        p.refresh_cpu(&cfg);
        assert_eq!(p.window_cycles, 1000);
        let e = CpuEval { cfg: &cfg, w: &p.cpu_win };
        assert!((e.read(Probe::Rob(0)).util - 1.0).abs() < 1e-6, "a full ROB over the window");
        // A reset (new run epoch) starts again; the same cycle twice adds
        // nothing.
        p.push_cpu(4.0, Some(&cpu_snap(300, 0)), 300, 2);
        p.push_cpu(4.1, Some(&cpu_snap(300, 0)), 300, 2);
        p.refresh_cpu(&cfg);
        assert_eq!(p.window_cycles, 300);
        assert_eq!(p.cpu_hist.len(), 1);
    }
}
