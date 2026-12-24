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
    last_seen: Option<(u64, u64, bool)>,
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

/// The newest entry of `hist` at least `LIVE_SPAN` older than the last,
/// else the oldest (None with a single entry).
fn live_prev<T>(hist: &VecDeque<(f64, T)>) -> Option<&T> {
    let (t, _) = hist.back()?;
    hist.iter()
        .rev()
        .skip(1)
        .find(|(pt, _)| t - pt >= LIVE_SPAN)
        .or_else(|| if hist.len() > 1 { hist.front() } else { None })
        .map(|(_, c)| c)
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

    /// Ingest a CPU snapshot taken at `now` (seconds) if it is new, and
    /// recompute the targets when needed.
    pub fn ingest_cpu(&mut self, now: f64, cfg: &SimConfig, stats: Option<&SimStats>, cycle: u64) {
        if let Some(st) = stats {
            let id = (cycle, st.insts, false);
            if self.last_seen != Some(id) {
                self.last_seen = Some(id);
                let ctr = CpuCtr::from_stats(st);
                if self.cpu_hist.back().is_some_and(|(_, c)| c.cycles > ctr.cycles) {
                    self.cpu_hist.clear();
                }
                self.cpu_hist.push_back((now, ctr));
                while self.cpu_hist.len() > 2 && now - self.cpu_hist[1].0 > LIVE_SPAN * 3.0 {
                    self.cpu_hist.pop_front();
                }
                while self.cpu_hist.len() > 24 {
                    self.cpu_hist.pop_front();
                }
                self.dirty = true;
            }
        } else if !self.cpu_hist.is_empty() {
            self.cpu_hist.clear();
            self.last_seen = None;
            self.dirty = true;
        }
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
        self.cpu_win = win;
    }

    /// Ingest GPU statistics of launch `epoch` taken at `now`.
    pub fn ingest_gpu(&mut self, now: f64, cfg: &GpuConfig, stats: Option<&LaunchStats>, epoch: u64) {
        if let Some(st) = stats {
            let id = (st.cycles, epoch, true);
            if self.last_seen != Some(id) {
                self.last_seen = Some(id);
                let ctr = GpuCtr::from_stats(st);
                if self.gpu_hist.back().is_some_and(|(_, c)| c.cycles > ctr.cycles) {
                    self.gpu_hist.clear();
                }
                self.gpu_hist.push_back((now, ctr));
                while self.gpu_hist.len() > 24 {
                    self.gpu_hist.pop_front();
                }
                self.regs_per_thread = st.regs_per_thread;
                self.dirty = true;
            }
        } else if !self.gpu_hist.is_empty() {
            self.gpu_hist.clear();
            self.last_seen = None;
            self.dirty = true;
        }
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
