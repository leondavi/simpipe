//! The Architecture tab: a top view of the simulated chip, every block
//! coloured by how busy it is (a live heat map), with animated traffic on
//! the wires between blocks.

pub mod draw;
pub mod finale;
pub mod heat;
pub mod layout_cpu;
pub mod layout_gpu;
pub mod metrics;
pub mod model;
pub mod panel;
pub mod power;

use std::collections::VecDeque;
use std::time::Instant;

use eframe::egui::{
    self, emath::TSTransform, pos2, vec2, Align2, Color32, CornerRadius, FontId, Rect, Sense, Stroke, StrokeKind, Vec2,
};
use serde_json::Value;
use simpipe_core::config::SimConfig;
use simpipe_core::gpu::GpuConfig;

use crate::app::{App, Mode};
use crate::theme;
use crate::widgets;
use draw::Opts;
use layout_cpu::CpuView;
use layout_gpu::GpuView;
use metrics::{CpuEval, GpuEval};
use model::{Nav, Probe};
pub use panel::{Panel, View};

/// A pinned block: its detail card stays open.
#[derive(Clone, Debug)]
struct Pin {
    probe: Probe,
    history: VecDeque<f32>,
}

/// Scripted camera of the demo video: `scale` around the layout point
/// `focus`, which is drawn at the canvas centre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub scale: f32,
    /// Focus as a fraction of the canvas (0.5, 0.5 = centre).
    pub focus: (f32, f32),
}

impl Default for Camera {
    fn default() -> Self {
        Camera { scale: 1.0, focus: (0.5, 0.5) }
    }
}

pub struct ArchView {
    pub cpu_view: CpuView,
    pub gpu_view: GpuView,
    /// Cumulative averages instead of the live interval.
    pub whole: bool,
    /// Animated traffic on the wires.
    pub flow: bool,
    pub panel: Panel,
    hover: Option<usize>,
    hover_wire: Option<usize>,
    pin: Option<Pin>,
    start: Instant,
    /// Video clock (seconds): when set, time and animation follow it
    /// instead of the wall clock, so recordings do not depend on host speed.
    pub video_time: Option<f64>,
    last_now: Option<f64>,
    /// Camera of the demo video (identity in the interactive tab).
    pub camera: Camera,
    /// Block name the demo video points at (shows its telemetry panel).
    pub demo_hover: Option<String>,
    /// Video finale: the wall of live tiles.
    pub finale: Option<finale::Finale>,
    /// Canvas of the last frame (for scripted demos).
    pub canvas: Rect,
    cfg_cache: Option<(Value, SimConfig, u64)>,
    gcfg_cache: Option<(Value, GpuConfig, u64)>,
}

impl Default for ArchView {
    fn default() -> Self {
        ArchView {
            cpu_view: CpuView::Chip,
            gpu_view: GpuView::Device,
            whole: false,
            flow: true,
            panel: Panel::default(),
            hover: None,
            hover_wire: None,
            pin: None,
            start: Instant::now(),
            video_time: None,
            last_now: None,
            camera: Camera::default(),
            demo_hover: None,
            finale: None,
            canvas: Rect::NOTHING,
            cfg_cache: None,
            gcfg_cache: None,
        }
    }
}

fn hash_value(v: &Value) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    v.to_string().hash(&mut h);
    h.finish()
}

impl ArchView {
    /// Apply `SIMPIPE_UI_ARCH_VIEW` (screenshots): `chip`, `core:N`,
    /// `device`, `cu:N`, optionally followed by `,whole`, `,noflow` or
    /// `,power` (the Power colour mode).
    pub fn from_env() -> Self {
        let mut a = ArchView::default();
        if let Ok(v) = std::env::var("SIMPIPE_UI_ARCH_VIEW") {
            for part in v.split(',') {
                match part.split_once(':') {
                    Some(("core", n)) => a.cpu_view = CpuView::Core(n.parse().unwrap_or(0)),
                    Some(("cu", n)) => a.gpu_view = GpuView::Cu(n.parse().unwrap_or(0)),
                    _ => match part {
                        "chip" => a.cpu_view = CpuView::Chip,
                        "device" => a.gpu_view = GpuView::Device,
                        "whole" => a.whole = true,
                        "noflow" => a.flow = false,
                        "power" => a.panel.power = true,
                        _ => {}
                    },
                }
            }
        }
        a.panel.whole = a.whole;
        a
    }

    /// Seconds on the view's clock (the video clock when recording).
    pub fn now(&self) -> f64 {
        self.video_time.unwrap_or_else(|| self.start.elapsed().as_secs_f64())
    }

    fn cpu_cfg(&mut self, v: &Value) -> Option<(SimConfig, u64)> {
        if self.cfg_cache.as_ref().is_none_or(|c| &c.0 != v) {
            let cfg: SimConfig = serde_json::from_value(v.clone()).ok()?;
            self.cfg_cache = Some((v.clone(), cfg, hash_value(v)));
        }
        self.cfg_cache.as_ref().map(|c| (c.1.clone(), c.2))
    }

    fn gpu_cfg(&mut self, v: &Value) -> Option<(GpuConfig, u64)> {
        if self.gcfg_cache.as_ref().is_none_or(|c| &c.0 != v) {
            let cfg: GpuConfig = serde_json::from_value(v.clone()).ok()?;
            self.gcfg_cache = Some((v.clone(), cfg, hash_value(v)));
        }
        self.gcfg_cache.as_ref().map(|c| (c.1.clone(), c.2))
    }

    fn update_pin_history(&mut self) {
        let Some(pin) = self.pin.as_mut() else { return };
        if let Some(i) = self.panel.scene.blocks.iter().position(|b| b.probe == pin.probe) {
            if let Some(r) = self.panel.targets.get(i) {
                pin.history.push_back(r.util);
                while pin.history.len() > 90 {
                    pin.history.pop_front();
                }
            }
        }
    }

    fn detail_rows(&self, probe: Probe, app_mode: Mode) -> Vec<(String, String)> {
        match app_mode {
            Mode::Cpu => match &self.cfg_cache {
                Some((_, cfg, _)) => CpuEval { cfg, w: &self.panel.cpu_win }.detail(probe),
                None => vec![],
            },
            Mode::Gpu => match &self.gcfg_cache {
                Some((_, cfg, _)) => GpuEval { cfg, w: &self.panel.gpu_win }.detail(probe, self.panel.regs_per_thread),
                None => vec![],
            },
        }
    }

    /// Camera transform for `canvas` (identity unless the video moves it).
    fn transform(&self, canvas: Rect) -> TSTransform {
        let c = self.camera;
        if c.scale == 1.0 && c.focus == (0.5, 0.5) {
            return TSTransform::IDENTITY;
        }
        let focus = pos2(canvas.left() + canvas.width() * c.focus.0, canvas.top() + canvas.height() * c.focus.1);
        TSTransform::new(canvas.center().to_vec2() - focus.to_vec2() * c.scale, c.scale)
    }
}

impl model::Scene {
    /// Move every element by `d`.
    pub fn translate(&mut self, d: egui::Vec2) {
        self.package = self.package.translate(d);
        self.die = self.die.translate(d);
        for b in &mut self.blocks {
            b.rect = b.rect.translate(d);
        }
        for w in &mut self.wires {
            for p in &mut w.pts {
                *p += d;
            }
        }
        for r in &mut self.regions {
            r.rect = r.rect.translate(d);
        }
    }
}

fn toggle(ui: &mut egui::Ui, label: &str, on: bool, tip: &str) -> bool {
    let font = FontId::new(12.5, theme::semibold());
    let g = ui.painter().layout_no_wrap(label.to_string(), font.clone(), theme::TEXT);
    let size = vec2(g.size().x + 40.0, 26.0);
    let (r, resp) = ui.allocate_exact_size(size, Sense::click());
    let p = ui.painter();
    let bg = if resp.hovered() { theme::HOVER } else { theme::BG };
    p.rect(r, CornerRadius::same(7), bg, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
    // Switch knob.
    let track = Rect::from_min_size(pos2(r.left() + 8.0, r.center().y - 6.0), vec2(20.0, 12.0));
    p.rect_filled(track, CornerRadius::same(6), if on { theme::ACCENT_FILL } else { theme::RAISED });
    let kx = if on { track.right() - 6.0 } else { track.left() + 6.0 };
    p.circle_filled(pos2(kx, track.center().y), 4.5, if on { theme::ON_FILL } else { theme::TEXT_3 });
    p.text(
        pos2(track.right() + 7.0, r.center().y),
        Align2::LEFT_CENTER,
        label,
        font,
        if on { theme::TEXT } else { theme::TEXT_2 },
    );
    let clicked = resp.clicked();
    resp.on_hover_text(tip);
    clicked
}

impl App {
    pub(crate) fn arch_tab(&mut self, ui: &mut egui::Ui) {
        let mode = self.mode;
        // ---------------------------------------------------- controls
        let mut cfg_cpu = None;
        let mut cfg_gpu = None;
        match mode {
            Mode::Cpu => cfg_cpu = self.arch.cpu_cfg(&self.cfg_value.clone()),
            Mode::Gpu => {
                // The statistics on show come from the launched configuration.
                let v = match (&self.gpu_launch_cfg, &self.gpu_result) {
                    (Some(c), Some(_)) => c.clone(),
                    _ => self.gpu_cfg_value.clone(),
                };
                cfg_gpu = self.arch.gpu_cfg(&v)
            }
        }
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            match mode {
                Mode::Cpu => {
                    let cores = cfg_cpu.as_ref().map(|c| c.0.cores).unwrap_or(1);
                    if cores > 1 {
                        let (sel, k) = match self.arch.cpu_view {
                            CpuView::Chip => (0, 0),
                            CpuView::Core(k) => (1, k),
                        };
                        if let Some(i) = widgets::segmented(ui, "arch_cpu_view", &["Chip", "Core"], sel, 28.0) {
                            self.arch.cpu_view =
                                if i == 0 { CpuView::Chip } else { CpuView::Core(k.min(cores as u16 - 1)) };
                        }
                        if let CpuView::Core(k) = self.arch.cpu_view {
                            egui::ComboBox::from_id_salt("arch_core")
                                .selected_text(format!("Core {k}"))
                                .width(92.0)
                                .show_ui(ui, |ui| {
                                    for c in 0..cores as u16 {
                                        if ui.selectable_label(c == k, format!("Core {c}")).clicked() {
                                            self.arch.cpu_view = CpuView::Core(c);
                                        }
                                    }
                                });
                        }
                    }
                }
                Mode::Gpu => {
                    let n = cfg_gpu.as_ref().map(|c| c.0.num_sms).unwrap_or(1);
                    let (sel, k) = match self.arch.gpu_view {
                        GpuView::Device => (0, 0),
                        GpuView::Cu(k) => (1, k),
                    };
                    if let Some(i) = widgets::segmented(ui, "arch_gpu_view", &["Device", "CU"], sel, 28.0) {
                        self.arch.gpu_view = if i == 0 { GpuView::Device } else { GpuView::Cu(k.min(n as u16 - 1)) };
                    }
                    if let GpuView::Cu(k) = self.arch.gpu_view {
                        egui::ComboBox::from_id_salt("arch_cu")
                            .selected_text(format!("CU {k}"))
                            .width(86.0)
                            .height(320.0)
                            .show_ui(ui, |ui| {
                                for c in 0..n as u16 {
                                    if ui.selectable_label(c == k, format!("CU {c}")).clicked() {
                                        self.arch.gpu_view = GpuView::Cu(c);
                                    }
                                }
                            });
                    }
                }
            }
            let whole_label = if mode == Mode::Gpu { "Whole launch" } else { "Whole run" };
            let sel = if self.arch.whole { 1 } else { 0 };
            if let Some(i) = widgets::segmented(ui, "arch_window", &["Live", whole_label], sel, 28.0) {
                self.arch.whole = i == 1;
                self.arch.panel.whole = self.arch.whole;
                self.arch.panel.dirty = true;
            }
            let sel = if self.arch.panel.power { 1 } else { 0 };
            if let Some(i) = widgets::segmented(ui, "arch_colour", &["Utilization", "Power"], sel, 28.0) {
                self.arch.panel.power = i == 1;
                self.arch.panel.dirty = true;
            }
            if toggle(ui, "Flow", self.arch.flow, "Animate the traffic on the wires") {
                self.arch.flow = !self.arch.flow;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let txt = if self.arch.panel.window_cycles > 0 {
                    let what = if self.arch.whole { "whole" } else { "last" };
                    let watts = if self.arch.panel.power {
                        format!(" · {:.3} W", self.arch.panel.power_w)
                    } else {
                        String::new()
                    };
                    format!("{what} {} cycles{watts}", widgets::fmt_sep(self.arch.panel.window_cycles))
                } else {
                    String::new()
                };
                ui.label(theme::hint(txt).font(FontId::monospace(11.5)));
            });
        });
        ui.add_space(6.0);
        // ---------------------------------------------------- canvas
        let avail = ui.available_rect_before_wrap();
        let legend_h = 36.0;
        let canvas = Rect::from_min_max(avail.min, pos2(avail.right(), avail.bottom() - legend_h));
        self.arch.canvas = canvas;
        // A small canvas (a short window, a large interface scale) shows the
        // scene laid out at the smallest size its labels fit, scaled down.
        let fit = fit_scale(canvas.size());
        let lcanvas = Rect::from_min_size(canvas.min, canvas.size() / fit);
        let fit_t = TSTransform::new(canvas.min.to_vec2() * (1.0 - fit), fit);
        let resp = ui.allocate_rect(avail, Sense::click());
        let now = self.arch.now();
        let (running, empty_hint) = match mode {
            Mode::Cpu => {
                let Some((cfg, h)) = cfg_cpu else {
                    ui.label(theme::hint("The CPU configuration is not valid."));
                    return;
                };
                if let CpuView::Core(k) = self.arch.cpu_view {
                    if k as u32 >= cfg.cores {
                        self.arch.cpu_view = CpuView::Core(0);
                    }
                }
                let view = self.arch.cpu_view;
                if self.arch.panel.ensure_scene(View::Cpu(view), h, lcanvas, |size| layout_cpu::build(&cfg, view, size))
                {
                    self.arch.hover = None;
                    self.arch.hover_wire = None;
                }
                let snap = self.snap.as_ref();
                let dirty = self.arch.panel.dirty;
                self.arch.panel.ingest_cpu(now, &cfg, snap.map(|s| &s.stats), snap.map(|s| s.cycle).unwrap_or(0));
                if dirty || self.arch.panel.window_cycles > 0 {
                    self.arch.update_pin_history();
                }
                (self.running, snap.is_none().then_some("Load and run a program: the blocks heat up as they work."))
            }
            Mode::Gpu => {
                let Some((cfg, h)) = cfg_gpu else {
                    ui.label(theme::hint("The GPU configuration is not valid."));
                    return;
                };
                if let GpuView::Cu(k) = self.arch.gpu_view {
                    if k as u32 >= cfg.num_sms {
                        self.arch.gpu_view = GpuView::Cu(0);
                    }
                }
                let view = self.arch.gpu_view;
                if self.arch.panel.ensure_scene(View::Gpu(view), h, lcanvas, |size| layout_gpu::build(&cfg, view, size))
                {
                    self.arch.hover = None;
                    self.arch.hover_wire = None;
                }
                let stats = self.gpu_result.as_ref().map(|r| &*r.stats);
                self.arch.panel.ingest_gpu(now, &cfg, stats, self.gpu_epoch);
                let hint = (stats.is_none() && !self.gpu_busy)
                    .then_some("Launch a kernel: the compute units heat up as they work.");
                (self.gpu_busy && self.gpu_running, hint)
            }
        };
        // ---------------------------------------------------- animation
        let dt = self.arch.last_now.map(|t| (now - t) as f32).unwrap_or(0.0).clamp(0.0, 0.1);
        self.arch.last_now = Some(now);
        let flow = self.arch.flow;
        let moving = self.arch.panel.animate(dt, running, flow);
        if let Some(f) = self.arch.finale.as_mut() {
            if dt > 0.0 {
                f.step(canvas, now, dt);
            }
        }
        if moving && self.arch.video_time.is_none() {
            ui.ctx().request_repaint();
        }
        // ---------------------------------------------------- interaction
        let a = &mut self.arch;
        let interactive = a.video_time.is_none();
        let hover_pos = resp.hover_pos().filter(|p| canvas.contains(*p) && interactive).map(|p| fit_t.inverse() * p);
        a.hover = hover_pos.and_then(|p| a.panel.scene.block_at(p));
        a.hover_wire = if a.hover.is_none() { hover_pos.and_then(|p| a.panel.scene.wire_at(p, 4.0)) } else { None };
        if let Some(name) = &a.demo_hover {
            a.hover = a.panel.scene.blocks.iter().position(|b| !b.mini && &b.name == name);
        }
        if resp.clicked() && interactive {
            match a.hover.map(|i| (a.panel.scene.blocks[i].nav, a.panel.scene.blocks[i].probe)) {
                Some((Some(Nav::Core(k)), _)) => a.cpu_view = CpuView::Core(k),
                Some((Some(Nav::Cu(k)), _)) => a.gpu_view = GpuView::Cu(k),
                Some((None, p)) if p != Probe::None => {
                    a.pin = if a.pin.as_ref().is_some_and(|q| q.probe == p) {
                        None
                    } else {
                        Some(Pin { probe: p, history: VecDeque::new() })
                    };
                }
                _ => a.pin = None,
            }
        }
        if resp.double_clicked() && a.hover.is_none() && interactive {
            // Double-click on the background: back to the overview.
            a.cpu_view = CpuView::Chip;
            a.gpu_view = GpuView::Device;
        }
        // ---------------------------------------------------- paint
        let pinned = a.pin.as_ref().and_then(|pin| a.panel.scene.blocks.iter().position(|b| b.probe == pin.probe));
        let layer = ui.layer_id();
        let start = ui.ctx().graphics(|g| g.get(layer).map(|l| l.next_idx()));
        let (t, zoom) = match &a.finale {
            Some(f) => {
                let ft = f.frame as f32 / 30.0;
                let (s, tr) = f.camera(canvas, ft);
                (TSTransform::new(tr, s), s)
            }
            None => {
                let t = a.transform(canvas) * fit_t;
                (t, t.scaling)
            }
        };
        // Paint in layout coordinates, clipped to what the camera shows
        // (the clip rect is transformed with the shapes).
        let view = t.inverse() * canvas;
        let mut p = ui.painter().clone();
        p.set_clip_rect(view);
        match &a.finale {
            Some(f) => f.paint(&p, canvas, view, &a.panel, f.frame as f32 / 30.0, zoom),
            None => {
                // Labels hide when too small to read: what counts is their
                // size on screen, so a large interface scale keeps the
                // labels of a scene scaled down to fit.
                let o = Opts {
                    zoom: zoom * ui.ctx().zoom_factor().max(1.0),
                    hover: a.hover,
                    hover_wire: a.hover_wire,
                    pinned,
                    frame_figures: !a.panel.power,
                    ..Default::default()
                };
                a.panel.paint(&p, view.union(canvas), flow, o);
            }
        }
        if let (Some(start), true) = (start, t != TSTransform::IDENTITY) {
            ui.ctx().graphics_mut(|g| {
                let list = g.entry(layer);
                let end = list.next_idx();
                list.transform_range(start, end, t);
            });
        }
        let p = ui.painter_at(avail);
        if let Some(f) = &a.finale {
            f.wordmark(&p, canvas, f.frame as f32 / 30.0);
        }
        if let Some(h) = empty_hint {
            let g = p.layout_no_wrap(h.to_string(), FontId::proportional(13.0), theme::TEXT);
            let r = Rect::from_center_size(fit_t * a.panel.scene.die.center(), g.size() + vec2(28.0, 18.0));
            p.rect(
                r,
                CornerRadius::same(8),
                theme::mix(theme::CARD, Color32::BLACK, 0.1),
                Stroke::new(1.0, theme::BORDER_STRONG),
                StrokeKind::Inside,
            );
            p.galley(r.min + vec2(14.0, 9.0), g, theme::TEXT);
        }
        let legend_r = Rect::from_min_max(pos2(avail.left() + 4.0, canvas.bottom() + 6.0), avail.max);
        let (title, note) = if a.panel.power { power_legend_text(mode, a.whole) } else { legend_text(mode, a.whole) };
        draw::legend(&p, legend_r, title, note);
        // ---------------------------------------------------- tooltip and card
        let tip = a
            .hover
            .map(|i| {
                let b = &a.panel.scene.blocks[i];
                (b.name.clone(), Some(b.probe), b.nav, b.rect)
            })
            .or_else(|| {
                a.hover_wire.map(|i| {
                    (a.panel.scene.wires[i].name.clone(), Some(a.panel.scene.wires[i].probe), None, Rect::NOTHING)
                })
            });
        if let Some((name, probe, nav, rect)) = tip.filter(|_| a.finale.is_none()) {
            let mut rows = probe.filter(|p| *p != Probe::None).map(|p| a.detail_rows(p, mode)).unwrap_or_default();
            if let Some(i) = a.hover {
                rows.splice(0..0, power_rows(&a.panel, i));
            }
            let wire_traffic = a.hover_wire.map(|i| a.panel.heat.wire.get(i).copied().unwrap_or(0.0));
            let hint = if nav.is_some() {
                Some("Click to open")
            } else if probe.is_some_and(|p| p != Probe::None) && a.hover.is_some() {
                Some("Click to pin the details")
            } else {
                None
            };
            let body =
                |ui: &mut egui::Ui| telemetry(ui, &name, wire_traffic, &rows, if interactive { hint } else { None });
            if a.demo_hover.is_some() {
                // Scripted pointer: the panel sits next to the block.
                let r = t * rect;
                let rows_h = 46.0 + 19.0 * rows.len() as f32;
                let y = r.top().min(canvas.bottom() - rows_h).max(canvas.top() + 8.0);
                let at = pos2((r.right() + 12.0).min(canvas.right() - 300.0), y);
                egui::Area::new(egui::Id::unique("arch_demo_tip"))
                    .fixed_pos(at)
                    .order(egui::Order::Tooltip)
                    .show(ui.ctx(), |ui| egui::Frame::popup(ui.style()).show(ui, body));
            } else {
                resp.clone().on_hover_ui_at_pointer(body);
            }
        }
        if let Some(pin) = &a.pin {
            if let Some(i) = pinned {
                let b = &a.panel.scene.blocks[i];
                let mut rows = a.detail_rows(pin.probe, mode);
                rows.splice(0..0, power_rows(&a.panel, i));
                // The exact value the block's colour stands for (the colour
                // itself eases towards it).
                let (u, caption, swatch) = match (a.panel.power, b.frame) {
                    (true, true) => {
                        let share = a.panel.block_energy.get(i).copied().unwrap_or(0.0)
                            / a.panel.power_total_j.max(f64::MIN_POSITIVE);
                        (share as f32, "share of the total power", false)
                    }
                    (true, false) => {
                        (a.panel.targets.get(i).map_or(0.0, |t| t.util), "power, relative to the hottest block", true)
                    }
                    (false, _) => (a.panel.targets.get(i).map_or(0.0, |t| t.util), "utilization", true),
                };
                let card = Rect::from_min_size(pos2(canvas.right() - 262.0, canvas.top() + 10.0), vec2(250.0, 0.0));
                let mut close = false;
                egui::Area::new(egui::Id::unique("arch_pin")).fixed_pos(card.min).order(egui::Order::Foreground).show(
                    ui.ctx(),
                    |ui| {
                        theme::card_frame()
                            .shadow(egui::Shadow {
                                offset: [0, 6],
                                blur: 18,
                                spread: 0,
                                color: Color32::from_black_alpha(120),
                            })
                            .show(ui, |ui| {
                                ui.set_width(222.0);
                                ui.horizontal(|ui| {
                                    ui.label(theme::h(&b.name));
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        if widgets::icon_button(ui, widgets::Icon::Close, "Unpin").clicked() {
                                            close = true;
                                        }
                                    });
                                });
                                let (r, _) = ui.allocate_exact_size(vec2(222.0, 34.0), Sense::hover());
                                let pp = ui.painter();
                                pp.text(
                                    r.left_center(),
                                    Align2::LEFT_CENTER,
                                    format!("{:.1}%", u * 100.0),
                                    FontId::monospace(22.0),
                                    theme::TEXT,
                                );
                                let sw = Rect::from_min_size(pos2(r.left() + 100.0, r.top() + 7.0), vec2(20.0, 20.0));
                                if swatch {
                                    pp.rect_filled(sw, CornerRadius::same(4), heat::color(u));
                                }
                                let spark = Rect::from_min_max(
                                    pos2(sw.right() + 10.0, r.top() + 4.0),
                                    r.right_bottom() - vec2(0.0, 4.0),
                                );
                                let vals: Vec<f64> = pin.history.iter().map(|v| *v as f64).collect();
                                if vals.len() > 1 {
                                    widgets::sparkline(pp, spark, &vals, theme::ACCENT_2);
                                }
                                ui.label(theme::hint(caption));
                                detail_grid(ui, &rows, "arch_pin_grid");
                            });
                    },
                );
                if close {
                    a.pin = None;
                }
            }
        }
    }
}

/// The smallest canvas the architecture scenes are laid out for (points):
/// below it the labels of a core's blocks would crowd.
const LAYOUT_MIN: Vec2 = vec2(820.0, 250.0);

/// The scale at which a canvas of `size` shows a scene laid out at least
/// [`LAYOUT_MIN`] (1 when the canvas is large enough), keeping its shape.
fn fit_scale(size: Vec2) -> f32 {
    (size.x / LAYOUT_MIN.x).min(size.y / LAYOUT_MIN.y).clamp(0.25, 1.0)
}

/// A tooltip styled as a compact telemetry panel.
fn telemetry(ui: &mut egui::Ui, name: &str, traffic: Option<f32>, rows: &[(String, String)], hint: Option<&str>) {
    ui.set_max_width(320.0);
    ui.label(
        egui::RichText::new(name.to_uppercase())
            .family(theme::semibold())
            .size(11.5)
            .extra_letter_spacing(0.6)
            .color(theme::TEXT),
    );
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width().max(200.0), 1.0), Sense::hover());
    ui.painter().line_segment([r.left_center(), r.right_center()], Stroke::new(1.0, theme::BORDER_STRONG));
    if let Some(t) = traffic {
        ui.label(theme::hint(format!("Traffic {:.0}% of the link's capacity", t * 100.0)));
    }
    detail_grid(ui, rows, "arch_tip");
    if let Some(h) = hint {
        ui.add_space(2.0);
        ui.label(theme::hint(h));
    }
}

fn detail_grid(ui: &mut egui::Ui, rows: &[(String, String)], id: &str) {
    egui::Grid::new(id).num_columns(2).spacing(vec2(12.0, 3.0)).show(ui, |ui| {
        for (k, v) in rows {
            ui.label(theme::hint(k));
            ui.label(egui::RichText::new(v).font(FontId::monospace(11.5)).color(theme::TEXT));
            ui.end_row();
        }
    });
}

/// Power mode: the block's average power and share of the total.
fn power_rows(panel: &Panel, i: usize) -> Vec<(String, String)> {
    let Some(&j) = panel.block_energy.get(i).filter(|_| panel.power) else {
        return vec![];
    };
    let mw = if panel.power_secs > 0.0 { j / panel.power_secs * 1e3 } else { 0.0 };
    let share = if panel.power_total_j > 0.0 { j / panel.power_total_j * 100.0 } else { 0.0 };
    vec![("Power".into(), format!("{mw:.2} mW ({share:.1}% of the total)"))]
}

fn power_legend_text(mode: Mode, whole: bool) -> (&'static str, &'static str) {
    let note = "Share of the energy in the window · 100% = the block with the most power · the clock and parts \
                without a block are shared within each core · first-order model";
    match (mode, whole) {
        (_, false) => ("Power, last 0.3 s (wall clock)", note),
        (Mode::Cpu, true) => ("Power, whole run", note),
        (Mode::Gpu, true) => ("Power, whole launch", note),
    }
}

fn legend_text(mode: Mode, whole: bool) -> (&'static str, &'static str) {
    match (mode, whole) {
        (Mode::Cpu, false) => (
            "Utilization, last 0.3 s (wall clock)",
            "Busy share of each unit · bars: MSHR occupancy (blue), mispredicts (red, full at 20%)",
        ),
        (Mode::Cpu, true) => (
            "Utilization, whole run",
            "Averages since the start · bars: MSHR occupancy (blue), mispredicts (red, full at 20%)",
        ),
        (Mode::Gpu, false) => (
            "Utilization, last 0.3 s (wall clock)",
            "Compute Unit (CU): issue-slot use · units: busy cycles · memories: accesses per port",
        ),
        (Mode::Gpu, true) => ("Utilization, whole launch", "Averages over the launch · bars: MSHR occupancy (blue)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_canvases_show_a_scaled_layout() {
        assert_eq!(fit_scale(vec2(1400.0, 600.0)), 1.0);
        let f = fit_scale(vec2(720.0, 125.0));
        assert!((f - 0.5).abs() < 1e-6, "{f}");
        // The layout is then at least the minimum in both directions.
        let l = vec2(720.0, 125.0) / f;
        assert!(l.x >= LAYOUT_MIN.x && l.y >= LAYOUT_MIN.y - 1e-3);
    }
}
