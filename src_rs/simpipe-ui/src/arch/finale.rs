//! The video finale: the camera pulls back from the current view to a wall
//! of live heat maps, one tile per machine and view.

use eframe::egui::{pos2, vec2, Align2, Color32, CornerRadius, FontId, Painter, Rect};
use simpipe_core::config::SimConfig;
use simpipe_core::gpu::{GpuConfig, LaunchStats};
use simpipe_core::stats::SimStats;

use super::draw::Opts;
use super::layout_cpu;
use super::layout_gpu;
use super::panel::{Panel, View};
use crate::theme;

pub enum TileCfg {
    Cpu(Box<SimConfig>),
    Gpu(Box<GpuConfig>),
}

/// Statistics of a tile at one video frame.
pub enum TileFrame {
    Cpu(Box<SimStats>),
    Gpu(Box<LaunchStats>),
}

pub struct Tile {
    pub label: String,
    pub view: View,
    pub cfg: TileCfg,
    /// One snapshot per video frame (the last one repeats).
    pub frames: Vec<TileFrame>,
    panel: Panel,
}

impl Tile {
    pub fn new(label: impl Into<String>, view: View, cfg: TileCfg, frames: Vec<TileFrame>) -> Self {
        Tile { label: label.into(), view, cfg, frames, panel: Panel::default() }
    }
}

pub struct Finale {
    pub tiles: Vec<Tile>,
    /// Index in the grid where the current (live) view sits.
    pub main_slot: usize,
    pub main_label: String,
    pub cols: usize,
    /// Video frames since the finale started.
    pub frame: usize,
    /// Seconds of the pull-back, then of the hold.
    pub zoom_secs: f32,
}

fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x < 0.5 {
        4.0 * x * x * x
    } else {
        1.0 - (-2.0 * x + 2.0).powi(3) / 2.0
    }
}

impl Finale {
    pub fn new(tiles: Vec<Tile>, main_label: impl Into<String>) -> Self {
        let n = tiles.len() + 1;
        let cols = ((n as f32 * 1.0).sqrt().ceil() as usize).max(2);
        let rows = n.div_ceil(cols);
        // The live view sits in the middle of the wall.
        let main_slot = (rows / 2) * cols + cols / 2 - usize::from(cols.is_multiple_of(2));
        Finale { tiles, main_slot, main_label: main_label.into(), cols, frame: 0, zoom_secs: 4.0 }
    }

    fn slots(&self) -> usize {
        self.tiles.len() + 1
    }

    /// Virtual rect of grid slot `i` when the live view's slot is `canvas`.
    fn slot_rect(&self, canvas: Rect, i: usize) -> Rect {
        let gut = canvas.width() * 0.07;
        let (c, r) = ((i % self.cols) as f32, (i / self.cols) as f32);
        let (mc, mr) = ((self.main_slot % self.cols) as f32, (self.main_slot / self.cols) as f32);
        canvas.translate(vec2((c - mc) * (canvas.width() + gut), (r - mr) * (canvas.height() + gut * 1.6)))
    }

    fn bounds(&self, canvas: Rect) -> Rect {
        let mut b = self.slot_rect(canvas, 0);
        for i in 1..self.slots() {
            b = b.union(self.slot_rect(canvas, i));
        }
        // Room for the labels under the last row and the wordmark above.
        b.max.y += canvas.height() * 0.12;
        b.min.y -= canvas.height() * 0.22;
        b.expand(canvas.width() * 0.05)
    }

    /// Camera at time `t` seconds into the finale: (scale, translation).
    pub fn camera(&self, canvas: Rect, t: f32) -> (f32, eframe::egui::Vec2) {
        let k = ease(t / self.zoom_secs);
        let a = canvas;
        let b = self.bounds(canvas);
        let w = Rect::from_min_max(a.min + (b.min - a.min) * k, a.max + (b.max - a.max) * k);
        let s = (canvas.width() / w.width()).min(canvas.height() / w.height());
        (s, canvas.center().to_vec2() - w.center().to_vec2() * s)
    }

    /// Advance the tiles to the current frame and animate them.
    pub fn step(&mut self, canvas: Rect, now: f64, dt: f32) {
        let f = self.frame;
        for i in 0..self.tiles.len() {
            let slot = if i >= self.main_slot { i + 1 } else { i };
            let rect = self.slot_rect(canvas, slot);
            let t = &mut self.tiles[i];
            let frame = t.frames.get(f.min(t.frames.len().saturating_sub(1)));
            match (&t.cfg, t.view) {
                (TileCfg::Cpu(cfg), View::Cpu(v)) => {
                    let h = t.label.len() as u64 ^ 0x5eed;
                    t.panel.ensure_scene(t.view, h, rect, |size| layout_cpu::build(cfg, v, size));
                    if let Some(TileFrame::Cpu(st)) = frame {
                        t.panel.ingest_cpu(now, cfg, Some(st), st.cycles);
                    }
                }
                (TileCfg::Gpu(cfg), View::Gpu(v)) => {
                    let h = t.label.len() as u64 ^ 0xc0de;
                    t.panel.ensure_scene(t.view, h, rect, |size| layout_gpu::build(cfg, v, size));
                    if let Some(TileFrame::Gpu(st)) = frame {
                        t.panel.ingest_gpu(now, cfg, Some(st), 1);
                    }
                }
                _ => {}
            }
            t.panel.animate(dt, true, true);
        }
        self.frame += 1;
    }

    /// Paint the wall: every tile and the live view, then the labels and
    /// the wordmark. The caller transforms the painted range by `camera`.
    pub fn paint(&self, p: &Painter, canvas: Rect, view: Rect, main: &Panel, t: f32, zoom: f32) {
        let o = Opts { zoom, ..Default::default() };
        p.rect_filled(view, CornerRadius::ZERO, Color32::from_rgb(0x06, 0x08, 0x0C));
        for i in 0..self.tiles.len() {
            self.tiles[i].panel.paint(p, self.slot_rect(canvas, if i >= self.main_slot { i + 1 } else { i }), true, o);
        }
        main.paint(p, canvas, true, o);
        // Labels under the tiles, fading in as the wall appears.
        let fade = ((t / self.zoom_secs - 0.55) / 0.45).clamp(0.0, 1.0);
        if fade > 0.0 {
            let font = FontId::new(13.0 / zoom.max(0.05), theme::semibold());
            let col = Color32::from_rgba_unmultiplied(0xB4, 0xBF, 0xCC, (fade * 230.0) as u8);
            for i in 0..self.slots() {
                let r = self.slot_rect(canvas, i);
                let label = if i == self.main_slot {
                    &self.main_label
                } else {
                    &self.tiles[if i > self.main_slot { i - 1 } else { i }].label
                };
                p.text(pos2(r.center().x, r.bottom() + 10.0 / zoom), Align2::CENTER_TOP, label, font.clone(), col);
            }
        }
    }

    /// Screen-space wordmark on the final frames.
    pub fn wordmark(&self, p: &Painter, canvas: Rect, t: f32) {
        let a = ((t - self.zoom_secs * 0.85) / 1.2).clamp(0.0, 1.0);
        if a <= 0.0 {
            return;
        }
        let x0 = canvas.center().x - 130.0;
        let y0 = canvas.top() + 12.0;
        for (k, c) in [(0.0, theme::STAGE[0]), (1.0, theme::STAGE[1]), (2.0, theme::STAGE[3])] {
            let r = Rect::from_min_size(pos2(x0 + k * 4.0, y0 + k * 6.0), vec2(12.0, 4.0));
            let c = Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), (a * 255.0) as u8);
            p.rect_filled(r, CornerRadius::same(2), c);
        }
        let tc = Color32::from_rgba_unmultiplied(0xE6, 0xED, 0xF3, (a * 255.0) as u8);
        p.text(pos2(x0 + 26.0, y0 + 9.0), Align2::LEFT_CENTER, "simpipe", FontId::new(19.0, theme::semibold()), tc);
        let sc = Color32::from_rgba_unmultiplied(0x8D, 0x99, 0xA8, (a * 230.0) as u8);
        p.text(
            pos2(x0 + 104.0, y0 + 10.0),
            Align2::LEFT_CENTER,
            "every machine, every view: live architecture heat maps",
            FontId::proportional(12.0),
            sc,
        );
    }
}
