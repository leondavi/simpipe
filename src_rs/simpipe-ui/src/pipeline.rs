//! Konata-style pipeline diagram drawn with the egui painter.
//!
//! Time is an absolute-cycle viewport (`t_right` is the cycle at the right
//! edge) rather than a horizontal scroll offset, so the view never drifts
//! past the recorded window when the window's span changes between
//! snapshots. Only visible rows are drawn.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;
use std::time::Instant;

use eframe::egui::{
    self, pos2, text::LayoutJob, vec2, Align2, Color32, CornerRadius, FontId, Rect, RichText, Sense, Shape, Stroke,
    StrokeKind, TextFormat, Vec2,
};
use simpipe_core::pipeview::PipeRecord;

use crate::theme;
use crate::widgets::{self, Icon, Kind};

const HEADER: f32 = 26.0;
const GUTTER: f32 = 12.0;
/// Loads slower than this many cycles are highlighted as long-latency.
const LONG_LAT: u32 = 20;
/// How long a stage change stays highlighted after a step.
const GLOW_SECS: f32 = 1.6;

/// What changed in the last single step (or slow-speed tick).
#[derive(Clone, Debug)]
pub struct StepChange {
    pub from_cycle: u64,
    pub to_cycle: u64,
    pub committed: u64,
    /// Micro-ops that completed (appeared in the record) or changed.
    pub ids: HashSet<u64>,
    pub at: Instant,
}

/// Ids of records that are new or whose stage timestamps changed.
pub fn changed_ids(prev: &[PipeRecord], now: &[PipeRecord]) -> HashSet<u64> {
    let old: HashMap<u64, (&[u64; 6], bool)> = prev.iter().map(|r| (r.id, (&r.stages, r.squashed))).collect();
    now.iter()
        .filter(|r| old.get(&r.id).is_none_or(|(st, sq)| **st != r.stages || *sq != r.squashed))
        .map(|r| r.id)
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Density {
    Compact,
    Default,
    Comfortable,
}

impl Density {
    fn row_h(self) -> f32 {
        match self {
            Density::Compact => 10.0,
            Density::Default => 15.0,
            Density::Comfortable => 20.0,
        }
    }
}

pub struct PipelineView {
    pub px_per_cycle: f32,
    pub density: Density,
    pub label_w: f32,
    pub follow: bool,
    pub show_squashed: bool,
    t_right: f64,
    fit_pending: bool,
    pinned: Option<u64>,
    cache_key: (u64, usize, bool),
    rows: Vec<usize>,
    span: (u64, u64),
    /// Scripted hover for demo recordings (row index from the end).
    pub demo_hover: Option<usize>,
    /// Last single-step change (for the highlight and the toolbar readout).
    pub change: Option<StepChange>,
}

impl Default for PipelineView {
    fn default() -> Self {
        PipelineView {
            px_per_cycle: 14.0,
            density: Density::Default,
            label_w: 330.0,
            follow: true,
            show_squashed: true,
            t_right: 0.0,
            fit_pending: true,
            pinned: None,
            cache_key: (u64::MAX, 0, true),
            rows: Vec::new(),
            span: (0, 0),
            demo_hover: None,
            change: None,
        }
    }
}

/// Earliest and latest cycle referenced by the records.
#[cfg(test)]
pub fn time_span(recs: &[PipeRecord]) -> (u64, u64) {
    span_of(recs.iter())
}

fn span_of<'a>(recs: impl Iterator<Item = &'a PipeRecord>) -> (u64, u64) {
    let mut lo = u64::MAX;
    let mut hi = 0;
    for r in recs {
        for &c in r.stages.iter().filter(|&&c| c > 0) {
            lo = lo.min(c);
            hi = hi.max(c);
        }
    }
    if lo == u64::MAX {
        (0, 0)
    } else {
        (lo, hi)
    }
}

/// Rows intersecting a vertical window `[y0, y0+h)`.
pub fn visible_rows(y0: f32, h: f32, row_h: f32, n: usize) -> Range<usize> {
    let first = ((y0 / row_h).floor().max(0.0)) as usize;
    let last = (((y0 + h) / row_h).ceil().max(0.0)) as usize + 1;
    first.min(n)..last.min(n)
}

/// Coloured segments (stage index, start cycle, end cycle) of a record.
/// Stage `i` spans from its own timestamp to the next reached stage.
pub fn segments(stages: &[u64; 6]) -> Vec<(usize, u64, u64)> {
    let reached: Vec<(usize, u64)> = stages.iter().copied().enumerate().filter(|&(_, c)| c > 0).collect();
    let mut out = Vec::with_capacity(reached.len());
    for w in reached.windows(2) {
        let (s, a) = w[0];
        let (_, b) = w[1];
        out.push((s, a, b.max(a)));
    }
    if let Some(&(s, c)) = reached.last() {
        out.push((s, c, c + 1));
    }
    out
}

/// Tick step (1, 2, 5, 10, 20, 50, ... cycles) so labels are at least `min_px` apart.
pub fn tick_step(px_per_cycle: f32, min_px: f32) -> u64 {
    let mut base = 1u64;
    loop {
        for m in [1u64, 2, 5] {
            let step = base * m;
            if step as f32 * px_per_cycle >= min_px || step >= 1 << 40 {
                return step;
            }
        }
        base *= 10;
    }
}

/// Clamp the right-edge cycle into the recorded window.
pub fn clamp_t_right(t_right: f64, lo: u64, hi: u64, vis_cyc: f64) -> f64 {
    let span = (hi - lo) as f64 + 2.0;
    let min_r = lo as f64 + vis_cyc.min(span);
    let max_r = hi as f64 + 2.0 + vis_cyc * 0.25;
    t_right.clamp(min_r.min(max_r), max_r)
}

fn class_color(class: &str) -> Color32 {
    match class {
        "load" | "atomic" => theme::SERIES[0],
        "store" => theme::SERIES[6],
        "branch" | "jump" => theme::SERIES[5],
        c if c.starts_with("fp") || c.starts_with("simd") => theme::SERIES[2],
        "int_mul" | "int_div" => theme::SERIES[3],
        "system" | "fence" => theme::ERROR,
        _ => theme::BORDER_STRONG,
    }
}

impl PipelineView {
    pub fn toolbar(&mut self, ui: &mut egui::Ui, n: usize, on_export: &mut bool) {
        ui.horizontal(|ui| {
            ui.label(theme::caption(&format!("{} micro-ops", widgets::fmt_sep(n as u64))));
            ui.add_space(8.0);
            if let Some(c) = &self.change {
                step_readout(ui, c);
                ui.add_space(4.0);
            }
            let follow_kind = if self.follow { Kind::Primary } else { Kind::Secondary };
            if widgets::button(ui, Some(Icon::Play), "Follow", follow_kind)
                .on_hover_text("Keep the newest instructions in view")
                .clicked()
            {
                self.follow = !self.follow;
            }
            if widgets::button(ui, None, "Fit", Kind::Secondary)
                .on_hover_text("Zoom so the visible instructions fill the width")
                .clicked()
            {
                self.fit_pending = true;
            }
            ui.add_space(6.0);
            let sel = match self.density {
                Density::Compact => 0,
                Density::Default => 1,
                Density::Comfortable => 2,
            };
            if let Some(i) = widgets::segmented(ui, "density", &["Compact", "Default", "Large"], sel, 28.0) {
                self.density = [Density::Compact, Density::Default, Density::Comfortable][i];
            }
            ui.add_space(6.0);
            ui.label(theme::hint("Zoom"));
            ui.add(
                egui::Slider::new(&mut self.px_per_cycle, 1.0..=48.0)
                    .logarithmic(true)
                    .show_value(false)
                    .trailing_fill(true),
            )
            .on_hover_text("Pixels per cycle (Ctrl + wheel over the diagram)");
            ui.checkbox(&mut self.show_squashed, theme::dim("Squashed"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if widgets::button(ui, Some(Icon::Export), "Export Kanata", Kind::Secondary)
                    .on_hover_text("Save this window as a Kanata log for the Konata viewer")
                    .clicked()
                {
                    *on_export = true;
                }
            });
        });
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            for i in 0..6 {
                legend_chip(ui, i);
            }
            ui.add_space(6.0);
            legend_custom(ui, "Long-latency load", theme::STAGE_LONG, true, "Execute took 20+ cycles (cache miss).");
            legend_custom(ui, "Squashed", theme::ERROR, false, "Squashed by a memory-order violation and re-fetched.");
            let (r, resp) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
            ui.painter().add(Shape::convex_polygon(
                vec![
                    pos2(r.left() + 1.0, r.top() + 2.0),
                    pos2(r.right() - 1.0, r.center().y),
                    pos2(r.left() + 1.0, r.bottom() - 2.0),
                ],
                theme::ERROR,
                Stroke::NONE,
            ));
            resp.on_hover_text("Mispredicted branch: fetch was blocked until it resolved (dashed line).");
            ui.label(RichText::new("Mispredicted branch").size(12.0).color(theme::TEXT_2));
        });
    }

    /// Draw the diagram for `recs` (oldest first).
    pub fn ui(&mut self, ui: &mut egui::Ui, recs: &[PipeRecord], symbols: &BTreeMap<u64, String>, key: u64) {
        // Cache the filtered row list per snapshot.
        let ck = (key, recs.len(), self.show_squashed);
        if ck != self.cache_key {
            self.cache_key = ck;
            self.rows = (0..recs.len()).filter(|&i| self.show_squashed || !recs[i].squashed).collect();
            self.span = span_of(self.rows.iter().map(|&i| &recs[i]));
        }
        if self.rows.is_empty() {
            ui.add_space(60.0);
            ui.vertical_centered(|ui| {
                ui.label(theme::h("No pipeline records yet"));
                ui.label(theme::hint(
                    "Run or step a program. Each row will show one micro-op moving through the pipeline.",
                ));
            });
            return;
        }
        let row_h = self.density.row_h();
        let (lo, hi) = self.span;
        let full_w = ui.available_width();
        let plot_w = (full_w - self.label_w - GUTTER).max(60.0);

        // Fit: zoom so the most recent screenful of rows fills the width.
        if self.fit_pending {
            let n_vis = ((ui.available_height() - HEADER) / row_h).max(10.0) as usize;
            let tail = &self.rows[self.rows.len().saturating_sub(n_vis)..];
            let (a, b) = span_of(tail.iter().map(|&i| &recs[i]));
            if b > a {
                self.px_per_cycle = (plot_w / (b - a + 3) as f32).clamp(3.0, 32.0);
            }
            self.t_right = b as f64 + 2.0;
            self.fit_pending = false;
        }
        let px = self.px_per_cycle as f64;
        let vis_cyc = plot_w as f64 / px;
        if self.follow {
            let target = hi as f64 + 2.0;
            if (target - self.t_right).abs() > vis_cyc * 0.75 {
                self.t_right = target;
            } else {
                let k = 1.0 - (-(ui.input(|i| i.stable_dt) as f64) * 12.0).exp();
                self.t_right += (target - self.t_right) * k;
                if (target - self.t_right).abs() > 0.05 {
                    ui.ctx().request_repaint();
                }
            }
        }
        self.t_right = clamp_t_right(self.t_right, lo, hi, vis_cyc);
        let t_left = self.t_right - vis_cyc;

        // ------------------------------------------------------------ header
        let (hrect, _) = ui.allocate_exact_size(vec2(full_w, HEADER), Sense::hover());
        let hp = ui.painter_at(hrect);
        hp.rect_filled(hrect, CornerRadius { nw: 8, ne: 8, sw: 0, se: 0 }, theme::SURFACE);
        hp.text(
            pos2(hrect.left() + 12.0, hrect.center().y),
            Align2::LEFT_CENTER,
            "INSTRUCTION",
            FontId::new(10.5, theme::semibold()),
            theme::TEXT_3,
        );
        let x0 = hrect.left() + self.label_w + GUTTER;
        let x_of_h = |c: f64| x0 + ((c - t_left) * px) as f32;
        let step = tick_step(self.px_per_cycle, 80.0);
        let minor = (step / 5).max(1);
        let mut c = (t_left.max(0.0) as u64) / minor * minor;
        while (c as f64) < self.t_right {
            let x = x_of_h(c as f64);
            if x >= x0 {
                if c.is_multiple_of(step) {
                    hp.line_segment(
                        [pos2(x, hrect.bottom() - 7.0), pos2(x, hrect.bottom())],
                        Stroke::new(1.0, theme::TEXT_3),
                    );
                    hp.text(
                        pos2(x + 4.0, hrect.center().y - 2.0),
                        Align2::LEFT_CENTER,
                        widgets::fmt_sep(c),
                        FontId::monospace(11.0),
                        theme::TEXT_2,
                    );
                } else {
                    hp.line_segment(
                        [pos2(x, hrect.bottom() - 3.0), pos2(x, hrect.bottom())],
                        Stroke::new(1.0, theme::BORDER_STRONG),
                    );
                }
            }
            c += minor;
        }
        hp.line_segment([hrect.left_bottom(), hrect.right_bottom()], Stroke::new(1.0, theme::BORDER));

        // -------------------------------------------------------------- body
        let rows_n = self.rows.len();
        let mut hover_cycle: Option<f64> = None;
        let mut hover_row: Option<usize> = None;
        let mut new_pin = None;
        let follow = self.follow;
        let label_w = self.label_w;
        let rows = std::mem::take(&mut self.rows);
        let out = egui::ScrollArea::vertical()
            .id_salt("pipeline_rows")
            .auto_shrink([false, false])
            .stick_to_bottom(follow)
            .show_viewport(ui, |ui, viewport| {
                let (rect, resp) = ui.allocate_exact_size(
                    vec2(ui.available_width(), rows_n as f32 * row_h + 4.0),
                    Sense::click_and_drag(),
                );
                let vis = Rect::from_min_size(rect.min + viewport.min.to_vec2(), viewport.size());
                let painter = ui.painter_at(vis);
                painter.rect_filled(vis, CornerRadius::ZERO, theme::BG);
                let x0 = rect.left() + label_w + GUTTER;
                let x_of = |c: u64| x0 + ((c as f64 - t_left) * px) as f32;
                let tl_rect = Rect::from_min_max(pos2(x0, vis.top()), vis.right_bottom());

                // Interaction: drag pans, Ctrl+wheel zooms at the cursor, horizontal wheel pans.
                let mut pan_cycles = 0.0f64;
                let mut zoom = 1.0f32;
                let mut zoom_anchor = None;
                if let Some(pos) = resp.hover_pos() {
                    if pos.x >= x0 {
                        hover_cycle = Some(t_left + ((pos.x - x0) as f64) / px);
                        let (zd, sd) = ui.input(|i| (i.zoom_delta(), i.smooth_scroll_delta));
                        if (zd - 1.0).abs() > 1e-3 {
                            zoom = zd;
                            zoom_anchor = hover_cycle;
                        } else if sd.x.abs() > 0.1 {
                            pan_cycles -= sd.x as f64 / px;
                        }
                    }
                    let idx = ((pos.y - rect.top()) / row_h).floor();
                    if idx >= 0.0 && (idx as usize) < rows_n {
                        hover_row = Some(idx as usize);
                    }
                }
                if resp.dragged() {
                    pan_cycles -= resp.drag_delta().x as f64 / px;
                }

                // Grid lines.
                let step = tick_step(px as f32, 80.0);
                let mut c = (t_left.max(0.0) as u64) / step * step;
                while (c as f64) < t_left + vis_cyc {
                    let x = x_of(c);
                    if x >= x0 {
                        painter.line_segment(
                            [pos2(x, vis.top()), pos2(x, vis.bottom())],
                            Stroke::new(1.0, Color32::from_white_alpha(10)),
                        );
                    }
                    c += step;
                }

                let vr = visible_rows(viewport.min.y, viewport.height(), row_h, rows_n);
                let hover_pc = hover_row.map(|i| recs[rows[i]].pc);
                // Row backgrounds.
                for i in vr.clone() {
                    let r = &recs[rows[i]];
                    let y = rect.top() + i as f32 * row_h;
                    let band = Rect::from_min_size(pos2(vis.left(), y), vec2(vis.width(), row_h));
                    if i % 2 == 0 {
                        painter.rect_filled(band, CornerRadius::ZERO, Color32::from_white_alpha(6));
                    }
                    if Some(r.pc) == hover_pc && hover_row != Some(i) {
                        painter.rect_filled(
                            band,
                            CornerRadius::ZERO,
                            Color32::from_rgba_unmultiplied(0x6A, 0xA6, 0xFF, 14),
                        );
                    }
                    if hover_row == Some(i) {
                        painter.rect_filled(
                            band,
                            CornerRadius::ZERO,
                            Color32::from_rgba_unmultiplied(0x6A, 0xA6, 0xFF, 34),
                        );
                    }
                    if self.pinned == Some(r.id) {
                        painter.rect_stroke(
                            band.shrink(0.5),
                            CornerRadius::ZERO,
                            Stroke::new(1.0, theme::ACCENT),
                            StrokeKind::Inside,
                        );
                    }
                }
                // Bars.
                let bar_h = (row_h - 2.0).max(4.0);
                let letters = px >= 12.0 && bar_h >= 11.0;
                let glow = self.change.as_ref().and_then(|c| {
                    let age = c.at.elapsed().as_secs_f32();
                    (age < GLOW_SECS && !c.ids.is_empty()).then(|| (&c.ids, 1.0 - age / GLOW_SECS))
                });
                if glow.is_some() {
                    ui.ctx().request_repaint();
                }
                for i in vr.clone() {
                    let r = &recs[rows[i]];
                    let y = rect.top() + i as f32 * row_h;
                    let top = y + (row_h - bar_h) / 2.0;
                    if let Some((ids, a)) = glow {
                        if ids.contains(&r.id) {
                            let ease = a * a * (3.0 - 2.0 * a);
                            let band = Rect::from_min_size(pos2(x0, y), vec2(vis.right() - x0, row_h));
                            painter.rect_filled(
                                band,
                                CornerRadius::ZERO,
                                Color32::from_rgba_unmultiplied(0x6A, 0xA6, 0xFF, (48.0 * ease) as u8),
                            );
                            // Outline the stage the micro-op just entered.
                            if let Some((s, a0, b0)) = segments(&r.stages).last().copied() {
                                let xa = x_of(a0);
                                let xb = if s == 5 { xa + 3.0 } else { x_of(b0).max(xa + 2.0) };
                                if xb >= x0 && xa <= vis.right() {
                                    let seg =
                                        Rect::from_min_max(pos2(xa.max(x0 - 2.0), top), pos2(xb - 0.5, top + bar_h));
                                    for (grow, alpha, width) in [(5.0, 60.0, 2.0), (2.0, 180.0, 1.5)] {
                                        painter.rect_stroke(
                                            seg.expand(grow),
                                            CornerRadius::same(4),
                                            Stroke::new(
                                                width,
                                                Color32::from_rgba_unmultiplied(0xB8, 0xD4, 0xFF, (alpha * ease) as u8),
                                            ),
                                            StrokeKind::Outside,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    for (s, a, b) in segments(&r.stages) {
                        let xa = x_of(a);
                        let xb = if s == 5 { xa + 3.0 } else { x_of(b).max(xa + 2.0) };
                        if xb < x0 || xa > vis.right() {
                            continue;
                        }
                        let seg = Rect::from_min_max(pos2(xa.max(x0 - 2.0), top), pos2(xb - 0.5, top + bar_h));
                        let long = s == 3 && r.mem_latency >= LONG_LAT;
                        if r.squashed {
                            painter.rect_filled(seg, CornerRadius::same(2), Color32::from_rgb(0x3A, 0x1F, 0x26));
                            hatch(&painter, seg, Color32::from_rgba_unmultiplied(0xFF, 0x7A, 0x7A, 90));
                            continue;
                        }
                        let (fill, border, letter_c) = match s {
                            2 => (theme::STAGE[2], Some(Color32::from_rgb(0x3F, 0x7F, 0xA6)), theme::TEXT),
                            4 => (theme::STAGE[4], Some(Color32::from_rgb(0x3E, 0x98, 0x6A)), theme::TEXT),
                            3 if long => (theme::STAGE_LONG, None, theme::ON_LIGHT),
                            5 => (theme::STAGE[5], None, theme::ON_LIGHT),
                            _ => (theme::STAGE[s], None, theme::ON_LIGHT),
                        };
                        painter.rect_filled(seg, CornerRadius::same(2), fill);
                        if let Some(bc) = border {
                            painter.rect_stroke(seg, CornerRadius::same(2), Stroke::new(1.0, bc), StrokeKind::Inside);
                        }
                        if long && seg.width() > 30.0 && bar_h >= 10.0 {
                            painter.text(
                                seg.center(),
                                Align2::CENTER_CENTER,
                                format!("{}c", r.mem_latency),
                                FontId::new(10.0, theme::semibold()),
                                theme::ON_LIGHT,
                            );
                        } else if letters && s != 5 && seg.width() >= 11.0 {
                            painter.text(
                                pos2(seg.left() + 3.0, seg.center().y),
                                Align2::LEFT_CENTER,
                                theme::STAGE_LETTER[s],
                                FontId::monospace(9.5),
                                letter_c,
                            );
                        }
                    }
                    if r.mispredicted && r.stages[0] > 0 {
                        let x = x_of(r.stages[0]) - 4.0;
                        if x >= x0 - GUTTER {
                            let cy = y + row_h / 2.0;
                            let tri = (row_h * 0.35).max(3.5);
                            painter.add(Shape::convex_polygon(
                                vec![pos2(x - tri * 1.4, cy - tri), pos2(x, cy), pos2(x - tri * 1.4, cy + tri)],
                                theme::ERROR,
                                Stroke::NONE,
                            ));
                        }
                        let done = r.stages[4].max(r.stages[3]);
                        if done > 0 {
                            let xd = x_of(done);
                            if xd >= x0 && xd <= vis.right() {
                                let y1 = y + row_h * 7.0;
                                dashed_vline(&painter, xd, y, y1, Stroke::new(1.5, theme::ERROR));
                            }
                        }
                    }
                }
                // "Now" line at the newest cycle.
                let xn = x_of(hi);
                if xn >= x0 && xn <= vis.right() {
                    painter
                        .line_segment([pos2(xn, vis.top()), pos2(xn, vis.bottom())], Stroke::new(1.0, theme::ACCENT));
                }
                // Cycle cursor.
                if let (Some(c), Some(pos)) = (hover_cycle, resp.hover_pos()) {
                    let _ = c;
                    painter.line_segment(
                        [pos2(pos.x, vis.top()), pos2(pos.x, vis.bottom())],
                        Stroke::new(1.0, theme::TEXT_3),
                    );
                }

                // Label column (drawn last so bars scroll under it).
                let col = Rect::from_min_size(vis.min, vec2(label_w + GUTTER, vis.height()));
                painter.rect_filled(col, CornerRadius::ZERO, theme::SURFACE);
                painter.line_segment(
                    [pos2(col.right(), col.top()), pos2(col.right(), col.bottom())],
                    Stroke::new(1.0, theme::BORDER),
                );
                for i in vr.clone() {
                    let r = &recs[rows[i]];
                    let y = rect.top() + i as f32 * row_h;
                    let band = Rect::from_min_size(pos2(col.left(), y), vec2(label_w, row_h));
                    if hover_row == Some(i) {
                        painter.rect_filled(
                            band,
                            CornerRadius::ZERO,
                            Color32::from_rgba_unmultiplied(0x6A, 0xA6, 0xFF, 34),
                        );
                    }
                    if let Some((ids, a)) = glow {
                        if ids.contains(&r.id) {
                            let band = Rect::from_min_size(pos2(col.left(), y), vec2(label_w + GUTTER, row_h));
                            painter.rect_filled(
                                band,
                                CornerRadius::ZERO,
                                Color32::from_rgba_unmultiplied(0x6A, 0xA6, 0xFF, (40.0 * a) as u8),
                            );
                        }
                    }
                    let strip = Rect::from_min_size(pos2(col.left() + 2.0, y + 1.0), vec2(3.0, row_h - 2.0));
                    painter.rect_filled(strip, CornerRadius::same(1), class_color(&r.class));
                    if row_h < 10.5 {
                        continue;
                    }
                    let fs = if row_h >= 18.0 { 12.5 } else { 11.5 };
                    let job = label_job(r, fs, label_w - 110.0);
                    let galley = ui.fonts_mut(|f| f.layout_job(job));
                    painter.galley(pos2(col.left() + 10.0, y + (row_h - galley.size().y) / 2.0), galley, theme::TEXT);
                    if r.squashed {
                        let ym = y + row_h / 2.0;
                        painter.line_segment(
                            [pos2(col.left() + 82.0, ym), pos2(col.left() + label_w - 110.0, ym)],
                            Stroke::new(1.0, theme::ERROR),
                        );
                    }
                    if let Some(sym) =
                        symbols.range(..=r.pc).next_back().filter(|(a, _)| r.pc - **a < 0x4000).map(|(_, s)| s)
                    {
                        let short: String = sym.chars().take(16).collect();
                        painter.text(
                            pos2(col.left() + label_w - 4.0, y + row_h / 2.0),
                            Align2::RIGHT_CENTER,
                            short,
                            FontId::proportional(11.0),
                            theme::TEXT_3,
                        );
                    }
                }
                // Scripted hover for demo recordings.
                let mut tip_row = hover_row;
                if let (None, Some(k)) = (tip_row, self.demo_hover) {
                    if rows_n > k {
                        tip_row = Some(rows_n - 1 - k);
                    }
                }
                if resp.clicked() {
                    if let Some(i) = hover_row {
                        let id = recs[rows[i]].id;
                        new_pin = Some(if self.pinned == Some(id) { None } else { Some(id) });
                    }
                }
                if let Some(i) = tip_row {
                    if resp.hovered() || self.demo_hover.is_some() {
                        let r = &recs[rows[i]];
                        if resp.hovered() {
                            resp.clone().on_hover_ui_at_pointer(|ui| record_tooltip(ui, r));
                        } else {
                            // Demo: draw a highlight band.
                            let y = rect.top() + i as f32 * row_h;
                            let band = Rect::from_min_size(pos2(vis.left(), y), vec2(vis.width(), row_h));
                            painter.rect_filled(
                                band,
                                CornerRadius::ZERO,
                                Color32::from_rgba_unmultiplied(0x6A, 0xA6, 0xFF, 40),
                            );
                        }
                    }
                }
                let _ = tl_rect;
                (pan_cycles, zoom, zoom_anchor)
            });
        self.rows = rows;
        let (pan, zoom, anchor) = out.inner;
        if pan != 0.0 {
            self.t_right += pan;
            self.follow = false;
        }
        if zoom != 1.0 {
            let old_px = self.px_per_cycle as f64;
            let new_px = (self.px_per_cycle * zoom).clamp(1.0, 48.0) as f64;
            if let Some(a) = anchor {
                // Keep the cycle under the cursor fixed.
                let frac = (a - t_left) / vis_cyc;
                let new_vis = plot_w as f64 / new_px;
                self.t_right = a - frac * new_vis + new_vis;
            }
            self.px_per_cycle = new_px as f32;
            let _ = old_px;
        }
        if let Some(p) = new_pin {
            self.pinned = p;
        }
        // Cycle readout in the header.
        if let Some(c) = hover_cycle {
            let txt = format!("cycle {}", widgets::fmt_sep(c.max(0.0) as u64));
            let font = FontId::monospace(11.5);
            let g = ui.painter().layout_no_wrap(txt, font, theme::TEXT);
            let r = Rect::from_min_size(
                pos2(hrect.right() - g.size().x - 20.0, hrect.top() + 4.0),
                g.size() + vec2(12.0, 6.0),
            );
            ui.painter().rect_filled(r, CornerRadius::same(5), theme::RAISED);
            ui.painter().galley(r.min + vec2(6.0, 3.0), g, theme::TEXT);
        }
    }

    /// Request a re-fit on the next frame.
    pub fn fit(&mut self) {
        self.fit_pending = true;
    }
}

fn label_job(r: &PipeRecord, fs: f32, max_w: f32) -> LayoutJob {
    let mut job = LayoutJob::default();
    job.wrap.max_width = max_w.max(60.0);
    job.wrap.max_rows = 1;
    job.wrap.break_anywhere = true;
    let mono = FontId::monospace(fs);
    job.append(&format!("{:08x}", r.pc), 0.0, TextFormat::simple(mono.clone(), theme::TEXT_3));
    let indent = if r.uop_idx > 0 { 18.0 } else { 8.0 };
    let (mn, ops) = match r.disasm.split_once(' ') {
        Some((a, b)) => (a, b),
        None => (r.disasm.as_str(), ""),
    };
    let (mc, oc) = if r.squashed { (theme::ERROR, theme::ERROR) } else { (theme::TEXT, theme::TEXT_2) };
    job.append(mn, indent, TextFormat::simple(mono.clone(), mc));
    if !ops.is_empty() {
        job.append(ops, 6.0, TextFormat::simple(mono, oc));
    }
    job
}

/// "Cycle N -> M" readout after a single step.
fn step_readout(ui: &mut egui::Ui, c: &StepChange) {
    let age = c.at.elapsed().as_secs_f32();
    let fresh = ui.ctx().animate_bool_with_time(ui.scope_id().with("step_fresh"), age < 0.6, 0.4);
    if age < 0.7 {
        ui.ctx().request_repaint();
    }
    let font = FontId::new(12.0, theme::semibold());
    let mono = FontId::monospace(12.0);
    let a = ui.painter().layout_no_wrap("Cycle".into(), font.clone(), theme::TEXT_2);
    let b = ui.painter().layout_no_wrap(widgets::fmt_sep(c.from_cycle), mono.clone(), theme::TEXT_2);
    let d = ui.painter().layout_no_wrap(widgets::fmt_sep(c.to_cycle), mono, theme::TEXT);
    let tail = match (c.to_cycle - c.from_cycle, c.committed) {
        (_, 0) => "nothing retired".into(),
        (_, 1) => "1 instruction retired".into(),
        (_, n) => format!("{} instructions retired", widgets::fmt_sep(n)),
    };
    let t = ui.painter().layout_no_wrap(tail.clone(), FontId::proportional(12.0), theme::TEXT_3);
    let w = 12.0
        + a.size().x
        + 6.0
        + b.size().x
        + 22.0
        + d.size().x
        + if tail.is_empty() { 12.0 } else { 14.0 + t.size().x + 12.0 };
    let (r, resp) = ui.allocate_exact_size(vec2(w, 26.0), Sense::hover());
    let p = ui.painter();
    let fill = theme::mix(theme::RAISED, theme::ACCENT, 0.08 + 0.14 * fresh);
    p.rect(
        r,
        CornerRadius::same(13),
        fill,
        Stroke::new(1.0, theme::mix(theme::BORDER, theme::ACCENT, 0.5)),
        StrokeKind::Inside,
    );
    let cy = r.center().y;
    let mut x = r.left() + 12.0;
    p.galley(pos2(x, cy - a.size().y / 2.0), a.clone(), theme::TEXT_2);
    x += a.size().x + 6.0;
    p.galley(pos2(x, cy - b.size().y / 2.0), b.clone(), theme::TEXT_2);
    x += b.size().x + 5.0;
    widgets::paint_icon(
        p,
        Rect::from_center_size(pos2(x + 6.0, cy), vec2(11.0, 11.0)),
        Icon::ArrowRight,
        theme::ACCENT,
    );
    x += 17.0;
    p.galley(pos2(x, cy - d.size().y / 2.0), d.clone(), theme::TEXT);
    x += d.size().x + 14.0;
    if !tail.is_empty() {
        p.circle_filled(pos2(x - 7.0, cy), 1.5, theme::TEXT_3);
        p.galley(pos2(x, cy - t.size().y / 2.0), t, theme::TEXT_3);
    }
    resp.on_hover_text(
        "What the last step did. The diagram records micro-ops as they complete; those that completed in this \
         step glow briefly.",
    );
}

fn legend_chip(ui: &mut egui::Ui, i: usize) {
    let (r, resp) = ui.allocate_exact_size(vec2(18.0, 15.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(r, CornerRadius::same(3), theme::STAGE[i]);
    if i == 2 || i == 4 {
        let bc = if i == 2 { Color32::from_rgb(0x3F, 0x7F, 0xA6) } else { Color32::from_rgb(0x3E, 0x98, 0x6A) };
        p.rect_stroke(r, CornerRadius::same(3), Stroke::new(1.0, bc), StrokeKind::Inside);
    }
    let lc = if i == 2 || i == 4 { theme::TEXT } else { theme::ON_LIGHT };
    p.text(r.center(), Align2::CENTER_CENTER, theme::STAGE_LETTER[i], FontId::new(10.0, theme::semibold()), lc);
    resp.on_hover_text(theme::STAGE_HELP[i]);
    ui.label(RichText::new(theme::STAGE_LABEL[i]).size(12.0).color(theme::TEXT_2)).on_hover_text(theme::STAGE_HELP[i]);
    ui.add_space(4.0);
}

fn legend_custom(ui: &mut egui::Ui, label: &str, c: Color32, solid: bool, help: &str) {
    let (r, resp) = ui.allocate_exact_size(vec2(18.0, 15.0), Sense::hover());
    let p = ui.painter();
    if solid {
        p.rect_filled(r, CornerRadius::same(3), c);
    } else {
        p.rect_filled(r, CornerRadius::same(3), Color32::from_rgb(0x3A, 0x1F, 0x26));
        hatch(p, r, Color32::from_rgba_unmultiplied(0xFF, 0x7A, 0x7A, 140));
    }
    resp.on_hover_text(help);
    ui.label(RichText::new(label).size(12.0).color(theme::TEXT_2)).on_hover_text(help);
    ui.add_space(4.0);
}

fn hatch(p: &egui::Painter, r: Rect, c: Color32) {
    let p = p.with_clip_rect(r.intersect(p.clip_rect()));
    let step = 5.0;
    let mut x = r.left() - r.height();
    while x < r.right() {
        p.line_segment([pos2(x, r.bottom()), pos2(x + r.height(), r.top())], Stroke::new(1.0, c));
        x += step;
    }
}

fn dashed_vline(p: &egui::Painter, x: f32, y0: f32, y1: f32, st: Stroke) {
    let mut y = y0;
    while y < y1 {
        p.line_segment([pos2(x, y), pos2(x, (y + 4.0).min(y1))], st);
        y += 7.0;
    }
}

fn record_tooltip(ui: &mut egui::Ui, r: &PipeRecord) {
    ui.set_max_width(360.0);
    ui.label(RichText::new(format!("{:#x}   {}", r.pc, r.disasm)).monospace().color(theme::TEXT));
    ui.label(theme::hint(format!("uop #{} · seq {} · thread {} · {}", r.id, r.seq, r.tid, r.class.replace('_', " "))));
    ui.add_space(4.0);
    egui::Grid::new("tt").num_columns(3).spacing([10.0, 3.0]).show(ui, |ui| {
        for (i, n) in theme::STAGE_LABEL.iter().enumerate() {
            let (rr, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
            ui.painter().rect_filled(rr, CornerRadius::same(2), theme::STAGE[i]);
            ui.label(theme::dim(*n));
            ui.label(
                RichText::new(if r.stages[i] > 0 { widgets::fmt_sep(r.stages[i]) } else { "-".into() }).monospace(),
            );
            ui.end_row();
        }
    });
    if r.stages[3] > 0 && r.stages[4] > 0 {
        ui.label(format!("Execute latency: {} cycles", r.stages[4].saturating_sub(r.stages[3])));
    }
    if r.mem_latency > 0 {
        let c = if r.mem_latency >= LONG_LAT { theme::STAGE_LONG } else { theme::TEXT };
        ui.colored_label(c, format!("Memory latency: {} cycles", r.mem_latency));
    }
    if r.mispredicted {
        ui.colored_label(theme::ERROR, "Mispredicted branch: fetch stalled until it resolved");
    }
    if r.squashed {
        ui.colored_label(theme::ERROR, "Squashed by a memory-order violation, then re-fetched");
    }
    ui.label(theme::hint("Click to pin"));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_skip_unreached_stages() {
        let s = segments(&[10, 11, 0, 14, 15, 18]);
        assert_eq!(s, vec![(0, 10, 11), (1, 11, 14), (3, 14, 15), (4, 15, 18), (5, 18, 19)]);
        assert!(segments(&[0; 6]).is_empty());
    }

    #[test]
    fn visible_row_window() {
        assert_eq!(visible_rows(0.0, 100.0, 20.0, 1000), 0..6);
        assert_eq!(visible_rows(390.0, 100.0, 20.0, 1000), 19..26);
        assert_eq!(visible_rows(0.0, 100.0, 20.0, 3), 0..3);
    }

    #[test]
    fn ticks_are_readable() {
        assert_eq!(tick_step(100.0, 70.0), 1);
        assert_eq!(tick_step(10.0, 70.0), 10);
        assert_eq!(tick_step(1.0, 70.0), 100);
        assert!(tick_step(0.5, 70.0) as f32 * 0.5 >= 70.0);
    }

    #[test]
    fn viewport_stays_inside_the_window_when_span_shrinks() {
        // Previous frame: wide span (28k cycles) and right edge at its end.
        let t = 14_511_750.0;
        // New snapshot: span shrank to 2,658 cycles ending at 14,486,419.
        let (lo, hi) = (14_483_761u64, 14_486_419u64);
        let vis = 1000.0 / 12.0;
        let r = clamp_t_right(t, lo, hi, vis);
        assert!(r <= hi as f64 + 2.0 + vis * 0.25);
        assert!(r - vis <= hi as f64, "left edge must be inside the window");
        // Very short spans still show the window.
        let r = clamp_t_right(0.0, 100, 105, 500.0);
        assert!(r - 500.0 <= 100.0 && r >= 105.0);
    }

    #[test]
    fn changed_ids_detects_stage_moves() {
        let mk = |id: u64, st: [u64; 6]| PipeRecord {
            id,
            tid: 0,
            seq: id,
            pc: 0,
            uop_idx: 0,
            class: "int_alu".into(),
            stages: st,
            squashed: false,
            mispredicted: false,
            mem_latency: 0,
            disasm: String::new(),
        };
        let prev = vec![mk(1, [1, 2, 3, 0, 0, 0]), mk(2, [2, 3, 0, 0, 0, 0])];
        let now = vec![mk(1, [1, 2, 3, 0, 0, 0]), mk(2, [2, 3, 4, 0, 0, 0]), mk(3, [4, 0, 0, 0, 0, 0])];
        let c = changed_ids(&prev, &now);
        assert_eq!(c, [2, 3].into_iter().collect());
    }

    #[test]
    fn span_of_records() {
        let r = PipeRecord { stages: [5, 6, 7, 9, 12, 14], ..Default::default() };
        let r2 = PipeRecord { stages: [3, 4, 0, 0, 0, 20], ..Default::default() };
        assert_eq!(time_span(&[r, r2]), (3, 20));
    }
}
