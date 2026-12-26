//! The GPU Dashboard's "IPC per CU" card.
//!
//! Every CU's IPC is drawn against the CU's peak (schedulers x issue width),
//! coloured with the heat ramp of the Cores and Architecture tabs, so idle
//! and lightly loaded CUs stand out. A few CUs get one labelled bar each
//! (two columns of them up to 16 CUs); more get a grid of heat cells that
//! keeps a bounded height for any CU count. The card is always as tall as
//! its content: nothing scrolls inside it and no row is ever cut.
//!
//! Everything is computed from the launch statistics in place (no per-frame
//! collections), and every live number sits in a fixed-width slot sized
//! from the peak, so the layout does not move while a launch runs.

use eframe::egui::{self, pos2, vec2, Align2, CornerRadius, FontId, Rect, Sense, Shape, Stroke, StrokeKind};
use simpipe_core::gpu::{GpuCoresSnapshot, LaunchStats};

use crate::cores_widgets as cw;
use crate::theme;
use crate::widgets::{self, fmt_sep, Icon};

/// Rows of bars up to this many CUs (one column).
const ROWS_MAX: usize = 8;
/// Two columns of bars up to this many CUs, when they fit.
const ROWS2_MAX: usize = 16;
/// Narrowest column of bars.
const MIN_COL_W: f32 = 230.0;
/// Height of one bar row.
const ROW_H: f32 = 22.0;
/// Height of the tick axis under the bars.
const AXIS_H: f32 = 20.0;
/// Gap between two columns of bars.
const COL_GAP: f32 = 24.0;
/// Heat grid: the tallest it grows, its cell sides and the gap.
const GRID_MAX_H: f32 = 156.0;
const CELL_MAX: f32 = 30.0;
const CELL_MIN: f32 = 12.0;
const CELL_GAP: f32 = 3.0;
/// Height of the legend under the grid.
const LEGEND_H: f32 = 22.0;

/// The theoretical peak IPC of one CU: every scheduler (or MIMD core)
/// issuing `issue_width` instructions every cycle.
pub fn peak_ipc(issue_units: u32, issue_width: u32) -> f64 {
    (issue_units.max(1) as f64) * (issue_width.max(1) as f64)
}

/// Issue width of the launch: from the compute-unit snapshot when there is
/// one, else from the issue slots the statistics account for (every
/// scheduler has `issue_width` slots a cycle).
pub fn issue_width(s: &LaunchStats, cores: Option<&GpuCoresSnapshot>) -> u32 {
    if let Some(c) = cores.filter(|c| c.issue_width > 0) {
        return c.issue_width;
    }
    match s.scheduler_stalls.first() {
        Some(b) if s.cycles > 0 => ((b.total() as f64 / s.cycles as f64).round() as u32).max(1),
        _ => 1,
    }
}

/// Share of the peak in [0, 1] (0 for a degenerate peak).
pub fn util(ipc: f64, peak: f64) -> f32 {
    if peak > 0.0 && ipc.is_finite() {
        (ipc / peak).clamp(0.0, 1.0) as f32
    } else {
        0.0
    }
}

/// Mean, extremes and imbalance of the CUs' IPC.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Summary {
    pub n: usize,
    pub mean: f64,
    pub min: f64,
    pub min_cu: usize,
    pub max: f64,
    pub max_cu: usize,
    /// CUs that issued nothing.
    pub idle: usize,
}

impl Summary {
    pub fn of(ipc: &[f64]) -> Summary {
        let mut s = Summary { n: ipc.len(), mean: 0.0, min: f64::INFINITY, min_cu: 0, max: 0.0, max_cu: 0, idle: 0 };
        let mut sum = 0.0;
        for (i, &v) in ipc.iter().enumerate() {
            let v = if v.is_finite() { v.max(0.0) } else { 0.0 };
            sum += v;
            if v < s.min {
                s.min = v;
                s.min_cu = i;
            }
            if v > s.max {
                s.max = v;
                s.max_cu = i;
            }
            if v == 0.0 {
                s.idle += 1;
            }
        }
        if s.n == 0 {
            s.min = 0.0;
        } else {
            s.mean = sum / s.n as f64;
        }
        s
    }

    /// How far the busiest CU is above the mean (max / mean - 1): 0 for a
    /// perfectly balanced launch.
    pub fn imbalance(&self) -> f64 {
        if self.mean > 0.0 {
            (self.max / self.mean - 1.0).max(0.0)
        } else {
            0.0
        }
    }
}

/// How the CUs are drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Form {
    /// Labelled bars in `cols` columns.
    Bars { cols: usize },
    /// Heat cells `cell` wide and `side` tall.
    Grid { cols: usize, cell: f32, side: f32 },
}

/// The body's layout for `n` CUs in `w` points: its shape, rows and size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub n: usize,
    pub w: f32,
    pub shape: Form,
    pub rows: usize,
    /// Height of the CU rows or cells (without the axis or legend).
    pub body_h: f32,
    /// Total height, axis or legend included.
    pub h: f32,
}

impl Plan {
    pub fn new(n: usize, w: f32) -> Plan {
        let w = w.max(1.0);
        let two_cols = n > ROWS_MAX && n <= ROWS2_MAX && w >= 2.0 * MIN_COL_W + COL_GAP;
        if n <= ROWS_MAX || two_cols {
            let cols = if two_cols { 2 } else { 1 };
            let rows = n.max(1).div_ceil(cols);
            let body_h = rows as f32 * ROW_H;
            return Plan { n, w, shape: Form::Bars { cols }, rows, body_h, h: body_h + AXIS_H };
        }
        // The largest cells whose rows fit in GRID_MAX_H, in balanced rows
        // (80 CUs where 26 fit a row: 4 rows of 20, not 26 + 26 + 26 + 2).
        let mut side = CELL_MAX;
        let (mut rows, mut fit);
        loop {
            fit = (((w + CELL_GAP) / (side + CELL_GAP)).floor() as usize).max(1);
            rows = n.div_ceil(fit);
            if rows as f32 * (side + CELL_GAP) - CELL_GAP <= GRID_MAX_H || side <= CELL_MIN {
                break;
            }
            side -= 1.0;
        }
        let cols = n.div_ceil(rows);
        // Cells stretch to fill the width, up to twice as wide as tall.
        let cell = ((w - CELL_GAP * (cols as f32 - 1.0)) / cols as f32).min(side * 2.0).max(1.0);
        let body_h = rows as f32 * (side + CELL_GAP) - CELL_GAP;
        Plan { n, w, shape: Form::Grid { cols, cell, side }, rows, body_h, h: body_h + LEGEND_H }
    }

    /// Rect of CU `i`'s row (bars) or cell (grid), relative to the body's
    /// top left corner.
    pub fn item(&self, i: usize) -> Rect {
        match self.shape {
            Form::Bars { cols } => {
                let col_w = (self.w - COL_GAP * (cols as f32 - 1.0)) / cols as f32;
                // Column-major: CU 0..7 down the left column, 8..15 the right.
                let (c, r) = (i / self.rows, i % self.rows);
                Rect::from_min_size(pos2(c as f32 * (col_w + COL_GAP), r as f32 * ROW_H), vec2(col_w, ROW_H))
            }
            Form::Grid { cols, cell, side } => {
                let (c, r) = (i % cols, i / cols);
                Rect::from_min_size(pos2(c as f32 * (cell + CELL_GAP), r as f32 * (side + CELL_GAP)), vec2(cell, side))
            }
        }
    }
}

/// What the card shows for one launch.
pub struct Input<'a> {
    pub stats: &'a LaunchStats,
    /// The compute units (resident WGs while the launch runs).
    pub cores: Option<&'a GpuCoresSnapshot>,
}

/// Fixed-width text slots of the bars, from the peak's width.
struct BarSlots {
    label: f32,
    value: f32,
    pct: f32,
}

const LABEL_FONT: f32 = 12.5;
const VALUE_FONT: f32 = 12.0;
const PCT_FONT: f32 = 11.5;
const AXIS_FONT: f32 = 10.5;

fn fmt_ipc(v: f64) -> String {
    format!("{v:.2}")
}

/// A tick label: up to two decimals, trailing zeros dropped (0, 0.5, 1.25).
pub fn fmt_tick(v: f64) -> String {
    let s = format!("{v:.2}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-0" {
        "0".to_string()
    } else {
        s.to_string()
    }
}

/// The peak as a label: one decimal at least (4.0, 2.5, 1.25).
pub fn fmt_peak(v: f64) -> String {
    if v.fract() == 0.0 {
        format!("{v:.1}")
    } else {
        fmt_tick(v)
    }
}

/// The card's contents (title, summary, CUs). Returns the body's plan.
pub fn card(ui: &mut egui::Ui, inp: &Input) -> Plan {
    let s = inp.stats;
    let mimd = s.exec_model == "mimd";
    let width = issue_width(s, inp.cores);
    let peak = peak_ipc(s.issue_units_per_sm, width);
    let ipc = &s.ipc_per_sm;
    let sum = Summary::of(ipc);
    let unit = if mimd { "core" } else { "scheduler" };
    header(ui, peak, s.issue_units_per_sm.max(1), width, unit);
    summary_pills(ui, inp, &sum, peak, mimd);
    ui.add_space(10.0);
    let plan = Plan::new(ipc.len(), ui.available_width());
    let (rect, resp) = ui.allocate_exact_size(vec2(plan.w, plan.h), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return plan;
    }
    let hover = resp.hover_pos();
    let mut hovered = None;
    match plan.shape {
        Form::Bars { cols } => {
            let font = FontId::proportional(LABEL_FONT);
            let p = ui.painter();
            let slots = BarSlots {
                label: cw::text_w(p, &format!("CU {}", plan.n.saturating_sub(1)), &font)
                    .max(cw::text_w(p, "CU 0", &font)),
                value: cw::text_w(p, &fmt_ipc(peak), &FontId::monospace(VALUE_FONT)),
                pct: cw::text_w(p, "100%", &FontId::monospace(PCT_FONT)),
            };
            for (i, &v) in ipc.iter().enumerate() {
                let r = plan.item(i).translate(rect.min.to_vec2());
                let hov = hover.is_some_and(|q| r.contains(q));
                if hov {
                    hovered = Some(i);
                }
                bar_row(p, r, i, v, peak, &slots, hov);
            }
            // The mean, dashed down each column, and the axis under it.
            for c in 0..cols {
                let top = plan.item(c * plan.rows).translate(rect.min.to_vec2());
                let track = track_rect(top, &slots);
                let x0 = track.left();
                let x1 = track.right();
                let bottom = rect.top() + plan.body_h;
                let mean_x = (plan.n > 1).then(|| x0 + (x1 - x0) * util(sum.mean, peak));
                if let Some(mx) = mean_x {
                    let pts = [pos2(mx, rect.top() + 3.0), pos2(mx, bottom + 2.0)];
                    p.extend(Shape::dashed_line(
                        &pts,
                        Stroke::new(1.0, theme::mix(theme::CARD, theme::TEXT_2, 0.6)),
                        3.0,
                        3.0,
                    ));
                }
                axis(p, x0, x1, bottom, peak, mean_x);
            }
        }
        Form::Grid { cell: cell_w, side, .. } => {
            let p = ui.painter();
            let label = label_size(p, plan.n, cell_w, side);
            for (i, &v) in ipc.iter().enumerate() {
                let r = plan.item(i).translate(rect.min.to_vec2());
                let hov = hover.is_some_and(|q| r.expand(CELL_GAP / 2.0).contains(q));
                if hov {
                    hovered = Some(i);
                }
                cell(p, r, i, v, peak, hov, label);
            }
            legend(p, Rect::from_min_max(pos2(rect.left(), rect.top() + plan.body_h), rect.max), peak, sum.idle > 0);
        }
    }
    if let Some(i) = hovered {
        let rows = cu_rows(inp, i, peak, &sum, mimd);
        resp.on_hover_ui_at_pointer(|ui| crate::gpu_cores::card(ui, &format!("CU {i}"), &rows, None));
    }
    plan
}

/// Title with its help, and the peak on the right.
fn header(ui: &mut egui::Ui, peak: f64, units: u32, width: u32, unit: &str) {
    ui.horizontal(|ui| {
        ui.label(theme::h("IPC per CU"));
        widgets::icon(ui, Icon::Info, 14.0, theme::TEXT_3).on_hover_text(format!(
            "Instructions each CU issued per cycle, against its peak of {} ({units} {unit}{} x {width} issue \
             slot{}). Bars and cells are coloured by the share of the peak they reach, so idle and lightly \
             loaded CUs stand out; the dashed line is the mean of all CUs. Hover a CU for its details.",
            fmt_peak(peak),
            if units == 1 { "" } else { "s" },
            if width == 1 { "" } else { "s" },
        ));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(theme::hint(format!("of {} peak per CU", fmt_peak(peak))));
        });
    });
    ui.add_space(6.0);
}

/// Mean, min, max and imbalance (one CU: its peak, issue slots and activity).
fn summary_pills(ui: &mut egui::Ui, inp: &Input, sum: &Summary, peak: f64, mimd: bool) {
    let s = inp.stats;
    let fv = FontId::monospace(widgets::PILL_VALUE_FONT);
    let ipc_w = widgets::text_width(ui, &fmt_ipc(peak), fv.clone());
    let cu_w = widgets::text_width(ui, &format!("{}  CU {}", fmt_ipc(peak), sum.n.saturating_sub(1)), fv.clone());
    let pct_w = widgets::text_width(ui, "100%", fv.clone());
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
        if sum.n <= 1 {
            let v = sum.mean;
            widgets::stat_pill_slot(ui, "IPC", &fmt_ipc(v), ipc_w, theme::ACCENT_2);
            widgets::stat_pill_slot(ui, "of peak", &format!("{:.0}%", util(v, peak) * 100.0), pct_w, theme::TEXT)
                .on_hover_text("Share of the CU's issue slots that issued an instruction");
            let active = s.sm_active_cycles.first().copied().unwrap_or(0) as f64 / s.cycles.max(1) as f64;
            widgets::stat_pill_slot(ui, "active", &format!("{:.0}%", active.min(1.0) * 100.0), pct_w, theme::TEXT)
                .on_hover_text("Share of the cycles the CU had resident work");
            let insts = s.sm_warp_insts.first().copied().unwrap_or(0);
            let count_w = widgets::text_width(ui, "999.9K", fv.clone());
            let caption = if mimd { "thread insts" } else { "SG insts" };
            widgets::stat_pill_slot(ui, caption, &widgets::fmt_count(insts), count_w, theme::TEXT);
            return;
        }
        widgets::stat_pill_slot(ui, "mean", &fmt_ipc(sum.mean), ipc_w, theme::ACCENT_2)
            .on_hover_text("Mean IPC of the CUs (the dashed line)");
        widgets::stat_pill_slot(ui, "min", &format!("{}  CU {}", fmt_ipc(sum.min), sum.min_cu), cu_w, theme::TEXT);
        widgets::stat_pill_slot(ui, "max", &format!("{}  CU {}", fmt_ipc(sum.max), sum.max_cu), cu_w, theme::TEXT);
        let imb = sum.imbalance();
        let c = if imb >= 0.25 { theme::WARN } else { theme::TEXT };
        widgets::stat_pill_slot(ui, "imbalance", &format!("{:.0}%", imb * 100.0), pct_w, c).on_hover_text(
            "How far the busiest CU is above the mean (max / mean - 1). 0% is a perfectly balanced launch; a CU \
             with less work finishes early and waits for the others.",
        );
    });
}

fn track_rect(row: Rect, sl: &BarSlots) -> Rect {
    let left = row.left() + sl.label + 12.0;
    let right = row.right() - sl.value - sl.pct - 22.0;
    Rect::from_min_max(pos2(left, row.center().y - 4.0), pos2(right.max(left + 8.0), row.center().y + 4.0))
}

/// One CU: label, track to the peak filled by heat, value and share.
fn bar_row(p: &egui::Painter, r: Rect, i: usize, ipc: f64, peak: f64, sl: &BarSlots, hov: bool) {
    if hov {
        p.rect_filled(r.expand2(vec2(4.0, 0.0)), CornerRadius::same(4), theme::RAISED);
    }
    let u = util(ipc, peak);
    let idle = ipc <= 0.0;
    p.text(
        r.left_center(),
        Align2::LEFT_CENTER,
        format!("CU {i}"),
        FontId::proportional(LABEL_FONT),
        if hov { theme::TEXT } else { theme::TEXT_2 },
    );
    let track = track_rect(r, sl);
    let cr = CornerRadius::same(4);
    p.rect_filled(track, cr, theme::BG);
    if u > 0.0 {
        let f = Rect::from_min_size(track.min, vec2((track.width() * u).max(track.height()), track.height()));
        p.rect_filled(f, cr, cw::heat(u));
    }
    // The peak: a faint cap at the end of the track.
    p.line_segment(
        [pos2(track.right(), track.top() - 2.0), pos2(track.right(), track.bottom() + 2.0)],
        Stroke::new(1.0, theme::BORDER_STRONG),
    );
    let pct_x = r.right();
    let value_x = pct_x - sl.pct - 10.0;
    p.text(
        pos2(value_x, r.center().y),
        Align2::RIGHT_CENTER,
        fmt_ipc(ipc),
        FontId::monospace(VALUE_FONT),
        if idle { theme::TEXT_3 } else { theme::TEXT },
    );
    p.text(
        pos2(pct_x, r.center().y),
        Align2::RIGHT_CENTER,
        if idle { "idle".to_string() } else { format!("{:.0}%", u * 100.0) },
        FontId::monospace(PCT_FONT),
        if idle { theme::WARN } else { theme::TEXT_3 },
    );
}

/// A label of the axis under the bars.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tick {
    Zero,
    Mean,
    /// "4.0 peak", or just "4.0" where that does not fit.
    Peak,
    PeakShort,
    /// `q` quarters of the peak (1 to 3).
    Quarter(u8),
}

/// At most this many axis labels.
const TICKS: usize = 6;

/// The axis labels that fit between `x0` and `x1`, by priority: "mean"
/// under the mean line, 0 and the peak at the ends, then the middle and
/// the quarter ticks wherever they fit. `width` gives each label's width.
/// Returns the labels with their left and right edges; no two overlap.
pub fn axis_ticks(
    x0: f32,
    x1: f32,
    mean_x: Option<f32>,
    width: impl Fn(Tick) -> f32,
) -> ([(Tick, f32, f32); TICKS], usize) {
    const PAD: f32 = 8.0;
    let mut out = [(Tick::Zero, 0.0f32, 0.0f32); TICKS];
    let mut n = 0;
    let place = |t: Tick, out: &mut [(Tick, f32, f32); TICKS], n: &mut usize| {
        let w = width(t);
        let x = match t {
            Tick::Zero => x0,
            Tick::Peak | Tick::PeakShort => x1 - w,
            Tick::Mean => mean_x.unwrap_or(x0).clamp(x0 + w / 2.0, (x1 - w / 2.0).max(x0 + w / 2.0)) - w / 2.0,
            Tick::Quarter(q) => x0 + (x1 - x0) * q as f32 / 4.0 - w / 2.0,
        };
        let fits = x >= x0 - 0.5 && x + w <= x1 + 0.5;
        let k = *n;
        if k < TICKS && fits && out[..k].iter().all(|&(_, l, r)| x + w + PAD <= l || x >= r + PAD) {
            out[k] = (t, x, x + w);
            *n += 1;
            true
        } else {
            false
        }
    };
    if mean_x.is_some() {
        place(Tick::Mean, &mut out, &mut n);
    }
    if !place(Tick::Peak, &mut out, &mut n) && !place(Tick::PeakShort, &mut out, &mut n) {
        // Too narrow for both: the scale's end matters more than the mean.
        n = 0;
        place(Tick::PeakShort, &mut out, &mut n);
    }
    place(Tick::Zero, &mut out, &mut n);
    for q in [2, 1, 3] {
        place(Tick::Quarter(q), &mut out, &mut n);
    }
    (out, n)
}

/// The axis under a column of bars (see [`axis_ticks`]).
fn axis(p: &egui::Painter, x0: f32, x1: f32, top: f32, peak: f64, mean_x: Option<f32>) {
    let font = FontId::proportional(AXIS_FONT);
    let bold = FontId::new(AXIS_FONT, theme::semibold());
    let text = |t: Tick| match t {
        Tick::Zero => "0".to_string(),
        Tick::Mean => "mean".to_string(),
        Tick::Peak => format!("{} peak", fmt_peak(peak)),
        Tick::PeakShort => fmt_peak(peak),
        Tick::Quarter(q) => fmt_tick(peak * q as f64 / 4.0),
    };
    let font_of = |t: Tick| if t == Tick::Mean { &bold } else { &font };
    let (ticks, n) = axis_ticks(x0, x1, mean_x, |t| cw::text_w(p, &text(t), font_of(t)));
    for &(t, left, _) in &ticks[..n] {
        let c = if t == Tick::Mean { theme::TEXT_2 } else { theme::TEXT_3 };
        p.text(pos2(left, top + 5.0), Align2::LEFT_TOP, text(t), font_of(t).clone(), c);
    }
}

/// One heat cell: the CU's share of the peak, numbered in `label` points.
fn cell(p: &egui::Painter, r: Rect, i: usize, ipc: f64, peak: f64, hov: bool, label: Option<f32>) {
    let cr = CornerRadius::same(if r.height() >= 20.0 { 4 } else { 3 });
    let idle = ipc <= 0.0;
    let fill = if idle { theme::BG } else { cell_fill(util(ipc, peak)) };
    let stroke = if hov {
        Stroke::new(1.5, theme::TEXT)
    } else if idle {
        Stroke::new(1.0, theme::BORDER_STRONG)
    } else {
        Stroke::NONE
    };
    p.rect(r, cr, fill, stroke, StrokeKind::Inside);
    if let Some(fs) = label {
        let c = if idle { theme::TEXT_3 } else { crate::arch::heat::text_on(fill) };
        let c = theme::mix(fill, c, 0.82);
        p.text(r.center(), Align2::CENTER_CENTER, i.to_string(), FontId::new(fs, theme::semibold()), c);
    }
}

/// The font size of the grid's CU numbers: the largest of 10, 9 and 8
/// points at which the widest number fits every cell, else none (every
/// cell is numbered, or none is).
fn label_size(p: &egui::Painter, n: usize, cell: f32, side: f32) -> Option<f32> {
    let widest = n.saturating_sub(1).to_string();
    [10.0, 9.0, 8.0]
        .into_iter()
        .find(|&f| side >= f + 6.0 && cw::text_w(p, &widest, &FontId::new(f, theme::semibold())) + 5.0 <= cell)
}

/// A heat cell's fill: the Cores tab's ramp, deepened over the card so a
/// wall of cells stays calm and its labels legible.
pub fn cell_fill(u: f32) -> egui::Color32 {
    theme::mix(theme::CARD, cw::heat(u), 0.68)
}

/// The ramp from idle to the peak, under the grid.
fn legend(p: &egui::Painter, r: Rect, peak: f64, idle: bool) {
    let font = FontId::proportional(AXIS_FONT);
    let y = r.top() + 6.0 + 4.0;
    let ramp_w = 140.0f32.min(r.width() * 0.4);
    let peak_txt = format!("{} peak", fmt_peak(peak));
    let peak_w = cw::text_w(p, &peak_txt, &font);
    let x1 = r.right() - peak_w - 6.0;
    let x0 = x1 - ramp_w;
    p.text(pos2(r.right(), y), Align2::RIGHT_CENTER, peak_txt, font.clone(), theme::TEXT_3);
    p.text(pos2(x0 - 6.0, y), Align2::RIGHT_CENTER, "0", font.clone(), theme::TEXT_3);
    // The ramp in thin slices.
    let steps = 28;
    let sw = ramp_w / steps as f32;
    for k in 0..steps {
        let u = (k as f32 + 0.5) / steps as f32;
        let sr = Rect::from_min_max(pos2(x0 + k as f32 * sw, y - 3.5), pos2(x0 + (k + 1) as f32 * sw + 0.5, y + 3.5));
        p.rect_filled(sr, CornerRadius::ZERO, cell_fill(u));
    }
    p.rect_stroke(
        Rect::from_min_max(pos2(x0, y - 3.5), pos2(x1, y + 3.5)),
        CornerRadius::same(2),
        Stroke::new(1.0, theme::CARD),
        StrokeKind::Outside,
    );
    let mut left = r.left();
    if idle {
        let sw = Rect::from_center_size(pos2(left + 5.0, y), vec2(10.0, 10.0));
        p.rect(sw, CornerRadius::same(2), theme::BG, Stroke::new(1.0, theme::BORDER_STRONG), StrokeKind::Inside);
        left += 16.0;
        p.text(pos2(left, y), Align2::LEFT_CENTER, "idle", FontId::proportional(11.0), theme::TEXT_3);
        left += 40.0;
    }
    let tip = "Hover a cell for the CU's details";
    if left + cw::text_w(p, tip, &FontId::proportional(11.0)) + 16.0 < x0 - 14.0 {
        p.text(pos2(left, y), Align2::LEFT_CENTER, tip, FontId::proportional(11.0), theme::TEXT_3);
    }
}

/// The hover card of CU `i`.
fn cu_rows(inp: &Input, i: usize, peak: f64, sum: &Summary, mimd: bool) -> Vec<(String, String)> {
    let s = inp.stats;
    let ipc = s.ipc_per_sm.get(i).copied().unwrap_or(0.0);
    let mut rows = vec![("IPC".to_string(), format!("{} of {} peak", fmt_ipc(ipc), fmt_peak(peak)))];
    let per = s.issue_units_per_sm.max(1) as usize;
    if let Some(sl) = s.scheduler_stalls.get(i * per..(i + 1) * per) {
        let (issued, total) = sl.iter().fold((0u64, 0u64), |a, b| (a.0 + b.issued, a.1 + b.total()));
        if total > 0 {
            rows.push(("Issue utilization".into(), format!("{:.1}%", issued as f64 * 100.0 / total as f64)));
        }
    }
    if sum.n > 1 && sum.mean > 0.0 {
        rows.push(("Against the mean".into(), format!("{:+.0}%", (ipc / sum.mean - 1.0) * 100.0)));
    }
    if let Some(&n) = s.sm_warp_insts.get(i) {
        rows.push((if mimd { "Thread instructions" } else { "SG instructions" }.into(), fmt_sep(n)));
    }
    if let Some(&a) = s.sm_active_cycles.get(i) {
        rows.push((
            "Active cycles".into(),
            format!("{} ({:.0}%)", fmt_sep(a), a as f64 * 100.0 / s.cycles.max(1) as f64),
        ));
    }
    if let Some(cu) = inp.cores.and_then(|c| c.cus.iter().find(|cu| cu.id as usize == i).map(|cu| (c, cu))) {
        let (c, cu) = cu;
        if !c.done {
            rows.push(("Resident WGs".into(), format!("{} of {}", cu.resident_wgs, c.max_wgs_per_cu)));
        }
        rows.push(("WGs done".into(), fmt_sep(cu.wgs_done)));
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heat_of(ipc: f64, peak: f64) -> egui::Color32 {
        cw::heat(util(ipc, peak))
    }

    /// Inner width of the dashboard's right-hand cards for a window
    /// `window` points wide (the central panel, two columns, the card's
    /// margins).
    fn card_w(window: f32) -> f32 {
        // The configuration panel (350 points) and the margins.
        let central = window - 386.0;
        (central - 14.0) / 2.0 - 30.0
    }

    #[test]
    fn peak_is_schedulers_times_issue_width() {
        assert_eq!(peak_ipc(4, 1), 4.0);
        assert_eq!(peak_ipc(2, 2), 4.0);
        assert_eq!(peak_ipc(0, 0), 1.0, "a degenerate configuration still has a positive peak");
        assert_eq!(util(1.0, 4.0), 0.25);
        assert_eq!(util(9.0, 4.0), 1.0);
        assert_eq!(util(f64::NAN, 4.0), 0.0);
        assert_eq!(util(1.0, 0.0), 0.0);
    }

    #[test]
    fn issue_width_from_the_slots() {
        let mut s = LaunchStats { cycles: 100, issue_units_per_sm: 2, ..Default::default() };
        let mut b = simpipe_core::gpu::StallBreakdown { issued: 50, ..Default::default() };
        b.idle = 150;
        s.scheduler_stalls = vec![b; 2];
        assert_eq!(issue_width(&s, None), 2);
        s.scheduler_stalls.clear();
        assert_eq!(issue_width(&s, None), 1);
    }

    #[test]
    fn summary_and_imbalance() {
        let s = Summary::of(&[0.5, 1.0, 0.0, 0.5]);
        assert_eq!((s.n, s.idle), (4, 1));
        assert_eq!((s.min, s.min_cu, s.max, s.max_cu), (0.0, 2, 1.0, 1));
        assert!((s.mean - 0.5).abs() < 1e-12);
        assert!((s.imbalance() - 1.0).abs() < 1e-12);
        let b = Summary::of(&[0.46; 16]);
        assert_eq!(b.imbalance(), 0.0);
        assert_eq!(b.idle, 0);
        assert_eq!(Summary::of(&[]).imbalance(), 0.0);
    }

    #[test]
    fn ticks() {
        assert_eq!(fmt_tick(0.0), "0");
        assert_eq!(fmt_tick(0.25), "0.25");
        assert_eq!(fmt_tick(0.5), "0.5");
        assert_eq!(fmt_tick(2.0), "2");
        assert_eq!(fmt_tick(1.25), "1.25");
        assert_eq!(fmt_peak(4.0), "4.0");
        assert_eq!(fmt_peak(2.5), "2.5");
    }

    #[test]
    fn axis_labels_never_overlap() {
        let width = |t: Tick| match t {
            Tick::Zero => 7.0,
            Tick::Mean => 28.0,
            Tick::Peak => 44.0,
            Tick::PeakShort => 18.0,
            Tick::Quarter(_) => 20.0,
        };
        for span in [60.0f32, 100.0, 150.0, 300.0, 500.0] {
            for m in [None, Some(0.0f32), Some(0.1), Some(0.3), Some(0.5), Some(0.9), Some(1.0)] {
                let mean_x = m.map(|f| 10.0 + span * f);
                let (t, n) = axis_ticks(10.0, 10.0 + span, mean_x, width);
                let t = &t[..n];
                for (i, a) in t.iter().enumerate() {
                    assert!(a.1 >= 9.5 && a.2 <= 10.5 + span, "{span} {m:?}: {a:?} outside the axis");
                    for b in &t[i + 1..] {
                        assert!(a.2 <= b.1 || b.2 <= a.1, "{span} {m:?}: {a:?} overlaps {b:?}");
                    }
                }
                // The mean is labelled unless it sits on the peak's label
                // (its dashed line still shows it).
                if span >= 100.0 && m.is_none_or(|f| f <= 0.6) {
                    assert_eq!(t.iter().any(|x| x.0 == Tick::Mean), m.is_some(), "{span} {m:?}: the mean");
                }
                assert!(t.iter().any(|x| matches!(x.0, Tick::Peak | Tick::PeakShort)), "{span} {m:?}: the peak");
            }
        }
        // A wide axis has every label.
        let (_, n) = axis_ticks(0.0, 500.0, None, width);
        assert_eq!(n, 5);
    }

    #[test]
    fn colour_follows_the_share_of_the_peak() {
        // The same IPC reads hotter on a smaller peak, and idle is the cool end.
        assert_eq!(heat_of(0.5, 1.0), cw::heat(0.5));
        assert_ne!(heat_of(0.5, 1.0), heat_of(0.5, 4.0));
        assert_eq!(heat_of(0.0, 4.0), cw::heat(0.0));
    }

    /// Every CU's row or cell lies wholly inside the body, rows never
    /// overlap, and the body stays within a sensible height: nothing is
    /// clipped and nothing scrolls, at every CU count and width.
    #[test]
    fn no_row_is_clipped() {
        let mut widths: Vec<f32> = [1600.0, 1280.0, 1600.0 / 1.25, 1280.0 / 1.25, 1600.0 / 0.9, 1280.0 / 0.9]
            .iter()
            .map(|&w| card_w(w))
            .collect();
        widths.extend((240..=1000).step_by(20).map(|w| w as f32));
        for n in [1usize, 2, 4, 8, 9, 12, 16, 17, 32, 64, 80, 100, 128, 256] {
            for &w in &widths {
                let p = Plan::new(n, w);
                let body = Rect::from_min_size(egui::Pos2::ZERO, vec2(w, p.body_h));
                for i in 0..n {
                    let r = p.item(i);
                    assert!(
                        body.expand(0.01).contains_rect(r),
                        "{n} CUs at {w}: CU {i} {r:?} outside the body {body:?}"
                    );
                    assert!(r.height() >= CELL_MIN - 0.01 && r.width() >= 1.0, "{n} CUs at {w}: CU {i} too small");
                    if i > 0 {
                        assert!(
                            !p.item(i - 1).shrink(0.01).intersects(r.shrink(0.01)),
                            "{n} CUs at {w}: CUs {} and {i} overlap",
                            i - 1
                        );
                    }
                }
                assert!(p.h >= p.body_h);
                match p.shape {
                    Form::Bars { .. } => {
                        assert!(n <= ROWS2_MAX);
                        assert!(p.body_h <= ROWS_MAX as f32 * ROW_H + 0.01, "{n} CUs at {w}: {} tall", p.body_h);
                    }
                    Form::Grid { .. } => {
                        // The cap holds down to the smallest cells (256 CUs
                        // in a narrow card may need more rows than that).
                        if n <= 128 && w >= 400.0 {
                            assert!(p.body_h <= GRID_MAX_H + 0.01, "{n} CUs at {w}: {} tall", p.body_h);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn shapes_by_cu_count() {
        let w = card_w(1600.0);
        assert_eq!(Plan::new(1, w).shape, Form::Bars { cols: 1 });
        assert_eq!(Plan::new(4, w).shape, Form::Bars { cols: 1 });
        assert_eq!(Plan::new(16, w).shape, Form::Bars { cols: 2 });
        assert!(matches!(Plan::new(80, w).shape, Form::Grid { .. }));
        assert!(matches!(Plan::new(128, card_w(1280.0)).shape, Form::Grid { .. }));
        // 80 CUs in balanced rows: no orphan row.
        let p = Plan::new(80, w);
        if let Form::Grid { cols, .. } = p.shape {
            assert_eq!(80 % cols, 0, "{p:?}");
        }
        // A narrow card puts 16 CUs in a grid rather than 16 rows.
        assert!(matches!(Plan::new(16, 300.0).shape, Form::Grid { .. }));
    }

    #[test]
    fn hover_card_rows() {
        let mut s =
            LaunchStats { cycles: 1000, issue_units_per_sm: 2, exec_model: "simt".into(), ..Default::default() };
        s.ipc_per_sm = vec![1.0, 0.5];
        s.sm_warp_insts = vec![1000, 500];
        s.sm_active_cycles = vec![1000, 600];
        let b = |issued| simpipe_core::gpu::StallBreakdown { issued, idle: 1000 - issued, ..Default::default() };
        s.scheduler_stalls = vec![b(600), b(400), b(300), b(200)];
        let sum = Summary::of(&s.ipc_per_sm);
        let rows = cu_rows(&Input { stats: &s, cores: None }, 1, 2.0, &sum, false);
        let get = |k: &str| rows.iter().find(|r| r.0 == k).map(|r| r.1.as_str());
        assert_eq!(get("IPC"), Some("0.50 of 2.0 peak"));
        assert_eq!(get("Issue utilization"), Some("25.0%"), "CU 1's two schedulers: 500 of 2000 slots");
        assert_eq!(get("Against the mean"), Some("-33%"));
        assert_eq!(get("SG instructions"), Some("500"));
        assert_eq!(get("Active cycles"), Some("600 (60%)"));
        assert_eq!(get("Resident WGs"), None);
        // While the launch runs, the snapshot adds the CU's resident WGs.
        let cu = simpipe_core::gpu::CuSnapshot { id: 1, resident_wgs: 3, wgs_done: 7, ..Default::default() };
        let snap = GpuCoresSnapshot { max_wgs_per_cu: 8, cus: vec![Default::default(), cu], ..Default::default() };
        let rows = cu_rows(&Input { stats: &s, cores: Some(&snap) }, 1, 2.0, &sum, false);
        let get = |k: &str| rows.iter().find(|r| r.0 == k).map(|r| r.1.as_str());
        assert_eq!(get("Resident WGs"), Some("3 of 8"));
        assert_eq!(get("WGs done"), Some("7"));
    }

    /// Draws the card headless and checks that what it allocates is the
    /// planned height, so the card frame grows with it (no inner scroll).
    #[test]
    fn card_allocates_its_plan() {
        let ctx = egui::Context::default();
        for n in [1usize, 4, 16, 80, 128] {
            for window in [1600.0f32, 1280.0] {
                let mut s = LaunchStats {
                    cycles: 1000,
                    issue_units_per_sm: 4,
                    exec_model: "simt".into(),
                    ..Default::default()
                };
                s.ipc_per_sm = (0..n).map(|i| (i % 5) as f64 * 0.4).collect();
                s.sm_warp_insts = vec![400; n];
                s.sm_active_cycles = vec![900; n];
                let w = card_w(window);
                let mut got = None;
                let input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, vec2(window, 4000.0))),
                    ..Default::default()
                };
                let mut out = ctx.run_ui(input, |ui| {
                    ui.allocate_ui(vec2(w, 4000.0), |ui| {
                        ui.set_width(w);
                        let before = ui.cursor().top();
                        let plan = card(ui, &Input { stats: &s, cores: None });
                        let after = ui.min_rect().bottom();
                        got = Some((plan, before, after));
                    });
                });
                out.textures_delta.clear();
                let (plan, before, after) = got.unwrap();
                assert_eq!(plan.n, n);
                assert!((plan.w - w).abs() < 1.0, "{n} CUs at {window}: body {} wide in {w}", plan.w);
                // Title, pills and the body, all inside the card's own rect.
                assert!(after - before >= plan.h, "{n} CUs at {window}");
                assert!(after - before <= plan.h + 120.0, "{n} CUs at {window}: {} tall", after - before);
            }
        }
    }
}
