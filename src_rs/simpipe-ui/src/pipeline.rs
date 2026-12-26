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

/// Identifies a record within a window: out-of-order cores reuse the id of
/// a squashed micro-op for its replay, which is fetched later.
pub type RecKey = (u64, u64);

/// What changed in the last single step (or slow-speed tick).
#[derive(Clone, Debug)]
pub struct StepChange {
    pub from_cycle: u64,
    pub to_cycle: u64,
    pub committed: u64,
    /// Micro-ops that completed (appeared in the record) or changed.
    pub ids: HashSet<RecKey>,
    pub at: Instant,
}

/// Records that are new or whose stage timestamps changed.
pub fn changed_ids(prev: &[PipeRecord], now: &[PipeRecord]) -> HashSet<RecKey> {
    let old: HashMap<RecKey, (&[u64; 6], bool)> = prev.iter().map(|r| (r.key(), (&r.stages, r.squashed))).collect();
    now.iter()
        .filter(|r| old.get(&r.key()).is_none_or(|(st, sq)| **st != r.stages || *sq != r.squashed))
        .map(|r| r.key())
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
    pinned: Option<RecKey>,
    cache_key: (u64, usize, bool, Option<RecKey>),
    rows: Vec<usize>,
    span: (u64, u64),
    /// Scripted hover for demo recordings (row index from the end).
    pub demo_hover: Option<usize>,
    /// Last single-step change (for the highlight and the toolbar readout).
    pub change: Option<StepChange>,
    /// Instruction filter, as edited in the toolbar.
    pub filter: InstrFilter,
    /// The filter the cached rows were built with.
    applied: InstrFilter,
    /// Per cached row: true when it is shown dimmed (dim mode, no match).
    dimmed: Vec<bool>,
    /// Records passing the filter in the current snapshot.
    matched: usize,
    /// Hardware threads present in the current snapshot.
    tids: Vec<u32>,
    /// Width of the step readout's slot: it only grows during a run, so the
    /// controls after it keep still.
    readout_w: f32,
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
            cache_key: (u64::MAX, 0, true, None),
            rows: Vec::new(),
            span: (0, 0),
            demo_hover: None,
            change: None,
            filter: InstrFilter::default(),
            applied: InstrFilter::default(),
            dimmed: Vec::new(),
            matched: 0,
            tids: Vec::new(),
            readout_w: 0.0,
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
        for (_, c) in r.reached_stages() {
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
/// Stage `i` occupies the cycles from its own timestamp up to (excluding)
/// the next reached stage; stages left in the cycle they were entered are
/// omitted. The last reached stage (retire, or the flush of a squashed
/// micro-op) occupies its one cycle.
pub fn segments(r: &PipeRecord) -> Vec<(usize, u64, u64)> {
    let reached: Vec<(usize, u64)> = r.reached_stages().collect();
    let mut out = Vec::with_capacity(reached.len());
    for w in reached.windows(2) {
        let (s, a) = w[0];
        let (_, b) = w[1];
        if b > a {
            out.push((s, a, b));
        }
    }
    if let Some(&(s, c)) = reached.last() {
        out.push((s, c, c + 1));
    }
    out
}

/// The segment a micro-op entered during a step that simulated cycles
/// `[from, to)`: the latest one starting in that range.
pub fn entered_segment(r: &PipeRecord, from: u64, to: u64) -> Option<(usize, u64, u64)> {
    segments(r).into_iter().rev().find(|&(_, a, _)| a >= from && a < to)
}

/// Horizontal pixel extent of a segment `[a, b)` for `x_of(cycle)` mapping
/// cycle starts to pixels: exactly `b - a` cycles wide (minus a hairline
/// gap), at least `min_w` so short stages stay visible. Retire is a tick.
pub fn segment_px(s: usize, a: u64, b: u64, x_of: impl Fn(u64) -> f32, min_w: f32) -> (f32, f32) {
    let xa = x_of(a);
    if s == 5 {
        return (xa, xa + 3.0);
    }
    (xa, (x_of(b) - 0.5).max(xa + min_w))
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

/// Instruction groups offered as filter chips.
const GROUPS: [(&str, &str); 7] = [
    ("Loads", "Loads and atomics"),
    ("Stores", "Stores"),
    ("Branches", "Conditional branches and jumps"),
    ("Integer", "Integer ALU operations"),
    ("Mul/Div", "Integer multiply and divide"),
    ("FP/SIMD", "Floating-point and SIMD operations"),
    ("System", "System calls, CSR accesses, fences and no-ops"),
];

/// Index into [`GROUPS`] for a micro-op class name.
pub fn group_of(class: &str) -> usize {
    match class {
        "load" | "atomic" => 0,
        "store" => 1,
        "branch" | "jump" => 2,
        "int_alu" => 3,
        "int_mul" | "int_div" => 4,
        c if c.starts_with("fp") || c.starts_with("simd") => 5,
        _ => 6,
    }
}

fn group_color(g: usize) -> Color32 {
    match g {
        0 => theme::SERIES[0],
        1 => theme::SERIES[6],
        2 => theme::SERIES[5],
        3 => theme::BORDER_STRONG,
        4 => theme::SERIES[3],
        5 => theme::SERIES[2],
        _ => theme::ERROR,
    }
}

const FILTER_HELP: &str = "Type words to keep matching micro-ops; all words must match.\n\
    - a mnemonic or its prefix: add, ld, fmadd\n\
    - a register or operand: a0, sp, rax\n\
    - a PC: 0x10074 (or 4+ hex digits)\n\
    - a function name: main, memcpy\n\
    - a class: load, store, branch, int_div, fp_add\n\
    Start a word with ! to exclude it, e.g. !nop.\n\
    Ctrl+F focuses this box, Esc clears it.";

/// Which micro-ops the pipeline diagram shows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InstrFilter {
    /// Free-text query (see [`FILTER_HELP`]).
    pub text: String,
    /// Bit `g` keeps group `g` of [`GROUPS`]; 0 keeps every group.
    pub groups: u8,
    pub mispredicted: bool,
    pub long_latency: bool,
    pub squashed: bool,
    /// Keep only this hardware thread.
    pub thread: Option<u32>,
    /// Dim non-matching micro-ops instead of hiding them.
    pub dim: bool,
}

/// One word of a text query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Term {
    neg: bool,
    word: String,
    /// The word as a PC fragment (hex digits), when it looks like one.
    pc: Option<String>,
}

impl InstrFilter {
    /// True when the filter removes or dims anything.
    pub fn is_active(&self) -> bool {
        !self.text.trim().is_empty()
            || self.groups != 0
            || self.mispredicted
            || self.long_latency
            || self.squashed
            || self.thread.is_some()
    }

    /// Reset every criterion (the hide/dim mode is kept).
    pub fn clear(&mut self) {
        *self = InstrFilter { dim: self.dim, ..Default::default() };
    }

    /// Parse the text query into terms.
    pub fn terms(&self) -> Vec<Term> {
        self.text
            .split_whitespace()
            .filter_map(|w| {
                let (neg, w) = match w.strip_prefix('!') {
                    Some(rest) => (true, rest),
                    None => (false, w),
                };
                if w.is_empty() {
                    return None;
                }
                let word = w.to_ascii_lowercase();
                let hex = word.strip_prefix("0x");
                let pc = match hex {
                    Some(h) if !h.is_empty() && h.chars().all(|c| c.is_ascii_hexdigit()) => {
                        Some(h.trim_start_matches('0').to_string())
                    }
                    None if word.len() >= 4
                        && word.chars().all(|c| c.is_ascii_hexdigit())
                        && word.chars().any(|c| c.is_ascii_digit()) =>
                    {
                        Some(word.clone())
                    }
                    _ => None,
                };
                Some(Term { neg, word, pc })
            })
            .collect()
    }

    /// Does `r` pass the filter? `sym` is the enclosing function name, if known.
    pub fn matches(&self, r: &PipeRecord, terms: &[Term], sym: Option<&str>) -> bool {
        if self.groups != 0 && self.groups & (1 << group_of(&r.class)) == 0 {
            return false;
        }
        if self.mispredicted && !r.mispredicted {
            return false;
        }
        if self.long_latency && r.mem_latency < LONG_LAT {
            return false;
        }
        if self.squashed && !r.squashed {
            return false;
        }
        if self.thread.is_some_and(|t| t != r.tid) {
            return false;
        }
        if terms.is_empty() {
            return true;
        }
        let dis = r.disasm.to_ascii_lowercase();
        let mnemonic = dis.split_whitespace().next().unwrap_or("");
        let pc_hex = format!("{:x}", r.pc);
        let sym = sym.map(|s| s.to_ascii_lowercase());
        terms.iter().all(|t| {
            let hit = mnemonic.starts_with(t.word.as_str())
                || dis.split(|c: char| !(c.is_ascii_alphanumeric() || c == '.' || c == '_')).any(|w| w == t.word)
                || r.class == t.word
                || t.pc.as_deref().is_some_and(|p| !p.is_empty() && pc_hex.contains(p))
                || sym.as_deref().is_some_and(|s| s.contains(t.word.as_str()));
            hit != t.neg
        })
    }
}

/// Rows of the diagram after filtering.
#[derive(Debug, Default, PartialEq)]
pub struct FilteredRows {
    /// Index into the records of each row, top to bottom.
    pub rows: Vec<usize>,
    /// Per row: shown dimmed (dim mode, no match).
    pub dimmed: Vec<bool>,
    /// Records passing the filter.
    pub matched: usize,
    /// Hardware threads present in the records.
    pub tids: Vec<u32>,
}

/// Apply `filter` to `recs`: hide mode keeps only matching records, dim mode
/// keeps every record and marks the others. `sym_of` names the function
/// containing a PC.
pub fn filter_rows<'s>(
    recs: &[PipeRecord],
    filter: &InstrFilter,
    show_squashed: bool,
    sym_of: impl Fn(u64) -> Option<&'s str>,
) -> FilteredRows {
    let active = filter.is_active();
    let terms = filter.terms();
    let mut out = FilteredRows::default();
    for (i, r) in recs.iter().enumerate() {
        if !out.tids.contains(&r.tid) {
            out.tids.push(r.tid);
        }
        if !show_squashed && r.squashed {
            continue;
        }
        let m = !active || filter.matches(r, &terms, if terms.is_empty() { None } else { sym_of(r.pc) });
        out.matched += usize::from(m);
        if m || filter.dim {
            out.rows.push(i);
            out.dimmed.push(!m);
        }
    }
    out.tids.sort_unstable();
    out
}

/// A rounded toggle chip with an optional colour dot.
fn filter_chip(ui: &mut egui::Ui, label: &str, dot: Option<Color32>, on: bool) -> egui::Response {
    let font = FontId::proportional(12.5);
    let g = ui.painter().layout_no_wrap(label.to_string(), font, if on { theme::TEXT } else { theme::TEXT_2 });
    let pad = if dot.is_some() { 24.0 } else { 12.0 };
    let size = vec2(g.size().x + pad + 10.0, 24.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let hovered = resp.hovered();
    let (fill, stroke) = if on {
        (Color32::from_rgba_unmultiplied(0x6A, 0xA6, 0xFF, 40), Stroke::new(1.0, theme::ACCENT))
    } else if hovered {
        (theme::RAISED, Stroke::new(1.0, theme::BORDER_STRONG))
    } else {
        (theme::SURFACE, Stroke::new(1.0, theme::BORDER))
    };
    let p = ui.painter();
    p.rect(rect, CornerRadius::same(12), fill, stroke, StrokeKind::Inside);
    let mut x = rect.left() + 10.0;
    if let Some(c) = dot {
        p.circle_filled(pos2(x + 4.0, rect.center().y), 4.0, c);
        x += 14.0;
    }
    p.galley(pos2(x, rect.center().y - g.size().y / 2.0), g, theme::TEXT);
    if hovered {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    resp
}

impl PipelineView {
    /// The toolbar, the filter row and the legend, one below the other;
    /// `lead` adds controls at the start of the toolbar's row.
    pub fn toolbar(&mut self, ui: &mut egui::Ui, n: usize, on_export: &mut bool, lead: &mut dyn FnMut(&mut egui::Ui)) {
        // The controls come in groups that wrap as units: on a narrow
        // window (or a large interface scale) a group moves to the next
        // row whole, and Export Kanata keeps to the right end of its row.
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            widgets::wrap_group(ui, "pipe_status", |ui| {
                lead(ui);
                // Fixed-width slots: the counts and the step readout change at
                // every step, and the controls after them must not move.
                let (text, template) = if self.filter.is_active() {
                    (
                        format!(
                            "{} of {} micro-ops match",
                            widgets::fmt_sep(self.matched as u64),
                            widgets::fmt_sep(n as u64)
                        ),
                        "8,888,888 of 8,888,888 micro-ops match",
                    )
                } else {
                    (format!("{} micro-ops", widgets::fmt_sep(n as u64)), "8,888,888 micro-ops")
                };
                widgets::fixed_slot(ui, caption_width(ui, template).max(caption_width(ui, &text)), |ui| {
                    ui.label(theme::caption(&text));
                });
                ui.add_space(8.0);
                let template = step_readout_width(ui, None);
                match &self.change {
                    Some(c) => {
                        self.readout_w = self.readout_w.max(template).max(step_readout_width(ui, Some(c)));
                        step_readout(ui, c, self.readout_w);
                    }
                    None => {
                        // No step yet (or a new run): reserve the slot.
                        self.readout_w = template;
                        ui.allocate_exact_size(vec2(template, 26.0), Sense::hover());
                    }
                }
                ui.add_space(4.0);
            });
            widgets::wrap_group(ui, "pipe_view", |ui| {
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
            });
            widgets::wrap_group(ui, "pipe_density", |ui| {
                let sel = match self.density {
                    Density::Compact => 0,
                    Density::Default => 1,
                    Density::Comfortable => 2,
                };
                if let Some(i) = widgets::segmented(ui, "density", &["Compact", "Default", "Large"], sel, 28.0) {
                    self.density = [Density::Compact, Density::Default, Density::Comfortable][i];
                }
                ui.add_space(6.0);
            });
            widgets::wrap_group(ui, "pipe_zoom", |ui| {
                ui.label(theme::hint("Zoom"));
                ui.add(
                    egui::Slider::new(&mut self.px_per_cycle, 1.0..=48.0)
                        .logarithmic(true)
                        .show_value(false)
                        .trailing_fill(true),
                )
                .on_hover_text("Pixels per cycle (Ctrl + wheel over the diagram)");
                ui.checkbox(&mut self.show_squashed, theme::dim("Squashed"));
            });
            // Export Kanata at the right end of its row.
            let w = widgets::wrap_group_width(ui, "pipe_export");
            let gap = ui.available_size_before_wrap().x - w - ui.spacing().item_spacing.x;
            if w > 0.0 && gap > 0.0 {
                ui.add_space(gap);
            }
            let clicked = widgets::wrap_group(ui, "pipe_export", |ui| {
                widgets::button(ui, Some(Icon::Export), "Export Kanata", Kind::Secondary)
                    .on_hover_text("Save this window as a Kanata log for the Konata viewer")
                    .clicked()
            });
            if clicked {
                *on_export = true;
            }
        });
        ui.add_space(6.0);
        self.filter_bar(ui);
        ui.add_space(4.0);
        // Each key stays with its swatch when the legend wraps; wrapped
        // rows sit close, as one block.
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.spacing_mut().interact_size.y = 18.0;
            for i in 0..6 {
                widgets::wrap_group(ui, ("pipe_key", i), |ui| legend_chip(ui, i));
            }
            ui.add_space(6.0);
            widgets::wrap_group(ui, "pipe_key_long", |ui| {
                legend_custom(ui, "Long-latency load", theme::STAGE_LONG, true, "Execute took 20+ cycles (cache miss).")
            });
            widgets::wrap_group(ui, "pipe_key_squashed", |ui| {
                legend_custom(
                    ui,
                    "Squashed",
                    theme::ERROR,
                    false,
                    "Squashed by a memory-order violation and re-fetched.",
                )
            });
            widgets::wrap_group(ui, "pipe_key_mispredict", |ui| {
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
        });
    }

    /// The filter row: text query, group chips, attribute toggles, threads and mode.
    fn filter_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let id = egui::Id::unique("pipeline_filter_text");
            let resp = widgets::wrap_group(ui, "pipe_filter_text", |ui| {
                widgets::icon(ui, Icon::Search, 16.0, theme::TEXT_3);
                ui.add(
                    egui::TextEdit::singleline(&mut self.filter.text)
                        .id(id)
                        .hint_text("Filter, e.g.  ld  a0  0x1006  main")
                        .desired_width(260.0),
                )
                .on_hover_text(FILTER_HELP)
            });
            let focus = ui.input_mut(|i| {
                i.consume_shortcut(&egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::F))
            });
            if focus {
                resp.request_focus();
            }
            if resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.filter.text.clear();
            }
            ui.add_space(4.0);
            for (g, (name, help)) in GROUPS.iter().enumerate() {
                let on = self.filter.groups & (1 << g) != 0;
                if filter_chip(ui, name, Some(group_color(g)), on)
                    .on_hover_text(format!("{help}. Select several groups to combine them."))
                    .clicked()
                {
                    self.filter.groups ^= 1 << g;
                }
            }
            ui.add_space(4.0);
            let toggles: [(&str, &str, bool); 3] = [
                ("Mispredicted", "Only branches that were mispredicted", self.filter.mispredicted),
                ("Long latency", "Only loads that took 20 or more cycles (cache misses)", self.filter.long_latency),
                ("Squashed", "Only micro-ops squashed by a memory-order violation", self.filter.squashed),
            ];
            for (k, (name, help, on)) in toggles.into_iter().enumerate() {
                if filter_chip(ui, name, None, on).on_hover_text(help).clicked() {
                    match k {
                        0 => self.filter.mispredicted ^= true,
                        1 => self.filter.long_latency ^= true,
                        _ => self.filter.squashed ^= true,
                    }
                }
            }
            if self.tids.len() > 1 {
                ui.add_space(4.0);
                let tids = self.tids.clone();
                for t in tids {
                    let on = self.filter.thread == Some(t);
                    if filter_chip(ui, &format!("T{t}"), None, on)
                        .on_hover_text(format!("Only hardware thread {t}"))
                        .clicked()
                    {
                        self.filter.thread = if on { None } else { Some(t) };
                    }
                }
            }
            ui.add_space(4.0);
            let sel = usize::from(self.filter.dim);
            if let Some(i) = widgets::segmented(ui, "filter_mode", &["Hide", "Dim"], sel, 24.0) {
                self.filter.dim = i == 1;
            }
            if self.filter.is_active()
                && widgets::button_sized(ui, Some(Icon::Close), "Clear", Kind::Secondary, 24.0)
                    .on_hover_text("Show every micro-op again")
                    .clicked()
            {
                self.filter.clear();
            }
        });
    }

    /// Draw the diagram for `recs` (in fetch order) of a simulation whose
    /// next cycle to simulate is `now`.
    pub fn ui(&mut self, ui: &mut egui::Ui, recs: &[PipeRecord], symbols: &BTreeMap<u64, String>, now: u64) {
        // Cache the filtered row list per snapshot.
        let ck = (now, recs.len(), self.show_squashed, recs.last().map(|r| r.key()));
        if ck != self.cache_key || self.filter != self.applied {
            let refit = self.filter != self.applied && !self.filter.dim;
            self.cache_key = ck;
            self.applied = self.filter.clone();
            let sym_of =
                |pc: u64| symbols.range(..=pc).next_back().filter(|(a, _)| pc - **a < 0x4000).map(|(_, s)| s.as_str());
            let f = filter_rows(recs, &self.filter, self.show_squashed, sym_of);
            (self.rows, self.dimmed, self.matched, self.tids) = (f.rows, f.dimmed, f.matched, f.tids);
            self.span = span_of(self.rows.iter().map(|&i| &recs[i]));
            if refit && !self.rows.is_empty() {
                self.fit_pending = true;
            }
        }
        if self.rows.is_empty() && !recs.is_empty() {
            ui.add_space(60.0);
            let mut clear = false;
            ui.vertical_centered(|ui| {
                ui.label(theme::h("No micro-ops match the filter"));
                ui.label(theme::hint("The filter applies to the recorded window. Run further or change the filter."));
                ui.add_space(8.0);
                clear = widgets::button(ui, Some(Icon::Close), "Clear filter", Kind::Secondary).clicked();
            });
            if clear {
                self.filter.clear();
            }
            return;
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
        // The view extends to the current cycle so the "now" line stays in
        // sight while following.
        let (lo, hi) = (self.span.0, self.span.1.max(now));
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
        let dimmed = std::mem::take(&mut self.dimmed);
        // While following, keep the newest rows in view, also right after a run
        // restarts (when the recorded window shrinks and the old offset is stale).
        let mut area =
            egui::ScrollArea::vertical().id_salt("pipeline_rows").auto_shrink([false, false]).stick_to_bottom(follow);
        if follow {
            let bottom = (rows_n as f32 * row_h + 4.0 - ui.available_height()).max(0.0);
            area = area.vertical_scroll_offset(bottom);
        }
        let mut user_scrolled = false;
        let out = area.show_viewport(ui, |ui, viewport| {
            let (rect, resp) = ui
                .allocate_exact_size(vec2(ui.available_width(), rows_n as f32 * row_h + 4.0), Sense::click_and_drag());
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
            // Scrolling the rows by hand stops following.
            if resp.hovered() && zoom == 1.0 && ui.input(|i| i.smooth_scroll_delta.y.abs() > 0.5) {
                user_scrolled = true;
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
                if self.pinned == Some(r.key()) {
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
                (age < GLOW_SECS && !c.ids.is_empty()).then_some((c, 1.0 - age / GLOW_SECS))
            });
            if glow.is_some() {
                ui.ctx().request_repaint();
            }
            for i in vr.clone() {
                let r = &recs[rows[i]];
                let y = rect.top() + i as f32 * row_h;
                let top = y + (row_h - bar_h) / 2.0;
                if let Some((ch, a)) = glow {
                    if ch.ids.contains(&r.key()) {
                        let ease = a * a * (3.0 - 2.0 * a);
                        let band = Rect::from_min_size(pos2(x0, y), vec2(vis.right() - x0, row_h));
                        painter.rect_filled(
                            band,
                            CornerRadius::ZERO,
                            Color32::from_rgba_unmultiplied(0x6A, 0xA6, 0xFF, (48.0 * ease) as u8),
                        );
                        // Outline the stage the micro-op entered during the step.
                        if let Some((s, a0, b0)) = entered_segment(r, ch.from_cycle, ch.to_cycle) {
                            let (xa, xb) = segment_px(s, a0, b0, x_of, 2.0);
                            if xb >= x0 && xa <= vis.right() {
                                let seg = Rect::from_min_max(pos2(xa.max(x0 - 2.0), top), pos2(xb, top + bar_h));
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
                for (s, a, b) in segments(r) {
                    let (xa, xb) = segment_px(s, a, b, x_of, 1.5);
                    if xb < x0 || xa > vis.right() {
                        continue;
                    }
                    let seg = Rect::from_min_max(pos2(xa.max(x0 - 2.0), top), pos2(xb, top + bar_h));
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
                if r.mispredicted {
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
                    // Fetch was redirected when the branch resolved.
                    if r.resolve > 0 {
                        let xd = x_of(r.resolve);
                        if xd >= x0 && xd <= vis.right() {
                            let y1 = y + row_h * 7.0;
                            dashed_vline(&painter, xd, y, y1, Stroke::new(1.5, theme::ERROR));
                        }
                    }
                }
            }
            // "Now" line: everything left of it has been simulated
            // (in-order cores schedule completion and retire ahead).
            let xn = x_of(now);
            if xn >= x0 && xn <= vis.right() {
                painter.line_segment([pos2(xn, vis.top()), pos2(xn, vis.bottom())], Stroke::new(1.0, theme::ACCENT));
            }
            // Cycle cursor.
            if let (Some(c), Some(pos)) = (hover_cycle, resp.hover_pos()) {
                let _ = c;
                painter
                    .line_segment([pos2(pos.x, vis.top()), pos2(pos.x, vis.bottom())], Stroke::new(1.0, theme::TEXT_3));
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
                if let Some((ch, a)) = glow {
                    if ch.ids.contains(&r.key()) {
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
            // Dim mode: fade the micro-ops that do not match the filter.
            let fade = Color32::from_rgba_unmultiplied(theme::BG.r(), theme::BG.g(), theme::BG.b(), 185);
            for i in vr.clone() {
                if dimmed.get(i).copied().unwrap_or(false) && hover_row != Some(i) {
                    let y = rect.top() + i as f32 * row_h;
                    let band = Rect::from_min_size(pos2(vis.left(), y), vec2(vis.width(), row_h));
                    painter.rect_filled(band, CornerRadius::ZERO, fade);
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
                    let k = recs[rows[i]].key();
                    new_pin = Some(if self.pinned == Some(k) { None } else { Some(k) });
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
        self.dimmed = dimmed;
        let (pan, zoom, anchor) = out.inner;
        if user_scrolled {
            self.follow = false;
        }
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
/// Width of a caption label showing `text`.
fn caption_width(ui: &egui::Ui, text: &str) -> f32 {
    egui::WidgetText::from(theme::caption(text))
        .into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Body)
        .size()
        .x
}

/// The step readout's parts: "Cycle", the two cycles and the retired note.
fn step_readout_texts(c: Option<&StepChange>) -> (String, String, String) {
    match c {
        Some(c) => (
            widgets::fmt_sep(c.from_cycle),
            widgets::fmt_sep(c.to_cycle),
            match c.committed {
                0 => "nothing retired".into(),
                n => format!("{} retired", widgets::fmt_sep(n)),
            },
        ),
        // The slot reserved for the readout: seven-digit cycles and a
        // four-digit retire count (longer values widen it once).
        None => ("8,888,888".into(), "8,888,888".into(), "8,888 retired".into()),
    }
}

/// Width of the step readout for `c`, or of its reserved slot.
fn step_readout_width(ui: &egui::Ui, c: Option<&StepChange>) -> f32 {
    let (from, to, tail) = step_readout_texts(c);
    let p = ui.painter();
    let w = |t: String, f: FontId| p.layout_no_wrap(t, f, theme::TEXT).size().x;
    12.0 + w("Cycle".into(), FontId::new(12.0, theme::semibold()))
        + 6.0
        + w(from, FontId::monospace(12.0))
        + 22.0
        + w(to, FontId::monospace(12.0))
        + 14.0
        + w(tail, FontId::proportional(12.0))
        + 12.0
}

/// The step readout at its own width, in a slot `width` wide so the
/// toolbar keeps still.
fn step_readout(ui: &mut egui::Ui, c: &StepChange, width: f32) {
    let age = c.at.elapsed().as_secs_f32();
    let fresh = ui.ctx().animate_bool_with_time(ui.scope_id().with("step_fresh"), age < 0.6, theme::motion(0.4));
    if age < 0.7 {
        ui.ctx().request_repaint();
    }
    let font = FontId::new(12.0, theme::semibold());
    let mono = FontId::monospace(12.0);
    let a = ui.painter().layout_no_wrap("Cycle".into(), font.clone(), theme::TEXT_2);
    let b = ui.painter().layout_no_wrap(widgets::fmt_sep(c.from_cycle), mono.clone(), theme::TEXT_2);
    let d = ui.painter().layout_no_wrap(widgets::fmt_sep(c.to_cycle), mono, theme::TEXT);
    let (_, _, tail) = step_readout_texts(Some(c));
    let t = ui.painter().layout_no_wrap(tail.clone(), FontId::proportional(12.0), theme::TEXT_3);
    let natural = step_readout_width(ui, Some(c));
    let (slot, _) = ui.allocate_exact_size(vec2(width.max(natural), 26.0), Sense::hover());
    let r = Rect::from_min_size(slot.min, vec2(natural, 26.0));
    let resp = ui.interact(r, ui.scope_id().with("step_readout"), Sense::hover());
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
        "What the last step did: the cycles it covered and the instructions it retired. The diagram records \
         micro-ops as they complete; those that completed in this step glow briefly.",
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
    let part = if r.uop_idx > 0 { format!(" · part {} of the instruction", r.uop_idx + 1) } else { String::new() };
    ui.label(theme::hint(format!(
        "uop #{} · seq {} · thread {} · {}{part}",
        r.id,
        r.seq,
        r.tid,
        r.class.replace('_', " ")
    )));
    ui.add_space(4.0);
    egui::Grid::new("tt").num_columns(3).spacing([10.0, 3.0]).show(ui, |ui| {
        for (i, n) in theme::STAGE_LABEL.iter().enumerate() {
            let (rr, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
            ui.painter().rect_filled(rr, CornerRadius::same(2), theme::STAGE[i]);
            ui.label(theme::dim(if i == 5 && r.squashed { "Flushed" } else { n }));
            ui.label(RichText::new(if r.reached(i) { widgets::fmt_sep(r.stages[i]) } else { "-".into() }).monospace());
            ui.end_row();
        }
    });
    if r.reached(3) && r.reached(4) {
        ui.label(format!("Execute latency: {} cycles", r.stages[4].saturating_sub(r.stages[3])));
    }
    if r.mem_latency > 0 {
        let c = if r.mem_latency >= LONG_LAT { theme::STAGE_LONG } else { theme::TEXT };
        ui.colored_label(c, format!("Memory latency: {} cycles", r.mem_latency));
    }
    if r.mispredicted {
        let when = if r.resolve > 0 { format!(" at cycle {}", widgets::fmt_sep(r.resolve)) } else { String::new() };
        ui.colored_label(theme::ERROR, format!("Mispredicted branch: fetch stalled until it resolved{when}"));
    }
    if r.squashed {
        ui.colored_label(theme::ERROR, "Squashed by a memory-order violation, then re-fetched");
    }
    ui.label(theme::hint("Click to pin"));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(stages: [u64; 6]) -> PipeRecord {
        PipeRecord { stages, class: "int_alu".into(), ..Default::default() }
    }

    #[test]
    fn toolbar_slots_fit_every_realistic_value() {
        // The micro-op count and the step readout sit in fixed slots so the
        // controls after them do not move as the numbers change.
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let slot = step_readout_width(ui, None);
            for (from, to, committed) in
                [(0, 1, 0), (1_346, 1_347, 0), (9_999, 10_000, 1), (8_888_887, 9_999_999, 8_888), (5, 100_005, 1_234)]
            {
                let c =
                    StepChange { from_cycle: from, to_cycle: to, committed, ids: HashSet::new(), at: Instant::now() };
                let w = step_readout_width(ui, Some(&c));
                assert!(w <= slot, "{from} -> {to}, {committed} retired: {w} > slot {slot}");
            }
            let plain = caption_width(ui, "8,888,888 micro-ops");
            for n in [0u64, 7, 306, 99_999, 9_999_999] {
                let w = caption_width(ui, &format!("{} micro-ops", widgets::fmt_sep(n)));
                assert!(w <= plain, "{n} micro-ops: {w} > {plain}");
            }
            let matched = caption_width(ui, "8,888,888 of 8,888,888 micro-ops match");
            let w = caption_width(ui, "9,999,999 of 9,999,999 micro-ops match");
            assert!(w <= matched + 0.5, "{w} > {matched}");
        });
        out.textures_delta.clear();
    }

    #[test]
    fn segments_skip_unreached_stages() {
        let s = segments(&rec([10, 11, 0, 14, 15, 18]));
        assert_eq!(s, vec![(0, 10, 11), (1, 11, 14), (3, 14, 15), (4, 15, 18), (5, 18, 19)]);
        // Fetch in cycle 0 is a real stage (it is never "unreached").
        let s = segments(&rec([0, 3, 0, 3, 4, 7]));
        assert_eq!(s, vec![(0, 0, 3), (3, 3, 4), (4, 4, 7), (5, 7, 8)], "decode left in its cycle is omitted");
        assert_eq!(segments(&rec([0; 6])), vec![(0, 0, 1)]);
        // A squashed micro-op ends at the flush.
        let s = segments(&rec([5, 6, 9, 10, 0, 12]));
        assert_eq!(s, vec![(0, 5, 6), (1, 6, 9), (2, 9, 10), (3, 10, 12), (5, 12, 13)]);
        // Every cycle from fetch to retire is covered exactly once.
        let r = rec([3, 4, 8, 9, 13, 13]);
        let segs = segments(&r);
        for w in segs.windows(2) {
            assert_eq!(w[0].2, w[1].1);
        }
        assert_eq!((segs[0].1, segs.last().unwrap().1), (3, 13));
    }

    #[test]
    fn stage_bars_are_exactly_their_cycles_wide() {
        let (x0, t_left, px) = (100.0f32, 37.25f64, 14.0f64);
        let x_of = |c: u64| x0 + ((c as f64 - t_left) * px) as f32;
        for (a, b) in [(40u64, 41u64), (40, 45), (100, 300)] {
            let (xa, xb) = segment_px(3, a, b, x_of, 1.5);
            assert!((xa - x_of(a)).abs() < 1e-3);
            assert!(((xb - xa) - ((b - a) as f32 * px as f32 - 0.5)).abs() < 1e-3, "[{a},{b})");
            // The next stage starts where this one's cycles end.
            assert!((x_of(b) - xb - 0.5).abs() < 1e-3);
        }
        // Retire is a fixed tick at the start of its cycle.
        assert_eq!(segment_px(5, 40, 41, x_of, 1.5), (x_of(40), x_of(40) + 3.0));
        // At tiny zoom a one-cycle stage stays visible.
        let tiny = |c: u64| c as f32;
        assert_eq!(segment_px(1, 10, 11, tiny, 1.5), (10.0, 11.5));
    }

    #[test]
    fn step_glow_outlines_the_stage_entered_in_the_step() {
        // Out-of-order record that appeared when it retired at cycle 20.
        let r = rec([10, 11, 15, 16, 17, 20]);
        assert_eq!(entered_segment(&r, 20, 21), Some((5, 20, 21)));
        // In-order record (written at issue, retire scheduled ahead).
        let r = rec([10, 12, 0, 14, 15, 18]);
        assert_eq!(entered_segment(&r, 14, 15), Some((3, 14, 15)));
        assert_eq!(entered_segment(&r, 30, 31), None);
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
        let mk = |id: u64, st: [u64; 6]| PipeRecord { id, seq: id, ..rec(st) };
        let prev = vec![mk(1, [1, 2, 3, 0, 0, 0]), mk(2, [2, 3, 0, 0, 0, 0])];
        let now = vec![mk(1, [1, 2, 3, 0, 0, 0]), mk(2, [2, 3, 4, 0, 0, 0]), mk(3, [4, 0, 0, 0, 0, 0])];
        let c = changed_ids(&prev, &now);
        assert_eq!(c, [(2, 2), (3, 4)].into_iter().collect());
    }

    /// Stepping one cycle at a time, the glow marks exactly the micro-ops
    /// whose record appeared in that cycle: those that retired (out-of-order
    /// cores record at retire) or issued (in-order cores record at issue).
    #[test]
    fn single_step_changes_are_the_records_of_that_cycle() {
        use simpipe_core::sim::{Program, Simulation};
        let src =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/riscv/branchy.s")).unwrap();
        for (name, stage) in [("ooo-medium", 5), ("inorder-dual", 3)] {
            let mut cfg = simpipe_core::config::preset(name).unwrap();
            cfg.sim.pipeview_capacity = 1 << 16;
            let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.clone()), &[]).unwrap();
            let mut prev = sim.pipeview(0);
            let mut marked = 0;
            for _ in 0..3000 {
                let from = sim.now;
                if !sim.step(1).unwrap() {
                    break;
                }
                let (to, now) = (sim.now, sim.pipeview(0));
                let changed = changed_ids(&prev, &now);
                let want: HashSet<RecKey> = now
                    .iter()
                    .filter(|r| !r.squashed && r.stages[stage] >= from && r.stages[stage] < to)
                    .map(|r| r.key())
                    .collect();
                assert_eq!(changed, want, "{name}: step {from}..{to}");
                for r in now.iter().filter(|r| changed.contains(&r.key())) {
                    assert_eq!(entered_segment(r, from, to).map(|s| s.0), Some(stage), "{name}: {r:?}");
                }
                marked += changed.len();
                prev = now;
            }
            assert!(marked > 1000, "{name}: {marked}");
        }
    }

    #[test]
    fn a_replay_does_not_mark_its_squashed_attempt() {
        // Out-of-order cores give the replay the squashed micro-op's id.
        let squashed = PipeRecord { id: 7, squashed: true, ..rec([5, 6, 9, 10, 0, 12]) };
        let replay = PipeRecord { id: 7, ..rec([15, 16, 20, 21, 22, 23]) };
        let prev = vec![squashed.clone()];
        let now = vec![squashed.clone(), replay.clone()];
        let c = changed_ids(&prev, &now);
        assert!(c.contains(&replay.key()) && !c.contains(&squashed.key()), "{c:?}");
    }

    #[test]
    fn hide_and_dim_rows_point_at_the_right_records() {
        let mk = |pc: u64, dis: &str, class: &str, tid: u32| PipeRecord {
            pc,
            disasm: dis.into(),
            class: class.into(),
            tid,
            ..rec([1, 2, 3, 4, 5, 6])
        };
        let recs = vec![
            mk(0x100, "addi a0, a0, 1", "int_alu", 0),
            mk(0x104, "ld a1, 0(a0)", "load", 1),
            PipeRecord { squashed: true, ..mk(0x108, "ld a2, 8(a0)", "load", 0) },
            mk(0x108, "ld a2, 8(a0)", "load", 0),
            mk(0x10c, "add a3, a1, a2", "int_alu", 1),
        ];
        let none = |_: u64| None;
        let mut f = InstrFilter { text: "ld".into(), ..Default::default() };
        let hide = filter_rows(&recs, &f, true, none);
        assert_eq!((hide.rows.clone(), hide.matched, hide.tids.clone()), (vec![1, 2, 3], 3, vec![0, 1]));
        assert!(hide.rows.iter().all(|&i| recs[i].disasm.starts_with("ld")));
        assert_eq!(hide.dimmed, [false; 3]);
        let hide_sq = filter_rows(&recs, &f, false, none);
        assert_eq!(hide_sq.rows, [1, 3]);
        f.dim = true;
        let dim = filter_rows(&recs, &f, true, none);
        assert_eq!(dim.rows, [0, 1, 2, 3, 4]);
        assert_eq!(dim.dimmed, [true, false, false, false, true]);
        assert_eq!(dim.matched, 3);
        // Row i of the view (hover, tooltip, pin) is record rows[i].
        for (i, &k) in dim.rows.iter().enumerate() {
            assert_eq!(dim.dimmed[i], !recs[k].disasm.starts_with("ld"));
        }
        // No filter: every record, nothing dimmed.
        let all = filter_rows(&recs, &InstrFilter::default(), true, none);
        assert_eq!((all.rows.len(), all.matched), (5, 5));
        let th = filter_rows(&recs, &InstrFilter { thread: Some(1), ..Default::default() }, true, none);
        assert_eq!(th.rows, [1, 4]);
    }

    #[test]
    fn filter_text_matches_mnemonics_registers_pcs_and_functions() {
        let mk = |pc: u64, dis: &str, class: &str| PipeRecord {
            pc,
            disasm: dis.into(),
            class: class.into(),
            ..Default::default()
        };
        let add = mk(0x10074, "addi a0, a0, 1", "int_alu");
        let ld = mk(0x10078, "ld a1, 16(sp)", "load");
        let f = |q: &str| InstrFilter { text: q.into(), ..Default::default() };
        let hit = |flt: &InstrFilter, r: &PipeRecord, sym: Option<&str>| flt.matches(r, &flt.terms(), sym);
        // Mnemonic prefix, whole-word register, class and negation.
        assert!(hit(&f("add"), &add, None) && !hit(&f("add"), &ld, None));
        assert!(hit(&f("a1"), &ld, None) && !hit(&f("a1"), &add, None));
        assert!(hit(&f("sp"), &ld, None));
        assert!(hit(&f("load"), &ld, None) && !hit(&f("load"), &add, None));
        assert!(!hit(&f("!ld"), &ld, None) && hit(&f("!ld"), &add, None));
        // "a" is not a register on its own, and "a10" does not match "a1".
        assert!(!hit(&f("a10"), &ld, None));
        // PCs with 0x or as 4+ hex digits; "add" is not mistaken for a PC.
        assert!(hit(&f("0x10078"), &ld, None) && !hit(&f("0x10078"), &add, None));
        assert!(hit(&f("10074"), &add, None));
        assert_eq!(f("add").terms()[0].pc, None);
        // Function names and AND of several words.
        assert!(hit(&f("main"), &add, Some("main")) && !hit(&f("main"), &add, Some("memcpy")));
        assert!(hit(&f("ld sp"), &ld, None) && !hit(&f("ld a0"), &ld, None));
    }

    #[test]
    fn filter_groups_and_attributes() {
        let mut ld = PipeRecord { class: "load".into(), mem_latency: 120, tid: 1, ..Default::default() };
        let br = PipeRecord { class: "branch".into(), mispredicted: true, ..Default::default() };
        let mut flt = InstrFilter { groups: 1 << group_of("load"), ..Default::default() };
        assert!(flt.is_active());
        assert!(flt.matches(&ld, &[], None) && !flt.matches(&br, &[], None));
        flt.groups |= 1 << group_of("jump");
        assert!(flt.matches(&br, &[], None));
        flt.long_latency = true;
        assert!(flt.matches(&ld, &[], None) && !flt.matches(&br, &[], None));
        ld.mem_latency = 4;
        assert!(!flt.matches(&ld, &[], None));
        let thread = InstrFilter { thread: Some(1), ..Default::default() };
        assert!(thread.matches(&PipeRecord { tid: 1, ..Default::default() }, &[], None));
        assert!(!thread.matches(&br, &[], None));
        flt.dim = true;
        flt.clear();
        assert!(!flt.is_active() && flt.dim);
    }

    #[test]
    fn span_of_records() {
        let r = PipeRecord { stages: [5, 6, 7, 9, 12, 14], ..Default::default() };
        let r2 = PipeRecord { stages: [3, 4, 0, 0, 0, 20], ..Default::default() };
        assert_eq!(time_span(&[r.clone(), r2]), (3, 20));
        // A fetch in cycle 0 starts the window.
        let r0 = PipeRecord { stages: [0, 2, 0, 2, 3, 6], ..Default::default() };
        assert_eq!(time_span(&[r0, r]), (0, 14));
        assert_eq!(time_span(&[]), (0, 0));
    }
}
