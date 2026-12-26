//! The CPU Cores tab: every core and hardware thread at a glance, a detail
//! panel per core, and the software threads of a multithreaded process.
//!
//! The data is the engine's [`CoresSnapshot`], sent with every worker
//! snapshot. Single-core runs open straight on the core's detail; several
//! cores show a grid of cards (compact beyond 16 cores) that opens a detail
//! panel beside it (or over it in narrow windows).

use std::collections::{BTreeMap, HashMap};

use eframe::egui::{self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Key, Rect, Sense, Stroke};
use simpipe_core::cores::{
    CoreModelKind, CoreSnapshot, CoresSnapshot, GuestThreadSnapshot, ProcessSnapshot, ThreadState,
};

use crate::app::{App, Tab};
use crate::cores_widgets as cw;
use crate::theme;
use crate::widgets::{self, fmt_count, fmt_sep, Icon, Kind, Kpi};
use crate::worker::Cmd;

/// Cores above which the grid starts compact.
const COMPACT_ABOVE: usize = 16;
/// Placement changes remembered per software thread.
const PLACEMENTS: usize = 512;
/// Seconds a gauge takes to reach a new value: shorter than the time
/// between two snapshots, so what is drawn never lags the data.
const ANIM: f32 = 0.06;

/// Sort key of the threads table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadCol {
    State,
    Tid,
    Core,
    Insts,
    Switches,
    Migrations,
    Waits,
}

/// State of the Cores tab.
pub struct CoresView {
    /// The core whose detail panel is open.
    pub selected: Option<usize>,
    /// The keyboard cursor in the grid, and whether the keyboard moved it last.
    pub cursor: usize,
    kbd: bool,
    /// Compact cards (`None`: by core count).
    pub compact: Option<bool>,
    /// Whole-run figures instead of the live (recent) ones.
    pub whole: bool,
    pub sort: ThreadCol,
    pub ascending: bool,
    /// Only threads in this state (`None`: all).
    pub filter: Option<ThreadState>,
    /// Observed placements per software thread: (cycle, core or `None` when
    /// it was not running), in time order, one entry per change.
    pub placements: BTreeMap<u32, Vec<(u64, Option<u32>)>>,
    last_cycle: u64,
    sent_focus: Option<Option<usize>>,
    /// The hardware thread the Registers and Code tabs show (the app's
    /// selection, highlighted in the details).
    pub ctx_sel: (usize, usize),
    /// The grid's card widgets this frame (keyboard focus), and its columns.
    card_ids: Vec<egui::Id>,
    cols: usize,
}

impl Default for CoresView {
    fn default() -> Self {
        CoresView {
            selected: None,
            cursor: 0,
            kbd: false,
            compact: None,
            whole: false,
            sort: ThreadCol::Tid,
            ascending: true,
            filter: None,
            placements: BTreeMap::new(),
            last_cycle: 0,
            sent_focus: None,
            ctx_sel: (0, 0),
            card_ids: Vec::new(),
            cols: 1,
        }
    }
}

impl CoresView {
    /// Note the software threads' placements of a new snapshot (called for
    /// every snapshot, whichever tab is shown, so the history has no gaps).
    pub fn observe(&mut self, s: &CoresSnapshot) {
        if s.cycle < self.last_cycle {
            self.placements.clear();
        }
        self.last_cycle = s.cycle;
        let Some(p) = &s.process else { return };
        for t in &p.threads {
            let core = if t.state == ThreadState::Running { t.core } else { None };
            let e = self.placements.entry(t.tid).or_default();
            if e.last().map(|x| x.1) != Some(core) {
                e.push((s.cycle, core));
                if e.len() > PLACEMENTS {
                    e.remove(0);
                }
            }
        }
    }
}

/// Something the user asked for, applied after drawing.
enum Action {
    Select(Option<usize>),
    Pipeline(usize),
    /// The code at a PC of hardware thread (core, thread).
    Code(usize, usize, u64),
    /// Show this hardware thread (core, thread) in the Registers and Code tabs.
    Context(usize, usize),
}

/// Where "Code at PC" goes for a core: its oldest instruction in flight,
/// or the PC of its first context; with the hardware thread it belongs to.
fn code_target(c: &CoreSnapshot) -> Option<(usize, u64)> {
    c.contexts
        .iter()
        .enumerate()
        .find_map(|(i, h)| h.commit_pc.map(|pc| (i, pc)))
        .or(c.contexts.first().map(|h| (0, h.pc)))
}

/// Whole-run occupancy averages of a core, as fractions of capacity, in
/// the order of its sparkbars.
type Averages = [Option<f32>; 3];

/// A full-width card of the detail panel.
fn card<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    theme::card_frame()
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            add(ui)
        })
        .inner
}

/// `name+0x1c` for a PC inside a known function.
fn symbolize(symbols: &BTreeMap<u64, String>, pc: u64) -> Option<String> {
    let (a, s) = symbols.range(..=pc).next_back()?;
    let off = pc - a;
    if off > 0x10_0000 {
        return None;
    }
    Some(if off == 0 { s.clone() } else { format!("{s}+{off:#x}") })
}

/// The three sparkbars of a core: (caption, used, capacity).
fn bars(c: &CoreSnapshot) -> [(&'static str, u32, u32); 3] {
    let occ = |n: &str| c.occ(n).map(|o| (o.used, o.capacity)).unwrap_or((0, 0));
    match c.model {
        CoreModelKind::InOrder => {
            let (a, ac) = occ("inflight");
            let (f, fc) = occ("fetch");
            let (s, sc) = occ("sb");
            [("In flight", a, ac), ("Fetch Q", f, fc), ("Store buf", s, sc)]
        }
        _ => {
            let (r, rc) = occ("rob");
            let (i, ic) = occ("iq");
            let (l, lc) = occ("lq");
            let (s, sc) = occ("sq");
            [("ROB", r, rc), ("IQ", i, ic), ("LSQ", l + s, lc + sc)]
        }
    }
}

const BAR_COLORS: [Color32; 3] = [theme::SERIES[0], theme::SERIES[2], theme::SERIES[1]];

/// The label of a hardware context: its software thread, else `T<k>`.
fn ctx_label(h: &simpipe_core::cores::HwContextSnapshot) -> String {
    match h.guest_tid {
        Some(t) => format!("tid {t}"),
        None => format!("T{}", h.hw_thread),
    }
}

fn model_badge(m: CoreModelKind) -> &'static str {
    match m {
        CoreModelKind::Ooo => "OoO",
        CoreModelKind::InOrder => "In-order",
        CoreModelKind::Other => "Core",
    }
}

impl App {
    pub(crate) fn cores_tab(&mut self, ui: &mut egui::Ui) {
        let Some(snap) = self.snap.as_ref() else {
            let go = crate::views::empty_state(
                ui,
                "No cores yet",
                "Load a program to see its cores, threads and program counters live.",
            );
            if go {
                self.tab = Tab::Home;
            }
            return;
        };
        let cs = snap.cores.clone();
        if cs.cores.is_empty() {
            crate::views::empty_state(ui, "No cores", "This run has no CPU cores to show.");
            return;
        }
        let disasm = snap.cores_disasm.clone();
        let avgs: Vec<Averages> = cs
            .cores
            .iter()
            .map(|c| {
                let Some(st) = snap.stats.cores.get(c.core as usize) else { return [None; 3] };
                let cyc = st.cycles.max(1) as f32;
                let cap = |b: usize| bars(c)[b].2.max(1) as f32;
                match c.model {
                    CoreModelKind::InOrder => [None, Some(st.activity.fetch_queue_occ as f32 / cyc / cap(1)), None],
                    _ => [
                        Some(st.avg_rob_occupancy as f32 / cap(0)),
                        Some(st.avg_iq_occupancy as f32 / cap(1)),
                        Some((st.activity.lq_occ + st.activity.sq_occ) as f32 / cyc / cap(2)),
                    ],
                }
            })
            .collect();
        let n = cs.cores.len();
        let mut acts: Vec<Action> = Vec::new();
        let v = &mut self.cores;
        v.ctx_sel = self.ctx_sel;
        v.card_ids.clear();
        if n == 1 {
            v.selected = Some(0);
        }
        if v.selected.is_some_and(|k| k >= n) {
            v.selected = None;
        }
        v.cursor = v.cursor.min(n - 1);
        let compact = v.compact.unwrap_or(n > COMPACT_ABOVE);
        toolbar(ui, v, &cs, compact);
        ui.add_space(8.0);
        let symbols = &self.symbols;
        let avail = ui.available_width();
        match v.selected {
            Some(k) if n == 1 => {
                egui::ScrollArea::vertical().id_salt("cores_single").auto_shrink([false, false]).show(ui, |ui| {
                    detail(ui, v, &cs, k, symbols, &disasm, &mut acts, false);
                });
            }
            Some(k) if avail >= 1080.0 => {
                // The grid (compact) beside the detail panel.
                let gw = (avail * 0.36).clamp(360.0, 560.0);
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 14.0;
                    ui.vertical(|ui| {
                        ui.set_width(gw);
                        egui::ScrollArea::vertical().id_salt("cores_grid_side").auto_shrink([false, false]).show(
                            ui,
                            |ui| {
                                grid(ui, v, &cs, &avgs, true, &mut acts);
                            },
                        );
                    });
                    ui.vertical(|ui| {
                        egui::ScrollArea::vertical().id_salt("cores_detail").auto_shrink([false, false]).show(
                            ui,
                            |ui| {
                                detail(ui, v, &cs, k, symbols, &disasm, &mut acts, true);
                            },
                        );
                    });
                });
            }
            Some(k) => {
                egui::ScrollArea::vertical().id_salt("cores_detail_full").auto_shrink([false, false]).show(ui, |ui| {
                    detail(ui, v, &cs, k, symbols, &disasm, &mut acts, true);
                });
            }
            None => {
                egui::ScrollArea::vertical().id_salt("cores_overview").auto_shrink([false, false]).show(ui, |ui| {
                    grid(ui, v, &cs, &avgs, compact, &mut acts);
                    if let Some(p) = &cs.process {
                        ui.add_space(14.0);
                        threads_table(ui, v, p, symbols, cs.cycle);
                    }
                });
            }
        }
        keyboard(ui, v, n, &cs, &mut acts);
        for a in acts {
            match a {
                Action::Select(k) => {
                    self.cores.selected = k;
                    if let Some(k) = k {
                        self.cores.cursor = k;
                        // The Registers and Code tabs follow the selected core.
                        if self.ctx_sel.0 != k {
                            self.select_context(k, 0);
                        }
                    }
                }
                Action::Context(core, thread) => self.select_context(core, thread),
                Action::Pipeline(k) => {
                    self.send(Cmd::SetPipelineCore(k));
                    self.tab = Tab::Pipeline;
                }
                Action::Code(core, thread, pc) => {
                    self.select_context(core, thread);
                    self.code_focus = Some(pc);
                    self.send(Cmd::SetCodeFocus(Some(pc)));
                    self.tab = Tab::Code;
                }
            }
        }
        // The worker disassembles the recent PCs of the focused core.
        let focus = if self.tab == Tab::Cores { self.cores.selected } else { None };
        if self.cores.sent_focus != Some(focus) {
            self.cores.sent_focus = Some(focus);
            self.send(Cmd::SetCoresFocus(focus));
        }
    }
}

// ------------------------------------------------------------------- toolbar
fn toolbar(ui: &mut egui::Ui, v: &mut CoresView, cs: &CoresSnapshot, compact: bool) {
    let n = cs.cores.len();
    let hw: usize = cs.cores.iter().map(|c| c.contexts.len()).sum();
    let model = match cs.cores[0].model {
        CoreModelKind::Ooo => "out-of-order",
        CoreModelKind::InOrder => "in-order",
        CoreModelKind::Other => "",
    };
    let title = if n == 1 { format!("1 {model} core") } else { format!("{n} {model} cores") };
    let isa = match cs.isa.as_str() {
        "riscv" => "RISC-V",
        "x86" => "x86-64",
        other => other,
    };
    let mut sub = vec![isa.to_string()];
    if hw != n {
        sub.push(format!("{hw} hardware threads"));
    }
    if let Some(p) = &cs.process {
        sub.push(format!("{} software thread{}", p.threads.len(), if p.threads.len() == 1 { "" } else { "s" }));
    }
    let sub = sub.join(" · ");
    // The view controls go on the title's row when they fit, else on a row
    // of their own.
    let p = ui.painter().clone();
    let seg = |items: &[&str]| -> f32 {
        items.iter().map(|t| cw::text_w(&p, t, &FontId::new(12.5, theme::semibold())) + 22.0).sum::<f32>() + 4.0
    };
    let controls_w = seg(&["Live", "Whole run"]) + if n > 1 { seg(&["Cards", "Compact"]) + 8.0 } else { 0.0 };
    let title_w = cw::text_w(&p, &title, &FontId::new(14.0, theme::semibold()))
        + cw::text_w(&p, &sub, &FontId::proportional(13.5))
        + 16.0;
    let one_row = title_w + controls_w + 16.0 <= ui.available_width();
    let mut controls = |ui: &mut egui::Ui| {
        if n > 1 {
            let sel = if compact { 1 } else { 0 };
            if let Some(i) = widgets::segmented(ui, "cores_density", &["Cards", "Compact"], sel, 28.0) {
                v.compact = Some(i == 1);
            }
        }
        let sel = if v.whole { 1 } else { 0 };
        if let Some(i) = widgets::segmented(ui, "cores_window", &["Live", "Whole run"], sel, 28.0) {
            v.whole = i == 1;
        }
    };
    ui.horizontal(|ui| {
        ui.label(theme::h(&title));
        let room = ui.available_width() - if one_row { controls_w + 16.0 } else { 0.0 };
        ui.label(theme::hint(cw::fit_text(ui.painter(), &sub, &FontId::proportional(13.5), room)));
        if one_row {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), &mut controls);
        }
    });
    if !one_row {
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), &mut controls);
        });
    }
    ui.add_space(4.0);
    let items: Vec<(&str, Color32, usize)> = match &cs.process {
        Some(p) => [ThreadState::Running, ThreadState::Ready, ThreadState::Blocked, ThreadState::Exited]
            .iter()
            .map(|&s| {
                let (c, l) = cw::thread_state_style(s);
                let k = p.count(s) + if s == ThreadState::Blocked { p.count(ThreadState::Sleeping) } else { 0 };
                (l, c, k)
            })
            .chain(std::iter::once({
                let idle = cs.contexts().filter(|(_, h)| h.state == ThreadState::Idle).count();
                ("Idle contexts", cw::STATE_IDLE, idle)
            }))
            .collect(),
        None => [ThreadState::Running, ThreadState::Idle, ThreadState::Exited]
            .iter()
            .map(|&s| {
                let (c, l) = cw::thread_state_style(s);
                (l, c, cs.contexts().filter(|(_, h)| h.state == s).count())
            })
            .collect(),
    };
    let what = if v.whole { "whole run" } else { "live" };
    let stamp = format!("cycle {} · {what}", fmt_sep(cs.cycle));
    let stamp_w = cw::text_w(&p, &stamp, &FontId::monospace(11.5));
    ui.horizontal(|ui| {
        cw::state_legend(ui, &items);
        // The stamp only where it fits (the banner shows the cycle too).
        if stamp_w + 24.0 <= ui.available_width() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(theme::hint(stamp).font(FontId::monospace(11.5)));
            });
        }
    });
}

// ---------------------------------------------------------------------- grid
fn grid(
    ui: &mut egui::Ui,
    v: &mut CoresView,
    cs: &CoresSnapshot,
    avgs: &[Averages],
    compact: bool,
    acts: &mut Vec<Action>,
) {
    let n = cs.cores.len();
    let gap = 10.0;
    let (min_w, h) = if compact { (178.0, 96.0) } else { (276.0, 196.0) };
    let w = ui.available_width();
    let cols = (((w + gap) / (min_w + gap)).floor() as usize).clamp(1, n);
    let card_w = ((w - gap * (cols as f32 - 1.0)) / cols as f32).floor();
    v.cols = cols;
    let digits = cw::addr_digits(cs.contexts().map(|(_, h)| h.commit_pc.unwrap_or(h.pc)).max().unwrap_or(0));
    for row in 0..n.div_ceil(cols) {
        let (rr, _) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
        for col in 0..cols {
            let k = row * cols + col;
            let Some(c) = cs.cores.get(k) else { break };
            let r = Rect::from_min_size(pos2(rr.left() + col as f32 * (card_w + gap), rr.top()), vec2(card_w, h));
            let id = ui.scope_id().with(("core_card", k));
            v.card_ids.push(id);
            let resp = ui.interact(r, id, Sense::click());
            let selected = v.selected == Some(k);
            let focused = resp.has_focus() || (v.kbd && v.cursor == k);
            cw::card_shell(ui.painter(), r, resp.hovered(), selected, focused);
            let p = ui.painter_at(r);
            if compact {
                compact_card(ui, &p, r, c, v.whole, digits);
            } else {
                full_card(ui, &p, r, c, v.whole, &avgs[k], digits);
            }
            let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            let resp = resp.on_hover_ui(|ui| core_tooltip(ui, c));
            if resp.clicked() {
                v.kbd = false;
                acts.push(Action::Select(if selected { None } else { Some(k) }));
            }
        }
        ui.add_space(gap - ui.spacing().item_spacing.y);
    }
}

/// The IPC a card shows: the recent window (live) or the whole run.
fn shown_ipc(c: &CoreSnapshot, whole: bool) -> f64 {
    if whole {
        c.ipc
    } else {
        c.ipc_recent.unwrap_or(c.ipc)
    }
}

fn full_card(ui: &egui::Ui, p: &egui::Painter, r: Rect, c: &CoreSnapshot, whole: bool, avg: &Averages, digits: usize) {
    let pad = 14.0;
    let x0 = r.left() + pad;
    let x1 = r.right() - pad;
    // Title row: name, model, stall.
    let ty = r.top() + 20.0;
    p.text(
        pos2(x0, ty),
        Align2::LEFT_CENTER,
        format!("Core {}", c.core),
        FontId::new(14.0, theme::semibold()),
        theme::TEXT,
    );
    let tw = cw::text_w(p, &format!("Core {}", c.core), &FontId::new(14.0, theme::semibold()));
    cw::paint_badge(p, pos2(x0 + tw + 8.0, ty), model_badge(c.model), theme::TEXT_3);
    cw::paint_badge_right(p, pos2(x1, ty), c.stall.kind.name(), cw::stall_color(c.stall.kind));
    // IPC ring.
    let ipc = shown_ipc(c, whole);
    let frac = (ipc / c.width.max(1) as f64) as f32;
    let anim = ui.ctx().animate_value_with_time(ui.scope_id().with(("ring", c.core)), frac, theme::motion(ANIM));
    let gc = pos2(x0 + 30.0, r.top() + 76.0);
    cw::ring_gauge(p, gc, 28.0, anim, &format!("{ipc:.2}"), "IPC");
    // Hardware threads: chip + PC line.
    let lx = x0 + 72.0;
    let mut y = r.top() + 52.0;
    let rows = if c.contexts.len() > 3 { 2 } else { c.contexts.len() };
    for h in c.contexts.iter().take(rows) {
        let label = ctx_label(h);
        let (col, _) = cw::thread_state_style(h.state);
        let chip = Rect::from_min_size(pos2(lx, y - cw::CHIP_H / 2.0), vec2(cw::chip_width(p, &label), cw::CHIP_H));
        cw::paint_chip(p, chip, &label, col, false);
        let pcx = chip.right() + 8.0;
        let line_w = x1 - pcx;
        match (h.state, h.commit_pc.or((h.state == ThreadState::Running).then_some(h.pc))) {
            (s, Some(pc)) if s != ThreadState::Exited => {
                // Address above, instruction below: both fit a narrow card.
                // An idle context still draining the instructions of the
                // thread that left it says so.
                let idle = s == ThreadState::Idle;
                let top = if idle { format!("{pc:0digits$x}  draining") } else { format!("{pc:0digits$x}") };
                p.text(pos2(pcx, y - 6.0), Align2::LEFT_CENTER, top, FontId::monospace(10.5), theme::TEXT_3);
                let d = cw::fit_text(p, &h.disasm, &FontId::monospace(11.5), line_w);
                let col = if idle { theme::TEXT_2 } else { theme::TEXT };
                p.text(pos2(pcx, y + 7.0), Align2::LEFT_CENTER, d, FontId::monospace(11.5), col);
            }
            (s, _) => {
                let txt = match s {
                    ThreadState::Idle => "no thread to run",
                    ThreadState::Exited => "finished",
                    _ => cw::thread_state_style(s).1,
                };
                p.text(pos2(pcx, y), Align2::LEFT_CENTER, txt, FontId::proportional(12.0), theme::TEXT_3);
            }
        }
        y += 30.0;
    }
    // One hardware thread leaves room for the IPC of recent intervals.
    if c.contexts.len() == 1 && c.history.len() >= 2 {
        let vals: Vec<f64> = c.history.iter().rev().take(48).rev().map(|s| s.ipc).collect();
        let sr = Rect::from_min_max(pos2(lx, r.top() + 86.0), pos2(x1, r.top() + 106.0));
        p.line_segment([sr.left_bottom(), sr.right_bottom()], Stroke::new(1.0, theme::BORDER));
        widgets::sparkline(p, sr.shrink2(vec2(0.0, 2.0)), &vals, theme::ACCENT_2);
    }
    if c.contexts.len() > rows {
        let more = c.contexts.len() - rows;
        let running = c.contexts.iter().skip(rows).filter(|h| h.state == ThreadState::Running).count();
        p.text(
            pos2(lx, y - 6.0),
            Align2::LEFT_CENTER,
            format!("+{more} more hardware threads, {running} running"),
            FontId::proportional(11.5),
            theme::TEXT_3,
        );
    }
    // Occupancy sparkbars.
    let by = r.top() + 124.0;
    for (i, (cap_txt, used, cap)) in bars(c).iter().enumerate() {
        let (u, a) = if whole {
            (avg[i].map(|f| (f * *cap as f32).round() as u32).unwrap_or(*used), None)
        } else {
            (*used, avg[i])
        };
        let target = if *cap > 0 { u as f32 / *cap as f32 } else { 0.0 };
        let anim =
            ui.ctx().animate_value_with_time(ui.scope_id().with(("bar", c.core, i)), target, theme::motion(ANIM));
        let rr = Rect::from_min_max(pos2(x0, by + i as f32 * 16.0), pos2(x1, by + i as f32 * 16.0 + 14.0));
        cw::sparkbar(p, rr, cap_txt, u, *cap, anim, BAR_COLORS[i], a, 62.0);
    }
    // Footer: caches and branches.
    let fy = r.bottom() - 16.0;
    p.line_segment([pos2(x0, fy - 12.0), pos2(x1, fy - 12.0)], Stroke::new(1.0, theme::BORDER));
    let mut parts: Vec<String> = Vec::new();
    if let Some(l1) = c.cache("l1d") {
        parts.push(format!("L1D {:.1}%", l1.miss_rate * 100.0));
    }
    if let Some(l2) = c.cache("l2") {
        parts.push(format!("L2 {:.1}%", l2.miss_rate * 100.0));
    }
    parts.push(format!("MPKI {:.1}", c.branch_mpki));
    let txt = cw::fit_text(p, &parts.join("   "), &FontId::monospace(11.0), x1 - x0);
    p.text(pos2(x0, fy), Align2::LEFT_CENTER, txt, FontId::monospace(11.0), theme::TEXT_2);
}

fn compact_card(ui: &egui::Ui, p: &egui::Painter, r: Rect, c: &CoreSnapshot, whole: bool, digits: usize) {
    let pad = 10.0;
    let x0 = r.left() + pad;
    let x1 = r.right() - pad;
    let ty = r.top() + 16.0;
    p.circle_filled(pos2(x0 + 4.0, ty), 4.0, cw::stall_color(c.stall.kind));
    p.text(
        pos2(x0 + 14.0, ty),
        Align2::LEFT_CENTER,
        format!("Core {}", c.core),
        FontId::new(12.5, theme::semibold()),
        theme::TEXT,
    );
    let ipc = shown_ipc(c, whole);
    p.text(pos2(x1, ty), Align2::RIGHT_CENTER, format!("{ipc:.2}"), FontId::monospace(12.0), theme::TEXT);
    let iw = cw::text_w(p, &format!("{ipc:.2}"), &FontId::monospace(12.0));
    p.text(pos2(x1 - iw - 5.0, ty), Align2::RIGHT_CENTER, "IPC", FontId::new(9.5, theme::semibold()), theme::TEXT_3);
    let frac = (ipc / c.width.max(1) as f64) as f32;
    let anim = ui.ctx().animate_value_with_time(ui.scope_id().with(("cbar", c.core)), frac, theme::motion(ANIM));
    cw::bar_gauge(p, Rect::from_min_max(pos2(x0, ty + 11.0), pos2(x1, ty + 15.0)), anim);
    // Thread dots and the first running context's PC.
    let ly = ty + 30.0;
    let mut x = x0;
    for h in c.contexts.iter().take(8) {
        let (col, _) = cw::thread_state_style(h.state);
        p.circle_filled(pos2(x + 4.0, ly), 4.0, col);
        x += 11.0;
    }
    // The stall class on the right of the PC row, when it fits.
    let stall = c.stall.kind.name();
    let sw = cw::text_w(p, stall, &FontId::new(10.0, theme::semibold()));
    let h = c.contexts.iter().find(|h| h.state == ThreadState::Running).or(c.contexts.first());
    let px = x + 4.0;
    let pc_room = x1 - px - sw - 10.0;
    let show_stall = pc_room > 70.0;
    if show_stall {
        p.text(
            pos2(x1, ly),
            Align2::RIGHT_CENTER,
            stall,
            FontId::new(10.0, theme::semibold()),
            cw::stall_color(c.stall.kind),
        );
    }
    let room = if show_stall { pc_room } else { x1 - px };
    if let Some(h) = h {
        match h.commit_pc.or((h.state == ThreadState::Running).then_some(h.pc)) {
            Some(pc) if h.state != ThreadState::Exited => {
                let mn = h.disasm.split_whitespace().next().unwrap_or("");
                let s = format!("{pc:0digits$x}  {mn}");
                let fit = cw::fit_text(p, &s, &FontId::monospace(11.0), room);
                p.text(pos2(px, ly), Align2::LEFT_CENTER, fit, FontId::monospace(11.0), theme::TEXT_2);
            }
            _ => {
                let t = if h.state == ThreadState::Exited { "finished" } else { "idle" };
                p.text(pos2(px, ly), Align2::LEFT_CENTER, t, FontId::proportional(11.5), theme::TEXT_3);
            }
        }
    }
    // Three occupancy bars side by side, captioned.
    let by = r.bottom() - 15.0;
    let bw = (x1 - x0 - 16.0) / 3.0;
    for (i, (name, used, cap)) in bars(c).iter().enumerate() {
        let rr = Rect::from_min_size(pos2(x0 + i as f32 * (bw + 8.0), by), vec2(bw, 5.0));
        p.text(
            pos2(rr.left(), by - 8.0),
            Align2::LEFT_CENTER,
            name.to_uppercase(),
            FontId::new(8.5, theme::semibold()),
            theme::TEXT_3,
        );
        p.rect_filled(rr, CornerRadius::same(2), theme::BG);
        let f = if *cap > 0 { (*used as f32 / *cap as f32).clamp(0.0, 1.0) } else { 0.0 };
        let anim = ui.ctx().animate_value_with_time(ui.scope_id().with(("cocc", c.core, i)), f, theme::motion(ANIM));
        if anim > 0.002 {
            p.rect_filled(
                Rect::from_min_size(rr.min, vec2((bw * anim).max(2.0), 5.0)),
                CornerRadius::same(2),
                BAR_COLORS[i],
            );
        }
    }
}

/// The hover card of a core.
fn core_tooltip(ui: &mut egui::Ui, c: &CoreSnapshot) {
    ui.set_max_width(340.0);
    ui.label(theme::h(&format!("Core {} · {}", c.core, c.model.name())));
    ui.label(theme::dim(format!("{}: {}", c.stall.kind.name(), c.stall.detail)));
    ui.add_space(4.0);
    for h in &c.contexts {
        let (col, st) = cw::thread_state_style(h.state);
        let pc = h.commit_pc.unwrap_or(h.pc);
        ui.label(
            egui::RichText::new(format!("{}  {st}  {pc:#x}  {}", ctx_label(h), h.disasm))
                .monospace()
                .size(11.5)
                .color(col),
        );
    }
    ui.add_space(4.0);
    ui.label(theme::hint(format!(
        "IPC {:.3} (whole run){}  ·  {} instructions",
        c.ipc,
        c.ipc_recent.map(|r| format!(", {r:.3} recent")).unwrap_or_default(),
        fmt_sep(c.insts)
    )));
    let caches: Vec<String> = c.caches.iter().map(|x| format!("{} {:.2}%", x.name, x.miss_rate * 100.0)).collect();
    if !caches.is_empty() {
        ui.label(theme::hint(format!("Miss rates: {}", caches.join(", "))));
    }
    ui.label(theme::hint("Click for details"));
}

// -------------------------------------------------------------------- detail
#[allow(clippy::too_many_arguments)]
fn detail(
    ui: &mut egui::Ui,
    v: &mut CoresView,
    cs: &CoresSnapshot,
    k: usize,
    symbols: &BTreeMap<u64, String>,
    disasm: &HashMap<u64, String>,
    acts: &mut Vec<Action>,
    closable: bool,
) {
    let c = &cs.cores[k];
    let digits = cw::addr_digits(
        c.contexts
            .iter()
            .flat_map(|h| h.recent_pcs.iter().copied().chain([h.pc]))
            .chain(c.window.iter().map(|w| w.pc))
            .max()
            .unwrap_or(0),
    );
    // Header.
    card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(theme::h1(&format!("Core {}", c.core)));
            ui.add_space(4.0);
            let (r, _) =
                ui.allocate_exact_size(vec2(cw::badge_width(ui.painter(), c.model.name()), 22.0), Sense::hover());
            cw::paint_badge(ui.painter(), r.left_center(), c.model.name(), theme::TEXT_3);
            let st = c.stall.kind.name();
            let (r, _) = ui.allocate_exact_size(vec2(cw::badge_width(ui.painter(), st), 22.0), Sense::hover());
            cw::paint_badge(ui.painter(), r.left_center(), st, cw::stall_color(c.stall.kind));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if closable && widgets::icon_button(ui, Icon::Close, "Close (Esc)").clicked() {
                    acts.push(Action::Select(None));
                }
                let target = code_target(c);
                ui.add_enabled_ui(target.is_some(), |ui| {
                    let r = widgets::button(ui, Some(Icon::Code), "Code at PC", Kind::Secondary)
                        .on_hover_text("Show the disassembly at this core's oldest instruction (C)");
                    if r.clicked() {
                        if let Some((t, pc)) = target {
                            acts.push(Action::Code(k, t, pc));
                        }
                    }
                });
                if widgets::button(ui, Some(Icon::Wave), "Pipeline", Kind::Secondary)
                    .on_hover_text("Record and show this core's pipeline (P)")
                    .clicked()
                {
                    acts.push(Action::Pipeline(k));
                }
            });
        });
        ui.label(theme::dim(&c.stall.detail));
    });
    ui.add_space(10.0);
    // Figures.
    let mut tiles = vec![
        Kpi::new(
            if v.whole { "IPC, whole run" } else { "IPC, last interval" },
            format!("{:.3}", shown_ipc(c, v.whole)),
        )
        .color(theme::ACCENT_2)
        .hint(format!(
            "Whole run {:.3}{}; at most {} per cycle",
            c.ipc,
            c.ipc_recent.map(|r| format!(", last interval {r:.3}")).unwrap_or_default(),
            c.width
        ))
        .spark(c.history.iter().map(|s| s.ipc).collect()),
        Kpi::new("Instructions", fmt_count(c.insts)).hint(format!(
            "{} committed, {} micro-ops",
            fmt_sep(c.insts),
            fmt_sep(c.uops)
        )),
        Kpi::new("Branch MPKI", format!("{:.2}", c.branch_mpki))
            .color(if c.branch_mpki > 5.0 { theme::WARN } else { theme::TEXT })
            .hint(format!("Prediction accuracy {:.2}%", c.branch_accuracy * 100.0)),
    ];
    if let Some(l1) = c.cache("l1d") {
        tiles.push(Kpi::new("L1D miss rate", format!("{:.2}%", l1.miss_rate * 100.0)).hint(format!(
            "{} misses of {} accesses, {:.2} MPKI",
            fmt_sep(l1.misses),
            fmt_sep(l1.accesses),
            l1.mpki
        )));
    }
    if let Some(e) = c.energy_j {
        tiles.push(
            Kpi::new("Energy", fmt_energy(e)).hint("This core and its private caches so far (first-order model)"),
        );
    }
    // Balanced rows (no tile alone on a row).
    let cols = (((ui.available_width() + 10.0) / 178.0).floor() as usize).clamp(1, tiles.len());
    let rows = tiles.len().div_ceil(cols);
    let per = tiles.len().div_ceil(rows);
    while !tiles.is_empty() {
        let rest = tiles.split_off(per.min(tiles.len()));
        widgets::kpi_grid(ui, tiles);
        tiles = rest;
    }
    ui.add_space(4.0);
    let w = ui.available_width();
    let two = w >= 860.0;
    let colw = if two { (w - 14.0) / 2.0 } else { w };
    let mut left = |ui: &mut egui::Ui| {
        contexts_card(ui, cs, c, symbols, digits, v.ctx_sel, acts);
        ui.add_space(12.0);
        window_card(ui, c, symbols, digits);
    };
    let right = |ui: &mut egui::Ui| {
        charts_card(ui, c);
        ui.add_space(12.0);
        trail_card(ui, c, symbols, disasm, digits);
        ui.add_space(12.0);
        caches_card(ui, c);
    };
    if two {
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 14.0;
            ui.vertical(|ui| {
                ui.set_width(colw);
                left(ui);
            });
            ui.vertical(|ui| {
                ui.set_width(colw);
                right(ui);
            });
        });
    } else {
        left(ui);
        ui.add_space(12.0);
        right(ui);
    }
    if let Some(p) = &cs.process {
        let seen: Vec<&GuestThreadSnapshot> =
            p.threads.iter().filter(|t| t.core == Some(c.core) || t.last_core == Some(c.core)).collect();
        if !seen.is_empty() {
            ui.add_space(12.0);
            card(ui, |ui| {
                widgets::section_help(
                    ui,
                    "Software threads on this core",
                    "Threads running here now, or that last ran here, with their placement over time.",
                );
                let v_threads: Vec<GuestThreadSnapshot> = seen.into_iter().cloned().collect();
                thread_rows(ui, v, &v_threads, symbols, cs.cycle, false);
            });
        }
    }
    ui.add_space(8.0);
}

pub(crate) fn fmt_energy(j: f64) -> String {
    if j >= 1.0 {
        format!("{j:.2} J")
    } else if j >= 1e-3 {
        format!("{:.2} mJ", j * 1e3)
    } else {
        format!("{:.1} \u{b5}J", j * 1e6)
    }
}

fn contexts_card(
    ui: &mut egui::Ui,
    cs: &CoresSnapshot,
    c: &CoreSnapshot,
    symbols: &BTreeMap<u64, String>,
    digits: usize,
    ctx_sel: (usize, usize),
    acts: &mut Vec<Action>,
) {
    card(ui, |ui| {
        let title = if c.contexts.len() == 1 { "Hardware thread" } else { "Hardware threads" };
        widgets::section_help(
            ui,
            title,
            "Each hardware thread context: what runs on it, the oldest instruction it has in flight (the next to commit), \
             and its committed instructions. The architectural PC runs ahead of commit by the instructions in flight. \
             Click one to show its registers and code in the Registers and Code tabs (marked with a bar).",
        );
        for (i, h) in c.contexts.iter().enumerate() {
            let w = ui.available_width();
            // Threads of an SMT core get a third line: what each holds of the
            // window, against its share or the shared pool.
            let smt = !h.occupancy.is_empty();
            let (r, resp) = ui.allocate_exact_size(vec2(w, if smt { 76.0 } else { 54.0 }), Sense::click());
            let p = ui.painter_at(r);
            let shown = ctx_sel == (c.core as usize, i);
            if resp.hovered() {
                p.rect_filled(r, CornerRadius::same(6), theme::RAISED);
            }
            if shown && (cs.cores.len() > 1 || c.contexts.len() > 1) {
                // The hardware thread of the Registers and Code tabs.
                p.rect_filled(
                    Rect::from_min_size(r.min + vec2(0.0, 6.0), vec2(3.0, r.height() - 12.0)),
                    CornerRadius::same(1),
                    theme::ACCENT,
                );
            }
            if resp.clicked() {
                acts.push(Action::Context(c.core as usize, i));
            }
            let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            let label = ctx_label(h);
            let (col, st) = cw::thread_state_style(h.state);
            let chip =
                Rect::from_min_size(pos2(r.left() + 6.0, r.top() + 6.0), vec2(cw::chip_width(&p, &label), cw::CHIP_H));
            cw::paint_chip(&p, chip, &label, col, false);
            let mut sx = chip.right() + 8.0;
            let stw = cw::text_w(&p, st, &FontId::new(11.5, theme::semibold()));
            p.text(pos2(sx, chip.center().y), Align2::LEFT_CENTER, st, FontId::new(11.5, theme::semibold()), col);
            sx += stw + 10.0;
            // Right: instructions and IPC.
            let right = r.right() - 8.0;
            let count = p.text(
                pos2(right, chip.center().y),
                Align2::RIGHT_CENTER,
                if c.contexts.len() == 1 {
                    format!("{} instructions", fmt_count(h.insts))
                } else {
                    format!("{} insts · IPC {:.2} over the run", fmt_count(h.insts), h.ipc)
                },
                FontId::monospace(11.5),
                theme::TEXT_2,
            );
            // Left: where the thread runs, shortened to the room before the count.
            if cs.cores.len() > 1 || c.contexts.len() > 1 {
                let sub = format!("context {} · hardware thread {}", h.context, h.hw_thread);
                let font = FontId::proportional(11.5);
                let room = count.left() - 12.0 - sx;
                if room > 24.0 {
                    let (sub, _) = crate::app::elide(ui, &sub, &font, room);
                    p.text(pos2(sx, chip.center().y), Align2::LEFT_CENTER, sub, font, theme::TEXT_3);
                }
            }
            // Second line: the PC, its function, and why it waits.
            let y2 = r.top() + 38.0;
            let x2 = r.left() + 8.0;
            match h.commit_pc.or((h.state == ThreadState::Running).then_some(h.pc)) {
                Some(pc) if h.state != ThreadState::Exited => {
                    let sym = symbolize(symbols, pc).unwrap_or_default();
                    let sw = cw::text_w(&p, &sym, &FontId::proportional(11.5));
                    let line_w = (r.width() - 20.0 - sw - 12.0).max(120.0);
                    cw::paint_pc_line(&p, pos2(x2, y2), line_w, pc, &h.disasm, 12.0, digits, true);
                    let mut extra = sym;
                    if let Some(f) = h.futex {
                        extra = format!("futex {f:#x}  {extra}");
                    }
                    p.text(pos2(right, y2), Align2::RIGHT_CENTER, extra, FontId::proportional(11.5), theme::TEXT_3);
                }
                _ => {
                    let t = match h.state {
                        ThreadState::Idle => "No thread to run: the context waits for the scheduler.".to_string(),
                        ThreadState::Exited => "Finished.".to_string(),
                        _ => String::new(),
                    };
                    p.text(pos2(x2, y2), Align2::LEFT_CENTER, t, FontId::proportional(12.0), theme::TEXT_3);
                }
            }
            if smt {
                let occ = |n: &str| h.occ(n).map(|o| (o.used, o.capacity)).unwrap_or((0, 0));
                let ((rb, rbc), (iq, iqc), (lq, lqc), (sq, sqc)) = (occ("rob"), occ("iq"), occ("lq"), occ("sq"));
                let items = [("ROB", rb, rbc), ("IQ", iq, iqc), ("LSQ", lq + sq, lqc + sqc)];
                let y3 = r.top() + 62.0;
                let bw = ((r.width() - 16.0 - 2.0 * 14.0) / 3.0).max(60.0);
                for (j, (name, used, cap)) in items.iter().enumerate() {
                    let br =
                        Rect::from_min_size(pos2(r.left() + 8.0 + j as f32 * (bw + 14.0), y3 - 7.0), vec2(bw, 14.0));
                    let f = if *cap > 0 { (*used as f32 / *cap as f32).clamp(0.0, 1.0) } else { 0.0 };
                    let anim = ui.ctx().animate_value_with_time(
                        ui.scope_id().with(("smtocc", c.core, i, j)),
                        f,
                        theme::motion(ANIM),
                    );
                    cw::sparkbar(&p, br, name, *used, *cap, anim, BAR_COLORS[j], None, 34.0);
                }
            }
            let mut tip = format!("PC (next to execute) {:#x}", h.pc);
            if let Some(cp) = h.commit_pc {
                tip.push_str(&format!("\nOldest in flight {cp:#x}"));
            }
            if let Some(sp) = h.sp {
                tip.push_str(&format!("\nStack pointer {sp:#x}"));
            }
            if let Some(tp) = h.tls.filter(|&t| t != 0) {
                tip.push_str(&format!("\nThread pointer {tp:#x}"));
            }
            if !h.occupancy.is_empty() {
                let split = if h.partitioned.is_empty() { "none".to_string() } else { h.partitioned.join(", ") };
                tip.push_str(&format!(
                    "\nEntries held against this thread's share of a partitioned structure, or the whole pool of a \
                     shared one (partitioned: {split})"
                ));
                for o in &h.occupancy {
                    tip.push_str(&format!("\n  {} {}/{}", o.name, o.used, o.capacity));
                }
            }
            tip.push_str(if shown {
                "\nShown in the Registers and Code tabs"
            } else {
                "\nClick: show it in the Registers and Code tabs"
            });
            resp.on_hover_text(tip);
        }
    });
}

fn window_card(ui: &mut egui::Ui, c: &CoreSnapshot, symbols: &BTreeMap<u64, String>, digits: usize) {
    card(ui, |ui| {
        let what = if c.model == CoreModelKind::Ooo { "reorder buffer" } else { "queues" };
        widgets::section_help(
            ui,
            "Oldest instructions",
            &format!("The oldest instructions in the {what}, oldest first, with where each one is and why it waits."),
        );
        if c.window.is_empty() {
            ui.label(theme::hint(if c.done { "The core has finished." } else { "Nothing in flight right now." }));
            return;
        }
        let multi = c.contexts.len() > 1;
        for (i, wi) in c.window.iter().enumerate() {
            let w = ui.available_width();
            let (r, resp) = ui.allocate_exact_size(vec2(w, 38.0), Sense::hover());
            let p = ui.painter_at(r);
            if i == 0 {
                p.rect_filled(r, CornerRadius::same(6), theme::mix(theme::CARD, theme::ACCENT, 0.08));
                p.rect_filled(Rect::from_min_size(r.min, vec2(3.0, r.height())), CornerRadius::same(1), theme::ACCENT);
            } else if resp.hovered() {
                p.rect_filled(r, CornerRadius::same(6), theme::RAISED);
            }
            let sc = cw::inst_state_color(wi.state);
            let label = match wi.level {
                Some(l) if wi.state == simpipe_core::cores::InstState::WaitingMemory => {
                    format!("{} {}", wi.state.name(), l.name())
                }
                _ => wi.state.name().to_string(),
            };
            let br = cw::paint_badge_right(&p, pos2(r.right() - 8.0, r.top() + 12.0), &label, sc);
            let mut x = r.left() + 10.0;
            if multi {
                let t = format!("T{}", wi.context);
                p.text(
                    pos2(x, r.top() + 12.0),
                    Align2::LEFT_CENTER,
                    &t,
                    FontId::new(10.5, theme::semibold()),
                    theme::TEXT_3,
                );
                x += 24.0;
            }
            cw::paint_pc_line(
                &p,
                pos2(x, r.top() + 12.0),
                br.left() - x - 8.0,
                wi.pc,
                &wi.disasm,
                12.0,
                digits,
                i == 0,
            );
            let mut why = wi.why.clone();
            if wi.wrong_path {
                why = format!("wrong path · {why}");
            }
            let why = cw::fit_text(&p, &why, &FontId::proportional(11.0), r.width() - 20.0);
            p.text(
                pos2(r.left() + 10.0, r.top() + 28.0),
                Align2::LEFT_CENTER,
                why,
                FontId::proportional(11.0),
                theme::TEXT_3,
            );
            let mut tip = format!("{} · {}", wi.class, wi.state.name());
            if let Some(s) = symbolize(symbols, wi.pc) {
                tip.push_str(&format!("\n{s}"));
            }
            tip.push_str(&format!("\nIn the window since cycle {}", wi.since));
            if let Some(u) = wi.until {
                tip.push_str(&format!("\nUntil cycle {u}"));
            }
            resp.on_hover_text(tip);
        }
    });
}

fn charts_card(ui: &mut egui::Ui, c: &CoreSnapshot) {
    card(ui, |ui| {
        widgets::section_help(
            ui,
            "Recent intervals",
            "IPC and occupancy at the end of each sampling interval (sim.sample_interval), the most recent on the right.",
        );
        if c.history.len() < 2 {
            ui.label(theme::hint("The charts fill in as the run advances."));
            return;
        }
        let ipc: Vec<f32> = c.history.iter().map(|s| s.ipc as f32).collect();
        let win: Vec<f32> = c.history.iter().map(|s| s.window).collect();
        let q: Vec<f32> = c.history.iter().map(|s| s.queue).collect();
        let m: Vec<f32> = c.history.iter().map(|s| s.mem).collect();
        let w = ui.available_width();
        let two = w >= 420.0;
        let cw_ = if two { (w - 12.0) / 2.0 } else { w };
        let names = bars(c).map(|b| b.0);
        let draw = |ui: &mut egui::Ui, which: usize| {
            let (r, _) = ui.allocate_exact_size(vec2(cw_, 112.0), Sense::hover());
            let p = ui.painter_at(r);
            let head = Rect::from_min_size(r.min, vec2(r.width(), 18.0));
            let plot = Rect::from_min_max(pos2(r.left(), r.top() + 22.0), r.max);
            if which == 0 {
                p.text(
                    head.left_center(),
                    Align2::LEFT_CENTER,
                    "IPC",
                    FontId::new(10.5, theme::semibold()),
                    theme::TEXT_3,
                );
                let last = ipc.last().copied().unwrap_or(0.0);
                p.text(
                    head.right_center(),
                    Align2::RIGHT_CENTER,
                    format!("{last:.2} now"),
                    FontId::monospace(11.0),
                    theme::ACCENT_2,
                );
                cw::mini_chart(&p, plot, &[(&ipc, theme::ACCENT_2)], Some(c.width.max(1) as f32));
            } else {
                let mut x = head.left();
                for (i, n) in names.iter().enumerate() {
                    p.circle_filled(pos2(x + 4.0, head.center().y), 3.5, BAR_COLORS[i]);
                    p.text(
                        pos2(x + 11.0, head.center().y),
                        Align2::LEFT_CENTER,
                        *n,
                        FontId::proportional(11.0),
                        theme::TEXT_2,
                    );
                    x += 18.0 + cw::text_w(&p, n, &FontId::proportional(11.0));
                }
                let series: [(&[f32], Color32); 3] = [(&win, BAR_COLORS[0]), (&q, BAR_COLORS[1]), (&m, BAR_COLORS[2])];
                cw::mini_chart(&p, plot, &series, Some(1.0));
            }
        };
        if two {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 12.0;
                draw(ui, 0);
                draw(ui, 1);
            });
        } else {
            draw(ui, 0);
            ui.add_space(8.0);
            draw(ui, 1);
        }
    });
}

fn trail_card(
    ui: &mut egui::Ui,
    c: &CoreSnapshot,
    symbols: &BTreeMap<u64, String>,
    disasm: &HashMap<u64, String>,
    digits: usize,
) {
    card(ui, |ui| {
        widgets::section_help(
            ui,
            "Recent PCs",
            "The last instructions this core committed, oldest first; the newest is marked. Recorded by the pipeline recorder (sim.pipeview_capacity).",
        );
        let any = c.contexts.iter().any(|h| !h.recent_pcs.is_empty());
        if !any {
            ui.label(theme::hint("No committed instructions recorded yet."));
            return;
        }
        let multi = c.contexts.len() > 1;
        for h in c.contexts.iter().filter(|h| !h.recent_pcs.is_empty()) {
            if multi {
                ui.label(theme::caption(&format!("{} · hardware thread {}", ctx_label(h), h.hw_thread)));
            }
            let n = h.recent_pcs.len();
            for (i, &pc) in h.recent_pcs.iter().enumerate() {
                let w = ui.available_width();
                let (r, resp) = ui.allocate_exact_size(vec2(w, 19.0), Sense::hover());
                let p = ui.painter_at(r);
                let newest = i + 1 == n;
                if newest {
                    p.rect_filled(r, CornerRadius::same(4), theme::mix(theme::CARD, theme::SUCCESS, 0.08));
                    p.circle_filled(pos2(r.left() + 6.0, r.center().y), 3.0, theme::SUCCESS);
                } else if resp.hovered() {
                    p.rect_filled(r, CornerRadius::same(4), theme::RAISED);
                }
                // A function entry starts a new segment of the trail.
                let sym = symbolize(symbols, pc);
                let entry = symbols.contains_key(&pc);
                let d = disasm.get(&pc).map(String::as_str).unwrap_or("");
                let sw = sym.as_deref().map(|s| cw::text_w(&p, s, &FontId::proportional(11.0))).unwrap_or(0.0);
                cw::paint_pc_line(
                    &p,
                    pos2(r.left() + 16.0, r.center().y),
                    r.width() - 30.0 - sw,
                    pc,
                    d,
                    11.5,
                    digits,
                    newest,
                );
                if let Some(s) = sym {
                    p.text(
                        pos2(r.right() - 6.0, r.center().y),
                        Align2::RIGHT_CENTER,
                        s,
                        FontId::proportional(11.0),
                        if entry { theme::ACCENT } else { theme::TEXT_3 },
                    );
                }
            }
            ui.add_space(4.0);
        }
    });
}

fn caches_card(ui: &mut egui::Ui, c: &CoreSnapshot) {
    card(ui, |ui| {
        widgets::section(ui, "Private caches");
        if c.caches.is_empty() {
            ui.label(theme::hint("This core has no private caches (perfect memory)."));
            return;
        }
        for x in &c.caches {
            let w = ui.available_width();
            let (r, resp) = ui.allocate_exact_size(vec2(w, 24.0), Sense::hover());
            let p = ui.painter_at(r);
            p.text(
                pos2(r.left(), r.center().y),
                Align2::LEFT_CENTER,
                x.name.to_uppercase(),
                FontId::new(11.5, theme::semibold()),
                theme::TEXT_2,
            );
            let val = format!("{:>6.2}%  {:>6.2} MPKI", x.miss_rate * 100.0, x.mpki);
            let vw = cw::text_w(&p, &val, &FontId::monospace(11.5));
            p.text(pos2(r.right(), r.center().y), Align2::RIGHT_CENTER, val, FontId::monospace(11.5), theme::TEXT);
            let track = Rect::from_min_max(
                pos2(r.left() + 70.0, r.center().y - 3.0),
                pos2(r.right() - vw - 12.0, r.center().y + 3.0),
            );
            if track.width() > 10.0 {
                cw::bar_gauge(&p, track, x.miss_rate as f32);
            }
            resp.on_hover_text(format!("{}: {} accesses, {} misses", x.name, fmt_sep(x.accesses), fmt_sep(x.misses)));
        }
    });
}

// ------------------------------------------------------------- threads table
fn threads_table(ui: &mut egui::Ui, v: &mut CoresView, p: &ProcessSnapshot, symbols: &BTreeMap<u64, String>, now: u64) {
    card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(theme::h("Software threads"));
            let r = widgets::icon(ui, Icon::Info, 14.0, theme::TEXT_3);
            r.on_hover_text(
                "Every thread of the process with its state, the core it runs on and its placement over time \
                 (one colour per core; gaps: not running). Click a column to sort.",
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let opts = [
                    (None, "All"),
                    (Some(ThreadState::Running), "Running"),
                    (Some(ThreadState::Ready), "Ready"),
                    (Some(ThreadState::Blocked), "Blocked"),
                    (Some(ThreadState::Exited), "Exited"),
                ];
                let labels: Vec<String> = opts
                    .iter()
                    .map(|(s, l)| match s {
                        None => format!("{l} {}", p.threads.len()),
                        Some(s) => format!("{l} {}", p.count(*s)),
                    })
                    .collect();
                let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
                let sel = opts.iter().position(|o| o.0 == v.filter).unwrap_or(0);
                if let Some(i) = widgets::segmented(ui, "cores_thread_filter", &refs, sel, 26.0) {
                    v.filter = opts[i].0;
                }
            });
        });
        ui.add_space(4.0);
        let mut rows: Vec<GuestThreadSnapshot> = p
            .threads
            .iter()
            .filter(|t| {
                v.filter.is_none_or(|f| t.state == f || (f == ThreadState::Blocked && t.state == ThreadState::Sleeping))
            })
            .cloned()
            .collect();
        let rank = |s: ThreadState| match s {
            ThreadState::Running => 0,
            ThreadState::Ready => 1,
            ThreadState::Blocked | ThreadState::Sleeping => 2,
            ThreadState::Idle | ThreadState::Other => 3,
            ThreadState::Exited => 4,
        };
        rows.sort_by(|a, b| {
            let o = match v.sort {
                ThreadCol::State => rank(a.state).cmp(&rank(b.state)),
                ThreadCol::Tid => a.tid.cmp(&b.tid),
                ThreadCol::Core => a.core.or(a.last_core).cmp(&b.core.or(b.last_core)),
                ThreadCol::Insts => a.insts.cmp(&b.insts),
                ThreadCol::Switches => a.dispatches.cmp(&b.dispatches),
                ThreadCol::Migrations => a.migrations.cmp(&b.migrations),
                ThreadCol::Waits => a.futex_waits.cmp(&b.futex_waits),
            };
            let o = o.then(a.tid.cmp(&b.tid));
            if v.ascending {
                o
            } else {
                o.reverse()
            }
        });
        if rows.is_empty() {
            ui.label(theme::hint("No thread in this state."));
            return;
        }
        thread_rows(ui, v, &rows, symbols, now, true);
        ui.add_space(4.0);
        ui.label(theme::hint(format!(
            "{} context switches · {} preemptions · {} migrations · {} futex waits, {} wake-ups{}",
            fmt_sep(p.context_switches),
            fmt_sep(p.preemptions),
            fmt_sep(p.migrations),
            fmt_sep(p.futex_waits),
            fmt_sep(p.futex_wakeups),
            p.coherence
                .as_ref()
                .map(|c| format!(
                    " · {}: {} coherence misses ({} false sharing), {} invalidations",
                    c.protocol.to_uppercase(),
                    fmt_sep(c.coherence_misses),
                    fmt_sep(c.false_sharing_misses),
                    fmt_sep(c.invalidations)
                ))
                .unwrap_or_default()
        )));
    });
}

/// Columns of the threads table: (key, caption, width weight, right-aligned).
const COLS: [(ThreadCol, &str, f32, bool); 7] = [
    (ThreadCol::State, "State", 1.25, false),
    (ThreadCol::Tid, "TID", 0.8, false),
    (ThreadCol::Core, "Core", 0.75, false),
    (ThreadCol::Insts, "Instructions", 1.1, true),
    (ThreadCol::Switches, "Switches", 0.9, true),
    (ThreadCol::Migrations, "Migrations", 0.95, true),
    (ThreadCol::Waits, "Futex waits", 0.95, true),
];

/// Rows of software threads: state chip, tid, core, placement strip, PC,
/// counters. `header` adds the sortable column captions.
fn thread_rows(
    ui: &mut egui::Ui,
    v: &mut CoresView,
    rows: &[GuestThreadSnapshot],
    symbols: &BTreeMap<u64, String>,
    now: u64,
    header: bool,
) {
    let w = ui.available_width();
    // Narrow: drop the scheduler counters.
    let ncols = if w >= 860.0 { 7 } else { 4 };
    let fixed: f32 = COLS[..ncols].iter().map(|c| c.2).sum();
    let unit = (w * 0.52 / fixed).clamp(48.0, 96.0);
    let widths: Vec<f32> = COLS[..ncols].iter().map(|c| c.2 * unit).collect();
    let rest = (w - widths.iter().sum::<f32>()).max(160.0);
    let strip_w = (rest * 0.42).clamp(80.0, 260.0);
    let pc_w = rest - strip_w - 12.0;
    // Column x positions: state, tid, core, strip, pc, then counters.
    let mut xs = Vec::new();
    let mut x = 0.0;
    for (i, wd) in widths.iter().enumerate() {
        if i == 3 {
            xs.push(("strip", x, strip_w));
            x += strip_w + 12.0;
            xs.push(("pc", x, pc_w));
            x += pc_w;
        }
        xs.push((COLS[i].1, x, *wd));
        x += wd;
    }
    if header {
        let (r, _) = ui.allocate_exact_size(vec2(w, 22.0), Sense::hover());
        for &(name, cx, cwd) in &xs {
            let cr = Rect::from_min_size(pos2(r.left() + cx, r.top()), vec2(cwd, r.height()));
            let (cap, col) = match name {
                "strip" => ("Placement".to_string(), None),
                "pc" => ("PC".to_string(), None),
                _ => {
                    let c = COLS.iter().find(|c| c.1 == name).unwrap();
                    let arrow = if v.sort == c.0 {
                        if v.ascending {
                            " \u{25B4}"
                        } else {
                            " \u{25BE}"
                        }
                    } else {
                        ""
                    };
                    (format!("{}{arrow}", c.1), Some(*c))
                }
            };
            let resp = ui.interact(
                cr,
                ui.scope_id().with(("thcol", name)),
                if col.is_some() { Sense::click() } else { Sense::hover() },
            );
            let right = col.is_some_and(|c| c.3);
            let font = FontId::new(10.5, theme::semibold());
            let color = if col.is_some_and(|c| c.0 == v.sort) || resp.hovered() { theme::TEXT } else { theme::TEXT_3 };
            let (pos, al) = if right {
                (cr.right_center() - vec2(6.0, 0.0), Align2::RIGHT_CENTER)
            } else {
                (cr.left_center(), Align2::LEFT_CENTER)
            };
            ui.painter().text(pos, al, cap.to_uppercase(), font, color);
            if let Some(c) = col {
                if resp.clicked() {
                    if v.sort == c.0 {
                        v.ascending = !v.ascending;
                    } else {
                        v.sort = c.0;
                        v.ascending = !matches!(
                            c.0,
                            ThreadCol::Insts | ThreadCol::Switches | ThreadCol::Migrations | ThreadCol::Waits
                        );
                    }
                }
                resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            }
        }
        ui.painter().line_segment([r.left_bottom(), r.right_bottom()], Stroke::new(1.0, theme::BORDER));
    }
    let first = v.placements.values().filter_map(|e| e.first().map(|x| x.0)).min().unwrap_or(0);
    for t in rows {
        let (r, resp) = ui.allocate_exact_size(vec2(w, 28.0), Sense::hover());
        let p = ui.painter_at(r);
        if resp.hovered() {
            p.rect_filled(r, CornerRadius::same(5), theme::RAISED);
        }
        let y = r.center().y;
        for &(name, cx, cwd) in &xs {
            let x0 = r.left() + cx;
            match name {
                "State" => {
                    let (col, l) = cw::thread_state_style(t.state);
                    let chip = Rect::from_min_size(
                        pos2(x0, y - cw::CHIP_H / 2.0),
                        vec2(cw::chip_width(&p, l).min(cwd - 4.0), cw::CHIP_H),
                    );
                    cw::paint_chip(&p, chip, l, col, false);
                }
                "TID" => {
                    p.text(pos2(x0, y), Align2::LEFT_CENTER, t.tid.to_string(), FontId::monospace(12.0), theme::TEXT);
                }
                "Core" => {
                    let (txt, col) = match (t.core, t.last_core) {
                        (Some(k), _) => (k.to_string(), theme::TEXT),
                        (None, Some(k)) => (format!("({k})"), theme::TEXT_3),
                        _ => ("-".to_string(), theme::TEXT_3),
                    };
                    p.text(pos2(x0, y), Align2::LEFT_CENTER, txt, FontId::monospace(12.0), col);
                }
                "strip" => {
                    let sr = Rect::from_min_size(pos2(x0, y - 5.0), vec2(cwd, 10.0));
                    placement_strip(&p, sr, v.placements.get(&t.tid).map(Vec::as_slice).unwrap_or(&[]), first, now);
                }
                "pc" => {
                    if t.state == ThreadState::Exited {
                        let txt = match t.exit_code {
                            Some(c) => format!("exited with {c}"),
                            None => "exited".to_string(),
                        };
                        p.text(pos2(x0, y), Align2::LEFT_CENTER, txt, FontId::proportional(12.0), theme::TEXT_3);
                    } else {
                        let mut s = format!("{:#x}", t.pc);
                        if let Some(sym) = symbolize(symbols, t.pc) {
                            s = format!("{s}  {sym}");
                        }
                        if let Some(f) = t.futex {
                            s = format!("{s}  · futex {f:#x}{}", if t.timed_wait { " (timed)" } else { "" });
                        }
                        let fit = cw::fit_text(&p, &s, &FontId::monospace(11.5), cwd - 6.0);
                        p.text(pos2(x0, y), Align2::LEFT_CENTER, fit, FontId::monospace(11.5), theme::TEXT_2);
                    }
                }
                _ => {
                    let val = match name {
                        "Instructions" => fmt_count(t.insts),
                        "Switches" => fmt_sep(t.dispatches),
                        "Migrations" => fmt_sep(t.migrations),
                        "Futex waits" => fmt_sep(t.futex_waits),
                        _ => String::new(),
                    };
                    p.text(pos2(x0 + cwd - 6.0, y), Align2::RIGHT_CENTER, val, FontId::monospace(12.0), theme::TEXT);
                }
            }
        }
        let hist = v.placements.get(&t.tid);
        resp.on_hover_ui(|ui| {
            ui.set_max_width(320.0);
            ui.label(theme::h(&format!("Thread {}", t.tid)));
            ui.label(theme::dim(format!(
                "{} instructions · {} dispatches · {} migrations · {} preemptions · {} futex waits",
                fmt_sep(t.insts),
                t.dispatches,
                t.migrations,
                t.preemptions,
                t.futex_waits
            )));
            if let Some(sp) = t.sp {
                ui.label(theme::hint(format!("Stack pointer {sp:#x}")));
            }
            if let Some(h) = hist {
                let moves: Vec<String> = h
                    .iter()
                    .rev()
                    .take(6)
                    .map(|(c, k)| match k {
                        Some(k) => format!("cycle {}: core {k}", fmt_sep(*c)),
                        None => format!("cycle {}: off-core", fmt_sep(*c)),
                    })
                    .collect();
                ui.label(theme::hint(format!("Latest placements:\n{}", moves.join("\n"))));
            }
        });
    }
}

/// A thread's placement over time from `first` to `now`: a segment per
/// stay on a core, coloured by core, on a dark track.
fn placement_strip(p: &egui::Painter, r: Rect, hist: &[(u64, Option<u32>)], first: u64, now: u64) {
    p.rect_filled(r, CornerRadius::same(3), theme::BG);
    let span = now.saturating_sub(first).max(1) as f32;
    let x_of = |c: u64| r.left() + r.width() * (c.saturating_sub(first) as f32 / span).clamp(0.0, 1.0);
    for (i, &(c, k)) in hist.iter().enumerate() {
        let Some(k) = k else { continue };
        let end = hist.get(i + 1).map(|x| x.0).unwrap_or(now);
        let (a, b) = (x_of(c), x_of(end).max(x_of(c) + 2.0));
        p.rect_filled(
            Rect::from_min_max(pos2(a, r.top()), pos2(b.min(r.right()), r.bottom())),
            CornerRadius::same(2),
            theme::SERIES[k as usize % theme::SERIES.len()],
        );
    }
}

// ------------------------------------------------------------------ keyboard
fn keyboard(ui: &egui::Ui, v: &mut CoresView, n: usize, cs: &CoresSnapshot, acts: &mut Vec<Action>) {
    let ctx = ui.ctx();
    // Keys act when nothing has the keyboard focus, or a core card has it
    // (then Enter is its click, handled by the card).
    let focus = ctx.memory(|m| m.focused());
    let on_card = focus.is_some_and(|f| v.card_ids.contains(&f));
    if ctx.egui_wants_keyboard_input() || (focus.is_some() && !on_card) {
        return;
    }
    use egui::Modifiers as M;
    let (l, r, u, d, enter, esc, pk, ck) = ctx.input_mut(|i| {
        (
            i.consume_key(M::NONE, Key::ArrowLeft),
            i.consume_key(M::NONE, Key::ArrowRight),
            i.consume_key(M::NONE, Key::ArrowUp),
            i.consume_key(M::NONE, Key::ArrowDown),
            !on_card && i.consume_key(M::NONE, Key::Enter),
            i.consume_key(M::NONE, Key::Escape),
            i.consume_key(M::NONE, Key::P),
            i.consume_key(M::NONE, Key::C),
        )
    });
    if n > 1 {
        // Columns of the grid as drawn (the detail panel alone keeps the
        // last ones), for up and down.
        let cols = v.cols.clamp(1, n);
        let mut cur = v.cursor as isize;
        if l {
            cur -= 1;
        }
        if r {
            cur += 1;
        }
        if u {
            cur -= cols as isize;
        }
        if d {
            cur += cols as isize;
        }
        if l || r || u || d {
            v.kbd = true;
            v.cursor = cur.clamp(0, n as isize - 1) as usize;
            if on_card {
                if let Some(id) = v.card_ids.get(v.cursor) {
                    ctx.memory_mut(|m| m.request_focus(*id));
                }
            }
            if v.selected.is_some() {
                acts.push(Action::Select(Some(v.cursor)));
            }
        }
        if enter {
            v.kbd = true;
            acts.push(Action::Select(if v.selected == Some(v.cursor) { None } else { Some(v.cursor) }));
        }
        if esc && v.selected.is_some() {
            acts.push(Action::Select(None));
        }
    }
    let k = v.selected.unwrap_or(v.cursor);
    if pk {
        acts.push(Action::Pipeline(k));
    }
    if ck {
        if let Some((t, pc)) = cs.cores.get(k).and_then(code_target) {
            acts.push(Action::Code(k, t, pc));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simpipe_core::cores::ProcessSnapshot;

    fn snap(cycle: u64, threads: &[(u32, ThreadState, Option<u32>)]) -> CoresSnapshot {
        CoresSnapshot {
            cycle,
            process: Some(ProcessSnapshot {
                threads: threads
                    .iter()
                    .map(|&(tid, state, core)| GuestThreadSnapshot { tid, state, core, ..Default::default() })
                    .collect(),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn placements_record_changes_only_and_reset_on_a_new_run() {
        let mut v = CoresView::default();
        v.observe(&snap(10, &[(1, ThreadState::Running, Some(0))]));
        v.observe(&snap(20, &[(1, ThreadState::Running, Some(0))]));
        v.observe(&snap(30, &[(1, ThreadState::Blocked, None), (2, ThreadState::Running, Some(1))]));
        v.observe(&snap(40, &[(1, ThreadState::Running, Some(1)), (2, ThreadState::Running, Some(1))]));
        assert_eq!(v.placements[&1], vec![(10, Some(0)), (30, None), (40, Some(1))]);
        assert_eq!(v.placements[&2], vec![(30, Some(1))]);
        v.observe(&snap(5, &[(1, ThreadState::Running, Some(0))]));
        assert_eq!(v.placements.len(), 1);
        assert_eq!(v.placements[&1], vec![(5, Some(0))]);
    }

    #[test]
    fn energy_uses_si_prefixes() {
        assert_eq!(fmt_energy(176.7e-6), "176.7 \u{b5}J");
        assert_eq!(fmt_energy(2.5e-3), "2.50 mJ");
        assert_eq!(fmt_energy(1.5), "1.50 J");
    }

    #[test]
    fn symbols_name_the_enclosing_function() {
        let mut s = BTreeMap::new();
        s.insert(0x1000, "main".to_string());
        s.insert(0x2000, "worker".to_string());
        assert_eq!(symbolize(&s, 0x1000).as_deref(), Some("main"));
        assert_eq!(symbolize(&s, 0x1010).as_deref(), Some("main+0x10"));
        assert_eq!(symbolize(&s, 0x2004).as_deref(), Some("worker+0x4"));
        assert_eq!(symbolize(&s, 0x10), None);
    }
}
