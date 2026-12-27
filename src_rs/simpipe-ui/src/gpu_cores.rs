//! The GPU Cores tab: every compute unit (CU) of the launch, live, and the
//! work-groups (WGs) and sub-groups (SGs) of the selected one.
//!
//! The view reads the engine's `GpuCoresSnapshot`, which the launch worker
//! takes with every live snapshot (and once more at the end). A grid of CU
//! tiles shows occupancy, the SG state mix and the busy pipelines; the
//! detail panel shows the selected CU's WGs with their barriers, its
//! schedulers, and a table of its SGs with PC, instruction, active lanes,
//! state, stall reason and recent PCs. Under MIMD the SGs are threads and
//! the schedulers are scalar cores.
//!
//! A launch plan shows the launch it is running (or the one picked), with
//! the plan's progress above it (see `gpu_plan_view`).

use std::collections::BTreeMap;
use std::sync::Arc;

use eframe::egui::{
    self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Key, Pos2, Rect, Sense, Shape, Stroke, StrokeKind,
    TextFormat,
};
use simpipe_core::gpu::{
    BarrierSnapshot, CuSnapshot, GpuCoresSnapshot, Kernel, SgPath, SgSnapshot, SgStall, SgState, StallBreakdown,
    StateCounts, SyncKind, WgSnapshot,
};

use crate::app::{App, Tab};
use crate::cores_widgets as cw;
use crate::theme;
use crate::widgets::{self, fmt_count, fmt_sep, Icon, Kind};
use crate::worker::{Cmd, GpuCmd, PlanView};

// ------------------------------------------------------------------ colours

/// SG state colours: the thread-state palette of the CPU Cores tab
/// (issued = running, stalled = blocked), plus a colour of its own for
/// barrier waits.
pub fn state_color(s: SgState) -> Color32 {
    match s {
        SgState::Issued => cw::STATE_RUNNING,
        SgState::Ready => cw::STATE_READY,
        SgState::Stalled => cw::STATE_BLOCKED,
        SgState::Barrier => theme::SERIES[6],
        SgState::Done => cw::STATE_IDLE,
    }
}

/// Stall-reason colours: those of the issue-slot breakdown on the GPU
/// dashboard, so a reason reads the same everywhere.
pub fn stall_color(s: SgStall) -> Color32 {
    match s {
        SgStall::Scoreboard => theme::SERIES[1],
        SgStall::Memory => theme::SERIES[2],
        SgStall::Pipeline => theme::SERIES[3],
        SgStall::Throttle => theme::SERIES[4],
        SgStall::Barrier => theme::SERIES[6],
        SgStall::WgCollective => Color32::from_rgb(0xC9, 0x9B, 0xFF),
        SgStall::Grid => theme::SERIES[5],
        SgStall::Collective => Color32::from_rgb(0xD7, 0x9C, 0xE8),
    }
}

fn state_label(s: SgState) -> &'static str {
    match s {
        SgState::Ready => "Ready",
        SgState::Issued => "Issued",
        SgState::Stalled => "Stalled",
        SgState::Barrier => "Barrier",
        SgState::Done => "Done",
    }
}

fn state_help(s: SgState, mimd: bool) -> &'static str {
    match (s, mimd) {
        (SgState::Ready, _) => "Can issue in the next cycle; the scheduler picks among the ready ones.",
        (SgState::Issued, _) => "Issued an instruction in the last simulated cycle.",
        (SgState::Stalled, _) => "Cannot issue in the next cycle (the stall reason says why).",
        (SgState::Barrier, _) => {
            "Waits at a synchronization point: a work-group barrier (barrier.wait), a WG collective or the grid \
             barrier."
        }
        (SgState::Done, false) => "Exited; its WG still has running SGs.",
        (SgState::Done, true) => "Exited; its WG still has running threads.",
    }
}

fn stall_label(s: SgStall) -> &'static str {
    match s {
        SgStall::Scoreboard => "Scoreboard",
        SgStall::Memory => "Memory",
        SgStall::Pipeline => "Pipeline",
        SgStall::Throttle => "Throttle",
        SgStall::Barrier => "Barrier",
        SgStall::WgCollective => "WG collective",
        SgStall::Grid => "Grid barrier",
        SgStall::Collective => "Collective",
    }
}

fn stall_help(s: SgStall) -> &'static str {
    match s {
        SgStall::Scoreboard => "A register waits for an ALU or SFU result.",
        SgStall::Memory => "A register waits for a memory result (or outstanding accesses must finish first).",
        SgStall::Pipeline => "Its pipeline is busy, or it issued in the last cycle.",
        SgStall::Throttle => "The load/store unit is held by a request waiting for an L1 MSHR or port.",
        SgStall::Barrier => "Waits at a named work-group barrier (barrier.wait) for the rest of its WG.",
        SgStall::WgCollective => "Waits at a WG collective (wgreduce, wgscan, wgbcast) for the rest of its WG.",
        SgStall::Grid => "Waits at the grid barrier (grid.sync) for every WG of the cooperative launch.",
        SgStall::Collective => "Waits for the other threads of its logical SG to reach the collective.",
    }
}

/// Issue-slot breakdown parts, in the dashboard's order and colours.
fn slot_parts(b: &StallBreakdown) -> [(&'static str, u64, Color32); 8] {
    [
        ("issued", b.issued, theme::SERIES[0]),
        ("scoreboard", b.scoreboard, theme::SERIES[1]),
        ("memory", b.memory, theme::SERIES[2]),
        ("pipeline", b.pipeline, theme::SERIES[3]),
        ("mem_throttle", b.mem_throttle, theme::SERIES[4]),
        ("barrier", b.barrier, theme::SERIES[5]),
        ("idle", b.idle, theme::SERIES[6]),
        ("drained", b.drained, theme::SERIES[7]),
    ]
}

// -------------------------------------------------------------- view state

/// How the SG table is ordered.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SgOrder {
    /// By WG, then the SG's index in it.
    #[default]
    Wg,
    /// By scheduler (core), oldest first.
    Scheduler,
}

/// State of the GPU Cores tab.
#[derive(Default)]
pub struct CoresView {
    /// Launch the view state belongs to (see `App::gpu_epoch`).
    epoch: u64,
    pub selected_cu: u32,
    /// Selected SG slot.
    pub selected_sg: Option<u32>,
    /// Only the SGs of this WG (slot) in the table.
    pub wg_filter: Option<u32>,
    pub order: SgOrder,
    /// The last live snapshot (with resident WGs) of a single launch that
    /// ended.
    pub last_live: Option<Arc<GpuCoresSnapshot>>,
    /// A launch that ended shows its final state instead of its last live
    /// view (which it shows by default: the final state is drained).
    pub show_final: bool,
    /// The plan launch the selection belongs to.
    launch: Option<usize>,
    /// The last live view the launch shown offers this frame: its cycle,
    /// and the CUs it holds the WGs and SGs of (`None`: all).
    last_live_at: Option<(u64, Option<Vec<u32>>)>,
    /// The CU whose detail the worker was asked for.
    sent_detail: Option<u32>,
    /// Scroll offset of the SG table.
    table_offset: f32,
    /// Kernel listing: the PC to highlight, and whether to scroll to it.
    pub listing_pc: Option<u32>,
    pub listing_scroll: bool,
}

impl CoresView {
    fn sync_epoch(&mut self, epoch: u64) {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.last_live = None;
            self.last_live_at = None;
            self.show_final = false;
            self.sent_detail = None;
            self.selected_sg = None;
            self.wg_filter = None;
            self.launch = None;
        }
    }

    /// The plan shows launch `cmd`: an SG or WG picked in another launch
    /// does not carry over (the CU does).
    pub fn sync_launch(&mut self, cmd: Option<usize>) {
        if self.launch != cmd {
            self.launch = cmd;
            self.selected_sg = None;
            self.wg_filter = None;
        }
    }

    /// The single launch of `epoch` ended; `prev` is its last live snapshot.
    pub fn launch_done(&mut self, epoch: u64, prev: Option<Arc<GpuCoresSnapshot>>) {
        self.sync_epoch(epoch);
        self.last_live = prev.filter(|p| is_live_view(p));
    }

    /// Offer `last` (a launch's last live view) this frame; whether it is
    /// shown.
    fn offer(&mut self, last: Option<&GpuCoresSnapshot>) -> bool {
        self.last_live_at = last.map(|l| {
            let all = l.cus.iter().all(|c| c.detailed);
            (l.cycle, (!all).then(|| l.cus.iter().filter(|c| c.detailed).map(|c| c.id).collect()))
        });
        self.last_live_at.is_some() && !self.show_final
    }
}

/// A snapshot worth keeping as a launch's last live view: taken while it
/// ran, with WGs resident.
pub fn is_live_view(s: &GpuCoresSnapshot) -> bool {
    !s.done && s.cus.iter().any(|c| c.resident_wgs > 0)
}

// ------------------------------------------------------------- components

/// A stacked state bar over `capacity` SG slots (the rest is the track).
fn state_bar(p: &egui::Painter, r: Rect, c: &StateCounts, capacity: u32) {
    let cr = CornerRadius::same((r.height() / 2.0).min(4.0) as u8);
    p.rect_filled(r, cr, theme::BG);
    let cap = capacity.max(c.total()).max(1) as f32;
    let mut x = r.left();
    let segs: Vec<(f32, Color32)> = SgState::ALL
        .iter()
        .map(|&s| (c.of(s) as f32 / cap * r.width(), state_color(s)))
        .filter(|s| s.0 > 0.0)
        .collect();
    let used: f32 = segs.iter().map(|s| s.0).sum();
    if used <= 0.0 {
        return;
    }
    let clip = p.with_clip_rect(Rect::from_min_max(r.min, pos2(r.left() + used, r.bottom())).intersect(p.clip_rect()));
    // Rounded at both ends of the used part; inner joins are straight.
    clip.rect_filled(Rect::from_min_max(r.min, pos2(r.left() + used, r.bottom())), cr, segs[0].1);
    for (i, (w, col)) in segs.iter().enumerate() {
        if i > 0 {
            let seg = Rect::from_min_max(pos2(x, r.top()), pos2(x + w, r.bottom()));
            let last = i + 1 == segs.len();
            let rr = if last { CornerRadius { nw: 0, sw: 0, ne: cr.ne, se: cr.se } } else { CornerRadius::ZERO };
            clip.rect_filled(seg, rr, *col);
        }
        x += w;
    }
}

/// A rounded badge with a filled dot and a label.
fn badge(p: &egui::Painter, r: Rect, text: &str, c: Color32) {
    p.rect_filled(r, CornerRadius::same(5), theme::mix(theme::CARD, c, 0.16));
    p.rect_stroke(r, CornerRadius::same(5), Stroke::new(1.0, theme::mix(theme::CARD, c, 0.42)), StrokeKind::Inside);
    p.circle_filled(pos2(r.left() + 9.0, r.center().y), 3.5, c);
    let clip = p.with_clip_rect(r.shrink(1.0).intersect(p.clip_rect()));
    clip.text(
        pos2(r.left() + 17.0, r.center().y),
        Align2::LEFT_CENTER,
        text,
        FontId::new(11.5, theme::semibold()),
        theme::TEXT,
    );
}

/// The lanes of an SG as tiny cells: active, live but inactive, exited.
fn lane_strip(p: &egui::Painter, r: Rect, lanes: u32, active: u64, live: u64) {
    let n = lanes.max(1) as usize;
    let gap = if r.width() / n as f32 >= 4.0 { 1.0 } else { 0.5 };
    let w = (r.width() - gap * (n as f32 - 1.0)) / n as f32;
    let h = r.height();
    for l in 0..n {
        let x = r.left() + l as f32 * (w + gap);
        let cell = Rect::from_min_size(pos2(x, r.top()), vec2(w.max(0.5), h));
        let bit = 1u64 << l;
        let c = if active & bit != 0 {
            theme::ACCENT_2
        } else if live & bit != 0 {
            theme::mix(theme::CARD, theme::TEXT_3, 0.45)
        } else {
            theme::mix(theme::BG, theme::BORDER, 0.6)
        };
        p.rect_filled(cell, CornerRadius::same(if w >= 3.0 { 1 } else { 0 }), c);
    }
}

/// A progress ring: `frac` of the circle in `c` over a track.
fn ring(p: &egui::Painter, center: Pos2, radius: f32, frac: f32, c: Color32) {
    let w = (radius * 0.24).max(3.0);
    p.circle_stroke(center, radius, Stroke::new(w, theme::mix(theme::CARD, theme::BORDER_STRONG, 0.8)));
    let frac = frac.clamp(0.0, 1.0);
    if frac > 0.0 {
        let n = ((48.0 * frac).ceil() as usize).max(2);
        let a0 = -std::f32::consts::FRAC_PI_2;
        let pts: Vec<Pos2> = (0..=n)
            .map(|i| {
                let a = a0 + std::f32::consts::TAU * frac * i as f32 / n as f32;
                pos2(center.x + radius * a.cos(), center.y + radius * a.sin())
            })
            .collect();
        p.add(Shape::line(pts, Stroke::new(w, c)));
    }
}

/// A horizontal meter (0..1).
fn meter(p: &egui::Painter, r: Rect, frac: f32, c: Color32) {
    let cr = CornerRadius::same((r.height() / 2.0).min(3.0) as u8);
    p.rect_filled(r, cr, theme::BG);
    let f = frac.clamp(0.0, 1.0);
    if f > 0.0 {
        p.rect_filled(Rect::from_min_size(r.min, vec2((r.width() * f).max(2.0), r.height())), cr, c);
    }
}

/// The recent PCs as a small step plot (a jump back is a loop), the last
/// point emphasised.
fn trail_plot(p: &egui::Painter, r: Rect, pcs: &[u32], next: Option<u32>) {
    let mut pts: Vec<u32> = pcs.to_vec();
    pts.extend(next);
    if pts.is_empty() {
        return;
    }
    let lo = *pts.iter().min().unwrap() as f32;
    let hi = (*pts.iter().max().unwrap() as f32).max(lo + 1.0);
    let n = pts.len().max(2) as f32 - 1.0;
    let at = |i: usize, v: u32| {
        pos2(r.left() + r.width() * i as f32 / n, r.bottom() - (v as f32 - lo) / (hi - lo) * r.height())
    };
    let line: Vec<Pos2> = pts.iter().enumerate().map(|(i, &v)| at(i, v)).collect();
    p.add(Shape::line(line.clone(), Stroke::new(1.2, theme::mix(theme::CARD, theme::ACCENT, 0.7))));
    for (i, q) in line.iter().enumerate() {
        let last = i + 1 == line.len();
        let c = if last && next.is_some() { theme::ACCENT_2 } else { theme::mix(theme::CARD, theme::ACCENT, 0.8) };
        p.circle_filled(*q, if last { 2.6 } else { 1.5 }, c);
    }
}

/// An instruction with the listing's syntax colours, clipped to `r`.
fn instr_text(p: &egui::Painter, r: Rect, pc: Option<u32>, text: &str, size: f32) {
    let mut job = egui::text::LayoutJob::default();
    let font = FontId::monospace(size);
    let mut room = r.width();
    if let Some(pc) = pc {
        let lead = format!("{pc:>4}  ");
        room -= cw::text_w(p, &lead, &font);
        job.append(&lead, 0.0, TextFormat::simple(font.clone(), theme::TEXT_3));
    }
    // Cut with an ellipsis rather than at the column edge.
    let text = &cw::fit_text(p, text, &font, room);
    for (a, b, t) in crate::gpu_view::tokenize_line(text) {
        job.append(&text[a..b], 0.0, TextFormat::simple(font.clone(), crate::gpu_view::tok_color(t)));
    }
    let g = p.layout_job(job);
    let clip = p.with_clip_rect(r.intersect(p.clip_rect()));
    clip.galley(pos2(r.left(), r.center().y - g.size().y / 2.0), g, theme::TEXT);
}

/// A hover card in the style of the architecture view's telemetry.
pub(crate) fn card(ui: &mut egui::Ui, title: &str, rows: &[(String, String)], hint: Option<&str>) {
    ui.set_max_width(340.0);
    ui.label(
        egui::RichText::new(title.to_uppercase())
            .family(theme::semibold())
            .size(11.5)
            .extra_letter_spacing(0.6)
            .color(theme::TEXT),
    );
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width().max(220.0), 1.0), Sense::hover());
    ui.painter().line_segment([r.left_center(), r.right_center()], Stroke::new(1.0, theme::BORDER_STRONG));
    egui::Grid::new(("cores_card", title)).num_columns(2).spacing(vec2(12.0, 3.0)).show(ui, |ui| {
        for (k, v) in rows {
            ui.label(theme::hint(k));
            ui.label(egui::RichText::new(v).font(FontId::monospace(11.5)).color(theme::TEXT));
            ui.end_row();
        }
    });
    if let Some(h) = hint {
        ui.add_space(2.0);
        ui.label(theme::hint(h));
    }
}

fn kib(b: u32) -> String {
    if b >= 1024 {
        format!("{:.1} KiB", b as f64 / 1024.0)
    } else {
        format!("{b} B")
    }
}

fn pct(a: f64) -> String {
    format!("{:.0}%", a * 100.0)
}

fn pipe_label(name: &str) -> &'static str {
    match name {
        "alu" => "ALU",
        "sfu" => "SFU",
        "ldst" => "LD/ST",
        _ => "Matrix",
    }
}

fn pipe_short(name: &str) -> &'static str {
    match name {
        "alu" => "ALU",
        "sfu" => "SFU",
        "ldst" => "LS",
        _ => "MX",
    }
}

fn states_text(c: &StateCounts) -> String {
    let parts: Vec<String> = SgState::ALL
        .iter()
        .filter(|&&s| c.of(s) > 0)
        .map(|&s| format!("{} {}", c.of(s), state_label(s).to_lowercase()))
        .collect();
    if parts.is_empty() {
        "none resident".into()
    } else {
        parts.join(" · ")
    }
}

fn stalls_text(c: &StateCounts) -> String {
    let parts: Vec<String> = [
        ("memory", c.memory),
        ("scoreboard", c.scoreboard),
        ("pipeline", c.pipeline),
        ("throttle", c.throttle),
        ("collective", c.collective),
    ]
    .iter()
    .filter(|p| p.1 > 0)
    .map(|p| format!("{} {}", p.1, p.0))
    .collect();
    parts.join(" · ")
}

// --------------------------------------------------------------- the tab

/// What the tab shows.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Showing {
    /// A running or paused launch.
    Live,
    /// The final state of a launch that ended.
    Final,
    /// The last live state of a launch that ended.
    LastLive,
}

impl App {
    pub(crate) fn gpu_cores_tab(&mut self, ui: &mut egui::Ui) {
        self.gpu_cores.sync_epoch(self.gpu_epoch);
        if let Some(view) = self.gpu_result.as_ref().and_then(|r| r.plan.clone()) {
            return self.plan_cores_tab(ui, &view);
        }
        // Shared, so holding it while the tab draws costs no copy.
        let Some(cur) = self.gpu_result.as_ref().and_then(|r| r.cores.clone()) else {
            empty_state(ui, self.gpu_busy, self.gpu_plan.is_some());
            return;
        };
        self.gpu_cores.sync_launch(None);
        let ended = cur.done && !self.gpu_busy;
        let last = self.gpu_cores.last_live.clone();
        let showing = if !ended {
            self.gpu_cores.offer(None);
            Showing::Live
        } else if self.gpu_cores.offer(last.as_deref()) {
            Showing::LastLive
        } else {
            Showing::Final
        };
        let snap = match showing {
            Showing::LastLive => self.gpu_cores.last_live.clone().unwrap_or(cur),
            _ => cur,
        };
        self.cores_body(ui, &snap, showing);
    }

    /// The Cores tab of a launch plan: its progress, then the compute units
    /// of the launch shown (see `PlanView::focus`): live while it runs, its
    /// final state once it finished.
    fn plan_cores_tab(&mut self, ui: &mut egui::Ui, view: &PlanView) {
        use simpipe_core::gpu::stream::CommandState;
        let focus = view.focus(self.gpu_plan_sel);
        self.gpu_cores.sync_launch(focus);
        self.plan_cores_bar(ui, view, focus);
        ui.add_space(10.0);
        let Some(cmd) = focus else {
            plan_empty(
                ui,
                "Waiting for the first launch",
                "Its compute units appear here as soon as the plan's inputs are on the device.",
            );
            return;
        };
        let running = view.state(cmd) == CommandState::Running;
        let Some(cur) = view.cores_of(cmd).cloned() else {
            if running {
                plan_empty(ui, "Starting the launch", "The compute units appear with the next snapshot.");
            } else {
                plan_empty(
                    ui,
                    &format!("{} finished", view.launch_title(cmd)),
                    &format!(
                        "Its final state is no longer kept (the app keeps the last {} launches); \
                         its statistics are on the GPU Dashboard.",
                        crate::worker::PLAN_FINAL_CORES_KEPT
                    ),
                );
            }
            return;
        };
        // A finished launch offers its last live view (shown by default).
        let last = view.last_live_of(cmd).cloned();
        let showing = if running && !view.done {
            self.gpu_cores.offer(None);
            Showing::Live
        } else if self.gpu_cores.offer(last.as_deref()) {
            Showing::LastLive
        } else {
            Showing::Final
        };
        let snap = match (showing, last) {
            (Showing::LastLive, Some(l)) => l,
            _ => cur,
        };
        self.cores_body(ui, &snap, showing);
    }

    fn cores_body(&mut self, ui: &mut egui::Ui, snap: &GpuCoresSnapshot, showing: Showing) {
        let ncu = snap.cus.len() as u32;
        if self.gpu_cores.selected_cu >= ncu {
            self.gpu_cores.selected_cu = 0;
        }
        // The worker carries the selected CU's WGs and SGs.
        if self.gpu_busy && self.gpu_cores.sent_detail != Some(self.gpu_cores.selected_cu) {
            self.send(Cmd::Gpu(GpuCmd::Detail(self.gpu_cores.selected_cu)));
            self.gpu_cores.sent_detail = Some(self.gpu_cores.selected_cu);
        }
        self.cores_header(ui, snap, showing);
        ui.add_space(8.0);
        let w = ui.available_width();
        let none = CuSnapshot::default();
        let cu = snap.cus.iter().find(|c| c.id == self.gpu_cores.selected_cu).unwrap_or(&none);
        let inspect = cu.resident_wgs > 0 && cu.detailed;
        if w >= 1120.0 {
            // Wide: the grid, WGs and schedulers on the left; the selected
            // CU and its SGs on the right.
            let left = (w * 0.33).clamp(330.0, 500.0);
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 14.0;
                ui.vertical(|ui| {
                    ui.set_width(left);
                    egui::ScrollArea::vertical().id_salt("cores_left").auto_shrink([false, false]).show(ui, |ui| {
                        self.cu_grid_card(ui, snap, showing, false);
                        if inspect {
                            ui.add_space(12.0);
                            self.wg_card(ui, cu, snap);
                            ui.add_space(12.0);
                            self.sched_card(ui, cu, snap, showing);
                        }
                    });
                });
                ui.vertical(|ui| {
                    ui.set_width(w - left - 14.0);
                    egui::ScrollArea::vertical().id_salt("cores_right").auto_shrink([false, false]).show(ui, |ui| {
                        self.cu_header(ui, cu, snap, showing);
                        ui.add_space(12.0);
                        if inspect {
                            self.sg_table_card(ui, cu, snap);
                        } else {
                            self.cu_info(ui, cu, snap, showing);
                            ui.add_space(12.0);
                            self.sched_card(ui, cu, snap, showing);
                        }
                    });
                });
            });
        } else {
            egui::ScrollArea::vertical().id_salt("cores_scroll").auto_shrink([false, false]).show(ui, |ui| {
                self.cu_grid_card(ui, snap, showing, true);
                ui.add_space(12.0);
                self.cu_header(ui, cu, snap, showing);
                ui.add_space(12.0);
                if inspect {
                    self.wg_card(ui, cu, snap);
                    ui.add_space(12.0);
                    self.sg_table_card(ui, cu, snap);
                } else {
                    self.cu_info(ui, cu, snap, showing);
                }
                ui.add_space(12.0);
                self.sched_card(ui, cu, snap, showing);
            });
        }
    }

    /// Title line, state legend with counts and the final / last-live switch.
    fn cores_header(&mut self, ui: &mut egui::Ui, s: &GpuCoresSnapshot, showing: Showing) {
        let mimd = s.exec_model == "mimd";
        let unit = if mimd { "threads" } else { "SGs" };
        ui.label(theme::dim(format!(
            "Kernel {}  ·  {} model  ·  {} CU{}  ·  {} {} per WG  ·  WGs {} of {} dispatched, {} done",
            s.kernel,
            s.exec_model.to_uppercase(),
            s.cus.len(),
            if s.cus.len() == 1 { "" } else { "s" },
            s.sgs_per_wg,
            unit,
            fmt_sep(s.wgs_dispatched as u64),
            fmt_sep(s.wgs_total as u64),
            fmt_sep(s.wgs_done),
        )));
        ui.add_space(4.0);
        // The cycle and the final / last-live switch on one row (the switch
        // at the right), the state legend below, so they never overlap.
        let (label, c) = match showing {
            Showing::Live if self.gpu_running => ("LIVE", theme::SUCCESS),
            Showing::Live => ("PAUSED", theme::WARN),
            Showing::Final => ("FINAL", theme::TEXT_2),
            Showing::LastLive => ("LAST LIVE", theme::ACCENT),
        };
        let last_live = if showing != Showing::Live { self.gpu_cores.last_live_at.clone() } else { None };
        let legend = |ui: &mut egui::Ui| {
            let tot = s.states();
            let items: Vec<(&str, Color32, usize)> =
                SgState::ALL.iter().map(|&st| (state_label(st), state_color(st), tot.of(st) as usize)).collect();
            cw::state_legend(ui, &items);
            let help: Vec<String> =
                SgState::ALL.iter().map(|&st| format!("{}: {}", state_label(st), state_help(st, mimd))).collect();
            widgets::icon(ui, Icon::Info, 14.0, theme::TEXT_3).on_hover_text(help.join("\n"));
        };
        if last_live.is_none() {
            // Live: the legend follows the cycle on the same row.
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                // A fixed-width cycle (as wide as "cycle 8,888,888"), so the legend keeps still.
                let font = egui::FontId::monospace(widgets::PILL_VALUE_FONT);
                let w = widgets::text_width(ui, "cycle 8,888,888", font);
                widgets::stat_pill_slot(ui, label, &format!("cycle {}", fmt_sep(s.cycle)), w, c);
                ui.add_space(10.0);
                legend(ui);
            });
            return;
        }
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            widgets::stat_pill(ui, label, &format!("cycle {}", fmt_sep(s.cycle)), c);
            if let Some((ll, _)) = last_live {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let items = ["Final state", "Last live view"];
                    let sel = if self.gpu_cores.show_final { 0 } else { 1 };
                    if let Some(i) = widgets::segmented(ui, "cores_final", &items, sel, 26.0) {
                        self.gpu_cores.show_final = i == 0;
                    }
                    let hint = format!("last live view at cycle {}", fmt_sep(ll));
                    if ui.available_width() >= cw::text_w(ui.painter(), &hint, &FontId::proportional(11.5)) + 12.0 {
                        ui.label(theme::hint(hint));
                    }
                });
            }
        });
        ui.add_space(2.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            legend(ui);
        });
    }

    // ---------------------------------------------------------- CU grid

    /// `stacked`: the detail follows below, so many CUs take compact cells.
    fn cu_grid_card(&mut self, ui: &mut egui::Ui, s: &GpuCoresSnapshot, showing: Showing, stacked: bool) {
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let mimd = s.exec_model == "mimd";
            let cap = format!(
                "{} {} slots, {} WG slots per CU",
                s.max_sgs_per_cu,
                if mimd { "thread" } else { "SG" },
                s.max_wgs_per_cu
            );
            let mut below = false;
            ui.horizontal(|ui| {
                widgets::section_help(
                    ui,
                    "Compute units",
                    "Each tile is one CU: the bar shows its SG slots by state (the empty part is free), the \
                     meters its busy pipelines. Click a tile, or focus the grid and use the arrow keys, to \
                     inspect a CU.",
                );
                // The capacity on the right when it fits, else on its own line.
                let cw_ = cw::text_w(ui.painter(), &cap, &FontId::proportional(13.5));
                if ui.available_width() >= cw_ + 12.0 {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(theme::hint(&cap));
                    });
                } else {
                    below = true;
                }
            });
            if below {
                ui.label(theme::hint(&cap));
                ui.add_space(4.0);
            }
            let n = s.cus.len();
            let w = ui.available_width();
            // Large tiles for a few CUs, compact cells for many: as large as
            // fits in about 420 points of height, 24 points at least.
            let (min_w, h, size, gap) = match n {
                0..=8 => (165.0, 104.0, 2, 8.0),
                9..=32 if !stacked => (112.0, 80.0, 1, 8.0),
                _ => {
                    let gap = 5.0;
                    let mut side = 48.0f32;
                    while side > 24.0 {
                        let cols = ((w + gap) / (side + gap)).floor().max(1.0);
                        if (n as f32 / cols).ceil() * (side + gap) <= 420.0 {
                            break;
                        }
                        side -= 2.0;
                    }
                    (side, side, 0, gap)
                }
            };
            let fit = (((w + gap) / (min_w + gap)).floor() as usize).clamp(1, n.max(1));
            // Large tiles in balanced rows: four CUs where three fit go two by two.
            let cols = if size == 2 { n.max(1).div_ceil(n.max(1).div_ceil(fit)) } else { fit };
            let tw = (w - gap * (cols as f32 - 1.0)) / cols as f32;
            let rows = n.div_ceil(cols);
            let total = vec2(w, rows as f32 * (h + gap) - gap);
            let (area, resp) = ui.allocate_exact_size(total, Sense::click());
            let grid_id = resp.id;
            let focused = resp.has_focus();
            if focused {
                ui.memory_mut(|m| {
                    m.set_focus_lock_filter(
                        grid_id,
                        egui::EventFilter { horizontal_arrows: true, vertical_arrows: true, ..Default::default() },
                    )
                });
                let sel = self.gpu_cores.selected_cu as i64;
                let (l, r, u, d, home, end) = ui.input_mut(|i| {
                    (
                        i.consume_key(egui::Modifiers::NONE, Key::ArrowLeft),
                        i.consume_key(egui::Modifiers::NONE, Key::ArrowRight),
                        i.consume_key(egui::Modifiers::NONE, Key::ArrowUp),
                        i.consume_key(egui::Modifiers::NONE, Key::ArrowDown),
                        i.consume_key(egui::Modifiers::NONE, Key::Home),
                        i.consume_key(egui::Modifiers::NONE, Key::End),
                    )
                });
                let mut next = sel;
                if l {
                    next -= 1;
                }
                if r {
                    next += 1;
                }
                if u {
                    next -= cols as i64;
                }
                if d {
                    next += cols as i64;
                }
                if home {
                    next = 0;
                }
                if end {
                    next = n as i64 - 1;
                }
                let next = next.clamp(0, n as i64 - 1) as u32;
                if next != self.gpu_cores.selected_cu {
                    self.select_cu(next);
                }
            }
            let p = ui.painter().clone();
            let hover = resp.hover_pos();
            let mut hovered: Option<usize> = None;
            for (i, cu) in s.cus.iter().enumerate() {
                let (cx, cy) = (i % cols, i / cols);
                let r = Rect::from_min_size(
                    pos2(area.left() + cx as f32 * (tw + gap), area.top() + cy as f32 * (h + gap)),
                    vec2(tw, h),
                );
                let hov = hover.is_some_and(|q| r.contains(q));
                if hov {
                    hovered = Some(i);
                }
                let sel = cu.id == self.gpu_cores.selected_cu;
                cu_tile(&p, r, cu, s, size, sel, hov, focused && sel, showing);
            }
            if let (Some(i), true) = (hovered, resp.clicked()) {
                self.select_cu(s.cus[i].id);
                resp.request_focus();
            }
            if let Some(i) = hovered {
                let cu = &s.cus[i];
                let rows = cu_rows(cu, s);
                resp.clone()
                    .on_hover_ui_at_pointer(|ui| card(ui, &format!("CU {}", cu.id), &rows, Some("Click to inspect")));
                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            }
        });
    }

    fn select_cu(&mut self, cu: u32) {
        self.gpu_cores.selected_cu = cu;
        self.gpu_cores.selected_sg = None;
        self.gpu_cores.wg_filter = None;
    }

    // ------------------------------------------------------- CU detail

    /// The selected CU: its resources, L1 and pipelines.
    fn cu_header(&mut self, ui: &mut egui::Ui, cu: &CuSnapshot, s: &GpuCoresSnapshot, showing: Showing) {
        let mimd = s.exec_model == "mimd";
        let fin = showing == Showing::Final;
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(theme::h1(&format!("CU {}", cu.id)));
                ui.add_space(6.0);
                let sub = match showing {
                    Showing::Final => format!("final state  ·  {} WGs completed", fmt_sep(cu.wgs_done)),
                    _ if cu.resident_wgs == 0 => "no resident WGs".to_string(),
                    _ => format!("{} of {} WG slots in use", cu.resident_wgs, s.max_wgs_per_cu),
                };
                ui.label(theme::dim(sub));
            });
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                let unit = if mimd { "THREADS" } else { "SGS" };
                let ipc = cu.insts as f64 / s.cycle.max(1) as f64;
                let avg = cu.sg_cycles as f64 / (cu.active_cycles.max(1) as f64 * s.max_sgs_per_cu.max(1) as f64);
                if fin {
                    widgets::stat_pill(ui, "Avg occupancy", &pct(avg), theme::ACCENT_2)
                        .on_hover_text("Resident SGs over the SG slots, averaged over the cycles the CU had work");
                    widgets::stat_pill(ui, "WGs done", &fmt_sep(cu.wgs_done), theme::TEXT);
                    widgets::stat_pill(ui, "Instructions", &fmt_count(cu.insts), theme::TEXT)
                        .on_hover_text(format!("{} SG instructions", fmt_sep(cu.insts)));
                    widgets::stat_pill(ui, "Active", &format!("{} cyc", fmt_count(cu.active_cycles)), theme::TEXT)
                        .on_hover_text("Cycles with resident SGs");
                } else {
                    widgets::stat_pill(ui, "Occupancy", &pct(cu.occupancy), theme::ACCENT_2)
                        .on_hover_text(format!("Average so far {}", pct(avg)));
                    widgets::stat_pill(ui, unit, &format!("{} / {}", cu.live_sgs, s.max_sgs_per_cu), theme::TEXT);
                    widgets::stat_pill(ui, "WGs", &format!("{} / {}", cu.resident_wgs, s.max_wgs_per_cu), theme::TEXT)
                        .on_hover_text(format!("{} completed", fmt_sep(cu.wgs_done)));
                    widgets::stat_pill(
                        ui,
                        "Local memory",
                        &format!("{} / {}", kib(cu.local_mem_used), kib(s.local_mem_per_cu)),
                        theme::TEXT,
                    )
                    .on_hover_text(format!("{} per WG", kib(s.local_mem_per_wg)));
                    widgets::stat_pill(
                        ui,
                        "Registers",
                        &format!("{} / {}", fmt_count(cu.regs_used as u64), fmt_count(s.regs_per_cu as u64)),
                        theme::TEXT,
                    )
                    .on_hover_text(format!("{} registers per thread, allocated per WG", s.regs_per_thread));
                }
                let l1 = &cu.l1;
                let hit = if l1.accesses > 0 { l1.hits as f64 / l1.accesses as f64 } else { 0.0 };
                widgets::stat_pill(ui, "L1 hits", &pct(hit), theme::SERIES[4]).on_hover_text(format!(
                    "{} accesses, {} misses since the launch started",
                    fmt_sep(l1.accesses),
                    fmt_sep(l1.misses)
                ));
                if !fin {
                    widgets::stat_pill(ui, "MSHRs", &format!("{} / {}", l1.mshrs_busy, l1.mshrs), theme::TEXT)
                        .on_hover_text("L1 misses in flight");
                }
                widgets::stat_pill(ui, "IPC", &format!("{ipc:.2}"), theme::ACCENT_2)
                    .on_hover_text(format!("{} SG instructions since the launch started", fmt_sep(cu.insts)));
            });
            ui.add_space(10.0);
            pipes_row(ui, cu, s, showing);
        });
    }

    /// Why the selected CU shows no WGs.
    fn cu_info(&mut self, ui: &mut egui::Ui, cu: &CuSnapshot, s: &GpuCoresSnapshot, showing: Showing) {
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let msg = match showing {
                Showing::Final => {
                    if self.gpu_cores.last_live_at.is_some() {
                        "The launch ended: every WG completed. Switch to the last live view to inspect the \
                         state just before the end."
                            .to_string()
                    } else {
                        "The launch ended: every WG completed.".to_string()
                    }
                }
                Showing::LastLive if !cu.detailed => {
                    let cus = self.gpu_cores.last_live_at.as_ref().and_then(|l| l.1.clone()).unwrap_or_default();
                    let list: Vec<String> = cus.iter().map(|c| format!("CU {c}")).collect();
                    format!(
                        "The last live view holds the WGs and SGs of {} only (large GPUs send one CU's at a time).",
                        if list.is_empty() { "no CU".to_string() } else { list.join(", ") }
                    )
                }
                _ if !cu.detailed => "Reading this CU's WGs and SGs from the launch.".to_string(),
                _ if s.wgs_dispatched >= s.wgs_total => {
                    "This CU finished its WGs; the others are still running.".to_string()
                }
                _ => "No WGs on this CU yet.".to_string(),
            };
            ui.horizontal_wrapped(|ui| {
                widgets::icon(ui, Icon::Info, 14.0, theme::TEXT_3);
                ui.label(theme::dim(msg));
            });
        });
    }

    fn wg_card(&mut self, ui: &mut egui::Ui, cu: &CuSnapshot, s: &GpuCoresSnapshot) {
        let mimd = s.exec_model == "mimd";
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                widgets::section_help(
                    ui,
                    "Work-groups",
                    "The ring shows the synchronization point the WG is gathering at (a barrier, a WG \
                     collective or the grid barrier): SGs arrived over SGs expected. Without \
                     a barrier it shows the WG's SGs still running. Click a WG to list only its SGs.",
                );
                if self.gpu_cores.wg_filter.is_some() {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if widgets::button_sized(ui, Some(Icon::Close), "Show all WGs", Kind::Ghost, 24.0).clicked() {
                            self.gpu_cores.wg_filter = None;
                        }
                    });
                }
            });
            let w = ui.available_width();
            let gap = 8.0;
            let min_w = 178.0;
            let cols = (((w + gap) / (min_w + gap)).floor() as usize).max(1);
            let tw = (w - gap * (cols as f32 - 1.0)) / cols as f32;
            for row in cu.wgs.chunks(cols) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for wg in row {
                        let sel = self.gpu_cores.wg_filter == Some(wg.slot);
                        let resp = wg_tile(ui, wg, tw, sel, mimd);
                        if resp.clicked() {
                            self.gpu_cores.wg_filter = if sel { None } else { Some(wg.slot) };
                        }
                    }
                });
                ui.add_space(gap - 6.0);
            }
        });
    }

    /// Per-scheduler issue view.
    fn sched_card(&mut self, ui: &mut egui::Ui, cu: &CuSnapshot, s: &GpuCoresSnapshot, showing: Showing) {
        let mimd = s.exec_model == "mimd";
        let unit = if mimd { "Core" } else { "Scheduler" };
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            widgets::section_help(
                ui,
                if mimd { "Cores" } else { "Schedulers" },
                if mimd {
                    "Each scalar core issues one of its thread contexts per cycle. The chips are its threads by \
                     state (outlined: issued last); the bar is what its issue slots did since the launch started."
                } else {
                    "Each scheduler issues from its own SGs. The chips are its SGs by state (outlined: the one \
                     it issued last); the bar is what its issue slots did since the launch started, in the \
                     colours of the issue-slot breakdown."
                },
            );
            let w = ui.available_width();
            // Wide: one row (name, last cycle, chips, slot bar). Narrow: the
            // name and last cycle above, the chips and the slot bar below.
            let wide = w >= 600.0;
            let label_w = 92.0;
            let now_w = 150.0;
            let bar_w = if wide { (w * 0.3).clamp(120.0, 280.0) } else { (w * 0.42).max(90.0) };
            let chips_w = if wide { (w - label_w - now_w - bar_w - 24.0).max(40.0) } else { w - bar_w - 16.0 };
            let cell = 11.0;
            for sc in &cu.schedulers {
                let sgs: Vec<&SgSnapshot> = sc.sgs.iter().collect();
                let per_row = ((chips_w + 3.0) / (cell + 3.0)).floor().max(1.0) as usize;
                let shown = sgs.len().min(per_row * 3);
                let chip_rows = shown.div_ceil(per_row).max(1);
                let chips_h = chip_rows as f32 * (cell + 3.0) - 3.0;
                let top_h = if wide { 0.0 } else { 28.0 };
                let h = top_h + (chips_h + 12.0).max(if wide { 30.0 } else { 24.0 });
                let (r, resp) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
                let p = ui.painter();
                if resp.hovered() {
                    p.rect_filled(r.expand2(vec2(6.0, 1.0)), CornerRadius::same(6), theme::RAISED);
                }
                let line1 = if wide { r.center().y } else { r.top() + 13.0 };
                p.text(
                    pos2(r.left(), line1),
                    Align2::LEFT_CENTER,
                    format!("{unit} {}", sc.index),
                    FontId::new(12.5, theme::semibold()),
                    theme::TEXT,
                );
                // What the slot did in the last cycle.
                let now_r = Rect::from_min_size(pos2(r.left() + label_w, line1 - 11.0), vec2(now_w - 12.0, 22.0));
                let (txt, c) = if showing == Showing::Final {
                    ("finished".to_string(), theme::TEXT_3)
                } else {
                    slot_now(&sc.now, sc.last_issued, mimd)
                };
                badge(p, now_r, &txt, c);
                // SG chips.
                let body = Rect::from_min_max(pos2(r.left(), r.top() + top_h), r.max);
                let x0 = if wide { r.left() + label_w + now_w } else { r.left() };
                let y0 = body.center().y - chips_h / 2.0;
                for (k, g) in sgs.iter().take(shown).enumerate() {
                    let cr = Rect::from_min_size(
                        pos2(x0 + (k % per_row) as f32 * (cell + 3.0), y0 + (k / per_row) as f32 * (cell + 3.0)),
                        vec2(cell, cell),
                    );
                    p.rect_filled(cr, CornerRadius::same(2), state_color(g.state));
                    if sc.last_issued == Some(g.slot) && g.state != SgState::Done {
                        p.rect_stroke(
                            cr.expand(1.5),
                            CornerRadius::same(3),
                            Stroke::new(1.5, theme::TEXT),
                            StrokeKind::Outside,
                        );
                    }
                }
                if sgs.len() > shown {
                    p.text(
                        pos2(x0 + chips_w - 2.0, body.bottom() - 4.0),
                        Align2::RIGHT_BOTTOM,
                        format!("+{}", sgs.len() - shown),
                        FontId::proportional(10.5),
                        theme::TEXT_3,
                    );
                } else if sgs.is_empty() {
                    let none = match (cu.detailed, mimd) {
                        (false, _) => "-",
                        (true, true) => "no resident threads",
                        (true, false) => "no resident SGs",
                    };
                    p.text(
                        pos2(x0, body.center().y),
                        Align2::LEFT_CENTER,
                        none,
                        FontId::proportional(11.5),
                        theme::TEXT_3,
                    );
                }
                // Cumulative slot breakdown, its issued share above it.
                let tot = sc.total.total().max(1);
                let issued = format!("issued {:.0}%", sc.total.issued as f64 * 100.0 / tot as f64);
                let br = Rect::from_min_size(pos2(r.right() - bar_w, body.center().y + 1.0), vec2(bar_w, 9.0));
                slots_bar(p, br, &sc.total);
                p.text(
                    pos2(br.right(), br.top() - 3.0),
                    Align2::RIGHT_BOTTOM,
                    issued,
                    FontId::proportional(10.5),
                    theme::TEXT_3,
                );
                let hov = resp.hover_pos();
                resp.on_hover_ui_at_pointer(|ui| {
                    let mut rows: Vec<(String, String)> = vec![
                        ("Resident".into(), format!("{} {}", sc.resident, if mimd { "threads" } else { "SGs" })),
                        ("Last cycle".into(), slot_now(&sc.now, sc.last_issued, mimd).0),
                    ];
                    for (name, v, _) in slot_parts(&sc.total) {
                        if v > 0 {
                            rows.push((name.replace('_', " "), format!("{:.1}%", v as f64 * 100.0 / tot as f64)));
                        }
                    }
                    let _ = hov;
                    card(ui, &format!("{unit} {}", sc.index), &rows, None);
                });
            }
        });
    }

    fn sg_table_card(&mut self, ui: &mut egui::Ui, cu: &CuSnapshot, s: &GpuCoresSnapshot) {
        let mimd = s.exec_model == "mimd";
        let mut sgs: Vec<&SgSnapshot> = cu.schedulers.iter().flat_map(|sc| sc.sgs.iter()).collect();
        if let Some(f) = self.gpu_cores.wg_filter {
            sgs.retain(|g| g.wg_slot == f);
        }
        match self.gpu_cores.order {
            SgOrder::Wg => sgs.sort_by_key(|g| (g.wg, g.index_in_wg)),
            SgOrder::Scheduler => {}
        }
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                widgets::section_help(
                    ui,
                    if mimd { "Threads" } else { "Sub-groups" },
                    "One row per resident SG: its next instruction, the lanes that execute it, its state and \
                     why it waits, and the PCs it issued last (a jump back is a loop). Click a row for its \
                     divergence and trail; Enter or the code button opens the Kernel listing at its PC.",
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let items = ["By WG", if mimd { "By core" } else { "By scheduler" }];
                    let sel = if self.gpu_cores.order == SgOrder::Wg { 0 } else { 1 };
                    if let Some(i) = widgets::segmented(ui, "cores_order", &items, sel, 26.0) {
                        self.gpu_cores.order = if i == 0 { SgOrder::Wg } else { SgOrder::Scheduler };
                    }
                    ui.label(theme::hint(format!("{} rows", sgs.len())));
                });
            });
            // The rows scroll past 14 of them: their scroll bar takes its
            // width from the rows, and the header lines up with them.
            let bar = if sgs.len() > 14 { ui.spacing().scroll.allocated_width() } else { 0.0 };
            let w = ui.available_width() - bar;
            let cols = Cols::new(w, s.sg_lanes, mimd);
            // Header.
            let (hr, _) = ui.allocate_exact_size(vec2(w, 18.0), Sense::hover());
            let hp = ui.painter();
            let heads = [
                (cols.sg, if mimd { "THREAD" } else { "SG" }),
                (cols.wg, "WG"),
                (cols.state, "STATE"),
                (cols.pc, "PC  INSTRUCTION"),
                (cols.lanes, "ACTIVE LANES"),
                (cols.stall, "WAITING ON"),
                (cols.recent, "RECENT PCS"),
            ];
            let hf = FontId::new(10.0, theme::semibold());
            for (c, t) in heads {
                if c.1 > c.0 {
                    // The last word alone when the caption does not fit.
                    let room = c.1 - c.0;
                    let t = if cw::text_w(hp, t, &hf) <= room { t } else { t.rsplit(' ').next().unwrap_or(t) };
                    hp.text(pos2(hr.left() + c.0, hr.center().y), Align2::LEFT_CENTER, t, hf.clone(), theme::TEXT_3);
                }
            }
            hp.line_segment(
                [pos2(hr.left(), hr.bottom()), pos2(hr.right(), hr.bottom())],
                Stroke::new(1.0, theme::BORDER),
            );
            ui.add_space(2.0);
            let row_h = 26.0;
            // Keyboard: the table is one focusable widget; arrows move the
            // selection, Enter opens the listing, Escape clears.
            let table_id = ui.scope_id().with("cores_sg_table");
            let focused = ui.memory(|m| m.has_focus(table_id));
            let mut sel_idx = self.gpu_cores.selected_sg.and_then(|slot| sgs.iter().position(|g| g.slot == slot));
            let mut jump: Option<u32> = None;
            let mut scroll_to_sel = false;
            if focused {
                ui.memory_mut(|m| {
                    m.set_focus_lock_filter(
                        table_id,
                        egui::EventFilter { vertical_arrows: true, escape: true, ..Default::default() },
                    )
                });
                let (up, down, enter, esc) = ui.input_mut(|i| {
                    (
                        i.consume_key(egui::Modifiers::NONE, Key::ArrowUp),
                        i.consume_key(egui::Modifiers::NONE, Key::ArrowDown),
                        i.consume_key(egui::Modifiers::NONE, Key::Enter),
                        i.consume_key(egui::Modifiers::NONE, Key::Escape),
                    )
                });
                if !sgs.is_empty() && (up || down) {
                    let i = match sel_idx {
                        None => 0,
                        Some(i) if up => i.saturating_sub(1),
                        Some(i) => (i + 1).min(sgs.len() - 1),
                    };
                    sel_idx = Some(i);
                    self.gpu_cores.selected_sg = Some(sgs[i].slot);
                    scroll_to_sel = true;
                }
                if enter {
                    jump = sel_idx.and_then(|i| sgs[i].pc);
                }
                if esc {
                    self.gpu_cores.selected_sg = None;
                    sel_idx = None;
                }
            }
            let visible = sgs.len().clamp(1, 14);
            let max_h = visible as f32 * row_h;
            let mut clicked: Option<u32> = None;
            let mut area =
                egui::ScrollArea::vertical().id_salt("cores_sg_rows").max_height(max_h).auto_shrink([false, true]);
            // Keep a row selected with the keyboard in view (only the
            // visible rows are laid out, so scroll by offset).
            if let (true, Some(i)) = (scroll_to_sel, sel_idx) {
                let (top, bottom) = (i as f32 * row_h, (i + 1) as f32 * row_h);
                let mut off = self.gpu_cores.table_offset;
                if top < off {
                    off = top;
                } else if bottom > off + max_h {
                    off = bottom - max_h;
                }
                area = area.vertical_scroll_offset(off);
            }
            let out = area.show_rows(ui, row_h, sgs.len(), |ui, range| {
                ui.spacing_mut().item_spacing.y = 0.0;
                for i in range {
                    let g = sgs[i];
                    let (r, resp) = ui.allocate_exact_size(vec2(w, row_h), Sense::click());
                    let sel = sel_idx == Some(i);
                    let jr = Rect::from_min_size(pos2(r.left() + cols.jump.0, r.top() + 3.0), vec2(20.0, 20.0));
                    let jresp = ui.interact(jr, ui.scope_id().with(("sg_jump", g.slot)), Sense::click());
                    sg_row(ui.painter(), r, g, s, &cols, sel, resp.hovered(), jresp.hovered());
                    if jresp.clicked() {
                        jump = g.pc;
                    } else if resp.clicked() {
                        clicked = Some(g.slot);
                    }
                    jresp.on_hover_text("Open the Kernel listing at this PC");
                    resp.on_hover_ui_at_pointer(|ui| sg_card(ui, g, s));
                }
            });
            self.gpu_cores.table_offset = out.state.clamped_offset().y;
            let table_rect = out.inner_rect;
            if let Some(slot) = clicked {
                self.gpu_cores.selected_sg = if self.gpu_cores.selected_sg == Some(slot) { None } else { Some(slot) };
                ui.memory_mut(|m| m.request_focus(table_id));
            }
            // The table takes keyboard focus with Tab like any widget.
            let fr = ui.interact(table_rect, table_id, Sense::focusable_noninteractive());
            if fr.has_focus() {
                ui.painter().rect_stroke(
                    table_rect.expand(2.0),
                    CornerRadius::same(6),
                    Stroke::new(2.0, theme::ACCENT),
                    StrokeKind::Outside,
                );
            }
            if sgs.is_empty() {
                ui.add_space(6.0);
                ui.label(theme::hint("No SGs to show."));
            }
            if let Some(g) = self.gpu_cores.selected_sg.and_then(|slot| sgs.iter().find(|g| g.slot == slot)) {
                ui.add_space(10.0);
                if let Some(pc) = sg_detail(ui, g, s) {
                    jump = Some(pc);
                }
            }
            if let Some(pc) = jump {
                self.gpu_cores.listing_pc = Some(pc);
                self.gpu_cores.listing_scroll = true;
                self.tab = Tab::Kernel;
            }
        });
    }
}

/// Column ranges (x from the row's left edge) of the SG table.
struct Cols {
    sg: (f32, f32),
    wg: (f32, f32),
    state: (f32, f32),
    pc: (f32, f32),
    lanes: (f32, f32),
    stall: (f32, f32),
    recent: (f32, f32),
    jump: (f32, f32),
}

impl Cols {
    fn new(w: f32, lanes: u32, mimd: bool) -> Cols {
        let gap = 8.0;
        let sg = 50.0;
        let wg = 60.0;
        let state = 82.0;
        let stall = 116.0;
        let jump = 22.0;
        let mut lanes_w = if mimd { 0.0 } else { (lanes as f32 * 3.5).clamp(56.0, 128.0) };
        let mut recent = 84.0;
        let fixed = |lw: f32, rc: f32| sg + wg + state + stall + jump + lw + rc + gap * 7.0;
        if w - fixed(lanes_w, recent) < 270.0 {
            recent = 0.0;
        }
        if w - fixed(lanes_w, recent) < 200.0 && !mimd {
            lanes_w = (lanes as f32 * 2.5).clamp(56.0, 96.0);
        }
        let pc_w = (w - fixed(lanes_w, recent)).max(120.0);
        let mut x = 6.0;
        let mut take = |len: f32| {
            let r = (x, x + len);
            if len > 0.0 {
                x += len + gap;
            }
            r
        };
        let sg = take(sg - 6.0);
        let wg = take(wg);
        let state = take(state);
        let pc = take(pc_w);
        let lanes = take(lanes_w);
        let stall = take(stall);
        let recent = take(recent);
        let jump = take(jump);
        Cols { sg, wg, state, pc, lanes, stall, recent, jump }
    }
}

fn col(r: Rect, c: (f32, f32)) -> Rect {
    Rect::from_min_max(pos2(r.left() + c.0, r.top()), pos2(r.left() + c.1, r.bottom()))
}

#[allow(clippy::too_many_arguments)]
fn sg_row(
    p: &egui::Painter,
    r: Rect,
    g: &SgSnapshot,
    s: &GpuCoresSnapshot,
    c: &Cols,
    sel: bool,
    hov: bool,
    jhov: bool,
) {
    if sel {
        p.rect_filled(r, CornerRadius::same(5), theme::SELECT);
        p.rect_filled(
            Rect::from_min_size(r.min + vec2(0.0, 4.0), vec2(3.0, r.height() - 8.0)),
            CornerRadius::same(2),
            theme::ACCENT,
        );
    } else if hov {
        p.rect_filled(r, CornerRadius::same(5), theme::RAISED);
    }
    let mono = FontId::monospace(12.0);
    let dim = g.state == SgState::Done;
    let tc = if dim { theme::TEXT_3 } else { theme::TEXT };
    let y = r.center().y;
    p.text(pos2(r.left() + c.sg.0 + 4.0, y), Align2::LEFT_CENTER, format!("{}", g.slot), mono.clone(), tc);
    p.text(
        pos2(r.left() + c.wg.0, y),
        Align2::LEFT_CENTER,
        format!("{}·{}", g.wg, g.index_in_wg),
        mono.clone(),
        if dim { theme::TEXT_3 } else { theme::TEXT_2 },
    );
    let br = Rect::from_min_size(pos2(r.left() + c.state.0, y - 10.0), vec2(c.state.1 - c.state.0, 20.0));
    badge(p, br, state_label(g.state), state_color(g.state));
    let pr = col(r, c.pc);
    match g.pc {
        Some(pc) => instr_text(p, pr, Some(pc), s.instr(pc).unwrap_or(""), 12.0),
        None => {
            p.text(pos2(pr.left(), y), Align2::LEFT_CENTER, "exited", FontId::proportional(12.0), theme::TEXT_3);
        }
    }
    if c.lanes.1 > c.lanes.0 {
        let lr = Rect::from_min_max(pos2(r.left() + c.lanes.0, y - 6.0), pos2(r.left() + c.lanes.1, y + 6.0));
        lane_strip(p, lr, s.sg_lanes, g.active_mask, g.live_mask);
    }
    if let Some(st) = g.stall.filter(|_| g.state != SgState::Done) {
        let sr = col(r, c.stall);
        p.circle_filled(pos2(sr.left() + 4.0, y), 3.5, stall_color(st));
        let mut t = stall_label(st).to_string();
        if let Some(n) = g.ready_in {
            t.push_str(&format!("  {n} cyc"));
        } else if let Some(q) = g.wait {
            match q.id {
                Some(b) => t.push_str(&format!("  bar {b} · {}/{}", q.arrived, q.expected)),
                None => t.push_str(&format!("  {}/{}", q.arrived, q.expected)),
            }
        }
        let clip = p.with_clip_rect(sr.intersect(p.clip_rect()));
        clip.text(pos2(sr.left() + 12.0, y), Align2::LEFT_CENTER, t, FontId::proportional(12.0), theme::TEXT_2);
    }
    if c.recent.1 > c.recent.0 {
        let tr = Rect::from_min_max(pos2(r.left() + c.recent.0, y - 7.0), pos2(r.left() + c.recent.1, y + 7.0));
        trail_plot(p, tr, &g.recent_pcs, g.pc);
    }
    if g.pc.is_some() {
        let jr = Rect::from_min_size(pos2(r.left() + c.jump.0, r.top() + 3.0), vec2(20.0, 20.0));
        if jhov {
            p.rect_filled(jr, CornerRadius::same(5), theme::HOVER);
        }
        widgets::paint_icon(p, jr.shrink(4.0), Icon::Code, if jhov { theme::TEXT } else { theme::TEXT_3 });
    }
}

/// The hover card of an SG row.
fn sg_card(ui: &mut egui::Ui, g: &SgSnapshot, s: &GpuCoresSnapshot) {
    let mimd = s.exec_model == "mimd";
    let mut rows: Vec<(String, String)> = vec![
        ("WG".into(), format!("{} ({} {} in it)", g.wg, if mimd { "thread" } else { "SG" }, g.index_in_wg)),
        (if mimd { "Core" } else { "Scheduler" }.into(), g.scheduler.to_string()),
        ("State".into(), state_label(g.state).to_string()),
    ];
    if let Some(st) = g.stall {
        let mut v = stall_label(st).to_string();
        if let Some(n) = g.ready_in {
            v.push_str(&format!(", clears in {n} cycles"));
        }
        if let Some(q) = g.wait {
            let at = q.id.map(|b| format!(" {b}")).unwrap_or_default();
            let of = if q.kind == SyncKind::Grid { " of its WG" } else { "" };
            v.push_str(&format!("{at}: {} of {} arrived{of}", q.arrived, q.expected));
        }
        rows.push(("Waiting on".into(), v));
    }
    if let Some(pc) = g.pc {
        rows.push(("PC".into(), format!("{pc}  {}", s.instr(pc).unwrap_or(""))));
    }
    if !mimd {
        rows.push((
            "Lanes".into(),
            format!("{} active of {} live ({} lanes)", g.active_lanes, g.live_mask.count_ones(), s.sg_lanes),
        ));
    }
    rows.push(("Issued".into(), fmt_sep(g.issued)));
    if let Some(t) = g.last_issue {
        rows.push(("Last issue".into(), format!("cycle {}", fmt_sep(t))));
    }
    if !g.paths.is_empty() {
        rows.push(("Divergence".into(), format!("{} paths", g.paths.len())));
    }
    let title = format!("{} {}", if mimd { "Thread" } else { "SG" }, g.slot);
    let hint = if g.state == SgState::Done { None } else { Some("Click for details") };
    card(ui, &title, &rows, hint);
    if let Some(st) = g.stall {
        ui.label(theme::hint(stall_help(st)));
    }
}

/// The selected SG: active lanes, divergence and the recent PCs with their
/// instructions. Returns a PC to open in the listing.
fn sg_detail(ui: &mut egui::Ui, g: &SgSnapshot, s: &GpuCoresSnapshot) -> Option<u32> {
    let mimd = s.exec_model == "mimd";
    let mut jump = None;
    egui::Frame::new()
        .fill(theme::mix(theme::CARD, theme::BG, 0.5))
        .stroke(Stroke::new(1.0, theme::BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(egui::Margin::same(12))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(theme::h(&format!("{} {}", if mimd { "Thread" } else { "SG" }, g.slot)));
                ui.label(theme::dim(format!(
                    "WG {}  ·  index {}  ·  {} {}",
                    g.wg,
                    g.index_in_wg,
                    if mimd { "core" } else { "scheduler" },
                    g.scheduler
                )));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some(pc) = g.pc {
                        if widgets::button_sized(ui, Some(Icon::Code), "Show in Kernel", Kind::Secondary, 26.0)
                            .clicked()
                        {
                            jump = Some(pc);
                        }
                    }
                });
            });
            ui.add_space(6.0);
            if !mimd {
                ui.label(theme::caption("Lanes"));
                let lanes = s.sg_lanes as usize;
                let per = if lanes > 32 { 32 } else { lanes };
                let cell = ((ui.available_width() - 40.0) / per as f32 - 3.0).clamp(8.0, 18.0);
                for row in 0..lanes.div_ceil(per) {
                    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), cell + 14.0), Sense::hover());
                    let p = ui.painter();
                    for k in 0..per.min(lanes - row * per) {
                        let l = row * per + k;
                        let cr =
                            Rect::from_min_size(pos2(r.left() + k as f32 * (cell + 3.0), r.top()), vec2(cell, cell));
                        let bit = 1u64 << l;
                        let (fill, txt) = if g.active_mask & bit != 0 {
                            (theme::ACCENT_2, theme::ON_LIGHT)
                        } else if g.live_mask & bit != 0 {
                            (theme::mix(theme::CARD, theme::TEXT_3, 0.45), theme::TEXT)
                        } else {
                            (theme::mix(theme::BG, theme::BORDER, 0.6), theme::TEXT_3)
                        };
                        p.rect_filled(cr, CornerRadius::same(3), fill);
                        if cell >= 14.0 || l % 8 == 0 {
                            p.text(
                                pos2(cr.center().x, cr.bottom() + 1.0),
                                Align2::CENTER_TOP,
                                l.to_string(),
                                FontId::monospace(9.0),
                                theme::TEXT_3,
                            );
                        }
                        let _ = txt;
                    }
                }
                ui.label(theme::hint(format!(
                    "{} of {} lanes active  ·  {} exited",
                    g.active_lanes,
                    g.live_mask.count_ones(),
                    s.sg_lanes - g.live_mask.count_ones().min(s.sg_lanes)
                )));
                ui.add_space(6.0);
            }
            if !g.paths.is_empty() {
                let its = s.exec_model == "its";
                ui.label(theme::caption(if its {
                    "Lane groups (next to issue first)"
                } else {
                    "Reconvergence stack (top runs first)"
                }));
                for (i, path) in g.paths.iter().enumerate() {
                    path_row(ui, path, s, i == 0, its);
                }
                if !g.convergence.is_empty() {
                    ui.add_space(4.0);
                    ui.label(theme::caption("Convergence barriers"));
                    for cb in &g.convergence {
                        let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 22.0), Sense::hover());
                        let p = ui.painter();
                        let lr = Rect::from_min_size(
                            pos2(r.left(), r.center().y - 5.0),
                            vec2((s.sg_lanes as f32 * 4.0).min(160.0), 10.0),
                        );
                        lane_strip(p, lr, s.sg_lanes, cb.arrived, cb.lanes);
                        let tr = Rect::from_min_max(pos2(lr.right() + 12.0, r.top()), r.max);
                        instr_text(p, tr, Some(cb.pc), s.instr(cb.pc).unwrap_or(""), 11.5);
                    }
                    ui.label(theme::hint("Bright lanes have reached the reconvergence point and wait for the others."));
                }
                ui.add_space(6.0);
            }
            if !g.recent_pcs.is_empty() {
                ui.label(theme::caption("Recent instructions (oldest first)"));
                let n = g.recent_pcs.len();
                for (i, &pc) in g.recent_pcs.iter().enumerate() {
                    let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 18.0), Sense::click());
                    let p = ui.painter();
                    if resp.hovered() {
                        p.rect_filled(r, CornerRadius::same(4), theme::RAISED);
                    }
                    let last = i + 1 == n;
                    if last {
                        p.circle_filled(pos2(r.left() + 5.0, r.center().y), 3.0, theme::ACCENT);
                    }
                    let tr = Rect::from_min_max(pos2(r.left() + 14.0, r.top()), r.max);
                    instr_text(p, tr, Some(pc), s.instr(pc).unwrap_or(""), 11.5);
                    if resp.clicked() {
                        jump = Some(pc);
                    }
                    resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                }
                if let Some(pc) = g.pc {
                    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 18.0), Sense::hover());
                    let p = ui.painter();
                    widgets::paint_icon(
                        p,
                        Rect::from_center_size(pos2(r.left() + 5.0, r.center().y), vec2(9.0, 9.0)),
                        Icon::ArrowRight,
                        theme::ACCENT_2,
                    );
                    let tr = Rect::from_min_max(pos2(r.left() + 14.0, r.top()), r.max);
                    instr_text(p, tr, Some(pc), s.instr(pc).unwrap_or(""), 11.5);
                }
            }
        });
    jump
}

fn path_row(ui: &mut egui::Ui, path: &SgPath, s: &GpuCoresSnapshot, top: bool, its: bool) {
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 22.0), Sense::hover());
    let p = ui.painter();
    if top {
        p.rect_filled(r, CornerRadius::same(4), theme::mix(theme::CARD, theme::ACCENT, 0.1));
    }
    let lw = (s.sg_lanes as f32 * 4.0).min(160.0);
    let lr = Rect::from_min_size(pos2(r.left() + 6.0, r.center().y - 5.0), vec2(lw, 10.0));
    lane_strip(p, lr, s.sg_lanes, path.mask, path.mask);
    let right = 150.0;
    let tr = Rect::from_min_max(pos2(lr.right() + 12.0, r.top()), pos2(r.right() - right, r.bottom()));
    instr_text(p, tr, Some(path.pc), s.instr(path.pc).unwrap_or(""), 11.5);
    let note = match (its, path.reconverge_pc) {
        (true, _) => format!("{} lanes", path.mask.count_ones()),
        (false, Some(rpc)) => format!("rejoins at pc {rpc}"),
        (false, None) => "until exit".into(),
    };
    p.text(pos2(r.right() - 4.0, r.center().y), Align2::RIGHT_CENTER, note, FontId::proportional(11.5), theme::TEXT_3);
}

/// What a scheduler's slots did in the last cycle: a short text and colour.
fn slot_now(b: &StallBreakdown, last: Option<u32>, mimd: bool) -> (String, Color32) {
    if b.issued > 0 {
        let who = match last {
            Some(l) => format!("issued {} {l}", if mimd { "thread" } else { "SG" }),
            None => "issued".into(),
        };
        return (who, theme::SERIES[0]);
    }
    let parts = slot_parts(b);
    match parts.iter().skip(1).max_by_key(|p| p.1).filter(|p| p.1 > 0) {
        Some((name, _, c)) => (format!("waiting: {}", name.replace('_', " ")), *c),
        None => ("no slots".into(), theme::TEXT_3),
    }
}

/// A thin stacked bar of issue-slot reasons.
fn slots_bar(p: &egui::Painter, r: Rect, b: &StallBreakdown) {
    let total = b.total();
    p.rect_filled(r, CornerRadius::same(3), theme::BG);
    if total == 0 {
        return;
    }
    let clip = p.with_clip_rect(r.intersect(p.clip_rect()));
    let mut x = r.left();
    let segs: Vec<(f32, Color32)> =
        slot_parts(b).iter().filter(|q| q.1 > 0).map(|q| (q.1 as f32 / total as f32 * r.width(), q.2)).collect();
    for (i, (w, c)) in segs.iter().enumerate() {
        let first = i == 0;
        let last = i + 1 == segs.len();
        let cr = CornerRadius {
            nw: if first { 3 } else { 0 },
            sw: if first { 3 } else { 0 },
            ne: if last { 3 } else { 0 },
            se: if last { 3 } else { 0 },
        };
        clip.rect_filled(Rect::from_min_max(pos2(x, r.top()), pos2(x + w, r.bottom())), cr, *c);
        x += w;
    }
}

/// The pipelines of a CU: units busy now and utilization so far.
fn pipes_row(ui: &mut egui::Ui, cu: &CuSnapshot, s: &GpuCoresSnapshot, showing: Showing) {
    let pipes: Vec<_> = cu.pipes.iter().filter(|p| p.units > 0).collect();
    if pipes.is_empty() {
        return;
    }
    ui.label(theme::caption(if showing == Showing::Final {
        "Pipelines: utilization over the launch"
    } else {
        "Pipelines: units busy in the last cycle, utilization so far"
    }));
    let w = ui.available_width();
    let gap = 14.0;
    let n = pipes.len();
    let cols = if w >= 520.0 { n } else { 2.min(n) };
    let pw = (w - gap * (cols as f32 - 1.0)) / cols as f32;
    for row in pipes.chunks(cols) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for pipe in row {
                let (r, resp) = ui.allocate_exact_size(vec2(pw, 34.0), Sense::hover());
                let p = ui.painter();
                let util = pipe.busy_cycles as f64 / (pipe.units as f64 * s.cycle.max(1) as f64);
                p.text(
                    pos2(r.left(), r.top() + 7.0),
                    Align2::LEFT_CENTER,
                    pipe_label(&pipe.name),
                    FontId::new(12.0, theme::semibold()),
                    theme::TEXT_2,
                );
                let right = if showing == Showing::Final {
                    pct(util)
                } else {
                    format!("{} / {}  ·  {}", pipe.busy_now, pipe.units, pct(util))
                };
                p.text(
                    pos2(r.right(), r.top() + 7.0),
                    Align2::RIGHT_CENTER,
                    right,
                    FontId::monospace(11.5),
                    theme::TEXT,
                );
                let mr = Rect::from_min_max(pos2(r.left(), r.top() + 17.0), pos2(r.right(), r.top() + 25.0));
                let now =
                    if showing == Showing::Final { util as f32 } else { pipe.busy_now as f32 / pipe.units as f32 };
                cw::bar_gauge(p, mr, now);
                // Utilization so far: a tick on the meter.
                if showing != Showing::Final {
                    let x = mr.left() + mr.width() * (util as f32).clamp(0.0, 1.0);
                    p.line_segment(
                        [pos2(x, mr.top() - 2.0), pos2(x, mr.bottom() + 2.0)],
                        Stroke::new(1.5, theme::TEXT),
                    );
                }
                resp.on_hover_text(format!(
                    "{}: {} unit(s); {} busy in the last cycle; {} busy unit-cycles, {} of the time",
                    pipe_label(&pipe.name),
                    pipe.units,
                    pipe.busy_now,
                    fmt_sep(pipe.busy_cycles),
                    pct(util)
                ));
            }
        });
    }
}

/// One CU tile. `size`: 2 large, 1 medium, 0 compact.
#[allow(clippy::too_many_arguments)]
fn cu_tile(
    p: &egui::Painter,
    r: Rect,
    cu: &CuSnapshot,
    s: &GpuCoresSnapshot,
    size: u8,
    sel: bool,
    hov: bool,
    focus: bool,
    showing: Showing,
) {
    let fill = if sel {
        theme::mix(theme::CARD, theme::ACCENT_FILL, 0.18)
    } else if hov {
        theme::HOVER
    } else {
        theme::RAISED
    };
    let stroke = if sel { Stroke::new(1.5, theme::ACCENT) } else { Stroke::new(1.0, theme::BORDER) };
    let cr = CornerRadius::same(if size == 0 { 5 } else { 8 });
    p.rect(r, cr, fill, stroke, StrokeKind::Inside);
    if focus {
        p.rect_stroke(r.expand(2.5), CornerRadius::same(10), Stroke::new(2.0, theme::ACCENT), StrokeKind::Outside);
    }
    let fin = showing == Showing::Final;
    let util = |name: &str| {
        cu.pipes.iter().find(|q| q.name == name).map_or(0.0, |q| {
            if fin {
                q.busy_cycles as f32 / (q.units.max(1) as f32 * s.cycle.max(1) as f32)
            } else {
                q.busy_now as f32 / q.units.max(1) as f32
            }
        })
    };
    let names = ["alu", "sfu", "ldst", "matrix"];
    let has: Vec<&str> =
        names.iter().copied().filter(|n| cu.pipes.iter().any(|q| q.name == *n && q.units > 0)).collect();
    match size {
        0 => {
            let small = r.height() < 34.0;
            p.text(
                r.left_top() + vec2(if small { 3.0 } else { 4.0 }, if small { 2.0 } else { 3.0 }),
                Align2::LEFT_TOP,
                cu.id.to_string(),
                FontId::new(if small { 9.0 } else { 10.0 }, theme::semibold()),
                if sel { theme::TEXT } else { theme::TEXT_2 },
            );
            // Pipeline dots (room permitting).
            let dots = r.right_top() + vec2(-4.0, 6.5);
            for (k, n) in has.iter().rev().enumerate().filter(|_| r.width() >= 40.0) {
                let u = util(n);
                let c = if u > 0.0 { cw::heat(u) } else { theme::mix(theme::RAISED, theme::BORDER_STRONG, 0.9) };
                p.circle_filled(dots - vec2(k as f32 * 5.0, 0.0), 1.8, c);
            }
            let inset = if small { 3.0 } else { 4.0 };
            let br = Rect::from_min_max(
                pos2(r.left() + inset, r.bottom() - inset - 4.0),
                pos2(r.right() - inset, r.bottom() - inset),
            );
            if fin {
                ipc_bar(p, br, cu, s);
            } else {
                state_bar(p, br, &cu.states, s.max_sgs_per_cu);
            }
        }
        _ => {
            let pad = if size == 2 { 12.0 } else { 9.0 };
            let top = r.top() + pad;
            p.text(
                pos2(r.left() + pad, top),
                Align2::LEFT_TOP,
                format!("CU {}", cu.id),
                FontId::new(if size == 2 { 13.0 } else { 12.0 }, theme::semibold()),
                theme::TEXT,
            );
            let right =
                if fin { format!("IPC {:.2}", cu.insts as f64 / s.cycle.max(1) as f64) } else { pct(cu.occupancy) };
            p.text(
                pos2(r.right() - pad, top + 1.0),
                Align2::RIGHT_TOP,
                right,
                FontId::monospace(11.5),
                theme::ACCENT_2,
            );
            let bar_y = top + if size == 2 { 24.0 } else { 20.0 };
            let br = Rect::from_min_max(pos2(r.left() + pad, bar_y), pos2(r.right() - pad, bar_y + 8.0));
            if fin {
                ipc_bar(p, br, cu, s);
            } else {
                state_bar(p, br, &cu.states, s.max_sgs_per_cu);
            }
            // Pipeline meters.
            let my = br.bottom() + if size == 2 { 12.0 } else { 9.0 };
            let n = has.len().max(1) as f32;
            let mg = 6.0;
            let mw = (br.width() - mg * (n - 1.0)) / n;
            for (k, name) in has.iter().enumerate() {
                let x = br.left() + k as f32 * (mw + mg);
                let u = util(name);
                let lf = FontId::new(9.5, theme::semibold());
                let label =
                    if cw::text_w(p, pipe_label(name), &lf) <= mw { pipe_label(name) } else { pipe_short(name) };
                let clip = p.with_clip_rect(Rect::from_min_size(pos2(x, my), vec2(mw, 12.0)).intersect(p.clip_rect()));
                clip.text(pos2(x, my), Align2::LEFT_TOP, label, FontId::new(9.5, theme::semibold()), theme::TEXT_3);
                cw::bar_gauge(p, Rect::from_min_size(pos2(x, my + 13.0), vec2(mw, 4.0)), u);
            }
            if size == 2 {
                let unit = if s.exec_model == "mimd" { "threads" } else { "SGs" };
                let foot = if fin {
                    format!("{} WGs done  ·  {} insts", fmt_sep(cu.wgs_done), fmt_count(cu.insts))
                } else {
                    if cu.resident_wgs == 0 {
                        "idle: no resident WGs".to_string()
                    } else {
                        format!(
                            "{} {unit}  ·  {} WG{}  ·  {} issued",
                            cu.live_sgs,
                            cu.resident_wgs,
                            if cu.resident_wgs == 1 { "" } else { "s" },
                            cu.issued_now
                        )
                    }
                };
                let clip = p.with_clip_rect(r.shrink(2.0).intersect(p.clip_rect()));
                clip.text(
                    pos2(r.left() + pad, r.bottom() - pad + 1.0),
                    Align2::LEFT_BOTTOM,
                    foot,
                    FontId::proportional(11.5),
                    theme::TEXT_3,
                );
            }
        }
    }
}

/// Final state: the CU's share of the busiest CU's instructions.
fn ipc_bar(p: &egui::Painter, r: Rect, cu: &CuSnapshot, s: &GpuCoresSnapshot) {
    let max = s.cus.iter().map(|c| c.insts).max().unwrap_or(0).max(1);
    meter(p, r, cu.insts as f32 / max as f32, theme::mix(theme::CARD, theme::ACCENT_2, 0.85));
}

/// `barrier 3`, `WG collective` or `grid barrier`.
fn sync_name(b: &BarrierSnapshot) -> String {
    match b.kind {
        SyncKind::Barrier => format!("barrier {}", b.id),
        SyncKind::Collective => "WG collective".into(),
        SyncKind::Grid => "grid barrier".into(),
    }
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
}

/// Hover-card rows of a CU tile.
fn cu_rows(cu: &CuSnapshot, s: &GpuCoresSnapshot) -> Vec<(String, String)> {
    let mimd = s.exec_model == "mimd";
    let unit = if mimd { "threads" } else { "SGs" };
    let mut rows = vec![
        ("Occupancy".to_string(), format!("{} / {} {unit} ({})", cu.live_sgs, s.max_sgs_per_cu, pct(cu.occupancy))),
        ("WGs".to_string(), format!("{} / {} resident, {} done", cu.resident_wgs, s.max_wgs_per_cu, cu.wgs_done)),
    ];
    if cu.states.total() > 0 {
        rows.push(("States".into(), states_text(&cu.states)));
        let st = stalls_text(&cu.states);
        if !st.is_empty() {
            rows.push(("Stalled on".into(), st));
        }
        rows.push((
            "Issued".into(),
            format!("{} of {} slots in the last cycle", cu.issued_now, s.schedulers_per_cu * s.issue_width),
        ));
    }
    let busy: Vec<String> = cu
        .pipes
        .iter()
        .filter(|p| p.units > 0)
        .map(|p| format!("{} {}/{}", pipe_label(&p.name), p.busy_now, p.units))
        .collect();
    rows.push(("Pipes busy".into(), busy.join("  ")));
    let l1 = &cu.l1;
    let hit = if l1.accesses > 0 { l1.hits as f64 / l1.accesses as f64 } else { 0.0 };
    rows.push((
        "L1".into(),
        format!("{} accesses, {} hits, {}/{} MSHRs", fmt_count(l1.accesses), pct(hit), l1.mshrs_busy, l1.mshrs),
    ));
    rows.push((
        "Instructions".into(),
        format!("{} (IPC {:.2})", fmt_count(cu.insts), cu.insts as f64 / s.cycle.max(1) as f64),
    ));
    rows
}

/// One WG tile with its barrier (or completion) ring.
fn wg_tile(ui: &mut egui::Ui, wg: &WgSnapshot, w: f32, sel: bool, mimd: bool) -> egui::Response {
    let (r, resp) = ui.allocate_exact_size(vec2(w, 62.0), Sense::click());
    let p = ui.painter();
    let fill = if sel {
        theme::mix(theme::CARD, theme::ACCENT_FILL, 0.18)
    } else if resp.hovered() {
        theme::HOVER
    } else {
        theme::RAISED
    };
    p.rect(
        r,
        CornerRadius::same(8),
        fill,
        Stroke::new(if sel { 1.5 } else { 1.0 }, if sel { theme::ACCENT } else { theme::BORDER }),
        StrokeKind::Inside,
    );
    let c = pos2(r.left() + 31.0, r.center().y);
    let bar = wg.barriers.first();
    let (frac, color, center) = match bar {
        Some(b) => (
            b.arrived as f32 / b.expected.max(1) as f32,
            match b.kind {
                SyncKind::Barrier => stall_color(SgStall::Barrier),
                SyncKind::Collective => stall_color(SgStall::WgCollective),
                SyncKind::Grid => stall_color(SgStall::Grid),
            },
            format!("{}/{}", b.arrived, b.expected),
        ),
        None => (wg.live_sgs as f32 / wg.sgs.max(1) as f32, theme::ACCENT_2, wg.live_sgs.to_string()),
    };
    ring(p, c, 19.0, frac, color);
    p.text(c, Align2::CENTER_CENTER, center, FontId::monospace(10.5), theme::TEXT);
    let x = r.left() + 60.0;
    let clip = p.with_clip_rect(r.shrink(2.0).intersect(p.clip_rect()));
    clip.text(
        pos2(x, r.top() + 10.0),
        Align2::LEFT_TOP,
        format!("WG {}", wg.id),
        FontId::new(12.5, theme::semibold()),
        theme::TEXT,
    );
    clip.text(
        pos2(r.right() - 10.0, r.top() + 11.0),
        Align2::RIGHT_TOP,
        format!("({},{},{})", wg.pos[0], wg.pos[1], wg.pos[2]),
        FontId::monospace(10.5),
        theme::TEXT_3,
    );
    let status = match bar {
        Some(b) => format!("{}: {} waiting", sync_name(b), b.waiting),
        None if wg.live_sgs < wg.sgs => {
            format!("{} of {} {} running", wg.live_sgs, wg.sgs, if mimd { "threads" } else { "SGs" })
        }
        None => format!("{} {} running", wg.sgs, if mimd { "threads" } else { "SGs" }),
    };
    clip.text(
        pos2(x, r.top() + 27.0),
        Align2::LEFT_TOP,
        status,
        FontId::proportional(11.5),
        if bar.is_some() { color } else { theme::TEXT_2 },
    );
    clip.text(
        pos2(x, r.top() + 43.0),
        Align2::LEFT_TOP,
        format!("{} cyc  ·  {} insts", fmt_count(wg.resident_cycles), fmt_count(wg.issued)),
        FontId::proportional(11.0),
        theme::TEXT_3,
    );
    let unit = if mimd { "threads" } else { "SGs" };
    let mut rows = vec![
        ("Position".to_string(), format!("({}, {}, {})", wg.pos[0], wg.pos[1], wg.pos[2])),
        ("Running".to_string(), format!("{} of {} {unit}", wg.live_sgs, wg.sgs)),
        ("Resident".to_string(), format!("{} cycles", fmt_sep(wg.resident_cycles))),
        ("Issued".to_string(), format!("{} instructions", fmt_sep(wg.issued))),
    ];
    for b in &wg.barriers {
        rows.push((
            capitalize(&sync_name(b)),
            format!("{} of {} arrived, {} waiting", b.arrived, b.expected, b.waiting),
        ));
    }
    resp.on_hover_ui_at_pointer(move |ui| {
        card(
            ui,
            &format!("WG {}", wg.id),
            &rows,
            Some(if sel { "Click to show all WGs" } else { "Click to list only its SGs" }),
        )
    })
}

fn empty_state(ui: &mut egui::Ui, busy: bool, plan: bool) {
    ui.add_space(70.0);
    ui.vertical_centered(|ui| {
        widgets::icon(ui, Icon::Gpu, 34.0, theme::TEXT_3);
        if busy {
            ui.label(theme::h1(if plan { "Starting the launch plan" } else { "Starting the launch" }));
            ui.label(theme::dim("The compute units appear with the first snapshot."));
        } else if plan {
            ui.label(theme::h1("No launch yet"));
            ui.label(theme::dim(format!(
                "Run the launch plan ({}), or Step to start it paused, to watch the compute units, \
                 work-groups and sub-groups of each of its launches.",
                crate::session::sc("Enter")
            )));
        } else {
            ui.label(theme::h1("No launch yet"));
            ui.label(theme::dim(format!(
                "Launch a kernel ({}), or Step to start it paused, to watch its compute units, \
                 work-groups and sub-groups.",
                crate::session::sc("Enter")
            )));
        }
    });
}

/// The body of the plan's Cores tab when it has no compute units to show.
fn plan_empty(ui: &mut egui::Ui, title: &str, text: &str) {
    ui.add_space(40.0);
    ui.vertical_centered(|ui| {
        widgets::icon(ui, Icon::Gpu, 30.0, theme::TEXT_3);
        ui.label(theme::h1(title));
        ui.add(egui::Label::new(theme::dim(text)).wrap());
    });
}

// ----------------------------------------------------------- the listing

/// The assembled listing of `k`, one line per row, with the line of
/// `focus` highlighted (scrolled to when `scroll` is set, which is then
/// cleared) and, at the right of each instruction, how many SGs of the
/// selected CU wait there (`at`).
pub(crate) fn kernel_listing(
    ui: &mut egui::Ui,
    k: &Kernel,
    focus: Option<u32>,
    scroll: &mut bool,
    at: &BTreeMap<u32, u32>,
) {
    let text = k.disasm();
    let font = FontId::monospace(13.0);
    ui.spacing_mut().item_spacing.y = 0.0;
    for line in text.split('\n') {
        // Instruction lines start with two spaces and the PC.
        let pc =
            line.strip_prefix("  ").and_then(|l| l.trim_start().split(' ').next()).and_then(|t| t.parse::<u32>().ok());
        let mut job = crate::gpu_view::highlight(line);
        job.wrap.max_width = f32::INFINITY;
        let g = ui.fonts_mut(|f| f.layout_job(job));
        let h = g.size().y.max(font.size + 3.0);
        let (r, _) = ui.allocate_exact_size(vec2(ui.available_width().max(g.size().x), h), Sense::hover());
        let p = ui.painter();
        let is_focus = pc.is_some() && pc == focus;
        if is_focus {
            p.rect_filled(r.expand2(vec2(4.0, 0.0)), CornerRadius::same(4), theme::SELECT);
            p.rect_filled(
                Rect::from_min_size(r.min - vec2(4.0, 0.0), vec2(3.0, r.height())),
                CornerRadius::same(1),
                theme::ACCENT,
            );
            if *scroll {
                ui.scroll_to_rect(r, Some(egui::Align::Center));
                *scroll = false;
            }
        }
        p.galley(pos2(r.left(), r.center().y - g.size().y / 2.0), g, theme::TEXT);
        if let Some(n) = pc.and_then(|pc| at.get(&pc)) {
            let t = format!("{n} SG{}", if *n == 1 { "" } else { "s" });
            let tg = p.layout_no_wrap(t, FontId::new(10.5, theme::semibold()), theme::ON_LIGHT);
            let br = Rect::from_min_size(
                pos2(r.right() - tg.size().x - 16.0, r.center().y - 8.0),
                vec2(tg.size().x + 12.0, 16.0),
            );
            p.rect_filled(br, CornerRadius::same(8), theme::ACCENT_2);
            p.galley(pos2(br.left() + 6.0, br.center().y - tg.size().y / 2.0), tg, theme::ON_LIGHT);
        }
    }
}

impl App {
    /// The live snapshot of the kernel the Kernel tab shows: the launch's,
    /// or of a plan the launch shown if it runs that kernel, else another
    /// launch of it that runs.
    fn listing_snapshot(&self) -> Option<&GpuCoresSnapshot> {
        if !self.gpu_busy {
            return None;
        }
        let r = self.gpu_result.as_ref()?;
        let Some(p) = &r.plan else { return r.cores.as_deref() };
        let name = self.kernel.as_ref().ok()?.name.as_str();
        let focus = p.focus(self.gpu_plan_sel);
        p.live_cores.iter().filter(|c| c.1.kernel == name).min_by_key(|c| Some(c.0) != focus).map(|c| &*c.1)
    }

    /// The live PCs of the selected CU's SGs (for the Kernel listing).
    pub(crate) fn cores_pc_counts(&self) -> BTreeMap<u32, u32> {
        let mut m = BTreeMap::new();
        let Some(s) = self.listing_snapshot() else { return m };
        if let Some(cu) = s.cus.iter().find(|c| c.id == self.gpu_cores.selected_cu) {
            for g in cu.schedulers.iter().flat_map(|sc| &sc.sgs) {
                if let (Some(pc), true) = (g.pc, g.state != SgState::Done) {
                    *m.entry(pc).or_insert(0) += 1;
                }
            }
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_are_distinct_and_readable() {
        let cs: Vec<Color32> = SgState::ALL.iter().map(|&s| state_color(s)).collect();
        for (i, a) in cs.iter().enumerate() {
            for b in &cs[i + 1..] {
                assert_ne!(a, b);
            }
        }
        let rs: Vec<Color32> = SgStall::ALL.iter().map(|&s| stall_color(s)).collect();
        for (i, a) in rs.iter().enumerate() {
            for b in &rs[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    #[test]
    fn table_columns_fit_and_keep_the_instruction_readable() {
        for w in [520.0f32, 700.0, 900.0, 1400.0] {
            for (lanes, mimd) in [(32, false), (64, false), (8, false), (1, true)] {
                let c = Cols::new(w, lanes, mimd);
                let cols = [c.sg, c.wg, c.state, c.pc, c.lanes, c.stall, c.recent, c.jump];
                for pair in cols.windows(2) {
                    assert!(pair[0].1 <= pair[1].0 + 0.01, "{w} {lanes}: {pair:?}");
                }
                assert!(c.pc.1 - c.pc.0 >= 120.0);
                if w >= 700.0 {
                    assert!(c.jump.1 <= w + 0.01, "{w} {lanes} {mimd}: {:?}", c.jump);
                }
                assert_eq!(c.lanes.1 > c.lanes.0, !mimd);
            }
        }
    }

    #[test]
    fn slot_now_names_the_issuer_or_the_main_reason() {
        let b = StallBreakdown { issued: 1, ..Default::default() };
        assert_eq!(slot_now(&b, Some(7), false).0, "issued SG 7");
        let b = StallBreakdown { memory: 1, ..Default::default() };
        assert_eq!(slot_now(&b, None, false).0, "waiting: memory");
        let b = StallBreakdown { mem_throttle: 1, ..Default::default() };
        assert_eq!(slot_now(&b, None, true).0, "waiting: mem throttle");
    }

    #[test]
    fn launch_done_keeps_only_a_live_snapshot_of_that_launch() {
        let mut v = CoresView::default();
        let live =
            GpuCoresSnapshot { cus: vec![CuSnapshot { resident_wgs: 1, ..Default::default() }], ..Default::default() };
        v.launch_done(3, Some(Arc::new(live.clone())));
        assert!(v.last_live.is_some());
        // Shown by default once the launch ended.
        assert!(v.offer(v.last_live.clone().as_deref()));
        v.show_final = true;
        assert!(!v.offer(v.last_live.clone().as_deref()));
        // A new launch drops it, and shows the last live view again.
        v.sync_epoch(4);
        assert!(v.last_live.is_none() && !v.show_final);
        let fin = GpuCoresSnapshot { done: true, ..live };
        v.launch_done(4, Some(Arc::new(fin)));
        assert!(v.last_live.is_none());
    }
}
