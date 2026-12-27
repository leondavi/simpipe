//! The Events tab: the app's and the simulator's messages (runs started
//! and finished, launches, files, configuration, Python mode, warnings and
//! errors), time-stamped with the wall time and the simulated cycle.
//!
//! [`EventLog`] keeps the latest [`MAX_EVENTS`] events with counts per
//! severity and the warnings and errors not seen yet (the tab's badge). The
//! view filters by severity and source, searches, and expands the details
//! of an event (the lines after its first).

use std::collections::{HashSet, VecDeque};
use std::time::Instant;

use eframe::egui::{self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Key, Rect, Sense, Stroke, StrokeKind};
use serde::{Deserialize, Serialize};

use crate::app::{App, Level, Mode};
use crate::console::{divider, search_field};
use crate::theme;
use crate::widgets::{self, fmt_sep, Icon};

/// Events kept (the most recent ones).
pub const MAX_EVENTS: usize = 5000;

/// What an event is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EventSource {
    Cpu,
    Gpu,
    Python,
    Files,
    Config,
}

impl EventSource {
    pub const ALL: [EventSource; 5] =
        [EventSource::Cpu, EventSource::Gpu, EventSource::Python, EventSource::Files, EventSource::Config];

    pub fn label(self) -> &'static str {
        match self {
            EventSource::Cpu => "CPU run",
            EventSource::Gpu => "GPU launch",
            EventSource::Python => "Python mode",
            EventSource::Files => "Files and import",
            EventSource::Config => "Configuration",
        }
    }

    /// The label of the source column.
    pub fn short(self) -> &'static str {
        match self {
            EventSource::Cpu => "CPU",
            EventSource::Gpu => "GPU",
            EventSource::Python => "Python",
            EventSource::Files => "Files",
            EventSource::Config => "Config",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// The source of a message from the file that logged it and its text, in
/// `mode` when nothing else tells.
pub fn classify(file: &str, msg: &str, mode: Mode) -> EventSource {
    let name = file.rsplit(['/', '\\']).next().unwrap_or(file);
    let dir_arch = file.contains("arch/") || file.contains("arch\\");
    let m = msg.to_ascii_lowercase();
    if name == "pymode_ui.rs"
        || name == "delegated.rs"
        || m.starts_with("python")
        || m.contains("python environment")
        || m.contains("python component")
    {
        return EventSource::Python;
    }
    match name {
        "machine_picker.rs" | "session.rs" | "config_editor.rs" => return EventSource::Config,
        "programs.rs" | "export.rs" | "wizard.rs" => return EventSource::Files,
        "gpu_view.rs" | "gpu_cores.rs" => return EventSource::Gpu,
        _ if dir_arch => return EventSource::Files,
        _ => {}
    }
    if m.starts_with("kernel ")
        || m.starts_with("launching grid")
        || m.starts_with("assembl")
        || m.contains("gpu ")
        || m.starts_with("gpu")
    {
        return EventSource::Gpu;
    }
    if m.contains("configuration") || m.contains("architecture") {
        return EventSource::Config;
    }
    if m.contains("saved to")
        || m.contains("not saved")
        || m.contains("written to")
        || m.contains("no such file")
        || m.contains("examples available")
        || m.starts_with("loaded ")
        || m.starts_with("demo:")
    {
        return EventSource::Files;
    }
    match mode {
        Mode::Gpu => EventSource::Gpu,
        Mode::Cpu => EventSource::Cpu,
    }
}

/// One event.
#[derive(Clone, Debug)]
pub struct LogEvent {
    pub id: u64,
    /// Wall time since the app started, in seconds.
    pub secs: f64,
    /// The simulated cycle of the run or launch it is about, when there is one.
    pub cycle: Option<u64>,
    pub level: Level,
    pub source: EventSource,
    pub text: String,
}

impl LogEvent {
    /// The first line.
    pub fn summary(&self) -> &str {
        self.text.lines().next().unwrap_or("")
    }

    /// The lines after the first, if any.
    pub fn details(&self) -> Option<&str> {
        self.text.split_once('\n').map(|(_, d)| d).filter(|d| !d.trim().is_empty())
    }

    /// One line (and its details, indented) of a saved or copied log.
    pub fn to_text(&self) -> String {
        let cycle = self.cycle.map(|c| format!("cycle {}", fmt_sep(c))).unwrap_or_default();
        let mut s = format!(
            "{}  {:<5}  {:<6}  {:>18}  {}",
            clock(self.secs),
            level_tag(self.level),
            self.source.short(),
            cycle,
            self.summary()
        );
        if let Some(d) = self.details() {
            for l in d.lines() {
                s.push_str("\n    ");
                s.push_str(l);
            }
        }
        s
    }
}

/// `mm:ss.cc` (or `h:mm:ss.c` past an hour) of `secs`.
pub fn clock(secs: f64) -> String {
    let secs = secs.max(0.0);
    let h = (secs / 3600.0) as u64;
    let m = ((secs % 3600.0) / 60.0) as u64;
    let s = secs % 60.0;
    if h > 0 {
        format!("{h}:{m:02}:{s:04.1}")
    } else {
        format!("{m:02}:{s:05.2}")
    }
}

fn level_tag(l: Level) -> &'static str {
    match l {
        Level::Info => "INFO",
        Level::Warn => "WARN",
        Level::Error => "ERROR",
    }
}

fn level_color(l: Level) -> Color32 {
    match l {
        Level::Info => theme::ACCENT,
        Level::Warn => theme::WARN,
        Level::Error => theme::ERROR,
    }
}

fn level_index(l: Level) -> usize {
    match l {
        Level::Info => 0,
        Level::Warn => 1,
        Level::Error => 2,
    }
}

/// The Events tab's filters, kept in the saved session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct EventPrefs {
    /// Info, warnings, errors.
    pub levels: [bool; 3],
    /// Shown sources, in the order of [`EventSource::ALL`].
    pub sources: [bool; 5],
}

impl Default for EventPrefs {
    fn default() -> Self {
        EventPrefs { levels: [true; 3], sources: [true; 5] }
    }
}

/// The event log and the Events tab's state.
pub struct EventLog {
    items: VecDeque<LogEvent>,
    next_id: u64,
    /// Events kept per severity (info, warnings, errors).
    counts: [usize; 3],
    /// Warnings and errors logged since the tab was last shown.
    unread: [u32; 2],
    dropped: u64,
    pub prefs: EventPrefs,
    pub query: String,
    expanded: HashSet<u64>,
    /// The event revealed last (highlighted for a moment).
    focus: Option<(u64, Instant)>,
    scroll_to: Option<u64>,
    focus_search: bool,
    max: usize,
    /// Events of the CPU run waiting for the cycle of the next snapshot
    /// (the worker reports an event before the snapshot that shows it).
    pending: Vec<u64>,
}

impl Default for EventLog {
    fn default() -> Self {
        Self::with_capacity(MAX_EVENTS)
    }
}

impl EventLog {
    pub fn with_capacity(max: usize) -> Self {
        EventLog {
            items: VecDeque::new(),
            next_id: 1,
            counts: [0; 3],
            unread: [0; 2],
            dropped: 0,
            prefs: EventPrefs::default(),
            query: String::new(),
            expanded: HashSet::new(),
            focus: None,
            scroll_to: None,
            focus_search: false,
            max: max.max(1),
            pending: Vec::new(),
        }
    }

    /// Keep at most `max` events from now on; older ones go at once.
    pub fn set_capacity(&mut self, max: usize) {
        self.max = max.max(1);
        while self.items.len() > self.max {
            if let Some(e) = self.items.pop_front() {
                self.counts[level_index(e.level)] -= 1;
                self.expanded.remove(&e.id);
            }
            self.dropped += 1;
        }
    }

    /// Events kept at most.
    pub fn capacity(&self) -> usize {
        self.max
    }

    /// Add an event; returns its id.
    pub fn push(&mut self, level: Level, source: EventSource, text: String, secs: f64, cycle: Option<u64>) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.counts[level_index(level)] += 1;
        match level {
            Level::Warn => self.unread[0] += 1,
            Level::Error => self.unread[1] += 1,
            Level::Info => {}
        }
        self.items.push_back(LogEvent { id, secs, cycle, level, source, text });
        while self.items.len() > self.max {
            if let Some(e) = self.items.pop_front() {
                self.counts[level_index(e.level)] -= 1;
                self.expanded.remove(&e.id);
            }
            self.dropped += 1;
        }
        id
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Stamp event `id` with the cycle of the next CPU snapshot.
    pub fn stamp_later(&mut self, id: u64) {
        if self.pending.len() < 256 {
            self.pending.push(id);
        }
    }

    /// A CPU snapshot at `cycle` arrived: the events waiting for it take its cycle.
    pub fn stamp_pending(&mut self, cycle: u64) {
        for id in std::mem::take(&mut self.pending) {
            let i = self.items.partition_point(|e| e.id < id);
            if let Some(e) = self.items.get_mut(i).filter(|e| e.id == id) {
                e.cycle = Some(cycle);
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &LogEvent> {
        self.items.iter()
    }

    pub fn get(&self, id: u64) -> Option<&LogEvent> {
        let i = self.items.partition_point(|e| e.id < id);
        self.items.get(i).filter(|e| e.id == id)
    }

    /// Events kept per severity: info, warnings, errors.
    pub fn counts(&self) -> [usize; 3] {
        self.counts
    }

    /// Warnings and errors not seen yet.
    #[cfg(test)]
    pub fn unread(&self) -> [u32; 2] {
        self.unread
    }

    pub fn mark_read(&mut self) {
        self.unread = [0; 2];
    }

    #[cfg(test)]
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// The newest error, if one is kept.
    pub fn last_error(&self) -> Option<u64> {
        self.items.iter().rev().find(|e| e.level == Level::Error).map(|e| e.id)
    }

    /// The badge of the tab: the unread errors (or else warnings) and their colour.
    pub fn badge(&self) -> Option<(String, Color32)> {
        let [w, e] = self.unread;
        let n = |v: u32| if v > 99 { "99+".to_string() } else { v.to_string() };
        if e > 0 {
            Some((n(e), theme::ERROR))
        } else if w > 0 {
            Some((n(w), theme::WARN))
        } else {
            None
        }
    }

    pub fn clear(&mut self) {
        let prefs = self.prefs;
        let next = self.next_id;
        *self = Self::with_capacity(self.max);
        self.prefs = prefs;
        self.next_id = next;
    }

    fn shown(&self, e: &LogEvent, q: &str) -> bool {
        self.prefs.levels[level_index(e.level)]
            && self.prefs.sources[e.source.index()]
            && (q.is_empty() || e.text.to_lowercase().contains(q))
    }

    /// Indices of the events the filters and the search let through.
    pub fn visible(&self) -> Vec<usize> {
        let q = self.query.trim().to_lowercase();
        self.items.iter().enumerate().filter(|(_, e)| self.shown(e, &q)).map(|(i, _)| i).collect()
    }

    /// The events shown, as text.
    pub fn visible_text(&self) -> String {
        let mut s = String::new();
        for i in self.visible() {
            s.push_str(&self.items[i].to_text());
            s.push('\n');
        }
        s
    }

    /// Show event `id`: filters that hide it are turned on, it scrolls
    /// into view, highlighted, with its details open.
    pub fn reveal(&mut self, id: u64) {
        let Some(e) = self.get(id) else { return };
        let (lvl, src, has_details) = (level_index(e.level), e.source.index(), e.details().is_some());
        let q = self.query.trim().to_lowercase();
        if !q.is_empty() && !e.text.to_lowercase().contains(&q) {
            self.query.clear();
        }
        self.prefs.levels[lvl] = true;
        self.prefs.sources[src] = true;
        if has_details {
            self.expanded.insert(id);
        }
        self.scroll_to = Some(id);
        self.focus = Some((id, Instant::now()));
    }

    pub fn is_expanded(&self, id: u64) -> bool {
        self.expanded.contains(&id)
    }

    pub fn toggle(&mut self, id: u64) {
        if !self.expanded.remove(&id) {
            self.expanded.insert(id);
        }
    }

    /// A click on severity filter `i` (info, warnings, errors): with every
    /// severity shown, show only this one; else show or hide it (hiding the
    /// last one shows them all again).
    pub fn click_level(&mut self, i: usize) {
        let lv = &mut self.prefs.levels;
        if lv.iter().all(|b| *b) {
            *lv = std::array::from_fn(|k| k == i);
        } else {
            lv[i] = !lv[i];
            if !lv.iter().any(|b| *b) {
                *lv = [true; 3];
            }
        }
    }
}

/// Height of an event row.
const ROW_H: f32 = 30.0;

impl App {
    /// Show event `id` in the Events tab.
    pub(crate) fn open_event(&mut self, id: u64) {
        self.tab = crate::app::Tab::Events;
        self.events.reveal(id);
    }

    pub(crate) fn events_tab(&mut self, ui: &mut egui::Ui) {
        self.events.mark_read();
        if ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, Key::F)) {
            self.events.focus_search = true;
        }
        self.events_toolbar(ui);
        ui.add_space(8.0);
        let h = (ui.available_height() - 4.0).max(80.0);
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::hover());
        ui.painter().rect(rect, CornerRadius::same(10), theme::BG, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
        let inner = rect.shrink(1.0);
        let vis = self.events.visible();
        if vis.is_empty() {
            let p = ui.painter_at(inner);
            let c = inner.center() - vec2(0.0, 18.0);
            widgets::paint_icon(&p, Rect::from_center_size(c, vec2(24.0, 24.0)), Icon::Info, theme::TEXT_3);
            let (t, b) = if self.events.is_empty() {
                ("No events yet", "Runs, launches, files, configuration changes, warnings and errors are listed here.")
            } else {
                ("No events match", "Change the severity or source filters, or the search.")
            };
            p.text(c + vec2(0.0, 28.0), Align2::CENTER_CENTER, t, FontId::new(14.0, theme::semibold()), theme::TEXT_2);
            p.text(c + vec2(0.0, 50.0), Align2::CENTER_CENTER, b, FontId::proportional(13.0), theme::TEXT_3);
            return;
        }
        let mut child =
            ui.new_child(egui::UiBuilder::new().max_rect(inner).layout(egui::Layout::top_down(egui::Align::Min)));
        child.set_clip_rect(inner);
        self.events_list(&mut child, &vis);
    }

    fn events_toolbar(&mut self, ui: &mut egui::Ui) {
        let w = ui.available_width();
        let show_title = w >= 900.0;
        let search_w = if w >= 900.0 {
            200.0
        } else if w >= 720.0 {
            150.0
        } else {
            116.0
        };
        let compact = w < 680.0;
        let mut action = None;
        ui.horizontal(|ui| {
            ui.set_min_height(30.0);
            ui.spacing_mut().item_spacing.x = 6.0;
            if show_title {
                ui.label(theme::h("Events"));
                ui.add_space(6.0);
            }
            let counts = self.events.counts();
            let lv = self.events.prefs.levels;
            let all_on = lv.iter().all(|b| *b);
            if !compact && filter_chip(ui, "All", counts.iter().sum(), all_on, None, "Show every severity").clicked() {
                self.events.prefs.levels = [true; 3];
            }
            for (i, (name, c)) in
                [("Info", theme::ACCENT), ("Warnings", theme::WARN), ("Errors", theme::ERROR)].into_iter().enumerate()
            {
                let tip = if all_on { "Show only this severity" } else { "Show or hide this severity" };
                if filter_chip(ui, name, counts[i], lv[i] && !all_on, Some(c), tip).clicked() {
                    self.events.click_level(i);
                }
            }
            self.source_menu(ui);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let has = !self.events.is_empty();
                ui.add_enabled_ui(has, |ui| {
                    if widgets::icon_button(ui, Icon::Close, "Clear the event log").clicked() {
                        action = Some("clear");
                    }
                    if widgets::icon_button(ui, Icon::Save, "Save the events shown to a text file").clicked() {
                        action = Some("save");
                    }
                    if widgets::icon_button(ui, Icon::Copy, "Copy the events shown").clicked() {
                        action = Some("copy");
                    }
                });
                divider(ui);
                let id = egui::Id::unique("events_search");
                let r = search_field(ui, id, &mut self.events.query, "Search events", search_w);
                if self.events.focus_search {
                    r.request_focus();
                    self.events.focus_search = false;
                }
            });
        });
        match action {
            Some("clear") => self.events.clear(),
            Some("copy") => {
                ui.ctx().copy_text(self.events.visible_text());
                self.toast(Level::Info, "Events copied");
            }
            Some("save") => self.save_events(),
            _ => {}
        }
    }

    /// The source filter: a menu of check rows.
    fn source_menu(&mut self, ui: &mut egui::Ui) {
        let on = self.events.prefs.sources;
        let n = on.iter().filter(|b| **b).count();
        let label = match n {
            5 => "All sources".to_string(),
            1 => EventSource::ALL[on.iter().position(|b| *b).unwrap_or(0)].label().to_string(),
            k => format!("{k} sources"),
        };
        let font = FontId::new(12.0, theme::semibold());
        let tw = widgets::text_width(ui, &label, font.clone());
        let (r, resp) = ui.allocate_exact_size(vec2(tw + 34.0, 24.0), Sense::click());
        let p = ui.painter();
        let filtered = n < 5;
        let (fill, stroke) = if filtered {
            (theme::mix(theme::BG, theme::ACCENT_FILL, 0.32), theme::mix(theme::BG, theme::ACCENT, 0.55))
        } else if resp.hovered() {
            (theme::HOVER, theme::BORDER_STRONG)
        } else {
            (Color32::TRANSPARENT, theme::BORDER)
        };
        p.rect(r, CornerRadius::same(6), fill, Stroke::new(1.0, stroke), StrokeKind::Inside);
        p.text(pos2(r.left() + 10.0, r.center().y), Align2::LEFT_CENTER, &label, font, theme::TEXT_2);
        widgets::paint_icon(
            p,
            Rect::from_center_size(pos2(r.right() - 12.0, r.center().y), vec2(9.0, 9.0)),
            Icon::Chevron,
            theme::TEXT_3,
        );
        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Show events by source");
        egui::Popup::menu(&resp).width(200.0).show(|ui| {
            for (i, s) in EventSource::ALL.iter().enumerate() {
                let n = self.events.iter().filter(|e| e.source == *s).count();
                let shortcut = if n > 0 { fmt_sep(n as u64) } else { String::new() };
                if widgets::check_row(ui, s.label(), self.events.prefs.sources[i], &shortcut).clicked() {
                    self.events.prefs.sources[i] = !self.events.prefs.sources[i];
                    if !self.events.prefs.sources.iter().any(|b| *b) {
                        self.events.prefs.sources = [true; 5];
                    }
                }
            }
            ui.separator();
            if widgets::check_row(ui, "All sources", self.events.prefs.sources == [true; 5], "").clicked() {
                self.events.prefs.sources = [true; 5];
            }
        });
    }

    pub(crate) fn save_events(&mut self) {
        let Some(p) = crate::dialogs::FileDialog::new()
            .set_title("Save the event log")
            .add_filter("Text", &["txt", "log"])
            .set_file_name("simpipe-events.log")
            .save_file()
        else {
            return;
        };
        match std::fs::write(&p, self.events.visible_text()) {
            Ok(()) => self.toast(Level::Info, format!("Events saved: {}", crate::session::file_label(&p))),
            Err(e) => self.log(Level::Error, format!("event log not saved: {}: {e}", p.display())),
        }
    }

    fn events_list(&mut self, ui: &mut egui::Ui, vis: &[usize]) {
        let ev = &self.events;
        let w = ui.available_width();
        let view_h = ui.available_height();
        // Columns: severity, time, cycle, source, message.
        let narrow = w < 640.0;
        // The time and cycle columns widen with a larger text size.
        let k = ((self.console.font - 1.0) / 11.5).max(1.0);
        let sev_w = 74.0;
        let time_w = 70.0 * k;
        let cycle_w = if narrow { 0.0 } else { 116.0 * k };
        let src_w = 78.0;
        let msg_x = 14.0 + sev_w + time_w + cycle_w + src_w + 8.0;
        let msg_w = (w - msg_x - 44.0).max(60.0);
        let detail_w = (w - msg_x - 30.0).max(120.0);
        // One point under the Console text (Settings > Appearance).
        let mono = FontId::monospace(self.console.font - 1.0);
        // Heights: a row, and the details of an expanded event below it.
        let mut tops = Vec::with_capacity(vis.len() + 1);
        let mut y = 4.0;
        let mut galleys: Vec<Option<std::sync::Arc<egui::Galley>>> = Vec::with_capacity(vis.len());
        for &i in vis {
            tops.push(y);
            let e = &ev.items[i];
            y += ROW_H;
            let g = if ev.is_expanded(e.id) {
                let full = e.details().map(str::to_string).unwrap_or_else(|| e.text.clone());
                let g = ui.painter().layout(full, mono.clone(), theme::TEXT_2, detail_w - 24.0);
                y += g.size().y + 22.0;
                Some(g)
            } else {
                None
            };
            galleys.push(g);
        }
        tops.push(y);
        let content_h = y + 4.0;
        let mut area =
            egui::ScrollArea::vertical().id_salt("events_list").auto_shrink([false, false]).stick_to_bottom(true);
        if let Some(id) = ev.scroll_to {
            if let Some(k) = vis.iter().position(|&i| ev.items[i].id == id) {
                let off = (tops[k] - view_h / 3.0).clamp(0.0, (content_h - view_h).max(0.0));
                area = area.vertical_scroll_offset(off);
            }
        }
        let flash = ev.focus.and_then(|(id, t)| {
            let a = 1.0 - t.elapsed().as_secs_f32() / 2.4;
            // Reduced motion: a steady highlight instead of a fade.
            (a > 0.0).then_some((id, if theme::reduced_motion() { 0.6 } else { a }))
        });
        if flash.is_some() {
            ui.ctx().request_repaint();
        }
        let mut toggle = None;
        let mut copy = None;
        area.show_viewport(ui, |ui, vp| {
            let (rect, _) = ui.allocate_exact_size(vec2(w, content_h), Sense::hover());
            let visr = Rect::from_min_size(rect.min + vp.min.to_vec2(), vp.size());
            let p = ui.painter_at(visr);
            let k0 = tops.partition_point(|t| *t + ROW_H < vp.min.y).saturating_sub(1).min(vis.len());
            for k in k0..vis.len() {
                let top = tops[k];
                if top > vp.max.y {
                    break;
                }
                let e = &ev.items[vis[k]];
                let row = Rect::from_min_size(pos2(rect.left(), rect.top() + top), vec2(w, ROW_H));
                let full = Rect::from_min_max(row.min, pos2(row.right(), rect.top() + tops[k + 1]));
                let expandable = e.details().is_some() || text_width_of(ui, e.summary()) > msg_w;
                let resp = ui.interact(row, ui.scope_id().with(("ev", e.id)), Sense::click());
                let c = level_color(e.level);
                // Background: errors tinted, the revealed event flashing, hover.
                let mut fill = match e.level {
                    Level::Error => theme::mix(theme::BG, theme::ERROR, 0.07),
                    Level::Warn => theme::mix(theme::BG, theme::WARN, 0.035),
                    Level::Info => Color32::TRANSPARENT,
                };
                if resp.hovered() {
                    fill = theme::mix(theme::BG, theme::HOVER, 0.7);
                }
                if let Some((_, a)) = flash.filter(|(id, _)| *id == e.id) {
                    fill = theme::mix(fill, theme::SELECT, a.clamp(0.0, 1.0));
                }
                if fill != Color32::TRANSPARENT {
                    p.rect_filled(full.shrink2(vec2(4.0, 1.0)), CornerRadius::same(6), fill);
                }
                let cy = row.center().y;
                let mut x = row.left() + 14.0;
                // Severity: a dot and a tag.
                p.circle_filled(pos2(x + 3.5, cy), 3.5, c);
                p.text(
                    pos2(x + 13.0, cy),
                    Align2::LEFT_CENTER,
                    level_tag(e.level),
                    FontId::new(10.5, theme::semibold()),
                    c,
                );
                x += sev_w;
                p.text(pos2(x, cy), Align2::LEFT_CENTER, clock(e.secs), mono.clone(), theme::TEXT_3);
                x += time_w;
                if cycle_w > 0.0 {
                    let t = e.cycle.map(fmt_sep).unwrap_or_else(|| "–".into());
                    p.text(pos2(x + cycle_w - 18.0, cy), Align2::RIGHT_CENTER, t, mono.clone(), theme::TEXT_3);
                    x += cycle_w;
                }
                // Source chip.
                let sf = FontId::new(11.0, theme::semibold());
                let sw = widgets::text_width(ui, e.source.short(), sf.clone()) + 14.0;
                let sr = Rect::from_min_size(pos2(x, cy - 9.0), vec2(sw, 18.0));
                p.rect(sr, CornerRadius::same(9), theme::SURFACE, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
                p.text(sr.center(), Align2::CENTER_CENTER, e.source.short(), sf, theme::TEXT_2);
                x = row.left() + msg_x;
                // The message, cut to its column.
                let mut job = egui::text::LayoutJob::single_section(
                    e.summary().to_string(),
                    egui::TextFormat::simple(
                        FontId::proportional(13.0),
                        if e.level == Level::Info { theme::TEXT } else { theme::mix(theme::TEXT, c, 0.25) },
                    ),
                );
                job.wrap = egui::text::TextWrapping {
                    max_width: msg_w,
                    max_rows: 1,
                    break_anywhere: true,
                    overflow_character: Some('…'),
                };
                let g = ui.fonts_mut(|f| f.layout_job(job));
                p.galley(pos2(x, cy - g.size().y / 2.0), g, theme::TEXT);
                if expandable {
                    let open = ev.is_expanded(e.id);
                    let ir = Rect::from_center_size(pos2(row.right() - 22.0, cy), vec2(10.0, 10.0));
                    let m = ir.center();
                    let s = 3.5;
                    let pts = if open {
                        vec![m + vec2(-s, -s * 0.5), m + vec2(0.0, s * 0.5), m + vec2(s, -s * 0.5)]
                    } else {
                        vec![m + vec2(-s * 0.5, -s), m + vec2(s * 0.5, 0.0), m + vec2(-s * 0.5, s)]
                    };
                    p.line(pts, Stroke::new(1.6, if resp.hovered() { theme::TEXT } else { theme::TEXT_3 }));
                    if resp.clicked() {
                        toggle = Some(e.id);
                    }
                    resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                } else {
                    resp.on_hover_text(e.summary());
                }
                if let Some(g) = &galleys[k] {
                    let dr = Rect::from_min_size(
                        pos2(row.left() + msg_x - 4.0, row.bottom()),
                        vec2(detail_w, g.size().y + 14.0),
                    );
                    p.rect(
                        dr,
                        CornerRadius::same(6),
                        theme::mix(theme::BG, theme::SURFACE, 0.8),
                        Stroke::new(1.0, theme::BORDER),
                        StrokeKind::Inside,
                    );
                    p.rect_filled(
                        Rect::from_min_size(dr.min + vec2(0.0, 6.0), vec2(2.0, dr.height() - 12.0)),
                        CornerRadius::same(1),
                        theme::mix(theme::BG, c, 0.7),
                    );
                    p.galley(dr.min + vec2(12.0, 7.0), g.clone(), theme::TEXT_2);
                    let cr = Rect::from_min_size(pos2(dr.right() - 30.0, dr.top() + 4.0), vec2(26.0, 26.0));
                    let mut cu = ui.new_child(egui::UiBuilder::new().max_rect(cr));
                    if widgets::icon_button(&mut cu, Icon::Copy, "Copy this event").clicked() {
                        copy = Some(e.to_text());
                    }
                }
            }
        });
        if let Some(id) = toggle {
            self.events.toggle(id);
        }
        if let Some(t) = copy {
            ui.ctx().copy_text(t);
        }
        self.events.scroll_to = None;
    }
}

fn text_width_of(ui: &egui::Ui, s: &str) -> f32 {
    widgets::text_width(ui, s, FontId::proportional(13.0))
}

/// A severity filter: a pill with a colour dot, a label and a count.
fn filter_chip(
    ui: &mut egui::Ui,
    label: &str,
    count: usize,
    on: bool,
    dot: Option<Color32>,
    tip: &str,
) -> egui::Response {
    let font = FontId::new(12.0, theme::semibold());
    let cf = FontId::monospace(11.0);
    let n = fmt_sep(count as u64);
    let tw = widgets::text_width(ui, label, font.clone());
    let cw = widgets::text_width(ui, &n, cf.clone());
    let dw = if dot.is_some() { 12.0 } else { 0.0 };
    let (r, resp) = ui.allocate_exact_size(vec2(dw + tw + cw + 26.0, 24.0), Sense::click());
    let hovered = resp.hovered();
    let (fill, stroke, fg) = if on {
        (theme::mix(theme::BG, theme::ACCENT_FILL, 0.32), theme::mix(theme::BG, theme::ACCENT, 0.55), theme::TEXT)
    } else if hovered {
        (theme::HOVER, theme::BORDER_STRONG, theme::TEXT)
    } else {
        (Color32::TRANSPARENT, theme::BORDER, theme::TEXT_2)
    };
    let p = ui.painter();
    p.rect(r, CornerRadius::same(12), fill, Stroke::new(1.0, stroke), StrokeKind::Inside);
    let mut x = r.left() + 10.0;
    if let Some(c) = dot {
        p.circle_filled(pos2(x + 3.0, r.center().y), 3.0, if count > 0 { c } else { theme::mix(theme::BG, c, 0.45) });
        x += dw;
    }
    p.text(pos2(x, r.center().y), Align2::LEFT_CENTER, label, font, fg);
    p.text(pos2(r.right() - 9.0, r.center().y), Align2::RIGHT_CENTER, n, cf, theme::TEXT_3);
    if resp.has_focus() {
        p.rect_stroke(r.expand(2.0), CornerRadius::same(14), Stroke::new(2.0, theme::ACCENT), StrokeKind::Outside);
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(tip)
}

/// The unread badge drawn after the Events tab's label.
pub fn paint_badge(p: &egui::Painter, left_center: egui::Pos2, text: &str, c: Color32) -> f32 {
    let font = FontId::new(10.5, theme::semibold());
    let g = p.layout_no_wrap(text.to_string(), font, c);
    let w = (g.size().x + 10.0).max(17.0);
    let r = Rect::from_min_size(pos2(left_center.x, left_center.y - 8.0), vec2(w, 16.0));
    p.rect(
        r,
        CornerRadius::same(8),
        theme::mix(theme::BG, c, 0.16),
        Stroke::new(1.0, theme::mix(theme::BG, c, 0.42)),
        StrokeKind::Inside,
    );
    p.galley(pos2(r.center().x - g.size().x / 2.0, r.center().y - g.size().y / 2.0), g, c);
    w
}

/// The width [`paint_badge`] takes for `text`.
pub fn badge_width(ui: &egui::Ui, text: &str) -> f32 {
    (widgets::text_width(ui, text, FontId::new(10.5, theme::semibold())) + 10.0).max(17.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_unread_and_the_badge() {
        let mut l = EventLog::with_capacity(10);
        assert!(l.badge().is_none());
        l.push(Level::Info, EventSource::Cpu, "loaded".into(), 0.1, None);
        assert!(l.badge().is_none(), "info is not a reason for a badge");
        l.push(Level::Warn, EventSource::Gpu, "w".into(), 0.2, Some(10));
        assert_eq!(l.badge(), Some(("1".into(), theme::WARN)));
        l.push(Level::Error, EventSource::Files, "e".into(), 0.3, None);
        assert_eq!(l.badge(), Some(("1".into(), theme::ERROR)), "errors first");
        assert_eq!(l.counts(), [1, 1, 1]);
        l.mark_read();
        assert!(l.badge().is_none());
        assert_eq!(l.counts(), [1, 1, 1], "reading does not remove events");
        for _ in 0..120 {
            l.push(Level::Error, EventSource::Cpu, "e".into(), 1.0, None);
        }
        assert_eq!(l.badge().unwrap().0, "99+");
        assert_eq!(l.len(), 10, "bounded");
        assert_eq!(l.counts(), [0, 0, 10]);
        assert_eq!(l.dropped(), 113);
    }

    #[test]
    fn run_events_take_the_cycle_of_the_next_snapshot() {
        let mut l = EventLog::default();
        let id = l.push(Level::Info, EventSource::Cpu, "stopped: program exited".into(), 1.0, Some(745));
        l.stamp_later(id);
        l.stamp_pending(1030);
        assert_eq!(l.get(id).unwrap().cycle, Some(1030));
        l.stamp_pending(0);
        assert_eq!(l.get(id).unwrap().cycle, Some(1030), "only the next snapshot");
    }

    #[test]
    fn filters_and_search() {
        let mut l = EventLog::default();
        l.push(Level::Info, EventSource::Cpu, "run started".into(), 0.0, Some(0));
        l.push(Level::Warn, EventSource::Python, "python: slow component".into(), 0.0, None);
        l.push(Level::Error, EventSource::Files, "x.elf: no such file or folder".into(), 0.0, None);
        l.push(Level::Error, EventSource::Gpu, "GPU launch failed: bad grid\nline 2\nline 3".into(), 0.0, None);
        assert_eq!(l.visible().len(), 4);
        l.click_level(2);
        assert_eq!(l.visible(), vec![2, 3], "from all: only errors");
        l.click_level(1);
        assert_eq!(l.visible(), vec![1, 2, 3], "warnings added");
        l.click_level(1);
        l.click_level(2);
        assert_eq!(l.visible().len(), 4, "hiding the last one shows every severity");
        l.prefs.sources[EventSource::Gpu.index()] = false;
        assert_eq!(l.visible(), vec![0, 1, 2]);
        l.query = "NO SUCH".into();
        assert_eq!(l.visible(), vec![2]);
        // Revealing a hidden event turns its filters on and clears a search it fails.
        let gpu = l.iter().nth(3).unwrap().id;
        l.reveal(gpu);
        assert!(l.prefs.sources[EventSource::Gpu.index()]);
        assert!(l.query.is_empty());
        assert!(l.is_expanded(gpu), "an event with details opens");
        let e = l.get(gpu).unwrap();
        assert_eq!(e.summary(), "GPU launch failed: bad grid");
        assert_eq!(e.details(), Some("line 2\nline 3"));
        assert!(l.visible_text().contains("\n    line 2\n"));
        assert_eq!(l.last_error(), Some(gpu));
    }

    #[test]
    fn sources_from_the_caller_and_the_message() {
        let c = |f: &str, m: &str| classify(f, m, Mode::Cpu);
        assert_eq!(c("src/pymode_ui.rs", "anything"), EventSource::Python);
        assert_eq!(c("src/app.rs", "python: component traceback\n..."), EventSource::Python);
        assert_eq!(c("src/app.rs", "running in the Python environment (Python 3.12)"), EventSource::Python);
        assert_eq!(c("src/session.rs", "loaded configuration x"), EventSource::Config);
        assert_eq!(c("src/export.rs", "image saved to x.png"), EventSource::Files);
        assert_eq!(c("src/arch/mod.rs", "figure"), EventSource::Files);
        assert_eq!(c("src/app.rs", "kernel vadd finished: 120 cycles"), EventSource::Gpu);
        assert_eq!(c("src/app.rs", "GPU launch failed: x"), EventSource::Gpu);
        assert_eq!(c("src/app.rs", "assembler: line 3: unknown op"), EventSource::Gpu);
        assert_eq!(c("src/app.rs", "configuration applied"), EventSource::Config);
        assert_eq!(c("src/app.rs", "loaded hello.s in 3 ms"), EventSource::Files);
        assert_eq!(c("src/app.rs", "x: no such file or folder"), EventSource::Files);
        assert_eq!(c("src/app.rs", "run finished"), EventSource::Cpu);
        assert_eq!(classify("src/app.rs", "stopped", Mode::Gpu), EventSource::Gpu);
    }

    #[test]
    fn clock_format() {
        assert_eq!(clock(0.0), "00:00.00");
        assert_eq!(clock(72.456), "01:12.46");
        assert_eq!(clock(3725.0), "1:02:05.0");
    }
}
