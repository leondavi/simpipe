//! The Settings window and the top bar's Settings button.
//!
//! A dialog over the dimmed window: sections on the left (with a search
//! box that filters every setting), the section's settings on the right,
//! each with a one-line description and, when it does not apply at once,
//! a chip that says when it does. Changes apply immediately and are saved
//! with the session; sections and the whole set reset to their defaults
//! after a confirmation.

use std::path::{Path, PathBuf};

use eframe::egui::{
    self, pos2, vec2, Align, Align2, Color32, CornerRadius, FontId, Layout, Margin, Rect, RichText, Sense, Stroke,
    StrokeKind, UiBuilder,
};

use crate::app::{App, Level, SPEEDS};
use crate::settings::{
    self, Applies, DigitGroups, GpuPace, Item, Section, Settings, StepUnit, CONSOLE_FONTS, CONSOLE_LINES, EVENT_CAPS,
    GPU_CHUNKS, GPU_THREADS, IMPORT_LIMITS, RECENT_COUNTS, SCALES,
};
use crate::theme;
use crate::widgets::{self, fmt_sep, Icon, Kind};

/// Groups of settings: a title (empty for none) and the settings' keys.
pub type Groups = &'static [(&'static str, &'static [&'static str])];

/// The settings of each section, in groups (a group without a title is
/// shown without a caption, such as the Python switch or the keyboard list).
#[rustfmt::skip]
pub const LAYOUT: &[(Section, Groups)] = &[
    (Section::Appearance, &[
        ("Interface", &["scale", "reduced_motion"]),
        ("Text and numbers", &["console_font", "digits"]),
    ]),
    (Section::Simulation, &[
        ("At start", &["cpu_machine", "gpu_machine", "reopen_last"]),
        ("CPU runs", &["cpu_speed", "step_unit", "autorun"]),
        ("GPU launches", &["gpu_chunk", "gpu_pace", "gpu_threads"]),
        ("Importing programs", &["import_limit"]),
    ]),
    (Section::Console, &[
        ("Console", &["console_wrap", "console_numbers", "console_lines"]),
        ("Events", &["events_on_error", "events_max", "events_filters"]),
    ]),
    (Section::Files, &[
        ("File dialogs", &["open_dir", "save_dir"]),
        ("History", &["recent_max"]),
    ]),
    (Section::Python, &[("", &["python"]), ("Environment", &["python_env", "python_interpreter"])]),
    (Section::OpenCl, &[("", &["opencl"]), ("Compiler", &["opencl_env", "opencl_compiler"])]),
    (Section::Keyboard, &[("", &["shortcuts"])]),
    (Section::Data, &[("Folders", &["folders"]), ("Privacy", &["history", "reset_all"])]),
    (Section::About, &[("", &["version", "credits", "links"])]),
];

/// Settings drawn as a block under their title rather than beside it.
fn is_block(key: &str) -> bool {
    matches!(key, "python_env" | "opencl_env" | "shortcuts" | "folders" | "version" | "credits")
}

/// Docs and website.
const DOCS_URL: &str = "https://leondavi.github.io/simpipe/guide/gui.html";
const SITE_URL: &str = "https://leondavi.github.io/simpipe/";
const SOURCE_URL: &str = "https://github.com/leondavi/simpipe";

/// A reset or a forget waiting for its confirmation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Confirm {
    Section(Section),
    All,
    History,
}

/// The Settings window's view state.
#[derive(Default)]
pub struct SettingsUi {
    pub section: Section,
    pub query: String,
    pub confirm: Option<Confirm>,
    /// The settings last put into effect (see [`App::apply_settings`]).
    pub applied: Option<Settings>,
    /// Focus the search box on the next frame.
    focus_search: bool,
    /// The window was open last frame.
    was_open: bool,
}

/// Window geometry.
const NAV_W: f32 = 228.0;
const NAV_W_NARROW: f32 = 188.0;
const HEADER_H: f32 = 84.0;
const CONFIRM_H: f32 = 60.0;
const PAD: f32 = 28.0;

impl App {
    /// Open Settings at section `s`.
    pub(crate) fn open_settings(&mut self, s: Section) {
        self.session.settings_open = true;
        self.session.ui.section = s;
        self.session.ui.query.clear();
        self.session.ui.confirm = None;
    }

    /// Open or close Settings (the top bar's button and Cmd/Ctrl+,).
    pub(crate) fn toggle_settings(&mut self) {
        self.session.settings_open = !self.session.settings_open;
        if self.session.settings_open {
            self.session.ui.query.clear();
            self.session.ui.confirm = None;
        }
    }

    /// The top bar's Settings button (left of More).
    pub(crate) fn settings_button(&mut self, ui: &mut egui::Ui) {
        let open = self.session.settings_open;
        let resp = widgets::toolbar_icon(ui, Icon::Gear, "Settings", 32.0, 18.0, open);
        self.marks.insert("settings".into(), resp.rect);
        if resp.on_hover_text(format!("Settings ({})", crate::session::sc(","))).clicked() {
            self.toggle_settings();
        }
    }

    /// Put the settings into effect: at start, then whenever they change.
    /// The defaults that the top bar also changes (speed, step) are applied
    /// at start and when they change here, so the top bar's choice stands
    /// otherwise.
    pub(crate) fn apply_settings(&mut self, ctx: &egui::Context) {
        let s = self.session.settings.clone();
        let prev = self.session.ui.applied.take();
        let changed = |f: &dyn Fn(&Settings) -> bool| prev.as_ref().is_none_or(f);
        widgets::set_digit_groups(s.digit_groups);
        if changed(&|p| p.reduced_motion != s.reduced_motion) {
            theme::set_reduced_motion(ctx, s.reduced_motion);
        }
        self.console.font = s.console_font;
        if self.console.buf.max_lines() != s.console_lines {
            self.console.buf.set_max_lines(s.console_lines);
        }
        if self.events.capacity() != s.events_max {
            self.events.set_capacity(s.events_max);
        }
        let dir = |d: &str| (!d.is_empty()).then(|| PathBuf::from(d));
        crate::dialogs::set_default_dirs(dir(&s.open_dir), dir(&s.save_dir));
        self.session.recent.0.truncate(s.recent_max);
        if changed(&|p| p.step_unit != s.step_unit) {
            self.step_insts = s.step_unit == StepUnit::Instructions;
        }
        if changed(&|p| p.gpu_chunk != s.gpu_chunk) {
            self.set_gpu_chunk(s.gpu_chunk);
        }
        if changed(&|p| p.gpu_pace != s.gpu_pace) {
            self.set_gpu_speed(s.gpu_pace.speed());
        }
        if let Some(i) = s.cpu_speed.filter(|_| changed(&|p| p.cpu_speed != s.cpu_speed)) {
            self.select_speed(i);
        }
        if changed(&|p| p.import_max_insts != s.import_max_insts) {
            self.wizard.max_insts = s.import_max_insts;
        }
        self.session.ui.applied = Some(s);
    }

    /// Forget the session's history: the recent files, the last program
    /// and the Console's and Events' view options (the settings stay).
    pub(crate) fn forget_history(&mut self) {
        self.session.recent.0.clear();
        self.session.last_program = None;
        self.session.pending_reopen = None;
        self.console.prefs = Default::default();
        self.events.prefs = Default::default();
        self.toast(Level::Info, "Recent files, the last program and the view options are forgotten");
    }

    /// Screenshot mode: Settings showing `view` of
    /// [`crate::shots::SETTINGS_SHOTS`].
    pub(crate) fn settings_shot_state(&mut self, view: &str) {
        self.session.settings_open = true;
        self.session.ui.query.clear();
        self.session.ui.confirm = None;
        self.py.sheet = None;
        self.py.scroll_to = false;
        self.py.shown_root = None;
        match view {
            "search" => {
                self.session.ui.section = Section::Appearance;
                self.session.ui.query = "folder".into();
            }
            "confirm" => {
                self.session.ui.section = Section::Simulation;
                self.session.ui.confirm = Some(Confirm::Section(Section::Simulation));
            }
            "python" => self.py_shot_named("on"),
            v => {
                if let Some(s) = Section::ALL.into_iter().find(|s| s.slug() == v) {
                    self.session.ui.section = s;
                }
            }
        }
    }

    /// The Settings window.
    pub(crate) fn settings_window(&mut self, ctx: &egui::Context) {
        if !self.session.settings_open {
            // Read the Python-mode and OpenCL state again next time Settings opens.
            self.py.refreshed = false;
            self.ocl.refreshed = false;
            self.session.ui.was_open = false;
            return;
        }
        // Opened to show the Python components (the machine picker, a
        // machine that needs them, screenshot mode).
        if self.py.scroll_to {
            self.session.ui.section = Section::Python;
            self.session.ui.query.clear();
        }
        if self.ocl.scroll_to {
            self.session.ui.section = Section::OpenCl;
            self.session.ui.query.clear();
        }
        if !self.session.ui.was_open {
            self.session.ui.was_open = true;
            self.session.ui.focus_search = !self.session.capture;
        }
        let screen = ctx.content_rect();
        let w = (screen.width() - 48.0).clamp(520.0, 960.0);
        let h = (screen.height() - 40.0).clamp(400.0, 700.0);
        let frame = egui::Frame::new()
            .fill(theme::CARD)
            .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
            .corner_radius(CornerRadius::same(14))
            .shadow(egui::Shadow { offset: [0, 16], blur: 48, spread: 0, color: Color32::from_black_alpha(160) })
            .inner_margin(Margin::ZERO);
        let mut close = false;
        let resp = egui::Modal::new(egui::Id::unique("simpipe_settings"))
            .backdrop_color(Color32::from_black_alpha(150))
            .frame(frame)
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;
                let (rect, _) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
                let nav_w = if w < 760.0 { NAV_W_NARROW } else { NAV_W };
                let nav = Rect::from_min_size(rect.min, vec2(nav_w, h));
                let body = Rect::from_min_max(pos2(nav.right(), rect.top()), rect.max);
                let p = ui.painter().clone();
                p.rect_filled(nav, CornerRadius { nw: 14, sw: 14, ne: 0, se: 0 }, theme::SURFACE);
                p.line_segment(
                    [pos2(nav.right() - 0.5, nav.top()), pos2(nav.right() - 0.5, nav.bottom())],
                    Stroke::new(1.0, theme::BORDER),
                );
                let mut nav_ui = ui.new_child(
                    UiBuilder::new().max_rect(nav.shrink2(vec2(14.0, 18.0))).layout(Layout::top_down(Align::Min)),
                );
                self.settings_nav(&mut nav_ui);
                let mut body_ui = ui.new_child(UiBuilder::new().max_rect(body).layout(Layout::top_down(Align::Min)));
                close |= self.settings_body(&mut body_ui, body);
            });
        // Escape or a click outside closes it (not while a sheet above it
        // is open: the sheet takes them).
        if resp.should_close() && self.py.sheet.is_none() && self.ocl.sheet.is_none() {
            close = true;
        }
        if close {
            self.session.settings_open = false;
            self.session.ui.confirm = None;
        }
    }

    fn settings_nav(&mut self, ui: &mut egui::Ui) {
        let w = ui.available_width();
        // Title, with the gear on an accent tile.
        let (r, _) = ui.allocate_exact_size(vec2(w, 34.0), Sense::hover());
        let p = ui.painter();
        let tile = Rect::from_min_size(pos2(r.left() + 2.0, r.top()), vec2(32.0, 32.0));
        p.rect_filled(tile, CornerRadius::same(8), theme::mix(theme::SURFACE, theme::ACCENT, 0.16));
        widgets::paint_icon(p, tile.shrink(8.0), Icon::Gear, theme::ACCENT);
        p.text(
            pos2(tile.right() + 12.0, tile.center().y),
            Align2::LEFT_CENTER,
            "Settings",
            FontId::new(18.0, theme::semibold()),
            theme::TEXT,
        );
        ui.add_space(16.0);
        let id = egui::Id::unique("settings_search");
        if std::mem::take(&mut self.session.ui.focus_search) {
            ui.memory_mut(|m| m.request_focus(id));
        }
        let resp = crate::console::search_field(ui, id, &mut self.session.ui.query, "Search settings", w);
        self.marks.insert("settings:search".into(), resp.rect);
        if resp.changed() {
            self.session.ui.confirm = None;
        }
        ui.add_space(14.0);
        let query = self.session.ui.query.trim().to_string();
        for s in Section::ALL {
            let hits = if query.is_empty() {
                None
            } else {
                Some(settings::ITEMS.iter().filter(|i| i.section == s && settings::matches(i, &query)).count())
            };
            let sel = query.is_empty() && self.session.ui.section == s;
            let resp = nav_row(ui, s, sel, hits);
            self.marks.insert(format!("settings:{}", s.slug()), resp.rect);
            if resp.clicked() {
                self.session.ui.section = s;
                self.session.ui.query.clear();
                self.session.ui.confirm = None;
            }
            ui.add_space(2.0);
        }
        // Footer: how changes apply.
        let room = ui.available_height();
        if room > 70.0 {
            ui.add_space(room - 46.0);
            ui.label(
                RichText::new("Changes apply at once and are kept between sessions.").size(11.5).color(theme::TEXT_3),
            );
            ui.add_space(4.0);
            ui.label(RichText::new(format!("simpipe {}", simpipe_core::VERSION)).size(11.5).color(theme::TEXT_3));
        }
    }

    /// The right side; returns whether the close button was pressed.
    fn settings_body(&mut self, ui: &mut egui::Ui, body: Rect) -> bool {
        let query = self.session.ui.query.trim().to_string();
        let searching = !query.is_empty();
        let section = self.session.ui.section;
        let p = ui.painter().clone();
        // Header.
        let head = Rect::from_min_size(body.min, vec2(body.width(), HEADER_H));
        let (title, blurb) = if searching {
            let n = settings::search(&query).len();
            (
                "Search results".to_string(),
                match n {
                    0 => format!("No setting matches \u{201C}{query}\u{201D}."),
                    1 => format!("1 setting matches \u{201C}{query}\u{201D}."),
                    n => format!("{n} settings match \u{201C}{query}\u{201D}."),
                },
            )
        } else {
            (section.title().to_string(), section.blurb().to_string())
        };
        p.text(
            pos2(head.left() + PAD, head.top() + 24.0),
            Align2::LEFT_TOP,
            &title,
            FontId::new(18.0, theme::semibold()),
            theme::TEXT,
        );
        p.text(
            pos2(head.left() + PAD, head.top() + 50.0),
            Align2::LEFT_TOP,
            &blurb,
            FontId::proportional(13.0),
            theme::TEXT_2,
        );
        // Close.
        let cr = Rect::from_center_size(pos2(head.right() - 30.0, head.top() + 30.0), vec2(28.0, 28.0));
        let cresp = ui.interact(cr, ui.scope_id().with("settings_close"), Sense::click());
        if cresp.hovered() {
            p.rect_filled(cr, CornerRadius::same(6), theme::HOVER);
        }
        widgets::paint_icon(&p, cr.shrink(8.0), Icon::Close, if cresp.hovered() { theme::TEXT } else { theme::TEXT_2 });
        self.marks.insert("settings:close".into(), cr);
        let close = cresp.on_hover_text("Close (Esc)").clicked();
        // Reset this section.
        if !searching && section.resettable() {
            let br = Rect::from_min_size(pos2(cr.left() - 8.0 - 132.0, head.top() + 16.0), vec2(132.0, 28.0));
            let mut bui = ui.new_child(UiBuilder::new().max_rect(br).layout(Layout::right_to_left(Align::Center)));
            let r = widgets::button(&mut bui, Some(Icon::Reset), "Reset section", Kind::Ghost)
                .on_hover_text(format!("Put the {} settings back to their defaults", section.title()));
            self.marks.insert("settings:reset_section".into(), r.rect);
            if r.clicked() {
                self.session.ui.confirm = Some(Confirm::Section(section));
            }
        }
        p.line_segment(
            [pos2(head.left(), head.bottom() - 0.5), pos2(head.right(), head.bottom() - 0.5)],
            Stroke::new(1.0, theme::BORDER),
        );
        // Content, and the confirmation bar below it.
        let confirm_h = if self.session.ui.confirm.is_some() { CONFIRM_H } else { 0.0 };
        let content =
            Rect::from_min_max(pos2(body.left(), head.bottom()), pos2(body.right(), body.bottom() - confirm_h));
        let mut cui = ui.new_child(UiBuilder::new().max_rect(content).layout(Layout::top_down(Align::Min)));
        egui::ScrollArea::vertical()
            .id_salt(("settings_scroll", if searching { "search" } else { section.slug() }))
            .auto_shrink([false, false])
            .show(&mut cui, |ui| {
                egui::Frame::new()
                    .inner_margin(Margin { left: PAD as i8, right: PAD as i8, top: 18, bottom: 24 })
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.spacing_mut().item_spacing.y = 0.0;
                        if searching {
                            self.search_results(ui, &query);
                        } else {
                            self.section_content(ui, section);
                        }
                    });
            });
        if let Some(c) = self.session.ui.confirm {
            let bar = Rect::from_min_max(pos2(body.left(), body.bottom() - CONFIRM_H), body.max);
            self.confirm_bar(ui, bar, c);
        }
        close
    }

    fn section_content(&mut self, ui: &mut egui::Ui, s: Section) {
        let groups = LAYOUT.iter().find(|(x, _)| *x == s).map(|(_, g)| *g).unwrap_or(&[]);
        for (k, (title, keys)) in groups.iter().enumerate() {
            if k > 0 {
                ui.add_space(22.0);
            }
            if !title.is_empty() {
                ui.label(theme::caption(title));
                ui.add_space(8.0);
            }
            let items: Vec<&'static Item> = keys.iter().map(|k| settings::item(k)).collect();
            self.group_card(ui, &items);
        }
    }

    fn search_results(&mut self, ui: &mut egui::Ui, query: &str) {
        let hits = settings::search(query);
        if hits.is_empty() {
            ui.add_space(30.0);
            ui.vertical_centered(|ui| {
                widgets::icon(ui, Icon::Search, 26.0, theme::TEXT_3);
                ui.add_space(10.0);
                ui.label(RichText::new("Nothing found").size(14.0).family(theme::semibold()).color(theme::TEXT_2));
                ui.add_space(4.0);
                ui.label(theme::hint("Try another word, such as scale, font, folder or limit."));
            });
            return;
        }
        let mut first = true;
        for s in Section::ALL {
            let items: Vec<&'static Item> = hits.iter().copied().filter(|i| i.section == s).collect();
            if items.is_empty() {
                continue;
            }
            if !first {
                ui.add_space(22.0);
            }
            first = false;
            ui.label(theme::caption(s.title()));
            ui.add_space(8.0);
            self.group_card(ui, &items);
        }
    }

    /// A card of settings rows.
    fn group_card(&mut self, ui: &mut egui::Ui, items: &[&'static Item]) {
        egui::Frame::new()
            .fill(theme::mix(theme::CARD, theme::BG, 0.45))
            .stroke(Stroke::new(1.0, theme::BORDER))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::ZERO)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                for (k, it) in items.iter().enumerate() {
                    if k > 0 {
                        let r = ui.available_rect_before_wrap();
                        ui.painter().line_segment(
                            [pos2(r.left() + 16.0, r.top()), pos2(r.right() - 16.0, r.top())],
                            Stroke::new(1.0, theme::BORDER),
                        );
                    }
                    self.setting_row(ui, it);
                }
            });
    }

    /// One setting: title (with when it applies), its description, and
    /// its control beside it (or below, for blocks and narrow windows).
    fn setting_row(&mut self, ui: &mut egui::Ui, it: &'static Item) {
        let r = egui::Frame::new().inner_margin(Margin::symmetric(16, 13)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            let w = ui.available_width();
            let block = is_block(it.key);
            let ctrl_w = (w * 0.46).clamp(180.0, 330.0);
            let side = !block && w >= 520.0;
            if side {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 16.0;
                    ui.vertical(|ui| {
                        ui.set_width(w - ctrl_w - 16.0);
                        row_text(ui, it);
                    });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.set_width(ctrl_w);
                        ui.spacing_mut().item_spacing.x = 8.0;
                        self.setting_control(ui, it.key, ctrl_w);
                    });
                });
            } else {
                row_text(ui, it);
                ui.add_space(10.0);
                ui.spacing_mut().item_spacing.y = 6.0;
                if block {
                    self.setting_block(ui, it.key);
                } else {
                    ui.horizontal_wrapped(|ui| self.setting_control(ui, it.key, ctrl_w));
                }
            }
        });
        self.marks.insert(format!("setting:{}", it.key), r.response.rect);
    }

    /// The control of an inline setting.
    fn setting_control(&mut self, ui: &mut egui::Ui, key: &str, w: f32) {
        let st = &mut self.session.settings;
        match key {
            "scale" => {
                let cur = st.ui_scale;
                let labels: Vec<String> = SCALES
                    .iter()
                    .map(|s| format!("{:.0}%{}", s * 100.0, if *s == 1.0 { " (default)" } else { "" }))
                    .collect();
                let sel = SCALES.iter().position(|s| (s - cur).abs() < 0.005);
                let shown = format!("{:.0}%", cur * 100.0);
                if let Some(i) = select(ui, "scale", &shown, w.min(200.0), &labels, sel) {
                    st.ui_scale = SCALES[i];
                }
            }
            "reduced_motion" => {
                widgets::switch(ui, &mut st.reduced_motion);
            }
            "console_font" => {
                let names: Vec<&str> = CONSOLE_FONTS.iter().map(|f| f.1).collect();
                let sel = CONSOLE_FONTS.iter().position(|f| (f.0 - st.console_font).abs() < 0.05).unwrap_or(usize::MAX);
                if let Some(i) = widgets::segmented(ui, "set_font", &names, sel, 28.0) {
                    st.console_font = CONSOLE_FONTS[i].0;
                }
            }
            "digits" => {
                let names: Vec<&str> = DigitGroups::ALL.iter().map(|d| d.label()).collect();
                let sel = DigitGroups::ALL.iter().position(|d| *d == st.digit_groups).unwrap_or(0);
                if let Some(i) = widgets::segmented(ui, "set_digits", &names, sel, 28.0) {
                    st.digit_groups = DigitGroups::ALL[i];
                }
            }
            "cpu_machine" => {
                let mut opts = vec!["The last one used".to_string()];
                opts.extend(simpipe_core::config::PRESETS.iter().map(|(n, _)| n.to_string()));
                let mut sel =
                    simpipe_core::config::PRESETS.iter().position(|(n, _)| *n == st.cpu_machine).map(|i| i + 1);
                if st.cpu_machine.is_empty() {
                    sel = Some(0);
                } else if sel.is_none() {
                    // An architecture chosen by name.
                    opts.push(st.cpu_machine.clone());
                    sel = Some(opts.len() - 1);
                }
                let shown = if st.cpu_machine.is_empty() { "Last used".to_string() } else { st.cpu_machine.clone() };
                if let Some(i) = select(ui, "cpu_machine", &shown, w.min(220.0), &opts, sel) {
                    st.cpu_machine = if i == 0 { String::new() } else { opts[i].clone() };
                }
            }
            "gpu_machine" => {
                let mut opts = vec!["The last one used".to_string()];
                opts.extend(simpipe_core::gpu::PRESETS.iter().map(|n| n.to_string()));
                let sel = if st.gpu_machine.is_empty() {
                    Some(0)
                } else {
                    simpipe_core::gpu::PRESETS.iter().position(|n| *n == st.gpu_machine).map(|i| i + 1)
                };
                let shown = if st.gpu_machine.is_empty() { "Last used".to_string() } else { st.gpu_machine.clone() };
                if let Some(i) = select(ui, "gpu_machine", &shown, w.min(220.0), &opts, sel) {
                    st.gpu_machine = if i == 0 { String::new() } else { opts[i].clone() };
                }
            }
            "cpu_speed" => {
                let mut opts = vec!["The last one used".to_string()];
                opts.extend(SPEEDS.iter().map(|s| s.label.to_string()));
                let sel = Some(st.cpu_speed.map_or(0, |i| i + 1));
                let shown = st.cpu_speed.map_or("Last used".to_string(), |i| SPEEDS[i].label.to_string());
                if let Some(i) = select(ui, "cpu_speed", &shown, w.min(220.0), &opts, sel) {
                    st.cpu_speed = i.checked_sub(1);
                }
            }
            "step_unit" => {
                let sel = if st.step_unit == StepUnit::Cycles { 0 } else { 1 };
                if let Some(i) = widgets::segmented(ui, "set_step", &["Cycles", "Instructions"], sel, 28.0) {
                    st.step_unit = if i == 0 { StepUnit::Cycles } else { StepUnit::Instructions };
                }
            }
            "gpu_chunk" => {
                let opts: Vec<String> = GPU_CHUNKS
                    .iter()
                    .map(|n| format!("{} cycle{}", fmt_sep(*n), if *n > 1 { "s" } else { "" }))
                    .collect();
                let sel = GPU_CHUNKS.iter().position(|n| *n == st.gpu_chunk);
                let shown = format!("{} cycle{}", fmt_sep(st.gpu_chunk), if st.gpu_chunk > 1 { "s" } else { "" });
                if let Some(i) = select(ui, "gpu_chunk", &shown, w.min(200.0), &opts, sel) {
                    st.gpu_chunk = GPU_CHUNKS[i];
                }
            }
            "gpu_pace" => {
                let names: Vec<&str> = GpuPace::ALL.iter().map(|p| p.speed().label()).collect();
                let sel = GpuPace::ALL.iter().position(|p| *p == st.gpu_pace).unwrap_or(2);
                if let Some(i) = widgets::segmented(ui, "set_pace", &names, sel, 28.0) {
                    st.gpu_pace = GpuPace::ALL[i];
                }
            }
            "gpu_threads" => {
                let label = |n: u32| match n {
                    0 => "Automatic".to_string(),
                    1 => "1 (sequential)".to_string(),
                    n => format!("{n} threads"),
                };
                let mut opts = vec!["The machine's setting".to_string()];
                opts.extend(GPU_THREADS.iter().map(|n| label(*n)));
                let sel = Some(
                    st.gpu_host_threads.and_then(|n| GPU_THREADS.iter().position(|m| *m == n)).map_or(0, |i| i + 1),
                );
                let shown = st.gpu_host_threads.map_or("The machine's".to_string(), label);
                if let Some(i) = select(ui, "gpu_threads", &shown, w.min(200.0), &opts, sel) {
                    st.gpu_host_threads = i.checked_sub(1).map(|k| GPU_THREADS[k]);
                }
            }
            "autorun" => {
                widgets::switch(ui, &mut st.autorun);
            }
            "reopen_last" => {
                widgets::switch(ui, &mut st.reopen_last);
            }
            "import_limit" => {
                let opts: Vec<String> = IMPORT_LIMITS.iter().map(|n| limit_label(*n)).collect();
                let sel = IMPORT_LIMITS.iter().position(|n| *n == st.import_max_insts);
                let shown = limit_label(st.import_max_insts);
                if let Some(i) = select(ui, "import_limit", &shown, w.min(240.0), &opts, sel) {
                    st.import_max_insts = IMPORT_LIMITS[i];
                }
            }
            "console_wrap" => {
                widgets::switch(ui, &mut self.console.prefs.wrap);
            }
            "console_numbers" => {
                widgets::switch(ui, &mut self.console.prefs.line_numbers);
            }
            "console_lines" => {
                let opts: Vec<String> = CONSOLE_LINES.iter().map(|n| count_label(*n, "lines", 200_000)).collect();
                let sel = CONSOLE_LINES.iter().position(|n| *n == st.console_lines);
                let shown = format!("{} lines", fmt_sep(st.console_lines as u64));
                if let Some(i) = select(ui, "console_lines", &shown, w.min(220.0), &opts, sel) {
                    st.console_lines = CONSOLE_LINES[i];
                }
            }
            "events_max" => {
                let opts: Vec<String> = EVENT_CAPS.iter().map(|n| count_label(*n, "events", 5_000)).collect();
                let sel = EVENT_CAPS.iter().position(|n| *n == st.events_max);
                let shown = format!("{} events", fmt_sep(st.events_max as u64));
                if let Some(i) = select(ui, "events_max", &shown, w.min(220.0), &opts, sel) {
                    st.events_max = EVENT_CAPS[i];
                }
            }
            "events_on_error" => {
                widgets::switch(ui, &mut st.events_on_error);
            }
            "events_filters" => {
                let pr = self.events.prefs;
                let hidden = pr.levels.iter().filter(|x| !**x).count() + pr.sources.iter().filter(|x| !**x).count();
                ui.add_enabled_ui(hidden > 0, |ui| {
                    if widgets::button(ui, None, "Show all", Kind::Secondary).clicked() {
                        self.events.prefs = Default::default();
                    }
                });
                ui.label(theme::hint(if hidden == 0 {
                    "Everything shown".to_string()
                } else {
                    format!("{hidden} hidden")
                }));
            }
            "open_dir" | "save_dir" => {
                let open = key == "open_dir";
                let cur = if open { st.open_dir.clone() } else { st.save_dir.clone() };
                if !cur.is_empty() && widgets::icon_button(ui, Icon::Close, "Back to the system's choice").clicked() {
                    if open {
                        st.open_dir.clear();
                    } else {
                        st.save_dir.clear();
                    }
                }
                if widgets::button(ui, None, "Choose...", Kind::Secondary).clicked() {
                    self.choose_default_dir(open);
                }
                let shown = if cur.is_empty() { "System default".to_string() } else { short_path(&cur) };
                let room = (ui.available_width() - 4.0).max(60.0);
                let font = FontId::proportional(12.5);
                let (txt, _) = crate::app::elide(ui, &shown, &font, room);
                let c = if cur.is_empty() { theme::TEXT_3 } else { theme::TEXT };
                let r = ui.label(RichText::new(txt).font(font).color(c));
                if !cur.is_empty() {
                    r.on_hover_text(&cur);
                }
            }
            "recent_max" => {
                let n = self.session.recent.0.len();
                ui.add_enabled_ui(n > 0, |ui| {
                    if widgets::button(ui, None, &format!("Clear ({n})"), Kind::Secondary).clicked() {
                        self.session.recent.0.clear();
                    }
                });
                let st = &mut self.session.settings;
                let opts: Vec<String> = RECENT_COUNTS.iter().map(|n| count_label(*n, "files", 12)).collect();
                let sel = RECENT_COUNTS.iter().position(|n| *n == st.recent_max);
                let shown = format!("{} files", st.recent_max);
                if let Some(i) = select(ui, "recent_max", &shown, 130.0, &opts, sel) {
                    st.recent_max = RECENT_COUNTS[i];
                }
            }
            "history" => {
                let r = widgets::button(ui, None, "Forget...", Kind::Secondary);
                if r.clicked() {
                    self.session.ui.confirm = Some(Confirm::History);
                }
            }
            "reset_all" => {
                let r = widgets::button(ui, Some(Icon::Reset), "Reset all...", Kind::Secondary);
                self.marks.insert("settings:reset_all".into(), r.rect);
                if r.clicked() {
                    self.session.ui.confirm = Some(Confirm::All);
                }
            }
            "python" => self.python_switch(ui),
            "python_interpreter" => self.python_interpreter_control(ui),
            "opencl" => self.opencl_switch(ui),
            "opencl_compiler" => self.opencl_compiler_control(ui),
            "links" => {
                link_button(ui, "Source code", SOURCE_URL);
                link_button(ui, "Website", SITE_URL);
                link_button(ui, "Documentation", DOCS_URL);
            }
            _ => {
                self.setting_block(ui, key);
            }
        }
    }

    /// The content of a block setting.
    fn setting_block(&mut self, ui: &mut egui::Ui, key: &str) {
        match key {
            "python_env" => self.python_env_block(ui),
            "opencl_env" => {
                self.opencl_env_block(ui);
                self.opencl_note(ui);
            }
            "shortcuts" => shortcuts_block(ui),
            "folders" => self.folders_block(ui),
            "version" => {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    widgets::stat_pill(ui, "Version", simpipe_core::VERSION, theme::TEXT);
                    widgets::stat_pill(ui, "Licence", "GPL-3.0-or-later", theme::TEXT);
                    let os = match std::env::consts::OS {
                        "macos" => "macOS",
                        "windows" => "Windows",
                        "linux" => "Linux",
                        o => o,
                    };
                    widgets::stat_pill(ui, "Platform", os, theme::TEXT);
                });
            }
            "credits" => self.credits_block(ui),
            _ => {}
        }
    }

    fn choose_default_dir(&mut self, open: bool) {
        if self.session.capture {
            return;
        }
        let title = if open { "Folder for opening files" } else { "Folder for saving files" };
        if let Some(d) = crate::dialogs::FileDialog::new().set_title(title).pick_folder() {
            let d = d.to_string_lossy().into_owned();
            if open {
                self.session.settings.open_dir = d;
            } else {
                self.session.settings.save_dir = d;
            }
        }
    }

    /// The folders simpipe uses, each with an Open button.
    fn folders_block(&mut self, ui: &mut egui::Ui) {
        let rows: Vec<(&str, PathBuf)> = if self.session.capture {
            // Screenshots show sample paths, not the build machine's.
            let home = PathBuf::from(sample_home());
            vec![
                ("simpipe home", home.clone()),
                ("Your programs", home.join("programs")),
                ("Your architectures", home.join("architectures")),
                ("Python environments", home.join("python")),
                ("OpenCL support", home.join("opencl")),
                ("Saved session", home.clone()),
            ]
        } else {
            let paths = simpipe_core::pymode::Paths::from_env();
            let mut v = vec![
                ("simpipe home", paths.home.clone()),
                ("Your programs", self.programs_dir.clone()),
                ("Your architectures", paths.architectures()),
                ("Python environments", paths.python_root.clone()),
                ("OpenCL support", simpipe_core::opencl_env::Paths::from_env().root),
            ];
            if let Some(d) = eframe::storage_dir("simpipe") {
                v.push(("Saved session", d));
            }
            v
        };
        let w = ui.available_width();
        for (k, (name, path)) in rows.iter().enumerate() {
            if k > 0 {
                ui.add_space(6.0);
            }
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 10.0;
                let (r, _) = ui.allocate_exact_size(vec2(150.0f32.min(w * 0.3), 24.0), Sense::hover());
                ui.painter().text(
                    pos2(r.left(), r.center().y),
                    Align2::LEFT_CENTER,
                    *name,
                    FontId::new(13.0, theme::semibold()),
                    theme::TEXT,
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let open = widgets::button(ui, Some(Icon::Open), "Open", Kind::Ghost)
                        .on_hover_text(format!("Show {} in the file manager", path.display()));
                    if open.clicked() && !self.session.capture {
                        crate::pymode_ui::open_in_file_manager(path);
                    }
                    let font = FontId::monospace(12.0);
                    let shown = path.display().to_string();
                    let (txt, cut) = crate::app::elide(ui, &shown, &font, ui.available_width() - 4.0);
                    ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                        let r = ui.label(RichText::new(txt).font(font).color(theme::TEXT_2));
                        if cut {
                            r.on_hover_text(shown);
                        }
                    });
                });
            });
        }
        ui.add_space(8.0);
        ui.label(theme::hint(
            "Set SIMPIPE_HOME to move the simpipe home. Deleting the saved session starts the app afresh.",
        ));
    }

    fn credits_block(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.label(theme::dim("Created, developed and maintained by "));
            ui.hyperlink_to(RichText::new("David Leon").family(theme::semibold()), "https://github.com/leondavi");
            ui.label(theme::dim("."));
        });
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            ui.hyperlink_to(RichText::new("Yossi Eni").family(theme::semibold()), crate::app::YOSSI_URL);
            ui.label(theme::dim(": co-author; co-developed the original simpipe (v1) pipeline model."));
        });
        ui.add_space(10.0);
        ui.label(theme::caption("Cite simpipe"));
        ui.add_space(4.0);
        ui.label(RichText::new(crate::app::CITE_APA).size(12.5).color(theme::TEXT_2));
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if widgets::button(ui, Some(Icon::Copy), "Copy BibTeX", Kind::Secondary).clicked() {
                ui.ctx().copy_text(crate::app::CITE_BIBTEX.to_string());
                self.toast(Level::Info, "BibTeX copied to the clipboard");
            }
            if widgets::button(ui, Some(Icon::Copy), "Copy APA", Kind::Ghost).clicked() {
                ui.ctx().copy_text(crate::app::CITE_APA.to_string());
                self.toast(Level::Info, "Citation copied to the clipboard");
            }
        });
        ui.add_space(8.0);
        ui.label(theme::hint(
            "Bundled benchmarks: CoreMark (EEMBC), Dhrystone 2.1 (riscv-tests), Embench-IoT. Fonts: Inter and \
             JetBrains Mono (SIL Open Font License).",
        ));
    }

    /// The bar that asks before a reset or a forget.
    fn confirm_bar(&mut self, ui: &mut egui::Ui, bar: Rect, c: Confirm) {
        let p = ui.painter();
        p.rect_filled(bar, CornerRadius { nw: 0, ne: 0, sw: 0, se: 14 }, theme::mix(theme::CARD, theme::WARN, 0.07));
        p.line_segment(
            [bar.left_top(), bar.right_top()],
            Stroke::new(1.0, theme::mix(theme::BORDER, theme::WARN, 0.4)),
        );
        let text = match c {
            Confirm::Section(s) => format!("Put the {} settings back to their defaults?", s.title()),
            Confirm::All => "Put every setting back to its default? Python mode stays as it is.".to_string(),
            Confirm::History => "Forget the recent files, the last program and the view options?".to_string(),
        };
        let mut inner = ui.new_child(
            UiBuilder::new().max_rect(bar.shrink2(vec2(PAD - 4.0, 12.0))).layout(Layout::left_to_right(Align::Center)),
        );
        widgets::icon(&mut inner, Icon::Warn, 15.0, theme::WARN);
        inner.add_space(4.0);
        inner.label(RichText::new(text).size(13.0).color(theme::TEXT));
        let mut act = None;
        inner.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let label = if c == Confirm::History { "Forget" } else { "Reset" };
            let ok = widgets::button(ui, None, label, Kind::Reset);
            self.marks.insert("settings:confirm".into(), ok.rect);
            if ok.clicked() {
                act = Some(true);
            }
            if widgets::button(ui, None, "Cancel", Kind::Secondary).clicked() {
                act = Some(false);
            }
        });
        match act {
            Some(true) => {
                self.session.ui.confirm = None;
                match c {
                    Confirm::Section(s) => {
                        self.session.settings.reset_section(s);
                        if s == Section::Console {
                            self.console.prefs = Default::default();
                            self.events.prefs = Default::default();
                        }
                        self.toast(Level::Info, format!("{} settings reset", s.title()));
                    }
                    Confirm::All => {
                        self.session.settings.reset_all();
                        self.console.prefs = Default::default();
                        self.events.prefs = Default::default();
                        self.toast(Level::Info, "Every setting is back to its default");
                    }
                    Confirm::History => self.forget_history(),
                }
            }
            Some(false) => self.session.ui.confirm = None,
            None => {}
        }
    }
}

/// The title of a row, with a chip when it applies later, and its
/// description.
fn row_text(ui: &mut egui::Ui, it: &Item) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        ui.label(RichText::new(it.title).size(13.5).family(theme::semibold()).color(theme::TEXT));
        if let Some(chip) = it.applies.chip() {
            applies_chip(ui, chip, it.applies);
        }
    });
    ui.add_space(3.0);
    ui.label(RichText::new(it.about).size(12.5).color(theme::TEXT_3));
}

/// A small chip saying when a setting takes effect.
fn applies_chip(ui: &mut egui::Ui, text: &str, a: Applies) {
    let font = FontId::new(10.5, theme::semibold());
    let gw = widgets::text_width(ui, text, font.clone());
    let (r, resp) = ui.allocate_exact_size(vec2(gw + 14.0, 18.0), Sense::hover());
    let c = theme::ACCENT;
    ui.painter().rect(
        r,
        CornerRadius::same(9),
        theme::mix(theme::CARD, c, 0.14),
        Stroke::new(1.0, theme::mix(theme::CARD, c, 0.35)),
        StrokeKind::Inside,
    );
    ui.painter().text(r.center(), Align2::CENTER_CENTER, text, font, c);
    resp.on_hover_text(match a {
        Applies::Now => "",
        Applies::NextStart => "Takes effect the next time simpipe starts.",
        Applies::NextImport => "Takes effect for the next program you import.",
    });
}

/// A section in the left column: its icon and title, selected or not, and
/// while searching the number of matches (dimmed when none).
fn nav_row(ui: &mut egui::Ui, s: Section, selected: bool, hits: Option<usize>) -> egui::Response {
    let w = ui.available_width();
    let (r, resp) = ui.allocate_exact_size(vec2(w, 34.0), Sense::click());
    let p = ui.painter();
    let none = hits == Some(0);
    if selected {
        p.rect_filled(r, CornerRadius::same(7), theme::mix(theme::SURFACE, theme::ACCENT_FILL, 0.22));
        p.rect_filled(
            Rect::from_min_size(pos2(r.left(), r.top() + 9.0), vec2(3.0, r.height() - 18.0)),
            CornerRadius::same(2),
            theme::ACCENT,
        );
    } else if resp.hovered() {
        p.rect_filled(r, CornerRadius::same(7), theme::HOVER);
    }
    let (ic, tc) = if selected {
        (theme::ACCENT, theme::TEXT)
    } else if none {
        (theme::BORDER_STRONG, theme::TEXT_3)
    } else {
        (theme::TEXT_2, theme::TEXT_2)
    };
    widgets::paint_icon(
        p,
        Rect::from_center_size(pos2(r.left() + 20.0, r.center().y), vec2(15.0, 15.0)),
        icon_of(s),
        ic,
    );
    p.text(pos2(r.left() + 38.0, r.center().y), Align2::LEFT_CENTER, s.title(), FontId::proportional(13.5), tc);
    if let Some(n) = hits.filter(|n| *n > 0) {
        let t = n.to_string();
        let font = FontId::new(11.0, theme::semibold());
        let tw = widgets::text_width(ui, &t, font.clone());
        let br = Rect::from_center_size(pos2(r.right() - 8.0 - (tw + 12.0) / 2.0, r.center().y), vec2(tw + 12.0, 18.0));
        p.rect_filled(br, CornerRadius::same(9), theme::mix(theme::SURFACE, theme::ACCENT, 0.2));
        p.text(br.center(), Align2::CENTER_CENTER, t, font, theme::ACCENT);
    }
    if resp.has_focus() {
        p.rect_stroke(r, CornerRadius::same(7), Stroke::new(2.0, theme::ACCENT), StrokeKind::Inside);
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

fn icon_of(s: Section) -> Icon {
    match s {
        Section::Appearance => Icon::Contrast,
        Section::Simulation => Icon::Cpu,
        Section::Console => Icon::Terminal,
        Section::Files => Icon::Open,
        Section::Python => Icon::Code,
        Section::OpenCl => Icon::Gpu,
        Section::Keyboard => Icon::Keyboard,
        Section::Data => Icon::Shield,
        Section::About => Icon::Info,
    }
}

/// A drop-down: a field showing `shown` that opens a menu of `options`
/// (`selected` ticked). Returns the option picked.
fn select(
    ui: &mut egui::Ui,
    id: &str,
    shown: &str,
    width: f32,
    options: &[String],
    selected: Option<usize>,
) -> Option<usize> {
    let (r, resp) = ui.allocate_exact_size(vec2(width, 30.0), Sense::click());
    let p = ui.painter();
    let open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&resp));
    let fill = if resp.hovered() || open { theme::HOVER } else { theme::RAISED };
    let edge = if open { theme::ACCENT } else { theme::BORDER };
    p.rect(r, CornerRadius::same(7), fill, Stroke::new(1.0, edge), StrokeKind::Inside);
    let font = FontId::new(13.0, theme::semibold());
    let (txt, _) = crate::app::elide(ui, shown, &font, width - 40.0);
    p.text(pos2(r.left() + 11.0, r.center().y), Align2::LEFT_CENTER, txt, font, theme::TEXT);
    widgets::paint_icon(
        p,
        Rect::from_center_size(pos2(r.right() - 15.0, r.center().y), vec2(11.0, 11.0)),
        Icon::Chevron,
        theme::TEXT_2,
    );
    if resp.has_focus() {
        p.rect_stroke(r.expand(2.0), CornerRadius::same(9), Stroke::new(2.0, theme::ACCENT), StrokeKind::Outside);
    }
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    let mut out = None;
    egui::Popup::menu(&resp).id(egui::Id::unique(("settings_select", id))).width(width.max(200.0)).show(|ui| {
        egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
            for (i, o) in options.iter().enumerate() {
                if widgets::check_row(ui, o, selected == Some(i), "").clicked() {
                    out = Some(i);
                    ui.close();
                }
            }
        });
    });
    out.filter(|i| Some(*i) != selected)
}

/// A link styled as a ghost button.
fn link_button(ui: &mut egui::Ui, label: &str, url: &str) {
    let r = widgets::button(ui, None, label, Kind::Ghost).on_hover_text(url);
    if r.clicked() {
        ui.ctx().open_url(egui::OpenUrl::new_tab(url));
    }
}

/// Every keyboard shortcut, keys in key caps.
fn shortcuts_block(ui: &mut egui::Ui) {
    let font = FontId::monospace(12.0);
    let list = crate::session::shortcut_list();
    let key_w = list
        .iter()
        .map(|(k, _)| widgets::text_width(ui, k, font.clone()) + 16.0)
        .fold(0.0f32, f32::max)
        .min(ui.available_width() * 0.42);
    for (k, d) in &list {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 14.0;
            let (r, _) = ui.allocate_exact_size(vec2(key_w, 26.0), Sense::hover());
            let kw = widgets::text_width(ui, k, font.clone()) + 14.0;
            let cap = Rect::from_min_size(pos2(r.left(), r.top() + 2.0), vec2(kw.min(key_w), 22.0));
            ui.painter().rect(
                cap,
                CornerRadius::same(5),
                theme::BG,
                Stroke::new(1.0, theme::BORDER_STRONG),
                StrokeKind::Inside,
            );
            ui.painter().text(cap.center(), Align2::CENTER_CENTER, k, font.clone(), theme::TEXT);
            ui.label(RichText::new(d).size(13.0).color(theme::TEXT_2));
        });
        ui.add_space(4.0);
    }
}

/// "Whole program" or "10M instructions".
fn limit_label(n: u64) -> String {
    if n == 0 {
        "The whole program".to_string()
    } else {
        format!("Stop after {} instructions", widgets::fmt_count(n).replace(".00", "").replace(".0K", "K"))
    }
}

/// "200,000 lines (default)".
fn count_label(n: usize, what: &str, default: usize) -> String {
    format!("{} {what}{}", fmt_sep(n as u64), if n == default { " (default)" } else { "" })
}

/// A path with the home folder shown as `~`.
fn short_path(p: &str) -> String {
    let home = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).unwrap_or_default();
    if !home.is_empty() && Path::new(p).starts_with(&home) {
        format!("~{}", &p[home.len()..])
    } else {
        p.to_string()
    }
}

/// The simpipe home shown in screenshots.
fn sample_home() -> &'static str {
    if cfg!(windows) {
        r"C:\Users\you\AppData\Roaming\simpipe"
    } else if cfg!(target_os = "macos") {
        "/Users/you/Library/Application Support/simpipe"
    } else {
        "/home/you/.local/share/simpipe"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layout_lists_every_setting_once_in_its_section() {
        let mut seen = Vec::new();
        for (s, groups) in LAYOUT {
            for (_, keys) in *groups {
                for k in *keys {
                    assert_eq!(settings::item(k).section, *s, "{k} is listed under {s:?}");
                    seen.push(*k);
                }
            }
        }
        for i in settings::ITEMS {
            assert_eq!(seen.iter().filter(|k| **k == i.key).count(), 1, "{}", i.key);
        }
        assert_eq!(LAYOUT.len(), Section::ALL.len());
    }

    #[test]
    fn labels_read_well() {
        assert_eq!(limit_label(0), "The whole program");
        assert_eq!(limit_label(10_000_000), "Stop after 10M instructions");
        assert_eq!(limit_label(1_000_000_000), "Stop after 1G instructions");
        assert_eq!(count_label(200_000, "lines", 200_000), "200,000 lines (default)");
        assert_eq!(count_label(5, "files", 12), "5 files");
    }
}
