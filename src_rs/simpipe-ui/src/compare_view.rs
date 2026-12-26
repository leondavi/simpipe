//! The Compare tab: two CPU runs side by side (see [`crate::compare`]).

use std::path::Path;

use eframe::egui::{self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Rect, RichText, Sense, Stroke};
use egui_plot::{Corner, Legend, Line};

use crate::app::{App, Level};
use crate::compare::{self, Base, Run, Runner, SeriesKind, Verdict};
use crate::export::{self, rgb};
use crate::session::RecentKind;
use crate::svg;
use crate::theme;
use crate::widgets::{self, fmt_sep, section_help, Icon, Kind};

/// Colours of A and B everywhere in the tab.
pub const COLOR: [Color32; 2] = [theme::SERIES[0], theme::SERIES[1]];
const NAME: [&str; 2] = ["A", "B"];

pub struct CompareState {
    pub runs: [Option<Run>; 2],
    pub base: [Base; 2],
    pub overrides: [String; 2],
    /// Instruction limit of the two-configuration runs (0 = whole program).
    pub max_insts: u64,
    pub runner: Option<Runner>,
    /// The sides the last Stop abandoned before they finished.
    pub stopped: Vec<usize>,
    pub errors: [Option<String>; 2],
    /// Time series against committed instructions (else cycles).
    pub by_insts: bool,
    pub series: SeriesKind,
    /// Plot a moving average (interval samples are noisy).
    pub smooth: bool,
}

impl Default for CompareState {
    fn default() -> Self {
        CompareState {
            runs: [None, None],
            base: [Base::Current, Base::Preset("ooo-small".into())],
            overrides: [String::new(), String::new()],
            max_insts: 2_000_000,
            runner: None,
            stopped: Vec::new(),
            errors: [None, None],
            by_insts: true,
            series: SeriesKind::Ipc,
            smooth: true,
        }
    }
}

impl CompareState {
    pub fn busy(&self) -> bool {
        self.runner.as_ref().is_some_and(|r| r.busy())
    }
}

impl App {
    /// Stop the A/B runs, if any: their threads end within a step and
    /// what they had not finished is discarded. `why`, when given, is
    /// logged with it (another program loaded, the app closing).
    pub(crate) fn compare_stop(&mut self, why: Option<&str>) {
        if self.compare.runner.is_none() {
            return;
        }
        // Results that came in before the stop still count.
        self.compare_poll();
        let Some(mut r) = self.compare.runner.take() else { return };
        let left = r.cancel();
        if left.is_empty() {
            return;
        }
        let names = left.iter().map(|&i| NAME[i]).collect::<Vec<_>>().join(" and ");
        let why = why.map(|w| format!(" ({w})")).unwrap_or_default();
        self.log(Level::Info, format!("comparison stopped{why}: {names} did not finish"));
        self.compare.stopped = left;
    }

    /// Collect finished A/B runs; call once per frame.
    pub(crate) fn compare_poll(&mut self) {
        let Some(r) = self.compare.runner.as_mut() else { return };
        let labels = r.labels.clone();
        for (i, res) in r.poll() {
            match res {
                Ok(st) => {
                    let origin = format!("{} on {}", self.program_name, labels[i]);
                    self.compare.runs[i] = Some(Run::new(labels[i].clone(), origin, st));
                    self.compare.errors[i] = None;
                }
                Err(e) => {
                    self.compare.errors[i] = Some(e.clone());
                    self.log(Level::Error, format!("compare run {}: {e}", NAME[i]));
                }
            }
        }
        if !self.compare.busy() {
            self.compare.runner = None;
        }
    }

    /// Load a statistics JSON into side `side`, or the first empty side
    /// (B when both are filled), and show the Compare tab.
    pub(crate) fn compare_load_file(&mut self, p: &Path, side: Option<usize>) {
        let side = side.unwrap_or_else(|| self.compare.runs.iter().position(|r| r.is_none()).unwrap_or(1));
        let label = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| NAME[side].into());
        match compare::load_run(p, &label) {
            Ok(r) => {
                self.compare.runs[side] = Some(r);
                self.compare.errors[side] = None;
                self.note_recent(p, RecentKind::Results);
            }
            Err(e) => {
                self.compare.errors[side] = Some(e.clone());
                self.log(Level::Error, e);
            }
        }
        self.mode = crate::app::Mode::Cpu;
        self.tab = crate::app::Tab::Compare;
    }

    fn compare_pick_file(&mut self, side: usize) {
        if let Some(p) = crate::dialogs::FileDialog::new()
            .set_title(format!("Load run {} (statistics JSON)", NAME[side]))
            .add_filter("Statistics JSON", &["json"])
            .pick_file()
        {
            self.compare_load_file(&p, Some(side));
        }
    }

    fn compare_use_current(&mut self, side: usize) {
        let Some(s) = self.snap.as_ref().filter(|s| s.stats.cycles > 0) else {
            self.toast(Level::Info, "Run a program first.");
            return;
        };
        let partial = if s.done { String::new() } else { format!(", at cycle {}", fmt_sep(s.cycle)) };
        let label = format!("{} ({})", self.preset, if s.done { "run" } else { "partial" });
        let origin = format!("{} on {}{partial}", self.program_name, self.preset);
        self.compare.runs[side] = Some(Run::new(label, origin, s.stats.clone()));
        self.compare.errors[side] = None;
    }

    /// Run the loaded program on the two configurations.
    pub(crate) fn compare_start(&mut self) {
        let Some(src) = self.source.clone() else {
            self.toast(Level::Info, "Load a program first: the comparison runs it on both configurations.");
            return;
        };
        let cur = match self.cpu_cfg() {
            Ok(c) => c,
            Err(e) => return self.log(Level::Error, e),
        };
        let c = &self.compare;
        let mut cfgs = Vec::new();
        for (i, name) in NAME.iter().enumerate() {
            match compare::build_config(&c.base[i], &c.overrides[i], &cur, c.max_insts) {
                Ok(cfg) => cfgs.push(cfg),
                Err(e) => {
                    self.compare.errors[i] = Some(e.clone());
                    self.log(Level::Error, format!("configuration {name}: {e}"));
                    return;
                }
            }
        }
        let labels = [0, 1].map(|i| {
            let o = self.compare.overrides[i].trim();
            let base = match &self.compare.base[i] {
                Base::Current => self.preset.clone(),
                b => b.label(),
            };
            if o.is_empty() {
                base
            } else {
                format!("{base}, {o}")
            }
        });
        let cfgs: [simpipe_core::config::SimConfig; 2] = match cfgs.try_into() {
            Ok(c) => c,
            Err(_) => return,
        };
        self.compare.errors = [None, None];
        self.compare.stopped.clear();
        self.compare.runner = Some(Runner::start(src, cfgs, labels));
        self.log(Level::Info, format!("comparing {} on two configurations", self.program_name));
    }

    fn compare_export_csv(&mut self, rows: &[compare::Delta]) {
        let (Some(a), Some(b)) = (&self.compare.runs[0], &self.compare.runs[1]) else { return };
        let text = compare::csv(a, b, rows);
        if let Some(p) = crate::dialogs::FileDialog::new()
            .set_title("Export the comparison (CSV)")
            .add_filter("CSV", &["csv"])
            .set_file_name("comparison.csv")
            .save_file()
        {
            match std::fs::write(&p, text) {
                Ok(_) => self.log(Level::Info, format!("comparison saved to {}", p.display())),
                Err(e) => self.log(Level::Error, format!("{}: {e}", p.display())),
            }
        }
    }

    pub(crate) fn compare_tab(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            self.compare_sources(ui);
            ui.add_space(12.0);
            let runs: Vec<&Run> = self.compare.runs.iter().flatten().collect();
            if runs.is_empty() {
                theme::card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.vertical_centered(|ui| {
                        ui.add_space(16.0);
                        widgets::icon(ui, Icon::Sliders, 28.0, theme::TEXT_3);
                        ui.label(theme::h("Nothing to compare yet"));
                        ui.label(theme::hint(
                            "Run the loaded program on two configurations, load two statistics files \
                             (simpipe run --json, or Export statistics), or take the current run as A or B.",
                        ));
                        ui.add_space(16.0);
                    });
                });
                return;
            }
            self.compare_body(ui);
        });
    }

    /// The A and B columns: where each run comes from.
    fn compare_sources(&mut self, ui: &mut egui::Ui) {
        let mut act: Option<(usize, u8)> = None;
        let mut run = false;
        let mut stop = false;
        let mut swap = false;
        let has_source = self.source.is_some();
        let busy = self.compare.busy();
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            section_help(
                ui,
                "Compare two runs (A/B)",
                "Each side is a statistics file, the current run, or the loaded program run on a configuration \
                 (a preset, the configuration in the left panel or a file, with optional key=value overrides). \
                 Differences are B minus A; green marks an improvement, red a regression.",
            );
            ui.columns(2, |cols| {
                for (i, col) in cols.iter_mut().enumerate() {
                    self.compare_side(col, i, &mut act);
                }
            });
            ui.add_space(8.0);
            // The controls wrap as groups on a narrow window; the status
            // line moves below them when it does not fit beside them.
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.y = 6.0;
                widgets::wrap_group(ui, "compare_run", |ui| {
                    if busy {
                        if widgets::button_sized(ui, Some(Icon::Close), "Stop", Kind::Secondary, 32.0)
                            .on_hover_text("Stop both runs; what they have not finished is discarded")
                            .clicked()
                        {
                            stop = true;
                        }
                        return;
                    }
                    ui.add_enabled_ui(has_source, |ui| {
                        if widgets::button_sized(ui, Some(Icon::Play), "Run A and B", Kind::Run, 32.0)
                            .on_hover_text("Run the loaded program on both configurations, in parallel")
                            .on_disabled_hover_text("Load a program first")
                            .clicked()
                        {
                            run = true;
                        }
                    });
                });
                widgets::wrap_group(ui, "compare_limit", |ui| {
                    ui.label(theme::dim("Instruction limit"));
                    ui.add(
                        egui::DragValue::new(&mut self.compare.max_insts)
                            .speed(10_000.0)
                            .custom_formatter(|v, _| fmt_sep(v.max(0.0) as u64))
                            .custom_parser(|t| t.replace([',', '_', ' '], "").parse::<f64>().ok())
                            .suffix(" insts"),
                    )
                    .on_hover_text("0 runs the whole program");
                });
                widgets::wrap_group(ui, "compare_swap", |ui| {
                    if widgets::button(ui, None, "Swap A and B", Kind::Ghost).clicked() {
                        swap = true;
                    }
                });
                let status = if busy {
                    let left: Vec<&str> = self
                        .compare
                        .runner
                        .as_ref()
                        .map(|r| (0..2).filter(|i| r.pending[*i]).map(|i| NAME[i]).collect())
                        .unwrap_or_default();
                    format!("running {}", left.join(" and "))
                } else if !self.compare.stopped.is_empty() {
                    let names: Vec<&str> = self.compare.stopped.iter().map(|&i| NAME[i]).collect();
                    format!("Stopped: {} did not finish", names.join(" and "))
                } else if !has_source {
                    format!("Load a program to run it on both ({} to import one).", crate::session::sc("O"))
                } else {
                    format!("Program: {}", self.program_name)
                };
                let spinner = if busy { 24.0 } else { 0.0 };
                let need = widgets::text_width(ui, &status, egui::TextStyle::Body.resolve(ui.style())) + spinner;
                if need > ui.available_size_before_wrap().x {
                    ui.end_row();
                }
                if busy {
                    ui.add(egui::Spinner::new().size(16.0).color(theme::ACCENT));
                }
                ui.add(egui::Label::new(theme::hint(status)).truncate());
            });
        });
        if run {
            self.compare_start();
        }
        if stop {
            self.compare_stop(None);
        }
        if swap {
            self.compare.runs.swap(0, 1);
            self.compare.base.swap(0, 1);
            self.compare.overrides.swap(0, 1);
            self.compare.errors.swap(0, 1);
        }
        match act {
            Some((i, 1)) => self.compare_pick_file(i),
            Some((i, 2)) => self.compare_use_current(i),
            Some((i, 3)) => {
                self.compare.runs[i] = None;
                self.compare.errors[i] = None;
            }
            Some((i, 4)) => {
                if let Some(p) = crate::dialogs::FileDialog::new()
                    .set_title("Configuration file")
                    .add_filter("Config", &["json", "toml"])
                    .pick_file()
                {
                    self.compare.base[i] = Base::File(p.to_string_lossy().into_owned());
                }
            }
            _ => {}
        }
    }

    /// One side: its run (or error), how to fill it, and its configuration.
    fn compare_side(&mut self, ui: &mut egui::Ui, i: usize, act: &mut Option<(usize, u8)>) {
        let has_snap = self.snap.as_ref().is_some_and(|s| s.stats.cycles > 0);
        egui::Frame::new()
            .fill(theme::BG)
            .stroke(Stroke::new(1.0, theme::mix(theme::BORDER, COLOR[i], 0.35)))
            .corner_radius(8)
            .inner_margin(egui::Margin::same(10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let (t, c) = match (&self.compare.runs[i], &self.compare.errors[i]) {
                    (_, Some(e)) => (e.clone(), theme::ERROR),
                    (Some(r), None) => (r.label.clone(), theme::TEXT),
                    (None, None) => ("empty".to_string(), theme::TEXT_3),
                };
                let tip = self.compare.runs[i].as_ref().map(|r| r.origin.clone()).unwrap_or_else(|| t.clone());
                let filled = self.compare.runs[i].is_some();
                // The buttons share the name's row when there is room (about
                // 300 points), else they get a row of their own.
                let wide = ui.available_width() > 470.0;
                let buttons = |ui: &mut egui::Ui, act: &mut Option<(usize, u8)>| {
                    if filled && widgets::icon_button(ui, Icon::Close, &format!("Clear {}", NAME[i])).clicked() {
                        *act = Some((i, 3));
                    }
                    ui.add_enabled_ui(has_snap, |ui| {
                        if widgets::button(ui, None, if wide { "Use current run" } else { "Current run" }, Kind::Ghost)
                            .on_hover_text("The statistics of the run on screen")
                            .on_disabled_hover_text("Run a program first")
                            .clicked()
                        {
                            *act = Some((i, 2));
                        }
                    });
                    if widgets::button(ui, Some(Icon::Open), "Load JSON...", Kind::Secondary)
                        .on_hover_text("A statistics file: simpipe run --json, or Export statistics")
                        .clicked()
                    {
                        *act = Some((i, 1));
                    }
                };
                ui.horizontal(|ui| {
                    side_badge(ui, i);
                    let room = if wide { ui.available_width() - 300.0 } else { ui.available_width() };
                    ui.allocate_ui_with_layout(
                        vec2(room, 22.0),
                        egui::Layout::left_to_right(egui::Align::Center),
                        |ui| {
                            ui.add(egui::Label::new(RichText::new(&t).family(theme::semibold()).color(c)).truncate())
                                .on_hover_text(tip);
                        },
                    );
                    if wide {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| buttons(ui, act));
                    }
                });
                if !wide {
                    ui.add_space(2.0);
                    let row = vec2(ui.available_width(), 28.0);
                    ui.allocate_ui_with_layout(row, egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        buttons(ui, act)
                    });
                }
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let cur = self.compare.base[i].clone();
                    let w = (ui.available_width() * 0.42).clamp(150.0, 260.0);
                    egui::ComboBox::from_id_salt(("cmp_base", i))
                        .selected_text(cur.label())
                        .width(w)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.compare.base[i], Base::Current, "Current configuration");
                            for (n, _) in simpipe_core::config::PRESETS {
                                ui.selectable_value(&mut self.compare.base[i], Base::Preset(n.to_string()), *n);
                            }
                            if ui.selectable_label(matches!(cur, Base::File(_)), "Configuration file...").clicked() {
                                *act = Some((i, 4));
                            }
                        })
                        .response
                        .on_hover_text(format!("The machine {} runs on (Run A and B)", NAME[i]));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.compare.overrides[i])
                            .hint_text("overrides: key=value, ...")
                            .desired_width(ui.available_width()),
                    )
                    .on_hover_text("Changes on top of the configuration, e.g. ooo.rob_size=64, mem.l1d.size_kb=16");
                });
            });
    }

    fn compare_body(&mut self, ui: &mut egui::Ui) {
        let ma = self.compare.runs[0].as_ref().map(|r| r.metrics()).unwrap_or_default();
        let mb = self.compare.runs[1].as_ref().map(|r| r.metrics()).unwrap_or_default();
        let rows = compare::deltas(&ma, &mb);
        if let Some(s) = compare::summary(&ma, &mb) {
            let c = if s.insts_differ {
                theme::WARN
            } else if s.speedup > 1.0 + 1e-9 {
                theme::SUCCESS
            } else if s.speedup < 1.0 - 1e-9 {
                theme::ERROR
            } else {
                theme::TEXT
            };
            egui::Frame::new()
                .fill(theme::mix(theme::BG, c, 0.08))
                .stroke(Stroke::new(1.0, theme::mix(theme::BG, c, 0.35)))
                .corner_radius(8)
                .inner_margin(egui::Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        widgets::icon(ui, if s.insts_differ { Icon::Warn } else { Icon::Info }, 15.0, c);
                        ui.label(RichText::new(s.text()).family(theme::semibold()).color(c));
                    });
                });
            ui.add_space(10.0);
        }
        let w = ui.available_width();
        let two = w > 1000.0;
        let lw = if two { (w * 0.54).floor() } else { w };
        let rw = if two { w - lw - 14.0 } else { w };
        let mut csv = false;
        let table = |ui: &mut egui::Ui, me: &App, csv: &mut bool| {
            theme::card_frame().show(ui, |ui| {
                ui.set_width(lw - 30.0);
                ui.horizontal(|ui| {
                    ui.label(theme::h("Key statistics"));
                    ui.label(theme::hint("B - A; all cores"));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let both = me.compare.runs.iter().all(|r| r.is_some());
                        ui.add_enabled_ui(both, |ui| {
                            if widgets::icon_button(ui, Icon::Export, "Export the table as CSV").clicked() {
                                *csv = true;
                            }
                        });
                    });
                });
                ui.add_space(4.0);
                delta_table(ui, &rows, lw - 30.0);
            });
        };
        if two {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 14.0;
                ui.vertical(|ui| {
                    ui.set_width(lw);
                    table(ui, self, &mut csv);
                });
                ui.vertical(|ui| {
                    ui.set_width(rw);
                    self.compare_charts(ui, rw);
                });
            });
        } else {
            table(ui, self, &mut csv);
            ui.add_space(12.0);
            self.compare_charts(ui, rw);
        }
        if csv {
            self.compare_export_csv(&rows);
        }
    }

    /// Top-down bars of A and B, and the overlaid time series.
    fn compare_charts(&mut self, ui: &mut egui::Ui, w: f32) {
        let runs = [self.compare.runs[0].as_ref(), self.compare.runs[1].as_ref()];
        let kind = self.compare.series;
        let by_insts = self.compare.by_insts;
        let smooth = self.compare.smooth;
        let mut chart = svg::Chart::new(
            format!("{} over time{}", kind.label(), if smooth { " (moving average)" } else { "" }),
            if by_insts { "committed instructions" } else { "cycles" },
            kind.label(),
        );
        for (i, r) in runs.iter().enumerate() {
            if let Some(r) = r {
                let mut pts = compare::series(&r.stats, kind, by_insts);
                if smooth {
                    pts = compare::smooth(&pts, compare::smooth_window(pts.len()));
                }
                if pts.len() >= 2 {
                    let s = svg::Series::new(format!("{}: {}", NAME[i], r.label), rgb(COLOR[i]), pts);
                    chart.series.push(if i == 1 { s.dashed() } else { s });
                }
            }
        }
        let id = "compare_series";
        let mut pick = None;
        theme::card_frame().show(ui, |ui| {
            ui.set_width(w - 30.0);
            // The export menu keeps the top-right corner; the controls take
            // the rest of the row and wrap as groups when it is narrow.
            ui.horizontal_top(|ui| {
                let menu_w = 28.0;
                let controls_w = ui.available_width() - menu_w - ui.spacing().item_spacing.x;
                let wrap = egui::Layout::left_to_right(egui::Align::Center).with_main_wrap(true);
                ui.allocate_ui_with_layout(egui::vec2(controls_w, 0.0), wrap, |ui| {
                    ui.set_width(controls_w);
                    ui.spacing_mut().item_spacing.y = 6.0;
                    widgets::wrap_group(ui, "cmp_series_pick", |ui| {
                        ui.label(theme::h("Over time"));
                        egui::ComboBox::from_id_salt("cmp_series").selected_text(kind.label()).show_ui(ui, |ui| {
                            for k in SeriesKind::ALL {
                                ui.selectable_value(&mut self.compare.series, k, k.label());
                            }
                        });
                    });
                    widgets::wrap_group(ui, "cmp_series_x", |ui| {
                        let sel = usize::from(!self.compare.by_insts);
                        if let Some(i) = widgets::segmented(ui, "cmp_x", &["Instructions", "Cycles"], sel, 26.0) {
                            self.compare.by_insts = i == 0;
                        }
                    });
                    widgets::wrap_group(ui, "cmp_series_smooth", |ui| {
                        ui.checkbox(&mut self.compare.smooth, "Smooth").on_hover_text(
                            "A moving average over about 5% of the run (the samples are short intervals)",
                        );
                    });
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                    pick = export::plot_menu(ui, id);
                });
            });
            ui.add_space(4.0);
            if chart.series.is_empty() {
                ui.label(theme::hint("Neither run has periodic samples (sim.sample_interval was 0)."));
                return;
            }
            let missing: Vec<&str> = (0..2)
                .filter(|i| runs[*i].is_some() && !chart.series.iter().any(|s| s.name.starts_with(NAME[*i])))
                .map(|i| NAME[i])
                .collect();
            let resp = crate::views::time_plot(&format!("cmp_plot_{}_{}_{}", by_insts, smooth, kind.label()), 230.0)
                .legend(Legend::default().position(Corner::RightBottom).background_alpha(0.85))
                .show(ui, |p| {
                    for (k, s) in chart.series.iter().enumerate() {
                        let i = if s.name.starts_with('A') { 0 } else { 1 };
                        let mut l = Line::new(s.name.clone(), s.points.clone()).color(COLOR[i]).width(1.8);
                        if k > 0 && i == 1 {
                            l = l.style(egui_plot::LineStyle::dashed_loose());
                        }
                        p.line(l);
                    }
                });
            self.export.note(id, resp.response.rect);
            if !missing.is_empty() {
                ui.label(theme::hint(format!("{} has no periodic samples.", missing.join(" and "))));
            }
        });
        if let Some(k) = pick {
            if !chart.series.is_empty() {
                self.export_plot(k, id, chart);
            }
        }
        ui.add_space(12.0);
        let runs = [self.compare.runs[0].as_ref(), self.compare.runs[1].as_ref()];
        theme::card_frame().show(ui, |ui| {
            ui.set_width(w - 30.0);
            section_help(
                ui,
                "Top-down breakdown",
                "Where the dispatch slots went in each run (top-down method, level 1/2, all cores).",
            );
            let mut any = false;
            for (i, r) in runs.iter().enumerate() {
                let Some(r) = r else { continue };
                let td = r.stats.all_cores().topdown;
                if td.slots == 0 {
                    continue;
                }
                any = true;
                topdown_row(
                    ui,
                    i,
                    &[
                        ("Retiring", td.retiring as f64, theme::TOPDOWN[0]),
                        ("Bad speculation", td.bad_speculation as f64, theme::TOPDOWN[1]),
                        ("Frontend", td.frontend_bound as f64, theme::TOPDOWN[2]),
                        ("Backend memory", td.backend_memory as f64, theme::TOPDOWN[3]),
                        ("Backend core", td.backend_core as f64, theme::TOPDOWN[4]),
                    ],
                );
            }
            if any {
                ui.add_space(2.0);
                ui.horizontal_wrapped(|ui| {
                    for (k, n) in
                        ["Retiring", "Bad speculation", "Frontend", "Backend memory", "Backend core"].iter().enumerate()
                    {
                        let (r, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
                        ui.painter().rect_filled(r, CornerRadius::same(3), theme::TOPDOWN[k]);
                        ui.label(theme::hint(*n));
                        ui.add_space(6.0);
                    }
                });
            } else {
                ui.label(theme::hint("No top-down data in these runs."));
            }
        });
    }
}

fn side_badge(ui: &mut egui::Ui, i: usize) {
    let (r, _) = ui.allocate_exact_size(vec2(22.0, 20.0), Sense::hover());
    ui.painter().rect_filled(r, CornerRadius::same(5), theme::mix(theme::CARD, COLOR[i], 0.85));
    ui.painter().text(
        r.center(),
        Align2::CENTER_CENTER,
        NAME[i],
        FontId::new(12.0, theme::semibold()),
        theme::ON_LIGHT,
    );
}

/// One labelled stacked bar of top-down fractions.
fn topdown_row(ui: &mut egui::Ui, i: usize, parts: &[(&str, f64, Color32)]) {
    let total: f64 = parts.iter().map(|p| p.1).sum::<f64>().max(1e-12);
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 26.0), Sense::hover());
    let p = ui.painter();
    let badge = Rect::from_min_size(rect.min + vec2(0.0, 3.0), vec2(22.0, 20.0));
    p.rect_filled(badge, CornerRadius::same(5), theme::mix(theme::CARD, COLOR[i], 0.85));
    p.text(badge.center(), Align2::CENTER_CENTER, NAME[i], FontId::new(12.0, theme::semibold()), theme::ON_LIGHT);
    let bar = Rect::from_min_max(pos2(rect.left() + 32.0, rect.top()), rect.max);
    p.rect_filled(bar, CornerRadius::same(5), theme::BG);
    let mut x = bar.left();
    let mut hover = String::new();
    for (name, v, c) in parts {
        let fw = (v / total) as f32 * bar.width();
        if fw <= 0.0 {
            continue;
        }
        let seg = Rect::from_min_max(pos2(x, bar.top()), pos2(x + fw, bar.bottom()));
        p.rect_filled(seg, CornerRadius::ZERO, *c);
        let pct = v / total * 100.0;
        if fw > 40.0 {
            p.text(
                seg.center(),
                Align2::CENTER_CENTER,
                format!("{pct:.0}%"),
                FontId::new(11.5, theme::semibold()),
                theme::ON_LIGHT,
            );
        }
        hover.push_str(&format!("{name}: {pct:.1}%\n"));
        x += fw;
    }
    resp.on_hover_text(hover.trim_end().to_string());
    ui.add_space(4.0);
}

/// The comparison table: metric, A, B, difference and relative change,
/// grouped, with improvements in green and regressions in red.
fn delta_table(ui: &mut egui::Ui, rows: &[compare::Delta], w: f32) {
    let metric_w = (w * 0.30).max(150.0);
    let col = ((w - metric_w) / 4.0).max(70.0);
    let row_h = 22.0;
    let mono = FontId::monospace(12.0);
    let mut group = "";
    let header = |ui: &mut egui::Ui| {
        let (r, _) = ui.allocate_exact_size(vec2(w, row_h), Sense::hover());
        let p = ui.painter();
        let f = FontId::new(10.5, theme::semibold());
        p.text(pos2(r.left(), r.center().y), Align2::LEFT_CENTER, "METRIC", f.clone(), theme::TEXT_3);
        for (k, (t, c)) in
            [("A", COLOR[0]), ("B", COLOR[1]), ("B - A", theme::TEXT_3), ("CHANGE", theme::TEXT_3)].iter().enumerate()
        {
            let x = r.left() + metric_w + col * (k as f32 + 1.0);
            p.text(pos2(x - 6.0, r.center().y), Align2::RIGHT_CENTER, *t, f.clone(), *c);
        }
    };
    header(ui);
    for d in rows {
        if d.group != group {
            group = d.group;
            ui.add_space(4.0);
            let (r, _) = ui.allocate_exact_size(vec2(w, 18.0), Sense::hover());
            ui.painter().text(
                pos2(r.left(), r.center().y),
                Align2::LEFT_CENTER,
                d.group,
                FontId::new(11.5, theme::semibold()),
                theme::ACCENT,
            );
            ui.painter().line_segment([r.left_bottom(), r.right_bottom()], Stroke::new(1.0, theme::BORDER));
        }
        let (r, resp) = ui.allocate_exact_size(vec2(w, row_h), Sense::hover());
        let p = ui.painter();
        if resp.hovered() {
            p.rect_filled(r.expand2(vec2(4.0, 0.0)), CornerRadius::same(4), theme::RAISED);
        }
        p.text(pos2(r.left(), r.center().y), Align2::LEFT_CENTER, &d.label, FontId::proportional(12.5), theme::TEXT_2);
        let vc = match d.verdict {
            Verdict::Better => theme::SUCCESS,
            Verdict::Worse => theme::ERROR,
            Verdict::Same | Verdict::NotRated => theme::TEXT_2,
        };
        let cells = [
            (d.a.map(|v| compare::fmt_value(v, d.unit)), theme::TEXT),
            (d.b.map(|v| compare::fmt_value(v, d.unit)), theme::TEXT),
            (d.diff.map(|v| compare::fmt_diff(v, d.unit)), vc),
            (d.rel.map(compare::fmt_rel), vc),
        ];
        for (k, (t, c)) in cells.iter().enumerate() {
            let x = r.left() + metric_w + col * (k as f32 + 1.0);
            let t = t.clone().unwrap_or_else(|| "-".into());
            p.text(pos2(x - 6.0, r.center().y), Align2::RIGHT_CENTER, t, mono.clone(), *c);
        }
        let tip = match d.verdict {
            Verdict::Better => "B is better",
            Verdict::Worse => "B is worse",
            Verdict::Same => "No change",
            Verdict::NotRated => "Not rated (describes the run, or missing on one side)",
        };
        resp.on_hover_text(format!("{}: {tip}", d.label));
    }
}
