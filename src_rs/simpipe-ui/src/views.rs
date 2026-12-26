//! CPU-mode tabs: dashboard, pipeline, code, registers, memory, console, sweep.

use std::collections::HashMap;

use eframe::egui::{
    self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Margin, Rect, RichText, Sense, Stroke, StrokeKind,
};
use egui_plot::{Corner, Legend, Line, Plot, Points};

use crate::app::{App, Level, Tab};
use crate::theme;
use crate::widgets::{
    self, bar_list, fmt_count, fmt_sep, kpi_grid, section, section_help, stacked_bar, Icon, Kind, Kpi,
};
use crate::worker::Cmd;

pub(crate) fn empty_state(ui: &mut egui::Ui, title: &str, msg: &str) -> bool {
    let mut go = false;
    ui.add_space(70.0);
    ui.vertical_centered(|ui| {
        widgets::icon(ui, Icon::Cpu, 34.0, theme::TEXT_3);
        ui.add_space(8.0);
        ui.label(theme::h1(title));
        ui.label(theme::dim(msg));
        ui.add_space(10.0);
        go = widgets::button_sized(ui, Some(Icon::Play), "Browse examples", Kind::Primary, 34.0).clicked();
    });
    go
}

/// A plotted sample field: name, unit, colour and the value of a sample.
type SampleSeries = (&'static str, &'static str, Color32, fn(&simpipe_core::stats::Sample) -> f64);

/// (cycle, value) of every sample.
fn sample_points(samples: &[simpipe_core::stats::Sample], f: fn(&simpipe_core::stats::Sample) -> f64) -> Vec<[f64; 2]> {
    samples.iter().map(|s| [s.cycle as f64, f(s)]).collect()
}

/// The Dashboard's time series: interval and cumulative IPC, then the
/// memory and speculation plots (L1D miss rate, branch MPKI, ROB occupancy).
const DASH_SERIES: [fn(&simpipe_core::stats::Sample) -> f64; 5] = [
    |s| s.ipc,
    |s| s.insts as f64 / s.cycle.max(1) as f64,
    |s| s.l1d_miss_rate * 100.0,
    |s| s.branch_mpki,
    |s| s.rob_occupancy,
];

/// [`DASH_SERIES`] of a snapshot, decimated to about
/// [`widgets::PLOT_POINTS`] points each (minimum and maximum per bucket),
/// computed once per snapshot rather than every frame.
fn dash_series(ui: &egui::Ui, snap: &std::sync::Arc<crate::worker::Snapshot>) -> std::sync::Arc<Vec<Vec<[f64; 2]>>> {
    let samples = &snap.stats.samples;
    let key = (samples.len(), samples.last().map(|s| s.cycle));
    widgets::derived(ui.ctx(), egui::Id::unique("dash_series"), snap, key, |snap| {
        DASH_SERIES
            .iter()
            .map(|&f| widgets::decimate(&sample_points(&snap.stats.samples, f), widgets::PLOT_POINTS))
            .collect()
    })
}

/// Busy fraction of a functional-unit pool of `count` units per core:
/// `busy` sums every core's busy cycles, so it is divided by every core's
/// cycles (the run's cycles with one core).
pub(crate) fn fu_utilization(busy: u64, count: f64, st: &simpipe_core::stats::SimStats) -> f64 {
    let core_cycles: u64 = if st.cores.len() > 1 { st.cores.iter().map(|c| c.cycles).sum() } else { st.cycles };
    busy as f64 / (core_cycles.max(1) as f64 * count.max(1.0))
}

/// Y-axis grid lines at "nice" values (1, 2, 2.5 or 5 times a power of
/// ten) at least 30 points apart, so even a short plot labels two or three
/// values instead of only 0.
pub(crate) fn nice_grid(input: egui_plot::GridInput) -> Vec<egui_plot::GridMark> {
    let (lo, hi) = input.bounds;
    // `base_step_size` is the value of egui_plot's minimum grid spacing (8 points).
    let min_step = input.base_step_size / 8.0 * 30.0;
    if !(min_step.is_finite() && min_step > 0.0 && hi > lo) {
        return Vec::new();
    }
    let mag = 10f64.powf(min_step.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0].iter().map(|m| m * mag).find(|s| *s >= min_step).unwrap_or(10.0 * mag);
    let mut out = Vec::new();
    let mut k = (lo / step).ceil();
    while k * step <= hi + step * 1e-9 && out.len() < 64 {
        // + 0.0 turns -0 into 0.
        out.push(egui_plot::GridMark { value: k * step + 0.0, step_size: step });
        k += 1.0;
    }
    out
}

/// A styled time-series plot with dark background and linked x axis.
pub(crate) fn time_plot(id: &str, h: f32) -> Plot<'static> {
    Plot::new(id.to_string())
        .y_grid_spacer(nice_grid)
        .height(h)
        .show_background(true)
        .allow_scroll(false)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_boxed_zoom(false)
        .include_y(0.0)
        .x_axis_formatter(|m, _| widgets::fmt_axis(m.value))
        .y_axis_min_width(36.0)
}

impl App {
    /// The hardware-thread picker of the Registers and Code tabs (with
    /// several hardware threads): the snapshot's thread, the others in a
    /// menu. The Cores tab selects one too.
    fn context_picker(&mut self, ui: &mut egui::Ui, snap: &crate::worker::Snapshot) {
        let cs = &snap.cores;
        let total: usize = cs.cores.iter().map(|c| c.contexts.len()).sum();
        let (core, thread) = snap.ctx;
        let name = |core: usize, thread: usize, threads: usize| {
            if threads > 1 {
                format!("Core {core} \u{b7} thread {thread}")
            } else {
                format!("Core {core}")
            }
        };
        let threads_of = |k: usize| cs.cores.get(k).map(|c| c.contexts.len()).unwrap_or(1);
        if total <= 1 {
            return;
        }
        let mut pick = None;
        egui::ComboBox::from_id_salt("ctx_pick")
            .selected_text(name(core, thread, threads_of(core)))
            .width(140.0)
            .height(360.0)
            .show_ui(ui, |ui| {
                for c in &cs.cores {
                    for (t, h) in c.contexts.iter().enumerate() {
                        let k = c.core as usize;
                        let sel = (k, t) == (core, thread);
                        let (col, state) = crate::cores_widgets::thread_state_style(h.state);
                        let r = ui.add(
                            egui::Button::selectable(sel, name(k, t, c.contexts.len()))
                                .shortcut_text(RichText::new(state).size(11.0).color(col)),
                        );
                        if r.clicked() {
                            pick = Some((k, t));
                        }
                    }
                }
            })
            .response
            .on_hover_text("The hardware thread shown (also chosen on the Cores tab)");
        if let Some((k, t)) = pick {
            self.select_context(k, t);
        }
    }

    fn go_home_if(&mut self, go: bool) {
        if go {
            self.tab = Tab::Home;
        }
    }

    pub(crate) fn dashboard(&mut self, ui: &mut egui::Ui) {
        let Some(snap) = self.snap.clone() else {
            let go = empty_state(ui, "No simulation yet", "Load a program to see its performance live.");
            return self.go_home_if(go);
        };
        let st = &snap.stats;
        // With several cores every figure covers all of them (the per-core
        // split is in the table at the bottom).
        let core = &snap.all_cores;
        let multi = st.cores.len() > 1;
        let all = if multi { format!(" (all {} cores)", st.cores.len()) } else { String::new() };
        let ipc_spark = self.ipc_history.clone();
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            let mut tiles = vec![
                Kpi::new("IPC", format!("{:.3}", st.ipc))
                    .color(theme::ACCENT_2)
                    .hint(format!("Committed instructions per cycle{all}"))
                    .spark(ipc_spark),
                Kpi::new("CPI", format!("{:.3}", core.cpi)).hint(format!("Cycles per instruction{all}")),
                Kpi::new("Instructions", fmt_count(st.insts)).hint(fmt_sep(st.insts)),
                Kpi::new("Cycles", fmt_count(st.cycles)).hint(fmt_sep(st.cycles)),
                Kpi::new("Branch MPKI", format!("{:.2}", core.branch_mpki))
                    .color(if core.branch_mpki > 5.0 { theme::WARN } else { theme::TEXT })
                    .hint(format!("Branch mispredictions per 1000 instructions{all}")),
                Kpi::new("Prediction accuracy", format!("{:.2}%", core.bpred.accuracy() * 100.0)),
            ];
            if let (Some(r), Some(m)) = (st.level_miss_rate("l1d"), st.level_mpki("l1d")) {
                tiles.push(
                    Kpi::new("L1D miss rate", format!("{:.2}%", r * 100.0))
                        .color(if r > 0.1 { theme::WARN } else { theme::TEXT })
                        .hint(format!("MPKI {m:.2}{all}")),
                );
            }
            if let (Some(r), Some(m)) = (st.level_miss_rate("l2"), st.level_mpki("l2")) {
                tiles.push(Kpi::new("L2 miss rate", format!("{:.2}%", r * 100.0)).hint(format!("MPKI {m:.2}{all}")));
            }
            tiles.push(
                Kpi::new("Avg load latency", format!("{:.1} cyc", core.avg_load_latency))
                    .hint(format!("Issue to data, all loads{all}")),
            );
            kpi_grid(ui, tiles);
            ui.add_space(4.0);
            let w = ui.available_width();
            let two = w > 980.0;
            let colw = if two { (w - 14.0) / 2.0 } else { w };
            let left = |ui: &mut egui::Ui, me: &mut App| {
                theme::card_frame().show(ui, |ui| {
                    ui.set_width(colw - 30.0);
                    section_help(
                        ui,
                        "Top-down analysis",
                        &format!("Where the dispatch slots of every cycle went (top-down method, level 1/2){all}."),
                    );
                    let td = &core.topdown;
                    if td.slots > 0 {
                        stacked_bar(
                            ui,
                            &[
                                ("Retiring", td.retiring as f64, theme::TOPDOWN[0]),
                                ("Bad speculation", td.bad_speculation as f64, theme::TOPDOWN[1]),
                                ("Frontend", td.frontend_bound as f64, theme::TOPDOWN[2]),
                                ("Backend memory", td.backend_memory as f64, theme::TOPDOWN[3]),
                                ("Backend core", td.backend_core as f64, theme::TOPDOWN[4]),
                            ],
                            Some(&theme::TOPDOWN_HELP),
                        );
                    } else {
                        ui.label(theme::hint("Collected as the simulation runs."));
                    }
                });
                ui.add_space(12.0);
                theme::card_frame().show(ui, |ui| {
                    ui.set_width(colw - 30.0);
                    ui.horizontal(|ui| {
                        ui.label(theme::h("Dispatch stalls"));
                        ui.label(theme::hint(if multi { "% of core-cycles" } else { "% of cycles" }));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.checkbox(&mut me.show_zero_stalls, theme::hint("show zero"));
                        });
                    });
                    ui.add_space(6.0);
                    let s = &core.stalls;
                    // Core-cycles: with several cores, `core` sums them.
                    let cyc = if multi { core.cycles } else { st.cycles }.max(1) as f64;
                    let mut items: Vec<(String, f64, Color32)> = [
                        ("ROB full", s.rob_full),
                        ("Issue queue full", s.iq_full),
                        ("Load queue full", s.lq_full),
                        ("Store queue full", s.sq_full),
                        ("Int registers full", s.int_regs_full),
                        ("FP registers full", s.fp_regs_full),
                        ("Vector registers full", s.vec_regs_full),
                        ("Serialization", s.serialize),
                        ("Fetch empty", s.fetch_empty),
                        ("Mispredict recovery", s.mispredict_recovery),
                        ("I-cache stall", s.icache_stall),
                        ("Store buffer full", s.store_buffer_full),
                    ]
                    .iter()
                    .filter(|(_, v)| me.show_zero_stalls || *v > 0)
                    .map(|(n, v)| (n.to_string(), *v as f64 / cyc * 100.0, theme::ACCENT))
                    .collect();
                    items.sort_by(|a, b| b.1.total_cmp(&a.1));
                    if items.is_empty() {
                        ui.label(theme::hint("No stalls recorded."));
                    }
                    bar_list(ui, &items, Some(100.0), &|v| format!("{v:.1}%"));
                    if s.memory_order_violations > 0 {
                        ui.label(theme::hint(format!("{} memory-order violations (squash and replay)", fmt_sep(s.memory_order_violations))));
                    }
                });
                ui.add_space(12.0);
                theme::card_frame().show(ui, |ui| {
                    ui.set_width(colw - 30.0);
                    section(ui, "Branch prediction");
                    let b = &core.bpred;
                    let rows: [(&str, u64); 12] = [
                        ("Branches", b.branches),
                        ("Conditional", b.cond_branches),
                        ("Cond. mispredicts", b.cond_mispredicts),
                        ("Returns", b.returns),
                        ("Return mispredicts", b.return_mispredicts),
                        ("Indirect", b.indirect),
                        ("Indirect mispredicts", b.indirect_mispredicts),
                        ("BTB misses", b.btb_misses),
                        ("Taken-branch bubbles", b.btb_bubbles),
                        ("Decode redirects", b.decode_redirects),
                        ("Total mispredicts", b.mispredicts),
                        ("", 0),
                    ];
                    egui::Grid::new("bp").num_columns(4).spacing([18.0, 5.0]).show(ui, |ui| {
                        for pair in rows.chunks(2) {
                            for (name, val) in pair {
                                if name.is_empty() {
                                    continue;
                                }
                                ui.label(theme::dim(*name));
                                ui.label(RichText::new(fmt_sep(*val)).monospace().color(theme::TEXT));
                            }
                            ui.end_row();
                        }
                    });
                });
            };
            let right = |ui: &mut egui::Ui, me: &mut App| {
                theme::card_frame().show(ui, |ui| {
                    ui.set_width(colw - 30.0);
                    let pick = crate::export::plot_header(ui, "IPC over time", "dash_ipc");
                    if st.samples.len() >= 2 {
                        let series = dash_series(ui, &snap);
                        let (pts, avg) = (series[0].clone(), series[1].clone());
                        let top = widgets::plot_top(&pts).max(widgets::plot_top(&avg));
                        let r = time_plot(&format!("ipc_plot{}", me.plot_epoch), 170.0)
                            .include_y(top)
                            .x_axis_label(RichText::new("cycles").size(11.0).color(theme::TEXT_3))
                            .y_axis_label(RichText::new("IPC").size(11.0).color(theme::TEXT_3))
                            .legend(Legend::default().position(Corner::RightBottom).background_alpha(0.85))
                            .show(ui, |p| {
                                p.line(Line::new("interval", pts).color(theme::ACCENT_2).width(1.25).fill(0.0));
                                p.line(Line::new("cumulative", avg).color(theme::ACCENT).width(2.0));
                            });
                        me.export.note("dash_ipc", r.response.rect);
                        if let Some(k) = pick {
                            let n = widgets::PLOT_POINTS * 2;
                            let full: Vec<[f64; 2]> = sample_points(&st.samples, DASH_SERIES[0]);
                            let avg_full: Vec<[f64; 2]> = sample_points(&st.samples, DASH_SERIES[1]);
                            let chart = crate::svg::Chart::new("IPC over time", "cycles", "IPC")
                                .with(crate::svg::Series::new("interval", crate::export::rgb(theme::SERIES[2]), widgets::decimate(&full, n)))
                                .with(crate::svg::Series::new("cumulative", crate::export::rgb(theme::SERIES[0]), widgets::decimate(&avg_full, n)));
                            me.export_plot(k, "dash_ipc", chart);
                        }
                    } else {
                        ui.label(theme::hint("Samples appear as the simulation runs."));
                    }
                });
                ui.add_space(12.0);
                theme::card_frame().show(ui, |ui| {
                    ui.set_width(colw - 30.0);
                    section(ui, "Memory and speculation over time");
                    if st.samples.len() >= 2 {
                        let decimated = dash_series(ui, &snap);
                        let series: [SampleSeries; 3] = [
                            ("L1D miss rate", "%", theme::SERIES[1], DASH_SERIES[2]),
                            ("Branch MPKI", "", theme::SERIES[5], DASH_SERIES[3]),
                            ("ROB occupancy", " entries", theme::SERIES[4], DASH_SERIES[4]),
                        ];
                        let last_k = series.len() - 1;
                        for (k, (name, unit, col, f)) in series.into_iter().enumerate() {
                            let id = format!("dash_{name}");
                            let mut pick = None;
                            ui.horizontal(|ui| {
                                ui.label(theme::caption(name));
                                if let Some(last) = st.samples.last() {
                                    ui.label(RichText::new(format!("{:.1}{unit}", f(last))).monospace().color(col));
                                }
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    pick = crate::export::plot_menu(ui, &id);
                                });
                            });
                            let pts = decimated[2 + k].clone();
                            let pct = unit == "%";
                            let mut plot = time_plot(&format!("sm_{name}{}", me.plot_epoch), if k == last_k { 86.0 } else { 70.0 })
                                .include_y(widgets::plot_top(&pts))
                                .y_axis_formatter(move |m, _| if pct { format!("{}%", widgets::fmt_axis_fine(m.value)) } else { widgets::fmt_axis_fine(m.value) });
                            // The bottom plot carries the shared time axis's title.
                            if k == last_k {
                                plot = plot.x_axis_label(RichText::new("cycles").size(11.0).color(theme::TEXT_3));
                            }
                            let r = plot.show(ui, |p| {
                                p.line(Line::new(name, pts).color(col).width(1.5));
                            });
                            me.export.note(&id, r.response.rect);
                            if let Some(kind) = pick {
                                let label = if unit.is_empty() { name.to_string() } else { format!("{name} ({})", unit.trim()) };
                                let full = sample_points(&st.samples, f);
                                let chart = crate::svg::Chart::new(format!("{name} over time"), "cycles", label)
                                    .with(crate::svg::Series::new(name, crate::export::rgb(col), widgets::decimate(&full, widgets::PLOT_POINTS * 2)));
                                me.export_plot(kind, &id, chart);
                            }
                        }
                    } else {
                        ui.label(theme::hint("Samples appear as the simulation runs."));
                    }
                });
                ui.add_space(12.0);
                theme::card_frame().show(ui, |ui| {
                    ui.set_width(colw - 30.0);
                    section(ui, "Operation mix");
                    let mut mix: Vec<(String, u64)> = core.op_mix.iter().map(|(k, v)| (k.clone(), *v)).collect();
                    mix.sort_by_key(|m| std::cmp::Reverse(m.1));
                    let total: u64 = mix.iter().map(|m| m.1).sum::<u64>().max(1);
                    let items: Vec<(String, f64, Color32)> = mix
                        .iter()
                        .map(|(k, v)| (k.replace('_', " "), *v as f64 / total as f64 * 100.0, theme::ACCENT_2))
                        .collect();
                    bar_list(ui, &items, Some(100.0), &|v| format!("{v:.1}%"));
                });
                ui.add_space(12.0);
                theme::card_frame().show(ui, |ui| {
                    ui.set_width(colw - 30.0);
                    if multi {
                        section_help(
                            ui,
                            "Functional-unit utilization",
                            "Busy cycles of each unit pool over every core's cycles (the pools of one core x the cores).",
                        );
                    } else {
                        section(ui, "Functional-unit utilization");
                    }
                    let counts: HashMap<String, f64> = me
                        .cfg_value
                        .pointer(if core.model == "ooo" { "/ooo/fus" } else { "/inorder/fus" })
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .filter_map(|p| Some((p.get("name")?.as_str()?.to_string(), p.get("count")?.as_f64()?)))
                                .collect()
                        })
                        .unwrap_or_default();
                    let mut fu: Vec<(String, u64)> = core.fu_busy.iter().map(|(k, v)| (k.clone(), *v)).collect();
                    fu.sort();
                    let items: Vec<(String, f64, Color32)> = fu
                        .iter()
                        .map(|(k, v)| {
                            let n = counts.get(k).copied().unwrap_or(1.0).max(1.0);
                            (format!("{k} x{n}"), fu_utilization(*v, n, st) * 100.0, theme::ACCENT)
                        })
                        .collect();
                    bar_list(ui, &items, Some(100.0), &|v| format!("{v:.1}%"));
                    if core.avg_rob_occupancy > 0.0 {
                        ui.add_space(4.0);
                        ui.label(theme::hint(format!(
                            "ROB occupancy {:.1}  ·  IQ occupancy {:.1}  ·  store-to-load forwards {}  ·  squashed uops {}",
                            core.avg_rob_occupancy,
                            core.avg_iq_occupancy,
                            fmt_sep(core.store_forwards),
                            fmt_sep(core.squashed_uops)
                        )));
                    }
                });
            };
            if two {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 14.0;
                    ui.vertical(|ui| {
                        ui.set_width(colw);
                        left(ui, self);
                    });
                    ui.vertical(|ui| {
                        ui.set_width(colw);
                        right(ui, self);
                    });
                });
            } else {
                left(ui, self);
                ui.add_space(12.0);
                right(ui, self);
            }
            if st.cores.len() > 1 || core.threads.len() > 1 {
                ui.add_space(12.0);
                theme::card_frame().show(ui, |ui| {
                    section(ui, "Cores and hardware threads");
                    egui::Grid::new("threads").striped(true).num_columns(5).spacing([24.0, 5.0]).show(ui, |ui| {
                        for h in ["Core", "Thread", "Instructions", "Micro-ops", "Exit"] {
                            ui.label(theme::caption(h));
                        }
                        ui.end_row();
                        for c in &st.cores {
                            for t in &c.threads {
                                ui.label(c.core.to_string());
                                ui.label(t.tid.to_string());
                                ui.label(RichText::new(fmt_sep(t.insts)).monospace());
                                ui.label(RichText::new(fmt_sep(t.uops)).monospace());
                                ui.label(t.exit_code.map(|e| e.to_string()).unwrap_or("-".into()));
                                ui.end_row();
                            }
                        }
                    });
                });
            }
        });
    }

    pub(crate) fn pipeline_tab(&mut self, ui: &mut egui::Ui) {
        if self.snap.is_none() {
            let go = empty_state(ui, "No pipeline yet", "Load a program and run it to watch instructions flow.");
            return self.go_home_if(go);
        }
        let n = self.snap.as_ref().map(|s| s.pipeview.len()).unwrap_or(0);
        let mut export = false;
        // With several cores: which core's pipeline is recorded.
        let ncores = self.snap.as_ref().map(|s| s.cores.cores.len()).unwrap_or(1);
        let cur = self.snap.as_ref().map(|s| s.pipe_core).unwrap_or(0);
        let mut pick = None;
        // The core picker leads the toolbar's first row (the toolbar's other
        // rows, the diagram's filter and legend, follow below it).
        let mut core_picker = |ui: &mut egui::Ui| {
            if ncores > 1 {
                egui::ComboBox::from_id_salt("pipe_core")
                    .selected_text(format!("Core {cur}"))
                    .width(84.0)
                    .height(320.0)
                    .show_ui(ui, |ui| {
                        for c in 0..ncores {
                            if ui.selectable_label(c == cur, format!("Core {c}")).clicked() {
                                pick = Some(c);
                            }
                        }
                    })
                    .response
                    .on_hover_text("The core whose pipeline is shown (also from the Cores tab)");
                ui.add_space(4.0);
            }
        };
        self.pipeline.toolbar(ui, n, &mut export, &mut core_picker);
        if let Some(c) = pick {
            self.send(Cmd::SetPipelineCore(c));
        }
        if export {
            self.send(Cmd::Kanata);
        }
        ui.add_space(6.0);
        self.marks.insert("pipeline:diagram".into(), ui.available_rect_before_wrap());
        let (recs, now) = match &self.snap {
            Some(s) => (s.pipeview.as_slice(), s.cycle),
            None => (&[][..], 0),
        };
        self.pipeline.ui(ui, recs, &self.symbols, now);
    }

    pub(crate) fn code_tab(&mut self, ui: &mut egui::Ui) {
        let Some(snap) = self.snap.clone() else {
            let go = empty_state(ui, "No program loaded", "Disassembly and per-instruction hot spots appear here.");
            return self.go_home_if(go);
        };
        let prof: HashMap<u64, (u64, u64)> =
            snap.stats.profile.iter().map(|p| (p.pc, (p.count, p.stall_cycles))).collect();
        let max_stall = snap.stats.profile.iter().map(|p| p.stall_cycles).max().unwrap_or(1).max(1);
        // Misses, mispredictions and the main stall cause, for the hot-spot list.
        let detail: HashMap<u64, String> = snap.stats.profile.iter().map(|p| (p.pc, profile_detail(p))).collect();
        let total_cycles = snap.stats.cycles.max(1);
        let mut new_focus: Option<Option<u64>> = None;
        ui.horizontal(|ui| {
            self.context_picker(ui, &snap);
            ui.label(theme::caption("PC"));
            ui.label(RichText::new(format!("{:#x}", snap.pc)).monospace().color(theme::ACCENT_2));
            if let Some((a, s)) = self.symbols.range(..=snap.pc).next_back() {
                ui.label(theme::dim(format!("in {s}+{:#x}", snap.pc - a)));
            }
            ui.add_space(12.0);
            let following = self.code_focus.is_none();
            if widgets::button(
                ui,
                Some(Icon::Play),
                "Follow PC",
                if following { Kind::Primary } else { Kind::Secondary },
            )
            .clicked()
                && !following
            {
                new_focus = Some(None);
            }
            if let Some(f) = self.code_focus {
                ui.label(RichText::new(format!("viewing {f:#x}")).color(theme::WARN));
            }
        });
        ui.add_space(8.0);
        let w = ui.available_width();
        let lw = (w * 0.56).max(420.0).min(w);
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(lw - 8.0);
                theme::card_frame().inner_margin(Margin::same(8)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(theme::h("Disassembly"));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.add_space(6.0);
                            ui.label(theme::caption("stall cyc"));
                            ui.add_space(18.0);
                            ui.label(theme::caption("exec"));
                        });
                    });
                    egui::ScrollArea::vertical().id_salt("code_list").auto_shrink([false, false]).show(ui, |ui| {
                        for (pc, text) in &snap.code {
                            if let Some(sym) = self.symbols.get(pc) {
                                ui.add_space(6.0);
                                ui.label(RichText::new(format!("{sym}:")).monospace().color(theme::ACCENT));
                            }
                            let (count, stall) = prof.get(pc).copied().unwrap_or((0, 0));
                            let heat = stall as f32 / max_stall as f32;
                            let is_pc = *pc == snap.pc;
                            let w = ui.available_width();
                            let (rect, resp) = ui.allocate_exact_size(vec2(w, 20.0), Sense::click());
                            let p = ui.painter();
                            if heat > 0.0 {
                                p.rect_filled(rect, CornerRadius::same(3), theme::mix(theme::CARD, theme::WARN, 0.06 + 0.32 * heat));
                            }
                            if resp.hovered() {
                                p.rect_filled(rect, CornerRadius::same(3), Color32::from_white_alpha(8));
                            }
                            if is_pc {
                                p.rect_filled(rect, CornerRadius::same(3), theme::mix(theme::CARD, theme::ACCENT, 0.16));
                                p.rect_filled(Rect::from_min_size(rect.min, vec2(3.0, rect.height())), CornerRadius::same(1), theme::ACCENT);
                            }
                            p.text(rect.left_center() + vec2(10.0, 0.0), Align2::LEFT_CENTER, format!("{pc:08x}"), FontId::monospace(12.0), theme::TEXT_3);
                            let (mn, ops) = text.split_once(' ').unwrap_or((text.as_str(), ""));
                            p.text(rect.left_center() + vec2(92.0, 0.0), Align2::LEFT_CENTER, mn, FontId::monospace(12.5), theme::TEXT);
                            // The operands end before the counts, in an ellipsis when they are longer.
                            let mut ops_end = rect.right() - 10.0;
                            if count > 0 {
                                p.text(rect.right_center() - vec2(10.0, 0.0), Align2::RIGHT_CENTER, fmt_count(stall), FontId::monospace(11.5), if heat > 0.3 { theme::WARN } else { theme::TEXT_2 });
                                let exec = p.text(rect.right_center() - vec2(84.0, 0.0), Align2::RIGHT_CENTER, fmt_count(count), FontId::monospace(11.5), theme::TEXT_2);
                                ops_end = exec.left() - 10.0;
                            }
                            let ops_font = FontId::monospace(12.5);
                            let (ops, _) = crate::app::elide(ui, ops, &ops_font, ops_end - (rect.left() + 160.0));
                            p.text(rect.left_center() + vec2(160.0, 0.0), Align2::LEFT_CENTER, ops, ops_font, theme::TEXT_2);
                            if resp.clicked() {
                                new_focus = Some(Some(*pc));
                            }
                        }
                    });
                });
            });
            ui.vertical(|ui| {
                theme::card_frame().inner_margin(Margin::same(10)).show(ui, |ui| {
                    section_help(ui, "Hot spots", "Instructions where the oldest micro-op waited the longest (head-of-window stall cycles). Click to show it in the listing.");
                    egui::ScrollArea::vertical().id_salt("hot_list").auto_shrink([false, false]).show(ui, |ui| {
                        if snap.hot.is_empty() {
                            ui.label(theme::hint("Enable sim.profile to collect per-instruction statistics."));
                        }
                        for (pc, dis) in &snap.hot {
                            let (_, stall) = prof.get(pc).copied().unwrap_or((0, 0));
                            let frac = stall as f32 / total_cycles as f32;
                            let w = ui.available_width();
                            let (rect, resp) = ui.allocate_exact_size(vec2(w, 40.0), Sense::click());
                            let p = ui.painter();
                            p.rect_filled(rect, CornerRadius::same(6), if resp.hovered() { theme::HOVER } else { theme::CARD });
                            let loc = self.symbols.range(..=*pc).next_back().map(|(a, s)| format!("{s}+{:#x}", pc - a)).unwrap_or_default();
                            // The texts stop short of the share and its bar on the
                            // right, ending in an ellipsis when they are longer.
                            let line = |text: String, font: FontId, color, room: f32| {
                                let mut job = egui::text::LayoutJob::simple_singleline(text, font, color);
                                job.wrap = egui::text::TextWrapping {
                                    max_width: (rect.width() - 8.0 - room).max(20.0),
                                    max_rows: 1,
                                    break_anywhere: true,
                                    overflow_character: Some('\u{2026}'),
                                };
                                p.layout_job(job)
                            };
                            let g = line(dis.to_string(), FontId::monospace(12.5), theme::TEXT, 64.0);
                            p.galley(rect.left_top() + vec2(8.0, 5.0), g, theme::TEXT);
                            let more = detail.get(pc).map(String::as_str).unwrap_or("");
                            let g = line(format!("{pc:#x}  {loc}{more}"), FontId::proportional(11.0), theme::TEXT_3, 118.0);
                            p.galley(pos2(rect.left() + 8.0, rect.bottom() - 5.0 - g.size().y), g, theme::TEXT_3);
                            p.text(rect.right_top() + vec2(-8.0, 5.0), Align2::RIGHT_TOP, format!("{:.1}%", frac * 100.0), FontId::monospace(12.0), theme::WARN);
                            let bar = Rect::from_min_size(pos2(rect.right() - 108.0, rect.bottom() - 11.0), vec2(100.0, 4.0));
                            p.rect_filled(bar, CornerRadius::same(2), theme::BG);
                            let rel = stall as f32 / max_stall as f32;
                            if rel > 0.0 {
                                p.rect_filled(Rect::from_min_size(bar.min, vec2((100.0 * rel).max(2.0), 4.0)), CornerRadius::same(2), theme::WARN);
                            }
                            if resp.clicked() {
                                new_focus = Some(Some(*pc));
                            }
                            ui.add_space(2.0);
                        }
                    });
                });
            });
        });
        if let Some(f) = new_focus {
            self.code_focus = f;
            self.send(Cmd::SetCodeFocus(f));
        }
    }

    pub(crate) fn registers_tab(&mut self, ui: &mut egui::Ui) {
        let Some(snap) = self.snap.clone() else {
            let go = empty_state(ui, "No program loaded", "Architectural registers appear here.");
            return self.go_home_if(go);
        };
        ui.horizontal(|ui| {
            ui.label(theme::h("Architectural state"));
            self.context_picker(ui, &snap);
            ui.add_space(12.0);
            if let Some(i) =
                widgets::segmented(ui, "regfmt", &["Hex", "Decimal"], if self.hex_regs { 0 } else { 1 }, 28.0)
            {
                self.hex_regs = i == 0;
            }
            ui.label(theme::hint("Recently changed registers are highlighted."));
        });
        ui.add_space(8.0);
        let fp: Vec<_> =
            snap.regs.iter().filter(|r| r.name.starts_with('f') && r.name != "fp" && r.name != "fcsr").collect();
        let ints: Vec<_> = snap
            .regs
            .iter()
            .filter(|r| !(r.name.starts_with("xmm") || r.name.starts_with('f') && r.name != "fp" && r.name != "fcsr"))
            .collect();
        let xmm: Vec<_> = snap.regs.iter().filter(|r| r.name.starts_with("xmm")).collect();
        let hex = self.hex_regs;
        let changed = self.reg_changed.clone();
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for (title, regs) in [("Integer", ints), ("Floating point", fp), ("Vector", xmm)] {
                if regs.is_empty() {
                    continue;
                }
                theme::card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    section(ui, title);
                    let cols = ((ui.available_width() / 300.0).floor() as usize).clamp(1, 4);
                    egui::Grid::new(("regs", title)).num_columns(cols * 2).spacing([12.0, 4.0]).show(ui, |ui| {
                        for (i, r) in regs.iter().enumerate() {
                            let age = changed.get(&r.name).map(|t| t.elapsed().as_secs_f32());
                            ui.label(RichText::new(&r.name).monospace().color(if age.is_some() {
                                theme::ACCENT_2
                            } else {
                                theme::TEXT_2
                            }));
                            let (rect, _) = ui.allocate_exact_size(vec2(210.0, 20.0), Sense::hover());
                            let p = ui.painter();
                            if let Some(a) = age {
                                let alpha = (1.0 - a / 1.2).clamp(0.0, 1.0);
                                p.rect_filled(
                                    rect,
                                    CornerRadius::same(4),
                                    theme::mix(theme::CARD, theme::ACCENT_2, 0.25 * alpha),
                                );
                            }
                            if hex {
                                let s = format!("{:016x}", r.value);
                                let lead = s.chars().take_while(|c| *c == '0').count().min(15);
                                let grouped: String = s
                                    .chars()
                                    .enumerate()
                                    .flat_map(|(k, c)| if k > 0 && k % 4 == 0 { vec!['_', c] } else { vec![c] })
                                    .collect();
                                let lead_g = lead + lead / 4;
                                let mut job = egui::text::LayoutJob::default();
                                job.append(
                                    &grouped[..lead_g.min(grouped.len())],
                                    0.0,
                                    egui::TextFormat::simple(FontId::monospace(12.5), theme::TEXT_3),
                                );
                                job.append(
                                    &grouped[lead_g.min(grouped.len())..],
                                    0.0,
                                    egui::TextFormat::simple(FontId::monospace(12.5), theme::TEXT),
                                );
                                let g = ui.fonts_mut(|f| f.layout_job(job));
                                p.galley(rect.left_center() + vec2(6.0, -g.size().y / 2.0), g, theme::TEXT);
                            } else {
                                p.text(
                                    rect.left_center() + vec2(6.0, 0.0),
                                    Align2::LEFT_CENTER,
                                    (r.value as i64).to_string(),
                                    FontId::monospace(12.5),
                                    theme::TEXT,
                                );
                            }
                            if (i + 1) % cols == 0 {
                                ui.end_row();
                            }
                        }
                    });
                });
                ui.add_space(12.0);
            }
        });
    }

    pub(crate) fn memory_tab(&mut self, ui: &mut egui::Ui) {
        let Some(snap) = self.snap.clone() else {
            let go = empty_state(ui, "No program loaded", "Cache and DRAM behaviour appears here.");
            return self.go_home_if(go);
        };
        let st = &snap.stats;
        let perfect = self.cfg_value.pointer("/mem/perfect").and_then(|v| v.as_bool()).unwrap_or(false);
        let cfg_of = |name: &str| -> String {
            let key = ["l1i", "l1d", "l2", "l3"].iter().find(|k| name.starts_with(**k)).copied().unwrap_or("");
            match self.cfg_value.pointer(&format!("/mem/{key}")) {
                Some(v) if v.is_object() => format!(
                    "{} KB · {}-way · {} cyc",
                    v.get("size_kb").and_then(|x| x.as_u64()).unwrap_or(0),
                    v.get("assoc").and_then(|x| x.as_u64()).unwrap_or(0),
                    v.get("hit_latency").and_then(|x| x.as_u64()).unwrap_or(0)
                ),
                _ => String::new(),
            }
        };
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                section_help(
                    ui,
                    "Memory hierarchy",
                    "Each level shows its hit/miss split. Arrows carry the misses to the next level.",
                );
                if perfect {
                    ui.label(
                        RichText::new("Perfect memory is enabled: every access hits with L1 latency.")
                            .color(theme::WARN),
                    );
                }
                hierarchy(ui, st, &cfg_of);
            });
            ui.add_space(12.0);
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                section_help(
                    ui,
                    "Caches",
                    "The private caches of the cores are summed per level: open a level to see each one. \
                     Miss rates and MPKI of a level are over all of its caches.",
                );
                // Twelve columns: on a narrow window the table scrolls sideways.
                let out = egui::ScrollArea::horizontal()
                    .id_salt("caches_table")
                    .auto_shrink([false, true])
                    .show(ui, |ui| caches_table(ui, st));
                // The table's full height: the area's own rectangle stops at
                // the bottom of the view when the table runs past it.
                let r = out.inner_rect;
                widgets::note_hscroll(ui.ctx(), egui::Rect::from_min_size(r.min, vec2(r.width(), out.content_size.y)));
            });
            // Screenshot mode with open cache levels shows the table.
            if shots_scroll_to_caches() {
                ui.scroll_to_rect(ui.min_rect().with_min_y(ui.min_rect().bottom() - 40.0), Some(egui::Align::Max));
            }
            ui.add_space(12.0);
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                section(ui, "DRAM");
                let d = &st.dram;
                let rows = (d.row_hits + d.row_misses + d.row_conflicts).max(1) as f64;
                egui::Grid::new("dram").num_columns(6).spacing([24.0, 6.0]).show(ui, |ui| {
                    ui.label(theme::dim("Reads"));
                    ui.label(RichText::new(fmt_sep(d.reads)).monospace());
                    ui.label(theme::dim("Writes"));
                    ui.label(RichText::new(fmt_sep(d.writes)).monospace());
                    ui.label(theme::dim("Avg read latency"));
                    ui.label(
                        RichText::new(format!("{:.1} cycles", d.total_latency as f64 / d.reads.max(1) as f64))
                            .monospace(),
                    );
                    ui.end_row();
                    ui.label(theme::dim("Bus busy"));
                    ui.label(
                        RichText::new(format!("{:.1}%", d.bus_busy_cycles as f64 * 100.0 / st.cycles.max(1) as f64))
                            .monospace(),
                    );
                    ui.end_row();
                });
                ui.add_space(6.0);
                stacked_bar(
                    ui,
                    &[
                        ("Row hits", d.row_hits as f64 / rows, theme::SERIES[2]),
                        ("Row misses (closed)", d.row_misses as f64 / rows, theme::SERIES[1]),
                        ("Row conflicts", d.row_conflicts as f64 / rows, theme::SERIES[5]),
                    ],
                    None,
                );
            });
        });
    }

    pub(crate) fn sweep_tab(&mut self, ui: &mut egui::Ui) {
        let mut numeric_keys: Vec<(String, String)> = vec![];
        {
            let mut flat = serde_json::Map::new();
            crate::config_editor::flatten(&self.cfg_value, "", &mut flat);
            for (k, v) in flat {
                if (v.is_number() || v.is_string() || v.is_boolean()) && !k.starts_with("sim.") && k != "name" {
                    numeric_keys.push((k, v.to_string()));
                }
            }
        }
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                section_help(
                    ui,
                    "Parameter sweep",
                    "Runs the loaded program once per value, in parallel, using the current configuration as the base.",
                );
                egui::Grid::new("sweep_form").num_columns(2).spacing([14.0, 8.0]).show(ui, |ui| {
                    ui.label(theme::dim("Parameter"));
                    ui.horizontal(|ui| {
                        let cur = numeric_keys
                            .iter()
                            .find(|(k, _)| *k == self.sweep.path)
                            .map(|(_, v)| v.clone())
                            .unwrap_or_default();
                        egui::ComboBox::from_id_salt("sweep_path")
                            .selected_text(RichText::new(&self.sweep.path).monospace())
                            .width(260.0)
                            .height(400.0)
                            .show_ui(ui, |ui| {
                                for (k, v) in &numeric_keys {
                                    ui.selectable_value(&mut self.sweep.path, k.clone(), format!("{k}   ({v})"));
                                }
                            });
                        ui.label(theme::hint(format!("current: {cur}")));
                    });
                    ui.end_row();
                    ui.label(theme::dim("Values"));
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.sweep.values)
                                .hint_text("comma separated; ranges a..b..step")
                                .desired_width(320.0),
                        );
                        if widgets::button(ui, None, "Powers of two", Kind::Ghost)
                            .on_hover_text("Generate 16, 32, ..., 512")
                            .clicked()
                        {
                            self.sweep.values = "16, 32, 64, 128, 256, 512".into();
                        }
                    });
                    ui.end_row();
                    ui.label(theme::dim("Instruction limit"));
                    ui.add(
                        egui::DragValue::new(&mut self.sweep.max_insts).speed(10_000.0).suffix(" insts (0 = full run)"),
                    );
                    ui.end_row();
                    ui.label(theme::dim("Metrics"));
                    ui.horizontal(|ui| {
                        egui::ComboBox::from_id_salt("metric")
                            .selected_text(crate::sweep::METRICS[self.sweep.metric])
                            .show_ui(ui, |ui| {
                                for (i, m) in crate::sweep::METRICS.iter().enumerate() {
                                    ui.selectable_value(&mut self.sweep.metric, i, *m);
                                }
                            });
                        let sel = self.sweep.metric2.map(|i| crate::sweep::METRICS[i]).unwrap_or("none");
                        egui::ComboBox::from_id_salt("metric2").selected_text(format!("second: {sel}")).show_ui(
                            ui,
                            |ui| {
                                ui.selectable_value(&mut self.sweep.metric2, None, "none");
                                for (i, m) in crate::sweep::METRICS.iter().enumerate() {
                                    ui.selectable_value(&mut self.sweep.metric2, Some(i), *m);
                                }
                            },
                        );
                    });
                    ui.end_row();
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    let can = !self.sweep.running && self.source.is_some();
                    ui.add_enabled_ui(can, |ui| {
                        if widgets::button_sized(ui, Some(Icon::Play), "Run sweep", Kind::Run, 32.0).clicked() {
                            match (self.cpu_cfg(), self.source.clone()) {
                                (Ok(cfg), Some(src)) => {
                                    self.sweep.start(cfg, src);
                                    let msg = format!(
                                        "sweep of {} over {} values started",
                                        self.sweep.path, self.sweep.total
                                    );
                                    self.log(Level::Info, msg);
                                }
                                (Err(e), _) => self.log(Level::Error, e),
                                _ => self.toast(Level::Warn, "Load a program first."),
                            }
                        }
                    });
                    if self.source.is_none() {
                        ui.label(theme::hint("Load a program first."));
                    }
                    let done = self.sweep.results.iter().filter(|r| r.is_some()).count();
                    if self.sweep.running {
                        ui.spinner();
                        ui.add(
                            egui::ProgressBar::new(done as f32 / self.sweep.total.max(1) as f32)
                                .text(format!("{done} of {}", self.sweep.total))
                                .desired_width(220.0),
                        );
                        if widgets::button_sized(ui, Some(Icon::Close), "Cancel", Kind::Secondary, 32.0)
                            .on_hover_text("Stop the sweep; the points done so far are kept")
                            .clicked()
                        {
                            self.sweep.cancel();
                            self.log(
                                Level::Info,
                                format!("sweep cancelled after {done} of {} values", self.sweep.total),
                            );
                        }
                    } else if self.sweep.cancelled {
                        let stopping = self.sweep.live_threads() > 0;
                        if stopping {
                            ui.spinner();
                            ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
                        }
                        ui.label(theme::hint(format!(
                            "Cancelled{}: {done} of {} values done",
                            if stopping { ", stopping" } else { "" },
                            self.sweep.total
                        )));
                    }
                    if !self.sweep.results.is_empty()
                        && widgets::button(ui, Some(Icon::Export), "Export CSV", Kind::Secondary).clicked()
                    {
                        if let Some(p) = crate::dialogs::FileDialog::new().set_file_name("sweep.csv").save_file() {
                            if let Err(e) = std::fs::write(&p, self.sweep.csv()) {
                                self.log(Level::Error, e.to_string());
                            }
                        }
                    }
                });
            });
            ui.add_space(12.0);
            if self.sweep.results.is_empty() {
                theme::card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.vertical_centered(|ui| {
                        ui.add_space(20.0);
                        widgets::icon(ui, Icon::Sliders, 28.0, theme::TEXT_3);
                        ui.label(theme::h("No results yet"));
                        ui.label(theme::hint(
                            "Pick a parameter and values, then press Run sweep. Results are plotted here.",
                        ));
                        ui.add_space(20.0);
                    });
                });
                return;
            }
            let pts: Vec<crate::sweep::SweepPoint> = self.sweep.results.iter().flatten().cloned().collect();
            let numeric = pts.iter().all(|p| p.x.is_some());
            let m = self.sweep.metric;
            let w = ui.available_width();
            ui.horizontal_top(|ui| {
                ui.vertical(|ui| {
                    ui.set_width(w * 0.58 - 8.0);
                    theme::card_frame().show(ui, |ui| {
                        let title = format!("{} vs {}", crate::sweep::METRICS[m], self.sweep.path);
                        let pick = if numeric {
                            crate::export::plot_header(ui, &title, "sweep_plot")
                        } else {
                            section(ui, &title);
                            None
                        };
                        if numeric {
                            let mut xy: Vec<[f64; 2]> =
                                pts.iter().filter(|p| p.error.is_none()).map(|p| [p.x.unwrap(), p.metric(m)]).collect();
                            xy.sort_by(|a, b| a[0].total_cmp(&b[0]));
                            let best = xy.iter().copied().max_by(|a, b| {
                                if m == 0 {
                                    a[1].total_cmp(&b[1])
                                } else {
                                    b[1].total_cmp(&a[1])
                                }
                            });
                            let m2 = self.sweep.metric2;
                            let mut chart = crate::svg::Chart::new(
                                title.clone(),
                                self.sweep.path.clone(),
                                crate::sweep::METRICS[m],
                            )
                            .with(crate::svg::Series::new(
                                crate::sweep::METRICS[m],
                                crate::export::rgb(theme::SERIES[0]),
                                xy.clone(),
                            ));
                            if let Some(m2) = m2 {
                                let mut xy2: Vec<[f64; 2]> = pts
                                    .iter()
                                    .filter(|p| p.error.is_none())
                                    .map(|p| [p.x.unwrap(), p.metric(m2)])
                                    .collect();
                                xy2.sort_by(|a, b| a[0].total_cmp(&b[0]));
                                chart.series.push(
                                    crate::svg::Series::new(
                                        crate::sweep::METRICS[m2],
                                        crate::export::rgb(theme::SERIES[1]),
                                        xy2,
                                    )
                                    .dashed(),
                                );
                            }
                            let r = Plot::new("sweep_plot")
                                .height(300.0)
                                .show_background(true)
                                .legend(Legend::default().position(Corner::LeftTop).background_alpha(0.0))
                                .include_y(0.0)
                                .x_axis_label(self.sweep.path.clone())
                                .show(ui, |p| {
                                    p.line(
                                        Line::new(crate::sweep::METRICS[m], xy.clone())
                                            .color(theme::ACCENT_2)
                                            .width(2.0),
                                    );
                                    p.points(Points::new("points", xy).radius(4.0).color(theme::ACCENT_2));
                                    if let Some(b) = best {
                                        p.points(Points::new("best", vec![b]).radius(7.0).color(theme::WARN));
                                    }
                                    if let (Some(m2), Some(s2)) = (m2, chart.series.get(1)) {
                                        p.line(
                                            Line::new(crate::sweep::METRICS[m2], s2.points.clone())
                                                .color(theme::SERIES[1])
                                                .width(2.0),
                                        );
                                    }
                                });
                            self.export.note("sweep_plot", r.response.rect);
                            if let Some(k) = pick {
                                self.export_plot(k, "sweep_plot", chart);
                            }
                        } else {
                            let items: Vec<(String, f64, Color32)> =
                                pts.iter().map(|p| (p.value.clone(), p.metric(m), theme::ACCENT)).collect();
                            bar_list(ui, &items, None, &|v| format!("{v:.4}"));
                        }
                    });
                });
                ui.vertical(|ui| {
                    theme::card_frame().show(ui, |ui| {
                        section(ui, "Results");
                        egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                            egui::Grid::new("sweep_res").striped(true).num_columns(7).spacing([14.0, 5.0]).show(
                                ui,
                                |ui| {
                                    for h in ["Value", "IPC", "Cycles", "MPKI", "L1D miss", "L2 miss", "Load lat"] {
                                        ui.label(theme::caption(h));
                                    }
                                    ui.end_row();
                                    for p in &pts {
                                        ui.label(RichText::new(&p.value).monospace().color(theme::TEXT));
                                        if let Some(e) = &p.error {
                                            ui.label(RichText::new(e).color(theme::ERROR));
                                        } else {
                                            ui.label(RichText::new(format!("{:.4}", p.ipc)).monospace());
                                            ui.label(
                                                RichText::new(fmt_count(p.cycles)).monospace().color(theme::TEXT_2),
                                            );
                                            ui.label(
                                                RichText::new(format!("{:.2}", p.branch_mpki))
                                                    .monospace()
                                                    .color(theme::TEXT_2),
                                            );
                                            ui.label(
                                                RichText::new(format!("{:.2}%", p.l1d_miss * 100.0))
                                                    .monospace()
                                                    .color(theme::TEXT_2),
                                            );
                                            ui.label(
                                                RichText::new(format!("{:.2}%", p.l2_miss * 100.0))
                                                    .monospace()
                                                    .color(theme::TEXT_2),
                                            );
                                            ui.label(
                                                RichText::new(format!("{:.1}", p.load_latency))
                                                    .monospace()
                                                    .color(theme::TEXT_2),
                                            );
                                        }
                                        ui.end_row();
                                    }
                                },
                            );
                        });
                    });
                });
            });
        });
    }
}

/// Level (1, 2, 3, ...) and core index of a cache named like `l1d.2` or `l3`.
pub(crate) fn cache_place(name: &str) -> (u8, Option<usize>) {
    let b = name.as_bytes();
    let level = if b.len() > 1 && (b[0] == b'l' || b[0] == b'L') && b[1].is_ascii_digit() { b[1] - b'0' } else { 9 };
    let core = name.rsplit_once('.').and_then(|(_, k)| k.parse().ok());
    (level, core)
}

/// Where each cache card goes: `x` (card left edge, relative) and `level` row,
/// with `parent` the index of the cache its misses go to (`None` = DRAM).
pub(crate) struct HierLayout {
    pub levels: Vec<u8>,
    pub nodes: Vec<(usize, usize, f32, Option<usize>)>, // (cache index, row, x, parent node)
    pub width: f32,
    pub card_w: f32,
}

/// Lay the caches out as one tree per core: L1 caches side by side at the top,
/// grouped by core, and every outer level centred over the caches it serves.
pub(crate) fn hier_layout(names: &[&str], avail: f32) -> HierLayout {
    const GAP: f32 = 14.0;
    const GROUP_GAP: f32 = 30.0;
    let places: Vec<(u8, Option<usize>)> = names.iter().map(|n| cache_place(n)).collect();
    let mut levels: Vec<u8> = places.iter().map(|p| p.0).collect();
    levels.sort_unstable();
    levels.dedup();
    let row_of = |lvl: u8| levels.iter().position(|&l| l == lvl).unwrap_or(0);
    // Parent: the next outer level's cache of the same core, else its shared cache.
    let parent_of = |i: usize| -> Option<usize> {
        let (lvl, core) = places[i];
        let next = *levels.iter().find(|&&l| l > lvl)?;
        let same = |j: &usize| places[*j].0 == next;
        let cands: Vec<usize> = (0..names.len()).filter(same).collect();
        cands
            .iter()
            .copied()
            .find(|&j| core.is_some() && places[j].1 == core)
            .or_else(|| cands.iter().copied().find(|&j| places[j].1.is_none()))
            .or_else(|| cands.first().copied())
    };
    // Leaves: the innermost level, ordered by core, then by name (l1i before l1d).
    let mut leaves: Vec<usize> = (0..names.len()).filter(|&i| places[i].0 == levels[0]).collect();
    leaves.sort_by(|&a, &b| {
        let ka = (places[a].1.unwrap_or(0), names[a].starts_with("l1d"));
        let kb = (places[b].1.unwrap_or(0), names[b].starts_with("l1d"));
        ka.cmp(&kb).then_with(|| names[a].cmp(names[b]))
    });
    let n = leaves.len().max(1) as f32;
    let mut groups = 0usize;
    let mut last = None;
    for &i in &leaves {
        if Some(places[i].1) != last {
            groups += 1;
            last = Some(places[i].1);
        }
    }
    let extra = groups.saturating_sub(1) as f32 * (GROUP_GAP - GAP);
    let card_w = ((avail - (n - 1.0) * GAP - extra) / n).clamp(160.0, 240.0);
    let width = n * card_w + (n - 1.0) * GAP + extra;
    let mut x_of = vec![f32::NAN; names.len()];
    let mut x = 0.0;
    let mut last = None;
    for &i in &leaves {
        if last.is_some() && Some(places[i].1) != last {
            x += GROUP_GAP - GAP;
        }
        last = Some(places[i].1);
        x_of[i] = x;
        x += card_w + GAP;
    }
    // Every cache's parent, once (a 64-core machine has some 200 caches).
    let parents: Vec<Option<usize>> = (0..names.len()).map(parent_of).collect();
    // Outer levels: centre each cache over its children.
    for &lvl in &levels[1..] {
        let (mut sum, mut count) = (vec![0.0f32; names.len()], vec![0usize; names.len()]);
        for j in 0..names.len() {
            if let Some(p) = parents[j].filter(|&p| places[p].0 == lvl && !x_of[j].is_nan()) {
                sum[p] += x_of[j];
                count[p] += 1;
            }
        }
        for i in (0..names.len()).filter(|&i| places[i].0 == lvl) {
            x_of[i] = if count[i] == 0 { (width - card_w) / 2.0 } else { sum[i] / count[i] as f32 };
        }
    }
    let nodes = (0..names.len())
        .filter(|&i| !x_of[i].is_nan())
        .map(|i| (i, row_of(places[i].0), x_of[i], parents[i]))
        .collect();
    HierLayout { levels, nodes, width, card_w }
}

/// The caches of one level: every core's private copy (`l1d.0`, `l1d.1`,
/// ...) or a single cache.
struct CacheLevel<'a> {
    name: &'a str,
    caches: Vec<&'a simpipe_core::stats::NamedCacheStats>,
    /// The caches' counters summed.
    sum: simpipe_core::mem::cache::CacheStats,
}

/// The caches grouped by level, in the order the levels first appear.
fn cache_levels(st: &simpipe_core::stats::SimStats) -> Vec<CacheLevel<'_>> {
    let mut out: Vec<CacheLevel> = Vec::new();
    for c in &st.caches {
        let name = match c.name.split_once('.') {
            Some((b, r)) if !r.is_empty() && r.chars().all(|ch| ch.is_ascii_digit()) => b,
            _ => c.name.as_str(),
        };
        let i = match out.iter().position(|l| l.name == name) {
            Some(i) => i,
            None => {
                out.push(CacheLevel { name, caches: Vec::new(), sum: Default::default() });
                out.len() - 1
            }
        };
        let (l, s) = (&mut out[i], &c.stats);
        l.caches.push(c);
        let t = &mut l.sum;
        for (a, b) in [
            (&mut t.accesses, s.accesses),
            (&mut t.hits, s.hits),
            (&mut t.misses, s.misses),
            (&mut t.mshr_merges, s.mshr_merges),
            (&mut t.mshr_stall_cycles, s.mshr_stall_cycles),
            (&mut t.port_stall_cycles, s.port_stall_cycles),
            (&mut t.writebacks, s.writebacks),
            (&mut t.prefetches, s.prefetches),
            (&mut t.useful_prefetches, s.useful_prefetches),
        ] {
            *a += b;
        }
    }
    // Each core's copy in core order (`l1d.2` before `l1d.10`).
    let index = |c: &&simpipe_core::stats::NamedCacheStats| {
        c.name.rsplit_once('.').and_then(|(_, n)| n.parse::<u64>().ok()).unwrap_or(0)
    };
    for l in &mut out {
        l.caches.sort_by_key(index);
    }
    out
}

/// Screenshot mode with `SIMPIPE_UI_MEMORY_OPEN`: the Memory tab scrolls
/// to the caches table.
fn shots_scroll_to_caches() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SIMPIPE_UI_SHOTS").is_some() && std::env::var_os("SIMPIPE_UI_MEMORY_OPEN").is_some()
    })
}

/// Where the caches table keeps whether a level's row is open.
pub(crate) fn cache_level_open_id(level: &str) -> egui::Id {
    egui::Id::unique(("cache_level_open", level))
}

/// One row of the caches table: a level's summary, or one cache.
enum CacheRow<'a> {
    /// Level `.0` (index into the levels); `.1`: it has several caches.
    Level(usize, bool),
    Cache(&'a simpipe_core::stats::NamedCacheStats),
}

/// The Memory tab's caches table: one row per level, which opens to a row
/// per cache when the cores have private copies. Only the rows in view are
/// laid out (64 cores have some 200 caches).
fn caches_table(ui: &mut egui::Ui, st: &simpipe_core::stats::SimStats) {
    const HEADERS: [&str; 12] = [
        "Cache",
        "Accesses",
        "Hits",
        "Misses",
        "Miss rate",
        "MPKI",
        "MSHR merges",
        "MSHR stall",
        "Port stall",
        "Writebacks",
        "Prefetches",
        "Useful",
    ];
    let levels = cache_levels(st);
    let open_id = cache_level_open_id;
    let mut rows = Vec::new();
    for (i, l) in levels.iter().enumerate() {
        let group = l.caches.len() > 1;
        rows.push(CacheRow::Level(i, group));
        if group && ui.data(|d| d.get_temp::<bool>(open_id(l.name))).unwrap_or(false) {
            rows.extend(l.caches.iter().map(|&c| CacheRow::Cache(c)));
        }
    }
    let mono = egui::TextStyle::Monospace.resolve(ui.style());
    let gap = 18.0;
    let indent = 18.0;
    let caption_w =
        |h: &str| widgets::text_width(ui, &h.to_uppercase(), FontId::proportional(10.5)) + h.len() as f32 * 0.7;
    // A count is at most seven characters ("999.99M"), a rate "100.00%".
    let num_w = widgets::text_width(ui, "00000000", mono);
    let col_w: Vec<f32> = HEADERS[1..].iter().map(|h| caption_w(h).max(num_w)).collect();
    let longest = st.caches.iter().map(|c| c.name.as_str()).max_by_key(|n| n.len()).unwrap_or("");
    let name_w =
        (widgets::text_width(ui, &longest.to_uppercase(), FontId::new(13.5, theme::semibold())) + indent + 4.0)
            .max(caption_w(HEADERS[0]))
            .max(widgets::text_width(ui, "L1D  × 999", FontId::new(13.5, theme::semibold())) + indent);
    let width = name_w + col_w.iter().map(|w| w + gap).sum::<f32>();
    let row_h =
        ui.text_style_height(&egui::TextStyle::Body).max(ui.text_style_height(&egui::TextStyle::Monospace)) + 6.0;
    let insts = st.insts;
    // A level's summary row opens and closes; the values of the others can
    // be selected and copied.
    let num = |ui: &mut egui::Ui, w: f32, t: String, c: Color32, sel: bool| {
        widgets::cell(ui, w, gap, |ui| ui.add(egui::Label::new(RichText::new(t).monospace().color(c)).selectable(sel)));
    };
    let values = |ui: &mut egui::Ui,
                  s: &simpipe_core::mem::cache::CacheStats,
                  miss_rate: f64,
                  mpki: f64,
                  text: Color32,
                  sel: bool| {
        for (k, v) in [s.accesses, s.hits, s.misses].into_iter().enumerate() {
            num(ui, col_w[k], fmt_count(v), text, sel);
        }
        let mc = if miss_rate > 0.2 {
            theme::ERROR
        } else if miss_rate > 0.05 {
            theme::WARN
        } else {
            theme::SUCCESS
        };
        num(ui, col_w[3], format!("{:.2}%", miss_rate * 100.0), mc, sel);
        num(ui, col_w[4], format!("{mpki:.2}"), text, sel);
        for (k, v) in
            [s.mshr_merges, s.mshr_stall_cycles, s.port_stall_cycles, s.writebacks, s.prefetches, s.useful_prefetches]
                .into_iter()
                .enumerate()
        {
            num(ui, col_w[5 + k], fmt_count(v), text, sel);
        }
    };
    let mut toggle = None;
    widgets::visible_rows(ui, width, rows.len() + 1, row_h, true, |ui, k| {
        if k == 0 {
            widgets::cell(ui, name_w, gap, |ui| ui.label(theme::caption(HEADERS[0])));
            for (h, w) in HEADERS[1..].iter().zip(&col_w) {
                widgets::cell(ui, *w, gap, |ui| ui.label(theme::caption(h)));
            }
            return;
        }
        match rows[k - 1] {
            CacheRow::Level(i, group) => {
                let l = &levels[i];
                let row = ui.max_rect();
                let name = l.name.to_uppercase();
                if group {
                    let open = ui.data(|d| d.get_temp::<bool>(open_id(l.name))).unwrap_or(false);
                    let resp = ui.interact(row, open_id(l.name).with("row"), Sense::click());
                    let what = format!("{name}, {} caches", l.caches.len());
                    resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::DisclosureTriangle, true, open, &what));
                    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(if open {
                        "Hide the caches of this level"
                    } else {
                        "Show each cache of this level"
                    });
                    if resp.hovered() {
                        ui.painter().rect_filled(
                            row.expand2(vec2(2.0, 0.0)),
                            4.0,
                            theme::mix(theme::CARD, theme::HOVER, 0.5),
                        );
                    }
                    if resp.has_focus() {
                        ui.painter().rect_stroke(row, 4.0, Stroke::new(2.0, theme::ACCENT), StrokeKind::Inside);
                    }
                    if resp.clicked() {
                        toggle = Some((open_id(l.name), !open));
                    }
                    // The disclosure chevron: right when closed, down when open.
                    let t = ui.ctx().animate_bool_responsive(open_id(l.name).with("chev"), open);
                    let c = pos2(row.left() + 6.0, row.center().y);
                    let a = egui::emath::Rot2::from_angle(t * std::f32::consts::FRAC_PI_2);
                    let sz = 3.5;
                    let pts = [vec2(-sz * 0.5, -sz), vec2(sz * 0.5, 0.0), vec2(-sz * 0.5, sz)].map(|v| c + a * v);
                    let col = if resp.hovered() { theme::TEXT_2 } else { theme::TEXT_3 };
                    ui.painter().line(pts.to_vec(), Stroke::new(1.6, col));
                }
                widgets::cell(ui, name_w, gap, |ui| {
                    ui.add_space(indent);
                    ui.add(
                        egui::Label::new(RichText::new(&name).family(theme::semibold()).color(theme::TEXT))
                            .selectable(!group),
                    );
                    if group {
                        ui.add_space(6.0);
                        ui.add(
                            egui::Label::new(RichText::new(format!("× {}", l.caches.len())).color(theme::TEXT_3))
                                .selectable(false),
                        );
                    }
                });
                let (mr, mpki) = if group {
                    let s = &l.sum;
                    (
                        if s.accesses > 0 { s.misses as f64 / s.accesses as f64 } else { 0.0 },
                        if insts > 0 { s.misses as f64 * 1000.0 / insts as f64 } else { 0.0 },
                    )
                } else {
                    (l.caches[0].miss_rate, l.caches[0].mpki)
                };
                values(ui, &l.sum, mr, mpki, theme::TEXT_2, !group);
            }
            CacheRow::Cache(c) => {
                widgets::cell(ui, name_w, gap, |ui| {
                    ui.add_space(indent + 12.0);
                    ui.label(RichText::new(c.name.to_uppercase()).color(theme::TEXT_2));
                });
                values(ui, &c.stats, c.miss_rate, c.mpki, theme::TEXT_3, true);
            }
        }
    });
    if let Some((id, open)) = toggle {
        ui.data_mut(|d| d.insert_temp(id, open));
    }
}

/// Memory hierarchy as level cards connected by labelled arrows.
fn hierarchy(ui: &mut egui::Ui, st: &simpipe_core::stats::SimStats, cfg_of: &dyn Fn(&str) -> String) {
    let avail = ui.available_width() - 8.0;
    // With several cores, separate L1I/L1D cards may not fit side by side: then
    // each core's L1 caches share one card (one row per cache).
    let l1: Vec<usize> = (0..st.caches.len()).filter(|&i| cache_place(&st.caches[i].name).0 == 1).collect();
    let cores = {
        let mut c: Vec<Option<usize>> = l1.iter().map(|&i| cache_place(&st.caches[i].name).1).collect();
        c.dedup();
        c.len()
    };
    let merge = cores > 1 && l1.len() as f32 * 214.0 + cores as f32 * 30.0 > avail;
    let mut lay_names: Vec<String> = Vec::new();
    let mut sources: Vec<Vec<usize>> = Vec::new();
    for (i, c) in st.caches.iter().enumerate() {
        let (lvl, core) = cache_place(&c.name);
        if merge && lvl == 1 {
            let name = format!("l1.{}", core.unwrap_or(0));
            match lay_names.iter().position(|n| *n == name) {
                Some(k) => sources[k].push(i),
                None => {
                    lay_names.push(name);
                    sources.push(vec![i]);
                }
            }
        } else {
            lay_names.push(c.name.clone());
            sources.push(vec![i]);
        }
    }
    let names: Vec<&str> = lay_names.iter().map(|s| s.as_str()).collect();
    let lay = hier_layout(&names, avail);
    let card_w = lay.card_w;
    // Narrow cards put the geometry on its own line.
    let compact = card_w < 220.0;
    let card_h = if compact { 86.0 } else { 70.0 };
    let vgap = 44.0;
    let row_h = |row: usize| {
        if merge && row == 0 {
            if compact {
                136.0
            } else {
                112.0
            }
        } else {
            card_h
        }
    };
    let row_y: Vec<f32> = (0..=lay.levels.len())
        .scan(0.0, |y, r| {
            let top = *y;
            *y += row_h(r) + vgap;
            Some(top)
        })
        .collect();
    let h = row_y[lay.levels.len()] + 70.0 + 8.0;
    let w = lay.width.max(avail);
    let draw = |ui: &mut egui::Ui| {
        let (rect, _) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
        let p = ui.painter();
        let left = rect.left() + (w - lay.width) / 2.0;
        let mut card_rect = vec![Rect::NOTHING; names.len()];
        for &(i, row, x, _) in &lay.nodes {
            card_rect[i] = Rect::from_min_size(pos2(left + x, rect.top() + row_y[row]), vec2(card_w, row_h(row)));
        }
        let dram_y = rect.top() + row_y[lay.levels.len()];
        let last_row: Vec<f32> =
            lay.nodes.iter().filter(|n| n.3.is_none()).map(|n| card_rect[n.0].center().x).collect();
        let dram_cx =
            if last_row.is_empty() { rect.center().x } else { last_row.iter().sum::<f32>() / last_row.len() as f32 };
        let dram_w = card_w.max(240.0);
        let dram = Rect::from_min_size(pos2(dram_cx - dram_w / 2.0, dram_y), vec2(dram_w, 70.0));
        // Arrows first, so cards sit on top of the lines.
        for &(i, _, _, parent) in &lay.nodes {
            let r = card_rect[i];
            let to = match parent {
                Some(j) => card_rect[j].center_top(),
                None => dram.center_top(),
            };
            let misses: u64 = sources[i].iter().map(|&k| st.caches[k].stats.misses).sum();
            arrow(p, r.center_bottom(), to, &format!("{} misses", fmt_count(misses)));
        }
        for &(i, _, _, _) in &lay.nodes {
            let r = card_rect[i];
            if sources[i].len() > 1 {
                l1_group_card(p, r, &names[i][3..], &sources[i], st, cfg_of);
                continue;
            }
            let c = &st.caches[sources[i][0]];
            p.rect(
                r,
                CornerRadius::same(10),
                theme::RAISED,
                Stroke::new(1.0, theme::BORDER_STRONG),
                StrokeKind::Inside,
            );
            p.text(
                r.left_top() + vec2(12.0, 10.0),
                Align2::LEFT_TOP,
                c.name.to_uppercase(),
                FontId::new(14.0, theme::semibold()),
                theme::TEXT,
            );
            let (geo_pos, geo_align, bar_y) = if compact {
                (r.left_top() + vec2(12.0, 31.0), Align2::LEFT_TOP, 50.0)
            } else {
                (r.right_top() + vec2(-12.0, 12.0), Align2::RIGHT_TOP, 34.0)
            };
            p.text(geo_pos, geo_align, cfg_of(&c.name), FontId::proportional(11.0), theme::TEXT_3);
            let bar = Rect::from_min_size(r.left_top() + vec2(12.0, bar_y), vec2(card_w - 24.0, 8.0));
            p.rect_filled(bar, CornerRadius::same(4), theme::BG);
            let hit = 1.0 - c.miss_rate.clamp(0.0, 1.0) as f32;
            p.rect_filled(
                Rect::from_min_size(bar.min, vec2(bar.width() * hit, bar.height())),
                CornerRadius::same(4),
                theme::SERIES[2],
            );
            if hit < 1.0 {
                let mr = Rect::from_min_max(pos2(bar.left() + bar.width() * hit, bar.top()), bar.max);
                p.rect_filled(mr, CornerRadius::same(4), theme::SERIES[5]);
            }
            p.text(
                r.left_bottom() + vec2(12.0, -9.0),
                Align2::LEFT_BOTTOM,
                format!("{:.1}% miss · MPKI {:.2}", c.miss_rate * 100.0, c.mpki),
                FontId::proportional(11.5),
                theme::TEXT_2,
            );
        }
        // DRAM.
        p.rect(dram, CornerRadius::same(10), theme::CARD, Stroke::new(1.0, theme::BORDER_STRONG), StrokeKind::Inside);
        p.text(
            dram.left_top() + vec2(12.0, 10.0),
            Align2::LEFT_TOP,
            "DRAM",
            FontId::new(14.0, theme::semibold()),
            theme::TEXT,
        );
        let d = &st.dram;
        let rws = (d.row_hits + d.row_misses + d.row_conflicts).max(1) as f64;
        p.text(
            dram.left_bottom() + vec2(12.0, -9.0),
            Align2::LEFT_BOTTOM,
            format!(
                "{} reads · row hits {:.0}% · {:.0} cyc",
                fmt_count(d.reads),
                d.row_hits as f64 * 100.0 / rws,
                d.total_latency as f64 / d.reads.max(1) as f64
            ),
            FontId::proportional(11.5),
            theme::TEXT_2,
        );
    };
    if lay.width > avail + 1.0 {
        ui.label(theme::hint("Scroll sideways to see every core."));
        let out = egui::ScrollArea::horizontal().id_salt("mem_hierarchy").auto_shrink([false, true]).show(ui, draw);
        widgets::note_hscroll(ui.ctx(), out.inner_rect);
    } else {
        draw(ui);
    }
}

/// One card for a core's L1 caches: a row per cache with its geometry and hit bar.
fn l1_group_card(
    p: &egui::Painter,
    r: Rect,
    core: &str,
    caches: &[usize],
    st: &simpipe_core::stats::SimStats,
    cfg_of: &dyn Fn(&str) -> String,
) {
    p.rect(r, CornerRadius::same(10), theme::RAISED, Stroke::new(1.0, theme::BORDER_STRONG), StrokeKind::Inside);
    p.text(
        r.left_top() + vec2(12.0, 10.0),
        Align2::LEFT_TOP,
        format!("CORE {core} · L1"),
        FontId::new(14.0, theme::semibold()),
        theme::TEXT,
    );
    for (k, &ci) in caches.iter().take(2).enumerate() {
        let c = &st.caches[ci];
        // Narrow cards stack label, bar and numbers; wide cards put bar and numbers side by side.
        let narrow = r.width() < 220.0;
        let y = r.top() + 36.0 + k as f32 * if narrow { 49.0 } else { 37.0 };
        let short = c.name.split('.').next().unwrap_or(&c.name).to_uppercase();
        p.text(pos2(r.left() + 12.0, y), Align2::LEFT_TOP, short, FontId::new(12.0, theme::semibold()), theme::TEXT_2);
        p.text(
            pos2(r.right() - 12.0, y + 1.0),
            Align2::RIGHT_TOP,
            cfg_of(&c.name),
            FontId::proportional(10.5),
            theme::TEXT_3,
        );
        let stat = format!("{:.1}% miss · MPKI {:.2}", c.miss_rate * 100.0, c.mpki);
        let bar_w = (r.width() - 24.0) * if narrow { 1.0 } else { 0.38 };
        let bar = Rect::from_min_size(pos2(r.left() + 12.0, y + 20.0), vec2(bar_w, 6.0));
        p.rect_filled(bar, CornerRadius::same(3), theme::BG);
        let hit = 1.0 - c.miss_rate.clamp(0.0, 1.0) as f32;
        p.rect_filled(Rect::from_min_size(bar.min, vec2(bar_w * hit, 6.0)), CornerRadius::same(3), theme::SERIES[2]);
        if hit < 1.0 {
            let mr = Rect::from_min_max(pos2(bar.left() + bar_w * hit, bar.top()), bar.max);
            p.rect_filled(mr, CornerRadius::same(3), theme::SERIES[5]);
        }
        let (at, align) = if narrow {
            (pos2(r.left() + 12.0, y + 37.0), Align2::LEFT_CENTER)
        } else {
            (pos2(r.right() - 12.0, y + 23.0), Align2::RIGHT_CENTER)
        };
        p.text(at, align, stat, FontId::proportional(11.0), theme::TEXT_2);
    }
}

fn arrow(p: &egui::Painter, a: egui::Pos2, b: egui::Pos2, label: &str) {
    let st = Stroke::new(2.0, theme::BORDER_STRONG);
    let mid_y = (a.y + b.y) / 2.0;
    p.line_segment([a, pos2(a.x, mid_y)], st);
    p.line_segment([pos2(a.x, mid_y), pos2(b.x, mid_y)], st);
    p.line_segment([pos2(b.x, mid_y), pos2(b.x, b.y - 2.0)], st);
    p.add(egui::Shape::convex_polygon(
        vec![pos2(b.x - 5.0, b.y - 8.0), pos2(b.x + 5.0, b.y - 8.0), pos2(b.x, b.y - 1.0)],
        theme::BORDER_STRONG,
        Stroke::NONE,
    ));
    p.text(
        pos2(a.x + 8.0, (a.y + mid_y) / 2.0 + 1.0),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(11.0),
        theme::TEXT_3,
    );
}

/// One line of per-PC detail: cache misses, mispredictions and the main
/// cause of the head-of-window stalls.
fn profile_detail(p: &simpipe_core::stats::PcProfile) -> String {
    let mut s = String::new();
    if p.l1d_misses > 0 {
        s += &format!("  ·  L1D miss {}", fmt_count(p.l1d_misses));
        if p.l2_misses > 0 {
            s += &format!(" (L2 {})", fmt_count(p.l2_misses));
        }
    }
    if p.mispredicts > 0 {
        s += &format!("  ·  mispredicted {}", fmt_count(p.mispredicts));
    }
    let causes = [
        (p.stall_l1, "L1"),
        (p.stall_l2, "L2"),
        (p.stall_l3, "L3"),
        (p.stall_dram, "DRAM"),
        (p.stall_store, "store buffer"),
        (p.stall_core, "core"),
    ];
    if let Some(&(n, what)) = causes.iter().filter(|c| c.0 > 0).max_by_key(|c| c.0) {
        s += &format!("  ·  waits on {what} {:.0}%", n as f64 * 100.0 / p.stall_cycles.max(1) as f64);
    }
    s
}

#[cfg(test)]
mod hierarchy_tests {
    use super::*;

    fn names(cores: usize, l3: bool) -> Vec<String> {
        let mut v = Vec::new();
        for k in 0..cores {
            let s = if cores > 1 { format!(".{k}") } else { String::new() };
            v.extend([format!("l1i{s}"), format!("l1d{s}"), format!("l2{s}")]);
        }
        if l3 {
            v.push("l3".into());
        }
        v
    }

    #[test]
    fn every_cache_is_placed_inside_the_canvas_without_overlap() {
        for (cores, l3, avail) in [(1, false, 1200.0), (4, false, 1100.0), (4, true, 1100.0), (8, true, 900.0)] {
            let owned = names(cores, l3);
            let n: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
            let lay = hier_layout(&n, avail);
            assert_eq!(lay.nodes.len(), n.len(), "{cores} cores: some caches were not placed");
            for &(_, row, x, _) in &lay.nodes {
                assert!(x >= -0.01 && x + lay.card_w <= lay.width + 0.01, "card outside the canvas");
                for &(_, row2, x2, _) in &lay.nodes {
                    if row == row2 && x != x2 {
                        assert!((x - x2).abs() >= lay.card_w, "cards overlap on row {row}");
                    }
                }
            }
            // Fits without scrolling when the minimum card width allows it.
            if 2.0 * cores as f32 * 174.0 + 30.0 * cores as f32 <= avail {
                assert!(lay.width <= avail + 0.01);
            }
        }
    }

    #[test]
    fn each_l1_feeds_its_own_core_and_l2s_feed_the_shared_l3() {
        let owned = names(4, true);
        let n: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
        let lay = hier_layout(&n, 1100.0);
        let parent = |name: &str| {
            let i = n.iter().position(|&x| x == name).unwrap();
            let node = lay.nodes.iter().find(|t| t.0 == i).unwrap();
            node.3.map(|j| n[j])
        };
        assert_eq!(parent("l1i.2"), Some("l2.2"));
        assert_eq!(parent("l1d.3"), Some("l2.3"));
        assert_eq!(parent("l2.0"), Some("l3"));
        assert_eq!(parent("l3"), None);
        // Without an L2, L1s go straight to the shared L3; without anything, to DRAM.
        let flat = ["l1i", "l1d"];
        let lay = hier_layout(&flat, 800.0);
        assert!(lay.nodes.iter().all(|t| t.3.is_none()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simpipe_core::stats::{CoreStats, SimStats};

    /// The caches table sums the private caches of each level and keeps
    /// single caches (and names that only look numbered) as they are.
    #[test]
    fn caches_group_by_level() {
        let cache = |name: &str, acc: u64, miss: u64| {
            let mut c = simpipe_core::stats::NamedCacheStats { name: name.into(), ..Default::default() };
            c.stats.accesses = acc;
            c.stats.misses = miss;
            c.stats.writebacks = 1;
            c
        };
        let st = SimStats {
            caches: vec![
                cache("l1d.10", 100, 10),
                cache("l1i.0", 50, 1),
                cache("l1d.2", 300, 30),
                cache("l3", 40, 20),
                cache("l2.s0", 5, 1),
            ],
            ..Default::default()
        };
        let levels = cache_levels(&st);
        let names: Vec<(&str, usize)> = levels.iter().map(|l| (l.name, l.caches.len())).collect();
        assert_eq!(names, [("l1d", 2), ("l1i", 1), ("l3", 1), ("l2.s0", 1)]);
        assert_eq!((levels[0].sum.accesses, levels[0].sum.misses, levels[0].sum.writebacks), (400, 40, 2));
        assert_eq!(levels[2].sum.accesses, 40);
        let order: Vec<&str> = levels[0].caches.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(order, ["l1d.2", "l1d.10"], "in core order");
    }

    /// A pool busy every cycle of every core is 100% busy, however many cores.
    #[test]
    fn functional_unit_utilization_counts_every_core() {
        let core = |cycles| CoreStats { cycles, ..Default::default() };
        let one = SimStats { cycles: 1000, cores: vec![core(1000)], ..Default::default() };
        // Two ALUs, busy 1500 cycles in all: 75%.
        assert!((fu_utilization(1500, 2.0, &one) - 0.75).abs() < 1e-12);
        // Four cores of two ALUs each, every ALU busy every cycle: the
        // combined busy cycles are 4 x 2 x 1000 = 8000.
        let four = SimStats { cycles: 1000, cores: vec![core(1000); 4], ..Default::default() };
        assert!((fu_utilization(8000, 2.0, &four) - 1.0).abs() < 1e-12, "{}", fu_utilization(8000, 2.0, &four));
        // A core that finished early counts its own cycles only.
        let uneven = SimStats { cycles: 1000, cores: vec![core(1000), core(500)], ..Default::default() };
        assert!((fu_utilization(1500, 1.0, &uneven) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn y_grid_marks_are_nice_and_spaced() {
        // A 0..3 axis 60 points tall: base step is the value of 8 points.
        let marks = nice_grid(egui_plot::GridInput { bounds: (0.0, 3.0), base_step_size: 3.0 / 60.0 * 8.0 });
        let v: Vec<f64> = marks.iter().map(|m| m.value).collect();
        assert!(v.len() >= 2 && v.len() <= 4, "{v:?}");
        assert_eq!(v[0], 0.0);
        let step = v[1] - v[0];
        assert!(step * 60.0 / 3.0 >= 30.0, "at least 30 points apart");
        assert!([1.0, 2.0, 2.5, 5.0].iter().any(|m| ((step / 10f64.powf(step.log10().floor())) - m).abs() < 1e-9));
        assert!(nice_grid(egui_plot::GridInput { bounds: (1.0, 1.0), base_step_size: 0.0 }).is_empty());
    }
}
