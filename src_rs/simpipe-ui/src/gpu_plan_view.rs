//! Launch plans in the GPU tabs: the Launch tab's view of a plan (its
//! buffers, commands and streams, which run as given, and where each
//! command stands), the GPU Dashboard's plan card (the totals, a timeline
//! of the commands on their streams, and the launch whose statistics the
//! dashboard shows) and the Cores tab's plan bar (the launch shown, what
//! the plan is doing between launches, and a picker of its launches).

use eframe::egui::{self, pos2, vec2, Color32, CornerRadius, FontId, Rect, RichText, Sense, Stroke, StrokeKind};
use simpipe_core::gpu::stream::CommandState;

use crate::app::App;
use crate::theme;
use crate::widgets::{self, fmt_count, kpi_grid, section_help, Icon, Kind, Kpi};
use crate::worker::PlanView;

/// The colour of a command kind on the timeline.
fn kind_color(kind: &str) -> Color32 {
    match kind {
        "upload" => theme::SERIES[0],
        "download" => theme::SERIES[1],
        "launch" => theme::SERIES[2],
        _ => theme::TEXT_3,
    }
}

/// A command's state as the plan views show it: label and colour.
fn state_style(s: CommandState) -> (&'static str, Color32) {
    match s {
        CommandState::Queued => ("queued", theme::TEXT_3),
        CommandState::Running => ("running", theme::ACCENT),
        CommandState::Done => ("done", theme::SUCCESS),
    }
}

fn kind_label(kind: &str) -> &'static str {
    match kind {
        "upload" => "Upload",
        "download" => "Download",
        "launch" => "Launch",
        "record" => "Record",
        "wait" => "Wait",
        _ => "Command",
    }
}

impl App {
    /// The Launch tab of a launch plan: read-only, as the plan runs it.
    pub(crate) fn plan_launch_tab(&mut self, ui: &mut egui::Ui) {
        let Some(p) = self.gpu_plan.clone() else { return };
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                section_help(
                    ui,
                    &format!("Launch plan  ·  {}", p.name()),
                    "A launch plan is a complete benchmark: its buffers (with their input data), the copies to and \
                     from the device, and every launch with its grid, WG size and arguments, on one or more \
                     streams. It runs whole, exactly as written.",
                );
                ui.label(
                    RichText::new(format!(
                        "{} commands  ·  {} launch{}  ·  {} stream{}  ·  {} buffer{}",
                        p.commands,
                        p.launches.len(),
                        if p.launches.len() == 1 { "" } else { "es" },
                        p.streams,
                        if p.streams == 1 { "" } else { "s" },
                        p.buffers.len(),
                        if p.buffers.len() == 1 { "" } else { "s" }
                    ))
                    .color(theme::ACCENT_2),
                );
                ui.add_space(4.0);
                ui.add(
                    egui::Label::new(theme::dim(format!(
                        "The Kernel tab shows `{}`; an edit there runs in the plan in its place.",
                        p.kernel_key
                    )))
                    .wrap(),
                );
            });
            ui.add_space(12.0);
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                section_help(
                    ui,
                    "Buffers",
                    "Allocated in device memory in this order. A buffer that is uploaded starts with the data the \
                     plan gives; the others start as zeros.",
                );
                egui::Grid::new("plan_bufs").num_columns(3).spacing([18.0, 6.0]).striped(true).show(ui, |ui| {
                    for h in ["Buffer", "Elements", "Initial value"] {
                        ui.label(theme::caption(h));
                    }
                    ui.end_row();
                    for b in &p.buffers {
                        ui.label(RichText::new(&b.name).monospace().color(theme::TEXT));
                        ui.label(
                            RichText::new(format!("{} \u{d7} {}", b.elem.name(), widgets::fmt_sep(b.count as u64)))
                                .monospace()
                                .color(theme::TEXT_2),
                        );
                        let init = b.init.describe(b.elem, b.count);
                        let shown = match b.init {
                            simpipe_core::gpu::plan::BufInit::List => format!("{init}, from the plan"),
                            _ => init,
                        };
                        ui.label(theme::dim(shown));
                        ui.end_row();
                    }
                });
            });
            ui.add_space(12.0);
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                section_help(
                    ui,
                    "Commands",
                    "Commands of one stream run in order; commands of different streams overlap when their \
                     dependences allow.",
                );
                let mut launches = p.launches.iter();
                // Where each command stands, while the plan runs and after.
                let live =
                    self.gpu_result.as_ref().and_then(|r| r.plan.clone()).filter(|v| v.timings.len() == p.steps.len());
                let cols = if live.is_some() { 5 } else { 4 };
                egui::Grid::new("plan_cmds").num_columns(cols).spacing([18.0, 5.0]).striped(true).show(ui, |ui| {
                    let heads: &[&str] = if live.is_some() {
                        &["#", "State", "Stream", "Command", ""]
                    } else {
                        &["#", "Stream", "Command", ""]
                    };
                    for h in heads {
                        ui.label(theme::caption(h));
                    }
                    ui.end_row();
                    for (i, (stream, kind, what)) in p.steps.iter().enumerate() {
                        ui.label(RichText::new(format!("{}", i + 1)).monospace().color(theme::TEXT_3));
                        if let Some(v) = &live {
                            let (label, c) = state_style(v.state(i));
                            ui.horizontal(|ui| {
                                let (r, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                                if v.state(i) == CommandState::Queued {
                                    ui.painter().circle_stroke(r.center(), 3.0, Stroke::new(1.2, c));
                                } else {
                                    ui.painter().circle_filled(r.center(), 3.5, c);
                                }
                                ui.label(RichText::new(label).size(12.0).color(c));
                            });
                        }
                        ui.label(RichText::new(format!("{stream}")).monospace().color(theme::TEXT_2));
                        ui.horizontal(|ui| {
                            let (r, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                            ui.painter().circle_filled(r.center(), 3.5, kind_color(kind));
                            ui.label(RichText::new(kind_label(kind)).color(theme::TEXT));
                            ui.label(RichText::new(what).monospace().color(theme::ACCENT));
                        });
                        let detail = if *kind == "launch" {
                            launches
                                .next()
                                .map(|l| {
                                    let args: Vec<String> = l
                                        .args
                                        .iter()
                                        .map(|a| match a {
                                            simpipe_core::gpu::plan::PlanArg::Buffer(n) => n.clone(),
                                            simpipe_core::gpu::plan::PlanArg::Int(x) => x.to_string(),
                                            simpipe_core::gpu::plan::PlanArg::Float(f) => format!("{f}"),
                                        })
                                        .collect();
                                    format!("grid {}  ·  WG {}  ·  ({})", dims(l.grid), dims(l.block), args.join(", "))
                                })
                                .unwrap_or_default()
                        } else {
                            p.buffers
                                .iter()
                                .find(|b| &b.name == what)
                                .map(|b| crate::wizard::fmt_bytes(4 * b.count as u64))
                                .unwrap_or_default()
                        };
                        ui.add(egui::Label::new(theme::hint(detail)).truncate());
                        ui.end_row();
                    }
                });
            });
            ui.add_space(12.0);
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.exec_model_card_pub(ui);
            });
            ui.add_space(12.0);
            ui.add_enabled_ui(!self.gpu_busy && self.kernel.is_ok(), |ui| {
                let label = if self.gpu_busy { "Running..." } else { "Run launch plan" };
                if widgets::button_sized(ui, Some(Icon::Play), label, Kind::Run, 38.0).clicked() {
                    self.launch_gpu();
                }
            });
        });
    }

    /// The GPU Dashboard's plan card: totals, the commands on a timeline,
    /// and the launch the cards below show. Returns the selected launch's
    /// position in `view.kernels`.
    pub(crate) fn plan_dashboard_card(&mut self, ui: &mut egui::Ui, view: &PlanView) -> Option<usize> {
        let sel = view.focus(self.gpu_plan_sel).and_then(|c| view.kernels.iter().position(|k| k.0 == c));
        let mut pick = None;
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(theme::h(&format!("Launch plan  ·  {}", view.name)));
                let state = if view.done {
                    ("finished", theme::SUCCESS)
                } else if self.gpu_running {
                    ("running", theme::ACCENT)
                } else {
                    ("paused", theme::WARN)
                };
                ui.label(RichText::new(state.0).family(theme::semibold()).color(state.1));
            });
            ui.add_space(6.0);
            let link = view.link.clone().unwrap_or_default();
            let copies: u64 =
                view.timings.iter().filter(|t| t.kind != "launch" && t.end > 0).map(|t| t.end - t.start).sum();
            let kernel: u64 = view.kernels.iter().map(|k| k.1.cycles).sum();
            let mut tiles = vec![
                Kpi::new("Total cycles", fmt_count(view.cycle)).hint(widgets::fmt_sep(view.cycle)),
                Kpi::new("Commands", format!("{} of {}", view.commands_done, view.timings.len())),
                Kpi::new("Launches", format!("{}", view.kernels.len()))
                    .hint(format!("{} kernel cycles in all", widgets::fmt_sep(kernel))),
                Kpi::new("Copy time", fmt_count(copies)).hint("Cycles the uploads and downloads took, summed"),
            ];
            if view.done {
                tiles.push(
                    Kpi::new("Host link", crate::wizard::fmt_bytes(link.upload_bytes + link.download_bytes)).hint(
                        format!(
                            "{} uploads ({}), {} downloads ({})",
                            link.uploads,
                            crate::wizard::fmt_bytes(link.upload_bytes),
                            link.downloads,
                            crate::wizard::fmt_bytes(link.download_bytes)
                        ),
                    ),
                );
            }
            kpi_grid(ui, tiles);
            ui.add_space(4.0);
            timeline(ui, view, sel.map(|i| view.kernels[i].0));
            ui.horizontal(|ui| {
                for k in ["upload", "launch", "download"] {
                    let (r, _) = ui.allocate_exact_size(vec2(10.0, 10.0), Sense::hover());
                    ui.painter().rect_filled(r.shrink(1.0), CornerRadius::same(2), kind_color(k));
                    ui.label(theme::caption(kind_label(k)));
                    ui.add_space(8.0);
                }
            });
            ui.add_space(8.0);
            if !view.kernels.is_empty() {
                ui.label(theme::caption("Launch shown below"));
                ui.add_space(2.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                    let follow = self.gpu_plan_sel.is_none();
                    if launch_chip(ui, "Follow the plan", follow)
                        .on_hover_text("Show the launch running now; between launches and at the end, the last one")
                        .clicked()
                    {
                        pick = Some(None);
                    }
                    for (i, (cmd, st, running)) in view.kernels.iter().enumerate() {
                        let text = format!(
                            "#{} {}  ·  {}{}",
                            cmd + 1,
                            st.kernel,
                            fmt_count(st.cycles),
                            if *running { " (running)" } else { "" }
                        );
                        if launch_chip(ui, &text, !follow && sel == Some(i)).clicked() {
                            pick = Some(Some(*cmd));
                        }
                    }
                });
            }
        });
        if let Some(p) = pick {
            self.pick_plan_launch(p);
            return view.focus(p).and_then(|c| view.kernels.iter().position(|k| k.0 == c));
        }
        sel
    }

    /// The Cores tab's plan bar: the plan and the launch shown (or what the
    /// plan is doing while no launch runs), a strip of its launches and a
    /// picker of the launch shown. Its height never changes as the plan
    /// moves from launch to copy to launch, so the view below keeps still.
    pub(crate) fn plan_cores_bar(&mut self, ui: &mut egui::Ui, view: &PlanView, focus: Option<usize>) {
        let mut pick: Option<Option<usize>> = None;
        let activity = view.activity();
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            let picker_w = 232.0f32.min(ui.available_width() * 0.42);
            ui.horizontal(|ui| {
                let left = (ui.available_width() - picker_w - 16.0).max(120.0);
                ui.vertical(|ui| {
                    ui.set_width(left);
                    let state = if view.done {
                        ("finished", theme::SUCCESS)
                    } else if self.gpu_running {
                        ("running", theme::ACCENT)
                    } else {
                        ("paused", theme::WARN)
                    };
                    let launches = view.launch_cmds().count();
                    let done = view.launch_cmds().filter(|&c| view.state(c) == CommandState::Done).count();
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        ui.label(theme::caption("Launch plan"));
                        ui.label(RichText::new(&view.name).size(12.0).color(theme::TEXT_2));
                        ui.label(RichText::new("·").size(12.0).color(theme::TEXT_3));
                        ui.label(RichText::new(state.0).size(12.0).family(theme::semibold()).color(state.1));
                        ui.label(RichText::new("·").size(12.0).color(theme::TEXT_3));
                        ui.add(
                            egui::Label::new(
                                RichText::new(format!("{done} of {launches} launches done"))
                                    .size(12.0)
                                    .color(theme::TEXT_3),
                            )
                            .truncate(),
                        );
                    });
                    ui.add_space(3.0);
                    // The title and the line below it: the launch shown, or
                    // what the plan does while no launch runs.
                    let (title, line, dot, icon) = match (&activity, focus) {
                        (Some(a), shown) => {
                            let line = match shown.and_then(|c| view.launch_pos(c)) {
                                Some((i, n)) => format!("{}  ·  launch {i} of {n} shown below", a.detail),
                                None => a.detail.clone(),
                            };
                            let icon = match a.kind {
                                "download" => Icon::Export,
                                "wait" => Icon::Clock,
                                _ => Icon::Upload,
                            };
                            (a.title.clone(), line, None, icon)
                        }
                        (None, Some(c)) => {
                            let dot = match view.state(c) {
                                CommandState::Running if self.gpu_running => theme::SUCCESS,
                                CommandState::Running => theme::WARN,
                                CommandState::Done => theme::SUCCESS,
                                CommandState::Queued => theme::TEXT_3,
                            };
                            (view.launch_title(c), self.plan_launch_status(view, c), Some(dot), Icon::Dot)
                        }
                        (None, None) => ("Starting the plan".to_string(), String::new(), None, Icon::Clock),
                    };
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 7.0;
                        match dot {
                            Some(c) => {
                                let (r, _) = ui.allocate_exact_size(vec2(8.0, 16.0), Sense::hover());
                                ui.painter().circle_filled(r.center(), 4.0, c);
                            }
                            None => {
                                widgets::icon(ui, icon, 15.0, theme::ACCENT);
                            }
                        }
                        let t = RichText::new(&title).family(theme::semibold()).size(15.0).color(theme::TEXT);
                        ui.add(egui::Label::new(t).truncate());
                    });
                    ui.add(egui::Label::new(theme::dim(line)).truncate());
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let value = match (self.gpu_plan_sel, focus) {
                        (Some(_), Some(c)) => match view.launch_pos(c) {
                            Some((i, n)) => format!("Launch {i} of {n}"),
                            None => view.name(c).to_string(),
                        },
                        _ => "Following the plan".to_string(),
                    };
                    let resp = crate::app::picker_button(ui, &value, "LAUNCH SHOWN", picker_w)
                        .on_hover_text("Pick a launch to inspect, or follow the plan as it runs");
                    self.marks.insert("plan_launch_pick".into(), resp.rect);
                    egui::Popup::menu(&resp).width(300.0).show(|ui| {
                        let r = ui.add(
                            egui::Button::selectable(
                                self.gpu_plan_sel.is_none(),
                                RichText::new("Follow the plan").family(theme::semibold()).color(theme::TEXT),
                            )
                            .min_size(vec2(280.0, 0.0)),
                        );
                        ui.label(theme::hint("The launch running now; between launches and at the end, the last one"));
                        if r.clicked() {
                            pick = Some(None);
                            ui.close();
                        }
                        ui.separator();
                        ui.label(theme::caption("Launches"));
                        egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                            let all: Vec<usize> = view.launch_cmds().collect();
                            for (i, &c) in all.iter().enumerate() {
                                let st = view.state(c);
                                let kept = view.cores_of(c).is_some();
                                let (label, col) = match st {
                                    CommandState::Done if !kept => ("not kept", theme::TEXT_3),
                                    _ => state_style(st),
                                };
                                let on = self.gpu_plan_sel == Some(c);
                                let text = format!("{}  ·  {}", i + 1, view.name(c));
                                let r = ui.add_enabled(
                                    st != CommandState::Queued,
                                    egui::Button::selectable(on, RichText::new(text).color(theme::TEXT))
                                        .shortcut_text(RichText::new(label).size(11.0).color(col))
                                        .min_size(vec2(280.0, 0.0)),
                                );
                                if r.clicked() {
                                    pick = Some(Some(c));
                                    ui.close();
                                }
                            }
                        });
                    });
                });
            });
            ui.add_space(10.0);
            if let Some(c) = launch_strip(ui, view, focus) {
                pick = Some(Some(c));
            }
        });
        if let Some(p) = pick {
            self.pick_plan_launch(p);
        }
    }

    /// One line on the launch shown: running since when, alongside which
    /// launches, or when it finished.
    fn plan_launch_status(&self, view: &PlanView, cmd: usize) -> String {
        let t = &view.timings[cmd];
        match view.state(cmd) {
            CommandState::Running => {
                let others: Vec<String> = view
                    .running_launches()
                    .into_iter()
                    .filter(|&c| c != cmd)
                    .map(|c| format!("launch {} ({})", view.launch_pos(c).map_or(0, |p| p.0), view.name(c)))
                    .collect();
                let mut s = format!("Running on stream {} since cycle {}", t.stream, widgets::fmt_sep(t.start));
                if !others.is_empty() {
                    s.push_str(&format!("  ·  alongside {}", others.join(", ")));
                }
                s
            }
            CommandState::Done => format!(
                "Finished on stream {} at cycle {}  ·  {} cycles",
                t.stream,
                widgets::fmt_sep(t.end),
                widgets::fmt_sep(t.end.saturating_sub(t.start))
            ),
            CommandState::Queued => "Not started".to_string(),
        }
    }
}

/// The plan's launches as a strip of segments: done, running or queued,
/// the one shown outlined. A click on one that started shows it.
fn launch_strip(ui: &mut egui::Ui, view: &PlanView, focus: Option<usize>) -> Option<usize> {
    let all: Vec<usize> = view.launch_cmds().collect();
    let n = all.len().max(1);
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 14.0), Sense::click());
    let gap = if n > 48 { 1.0 } else { 3.0 };
    let seg = ((w - gap * (n as f32 - 1.0)) / n as f32).max(1.0);
    let p = ui.painter_at(rect.expand(2.0));
    let mut hovered = None;
    for (i, &c) in all.iter().enumerate() {
        let x = rect.left() + i as f32 * (seg + gap);
        let r = Rect::from_min_size(pos2(x, rect.center().y - 3.0), vec2(seg, 6.0));
        let st = view.state(c);
        let fill = match st {
            CommandState::Done => theme::mix(theme::CARD, theme::SUCCESS, 0.55),
            CommandState::Running => theme::ACCENT,
            CommandState::Queued => theme::mix(theme::RAISED, theme::BORDER_STRONG, 0.6),
        };
        let shown = focus == Some(c);
        let hot = resp.hover_pos().is_some_and(|m| m.x >= x - gap / 2.0 && m.x < x + seg + gap / 2.0);
        let r = if shown || hot { r.expand2(vec2(0.0, 1.5)) } else { r };
        p.rect_filled(r, CornerRadius::same(3), fill);
        if shown {
            p.rect_stroke(r.expand(1.5), CornerRadius::same(4), Stroke::new(1.5, theme::TEXT), StrokeKind::Outside);
        }
        if hot {
            hovered = Some((i, c, st));
        }
    }
    let mut pick = None;
    if let Some((i, c, st)) = hovered {
        let state = match st {
            CommandState::Done if view.cores_of(c).is_none() => "finished (final state not kept)",
            CommandState::Done => "finished, click to inspect its final state",
            CommandState::Running => "running, click to follow it",
            CommandState::Queued => "not started yet",
        };
        let text = format!("Launch {} of {}: {}\n{state}", i + 1, all.len(), view.name(c));
        if st == CommandState::Queued {
            resp.clone().on_hover_text(text);
        } else {
            let r = resp.clone().on_hover_text(text).on_hover_cursor(egui::CursorIcon::PointingHand);
            if r.clicked() {
                pick = Some(c);
            }
        }
    }
    pick
}

fn dims(d: [u32; 3]) -> String {
    match d {
        [x, 1, 1] => x.to_string(),
        [x, y, 1] => format!("{x} x {y}"),
        [x, y, z] => format!("{x} x {y} x {z}"),
    }
}

/// A selectable launch in the plan card.
fn launch_chip(ui: &mut egui::Ui, text: &str, on: bool) -> egui::Response {
    let font = FontId::new(12.0, theme::semibold());
    let g = ui.painter().layout_no_wrap(text.to_string(), font, if on { theme::ON_FILL } else { theme::TEXT_2 });
    let size = vec2(g.size().x + 20.0, 26.0);
    let (r, resp) = ui.allocate_exact_size(size, Sense::click());
    let fill = if on {
        theme::ACCENT_FILL
    } else if resp.hovered() {
        theme::HOVER
    } else {
        theme::RAISED
    };
    let stroke = if on { theme::ACCENT_FILL } else { theme::BORDER };
    ui.painter().rect(r, CornerRadius::same(13), fill, Stroke::new(1.0, stroke), StrokeKind::Inside);
    ui.painter().galley(pos2(r.min.x + 10.0, r.center().y - g.size().y / 2.0), g, theme::TEXT);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// The commands on their streams, one row per stream, over the plan's
/// cycles (the selected launch outlined).
fn timeline(ui: &mut egui::Ui, view: &PlanView, selected: Option<usize>) {
    let streams = view.timings.iter().map(|t| t.stream as usize + 1).max().unwrap_or(1);
    let total = view.cycle.max(view.timings.iter().map(|t| t.end).max().unwrap_or(0)).max(1);
    let row_h = 18.0;
    let label_w = 64.0;
    let w = ui.available_width();
    let h = streams as f32 * (row_h + 6.0) + 20.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(w, h), Sense::hover());
    let p = ui.painter_at(rect);
    let x0 = rect.left() + label_w;
    let span = (rect.right() - x0 - 4.0).max(10.0);
    let x = |c: u64| x0 + span * (c as f32 / total as f32);
    let mut hover = None;
    for s in 0..streams {
        let y = rect.top() + s as f32 * (row_h + 6.0);
        p.text(
            pos2(rect.left(), y + row_h / 2.0),
            egui::Align2::LEFT_CENTER,
            format!("stream {s}"),
            FontId::new(11.0, theme::semibold()),
            theme::TEXT_3,
        );
        let lane = Rect::from_min_size(pos2(x0, y), vec2(span, row_h));
        p.rect_filled(lane, CornerRadius::same(4), theme::mix(theme::CARD, theme::BG, 0.5));
    }
    for (i, t) in view.timings.iter().enumerate() {
        // A command not started yet, or an instant one (record, wait).
        let running = t.end == 0 && (t.start > 0 || view.kernels.iter().any(|k| k.0 == i && k.2));
        if t.end == 0 && !running {
            continue;
        }
        let end = if t.end == 0 { view.cycle } else { t.end };
        let y = rect.top() + t.stream as f32 * (row_h + 6.0);
        let r = Rect::from_min_max(pos2(x(t.start), y + 2.0), pos2(x(end).max(x(t.start) + 2.0), y + row_h - 2.0));
        let c = kind_color(&t.kind);
        p.rect_filled(r, CornerRadius::same(3), if running { theme::mix(c, theme::CARD, 0.35) } else { c });
        if selected == Some(i) {
            p.rect_stroke(r.expand(1.5), CornerRadius::same(4), Stroke::new(1.5, theme::TEXT), StrokeKind::Outside);
        }
        if resp.hover_pos().is_some_and(|m| r.expand(1.0).contains(m)) {
            hover = Some((i, t.clone()));
        }
    }
    // Axis: 0 and the total.
    let ya = rect.top() + streams as f32 * (row_h + 6.0) + 2.0;
    let small = FontId::new(10.5, egui::FontFamily::Proportional);
    p.text(pos2(x0, ya), egui::Align2::LEFT_TOP, "0", small.clone(), theme::TEXT_3);
    p.text(
        pos2(x0 + span, ya),
        egui::Align2::RIGHT_TOP,
        format!("{} cycles", widgets::fmt_sep(total)),
        small,
        theme::TEXT_3,
    );
    if let Some((i, t)) = hover {
        resp.on_hover_ui_at_pointer(|ui| {
            ui.label(RichText::new(format!("#{} {} {}", i + 1, kind_label(&t.kind), t.label)).color(theme::TEXT));
            let end = if t.end == 0 { "running".to_string() } else { widgets::fmt_sep(t.end) };
            ui.label(theme::dim(format!(
                "stream {}  ·  cycles {} .. {}{}",
                t.stream,
                widgets::fmt_sep(t.start),
                end,
                if t.end > 0 { format!(" ({})", widgets::fmt_sep(t.end - t.start)) } else { String::new() }
            )));
        });
    }
}
