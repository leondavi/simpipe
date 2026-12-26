//! Launch plans in the GPU tabs: the Launch tab's view of a plan (its
//! buffers, commands and streams, which run as given) and the GPU
//! Dashboard's plan card (the totals, a timeline of the commands on their
//! streams, and the launch whose statistics the dashboard shows).

use eframe::egui::{self, pos2, vec2, Color32, CornerRadius, FontId, Rect, RichText, Sense, Stroke, StrokeKind};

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
                egui::Grid::new("plan_cmds").num_columns(4).spacing([18.0, 5.0]).striped(true).show(ui, |ui| {
                    for h in ["#", "Stream", "Command", ""] {
                        ui.label(theme::caption(h));
                    }
                    ui.end_row();
                    for (i, (stream, kind, what)) in p.steps.iter().enumerate() {
                        ui.label(RichText::new(format!("{}", i + 1)).monospace().color(theme::TEXT_3));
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
        let sel = self
            .gpu_plan_sel
            .and_then(|c| view.kernels.iter().position(|k| k.0 == c))
            .or_else(|| view.default_kernel());
        let mut pick = None;
        theme::card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(theme::h(&format!("Launch plan  ·  {}", view.name)));
                let state = if view.done { ("finished", theme::SUCCESS) } else { ("running", theme::ACCENT) };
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
                    for (i, (cmd, st, running)) in view.kernels.iter().enumerate() {
                        let text = format!(
                            "#{} {}  ·  {}{}",
                            cmd + 1,
                            st.kernel,
                            fmt_count(st.cycles),
                            if *running { " (running)" } else { "" }
                        );
                        if launch_chip(ui, &text, sel == Some(i)).clicked() {
                            pick = Some(*cmd);
                        }
                    }
                });
            }
        });
        if pick.is_some() {
            self.gpu_plan_sel = pick;
        }
        sel
    }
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
