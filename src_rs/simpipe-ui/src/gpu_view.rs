//! GPU-mode tabs: kernel editor, launch setup, dashboard and buffers.

use std::sync::Arc;

use eframe::egui::{self, pos2, text::LayoutJob, vec2, Color32, FontId, RichText, Stroke, TextFormat};
use egui_plot::Line;

use crate::app::App;
use crate::theme;
use crate::widgets::{self, bar_list, fmt_count, gauge, kpi_grid, section, section_help, stacked_bar, Icon, Kind, Kpi};
use crate::worker::{BufSpec, BufType};

/// Token classes of the SIMT assembly highlighter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tok {
    Comment,
    Directive,
    Label,
    Opcode,
    Register,
    Special,
    Number,
    Guard,
    Plain,
}

pub(crate) fn tok_color(t: Tok) -> Color32 {
    match t {
        Tok::Comment => Color32::from_rgb(0x8B, 0x9A, 0x86),
        Tok::Directive => Color32::from_rgb(0xD7, 0x9C, 0xE8),
        Tok::Label => theme::ACCENT,
        Tok::Opcode => Color32::from_rgb(0x9C, 0xDC, 0xFE),
        Tok::Register => theme::ACCENT_2,
        Tok::Special => theme::WARN,
        Tok::Number => Color32::from_rgb(0xC6, 0xE0, 0xA8),
        Tok::Guard => theme::ERROR,
        Tok::Plain => theme::TEXT,
    }
}

/// Split one line of SIMT assembly into highlighted spans (byte ranges).
pub fn tokenize_line(line: &str) -> Vec<(usize, usize, Tok)> {
    let mut out = Vec::new();
    let code_end = [line.find("//"), line.find('#')].into_iter().flatten().min().unwrap_or(line.len());
    let code = &line[..code_end];
    let mut first_word = true;
    let bytes = code.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_whitespace() || ",[]()+{}".contains(c) {
            out.push((i, i + 1, Tok::Plain));
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && !(bytes[i] as char).is_whitespace() && !",[]()+{}".contains(bytes[i] as char) {
            i += 1;
        }
        let w = &code[start..i];
        let tok = if w.starts_with('@') {
            Tok::Guard
        } else if w.ends_with(':') {
            Tok::Label
        } else if w.starts_with('.') && first_word {
            Tok::Directive
        } else if w.starts_with('%') {
            Tok::Special
        } else if (w.starts_with('r') || w.starts_with('p'))
            && w.len() > 1
            && w[1..].chars().all(|c| c.is_ascii_digit())
        {
            Tok::Register
        } else if w.starts_with(|c: char| c.is_ascii_digit() || c == '-') {
            Tok::Number
        } else if first_word {
            Tok::Opcode
        } else {
            Tok::Plain
        };
        if tok != Tok::Guard && tok != Tok::Label {
            first_word = false;
        }
        out.push((start, i, tok));
    }
    if code_end < line.len() {
        out.push((code_end, line.len(), Tok::Comment));
    }
    out
}

pub fn highlight(text: &str) -> LayoutJob {
    let mut job = LayoutJob::default();
    let font = FontId::monospace(13.0);
    let mut first = true;
    for line in text.split('\n') {
        if !first {
            job.append("\n", 0.0, TextFormat::simple(font.clone(), theme::TEXT));
        }
        first = false;
        for (a, b, t) in tokenize_line(line) {
            job.append(&line[a..b], 0.0, TextFormat::simple(font.clone(), tok_color(t)));
        }
    }
    job
}

/// The Kernel tab's one-line description of an assembled kernel.
/// A pane's caption on a row `h` high: the text is shortened (in full on
/// hover) to leave room for what `right` adds from the right edge.
fn pane_caption(ui: &mut egui::Ui, w: f32, h: f32, text: &str, right: impl FnOnce(&mut egui::Ui)) {
    ui.allocate_ui_with_layout(vec2(w, h), egui::Layout::right_to_left(egui::Align::Center), |ui| {
        ui.set_min_size(vec2(w, h));
        right(ui);
        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.add(egui::Label::new(theme::caption(text)).truncate());
        });
    });
}

fn kernel_summary(name: &str, instrs: usize, regs: u32, local_bytes: u32, params: u32) -> String {
    format!(
        "{name}  ·  {instrs} instructions  ·  {regs} registers  ·  {local_bytes} B local memory  ·  {params} params"
    )
}

impl App {
    pub(crate) fn kernel_tab(&mut self, ui: &mut egui::Ui) {
        // The buttons are placed first, from the right, so the summary gets
        // the width that is left and is shortened (full text on hover)
        // instead of running under them on a narrow window.
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if widgets::button(ui, Some(Icon::Save), "Save", Kind::Secondary).clicked() {
                    if let Some(p) = crate::dialogs::FileDialog::new()
                        .add_filter("SIMT", &["simt"])
                        .set_file_name("kernel.simt")
                        .save_file()
                    {
                        if let Err(e) = std::fs::write(&p, &self.kernel_src) {
                            self.log(crate::app::Level::Error, e.to_string());
                        }
                    }
                }
                if widgets::button(ui, Some(Icon::Check), "Assemble", Kind::Secondary).clicked() {
                    self.assemble();
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    widgets::icon(ui, Icon::Gpu, 16.0, theme::TEXT_2);
                    ui.label(theme::h(&self.kernel_name));
                    ui.add_space(8.0);
                    match &self.kernel {
                        Ok(k) => {
                            widgets::icon(ui, Icon::Check, 14.0, theme::SUCCESS);
                            ui.add(
                                egui::Label::new(theme::dim(kernel_summary(
                                    &k.name,
                                    k.instrs.len(),
                                    k.regs_used,
                                    k.shared_bytes,
                                    k.params_used,
                                )))
                                .truncate(),
                            );
                        }
                        Err(_) => {
                            widgets::icon(ui, Icon::Warn, 14.0, theme::ERROR);
                            ui.label(RichText::new("Assembly failed").color(theme::ERROR));
                        }
                    }
                });
            });
        });
        ui.add_space(8.0);
        let err_line = self.kernel.as_ref().err().and_then(|e| parse_err_line(e));
        // Two equal panes that always fit the width, their captions on
        // rows of one height so the frames line up.
        let gap = 16.0;
        let pane_w = ((ui.available_width() - gap) / 2.0).floor();
        let cap_h = ui.spacing().interact_size.y;
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            ui.vertical(|ui| {
                ui.set_width(pane_w);
                pane_caption(ui, pane_w, cap_h, "Source", |_| {});
                theme::card_frame().fill(theme::BG).inner_margin(egui::Margin::same(6)).show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("kernel_src")
                        .auto_shrink([false, false])
                        .max_height(ui.available_height() - 70.0)
                        .show(ui, |ui| {
                            ui.horizontal_top(|ui| {
                                // The gutter is painted after the editor, from
                                // its layout: a line that wraps has one number,
                                // on its first row.
                                let font = FontId::monospace(13.0);
                                let digits = self.kernel_src.lines().count().max(1).to_string().len().max(3);
                                let gutter_w = widgets::text_width(ui, &"9".repeat(digits), font.clone());
                                let (gutter, _) = ui.allocate_exact_size(vec2(gutter_w, 1.0), egui::Sense::hover());
                                let mut layouter =
                                    |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap: f32| -> Arc<egui::Galley> {
                                        let mut job = highlight(buf.as_str());
                                        job.wrap.max_width = wrap;
                                        ui.fonts_mut(|f| f.layout_job(job))
                                    };
                                let out = egui::TextEdit::multiline(&mut self.kernel_src)
                                    .code_editor()
                                    .frame(egui::Frame::NONE)
                                    .desired_width(f32::INFINITY)
                                    .desired_rows(30)
                                    .layouter(&mut layouter)
                                    .show(ui);
                                let p = ui.painter();
                                let (mut line, mut first_row) = (1usize, true);
                                for row in &out.galley.rows {
                                    if first_row {
                                        let c = if Some(line) == err_line { theme::ERROR } else { theme::TEXT_3 };
                                        let y = out.galley_pos.y + row.min_y();
                                        p.text(
                                            pos2(gutter.right(), y),
                                            egui::Align2::RIGHT_TOP,
                                            line.to_string(),
                                            font.clone(),
                                            c,
                                        );
                                        line += 1;
                                    }
                                    first_row = row.ends_with_newline;
                                }
                                if out.response.changed() {
                                    self.kernel = gpu_quick_check(&self.kernel_src);
                                }
                            });
                        });
                });
                if let Err(e) = &self.kernel {
                    egui::Frame::new()
                        .fill(theme::mix(theme::BG, theme::ERROR, 0.12))
                        .stroke(Stroke::new(1.0, theme::mix(theme::BG, theme::ERROR, 0.5)))
                        .corner_radius(8)
                        .inner_margin(egui::Margin::same(10))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                widgets::icon(ui, Icon::Warn, 14.0, theme::ERROR);
                                ui.label(RichText::new(e).monospace().color(theme::TEXT));
                            });
                        });
                }
            });
            ui.vertical(|ui| {
                ui.set_width(pane_w);
                let pc = self.gpu_cores.listing_pc;
                let mut clear = false;
                let plan_now = self.plan_listing_note();
                pane_caption(ui, pane_w, cap_h, "Assembled listing with automatic reconvergence points", |ui| {
                    if let Some(pc) = pc {
                        if widgets::icon_button(ui, Icon::Close, "Clear the highlight").clicked() {
                            clear = true;
                        }
                        ui.label(RichText::new(format!("PC {pc} from the Cores tab")).size(11.5).color(theme::ACCENT));
                    } else if let Some((text, live, tip)) = plan_now {
                        let c = if live { theme::SUCCESS } else { theme::TEXT_3 };
                        ui.label(RichText::new(text).size(11.5).color(c)).on_hover_text(tip);
                    }
                });
                if clear {
                    self.gpu_cores.listing_pc = None;
                }
                theme::card_frame().inner_margin(egui::Margin::same(10)).show(ui, |ui| {
                    let at = self.cores_pc_counts();
                    let (focus, scroll) = (self.gpu_cores.listing_pc, &mut self.gpu_cores.listing_scroll);
                    let out =
                        egui::ScrollArea::both().id_salt("kernel_listing").auto_shrink([false, false]).show(ui, |ui| {
                            match &self.kernel {
                                Ok(k) => {
                                    crate::gpu_cores::kernel_listing(ui, k, focus, scroll, &at);
                                }
                                Err(_) => {
                                    ui.label(theme::hint("Fix the error to see the listing."));
                                }
                            }
                        });
                    widgets::note_hscroll(ui.ctx(), out.inner_rect);
                });
            });
        });
    }

    /// What a running plan does, for the Kernel tab's listing: (note,
    /// whether it runs the kernel shown, tooltip).
    fn plan_listing_note(&self) -> Option<(String, bool, String)> {
        if !self.gpu_busy {
            return None;
        }
        let view = self.gpu_result.as_ref()?.plan.as_ref()?;
        let name = self.kernel.as_ref().ok()?.name.as_str();
        let running = view.running_launches();
        if let Some(&c) = running.iter().find(|&&c| view.name(c) == name) {
            let (i, n) = view.launch_pos(c)?;
            let tip = "The badges count the SGs of the selected CU at each instruction".to_string();
            return Some((format!("Live: launch {i} of {n}"), true, tip));
        }
        let &c = running.first()?;
        let (i, n) = view.launch_pos(c)?;
        let tip = format!("The plan is running launch {i} of {n}, {}; this listing is {name}", view.name(c));
        Some((format!("Running: {}", view.name(c)), false, tip))
    }

    pub(crate) fn launch_tab(&mut self, ui: &mut egui::Ui) {
        if self.gpu_plan.is_some() {
            return self.plan_launch_tab(ui);
        }
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                section(ui, "Launch geometry");
                egui::Grid::new("dims").num_columns(4).spacing([10.0, 8.0]).show(ui, |ui| {
                    let rows = [
                        ("Grid (WGs)", "Work-Groups (WGs) in the launch, per dimension.", &mut self.grid),
                        (
                            "WG (threads)",
                            "Threads per Work-Group (WG), per dimension. A WG runs on one Compute Unit (CU) \
                             and is split into Sub-Groups (SGs).",
                            &mut self.block,
                        ),
                    ];
                    for (name, tip, dims) in rows {
                        ui.label(theme::dim(name)).on_hover_text(tip);
                        for (i, d) in dims.iter_mut().enumerate() {
                            ui.add(egui::DragValue::new(d).range(1..=65535).prefix(["x  ", "y  ", "z  "][i]));
                        }
                        ui.end_row();
                    }
                });
                let blocks = self.grid.iter().product::<u32>() as u64;
                let tpb = self.block.iter().product::<u32>() as u64;
                let warp = self.gpu_cfg().map(|c| c.warp_size as u64).unwrap_or(32).max(1);
                ui.add_space(6.0);
                ui.label(RichText::new(format!(
                    "{} threads  ·  {} WGs  ·  {} SGs",
                    widgets::fmt_sep(blocks * tpb),
                    widgets::fmt_sep(blocks),
                    widgets::fmt_sep(blocks * tpb.div_ceil(warp))
                )).color(theme::ACCENT_2));
            });
            ui.add_space(12.0);
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                section_help(ui, "Kernel arguments", "Buffers are allocated in device memory and passed first (as 32-bit addresses), followed by the scalars. Read them with ld.arg rD, [i].");
                let mut remove = None;
                egui::Grid::new("bufs").num_columns(5).spacing([12.0, 6.0]).show(ui, |ui| {
                    for h in ["Param", "Type", "Elements", "Initial value", ""] {
                        ui.label(theme::caption(h));
                    }
                    ui.end_row();
                    for (i, b) in self.buffers.iter_mut().enumerate() {
                        ui.add_sized([104.0, 22.0], egui::Label::new(RichText::new(format!("[{i}] buffer")).monospace().color(theme::TEXT)).extend());
                        egui::ComboBox::from_id_salt(("bt", i)).selected_text(b.ty.name()).width(70.0).show_ui(ui, |ui| {
                            for t in BufType::ALL {
                                ui.selectable_value(&mut b.ty, t, t.name());
                            }
                        });
                        ui.add(egui::DragValue::new(&mut b.count).range(1..=16_777_216).speed(16.0));
                        ui.horizontal(|ui| {
                            let named = ["zero", "iota", "rand", "ones"];
                            let is_const = !named.contains(&b.init.as_str());
                            let label = match b.init.as_str() {
                                "zero" => "Zeros",
                                "iota" => "0, 1, 2, ...",
                                "rand" => "Random",
                                "ones" => "Ones",
                                _ => "Constant",
                            };
                            egui::ComboBox::from_id_salt(("bi", i)).selected_text(label).width(110.0).show_ui(ui, |ui| {
                                for (k, l) in [("zero", "Zeros"), ("iota", "0, 1, 2, ..."), ("rand", "Random"), ("ones", "Ones")] {
                                    ui.selectable_value(&mut b.init, k.to_string(), l);
                                }
                                if ui.selectable_label(is_const, "Constant").clicked() && !is_const {
                                    b.init = "1".into();
                                }
                            });
                            if is_const {
                                ui.add(egui::TextEdit::singleline(&mut b.init).desired_width(70.0));
                            }
                        });
                        if widgets::icon_button(ui, Icon::Close, "Remove buffer").clicked() {
                            remove = Some(i);
                        }
                        ui.end_row();
                    }
                });
                if let Some(i) = remove {
                    self.buffers.remove(i);
                }
                if widgets::button(ui, Some(Icon::Plus), "Add buffer", Kind::Ghost).clicked() {
                    let n = self.buffers.last().map(|b| b.count).unwrap_or(1024);
                    self.buffers.push(BufSpec { ty: BufType::F32, count: n, init: "zero".into() });
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label(theme::dim(format!("Scalar arguments (params [{}] onward)", self.buffers.len())));
                    ui.add(egui::TextEdit::singleline(&mut self.scalars).hint_text("e.g. 4096, 2.5, 0x10").desired_width(260.0));
                });
                if let Ok(k) = &self.kernel {
                    let given = self.buffers.len() + self.scalars.split([',', ' ']).filter(|s| !s.trim().is_empty()).count();
                    if (k.params_used as usize) > given {
                        ui.horizontal(|ui| {
                            widgets::icon(ui, Icon::Warn, 14.0, theme::WARN);
                            ui.label(RichText::new(format!("The kernel reads {} parameters but only {given} are provided.", k.params_used)).color(theme::WARN));
                        });
                    }
                }
            });
            ui.add_space(12.0);
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.exec_model_card(ui);
            });
            ui.add_space(12.0);
            ui.add_enabled_ui(!self.gpu_busy && self.kernel.is_ok(), |ui| {
                let label = if self.gpu_busy { "Running..." } else { "Launch kernel" };
                if widgets::button_sized(ui, Some(Icon::Play), label, Kind::Run, 38.0).clicked() {
                    self.launch_gpu();
                }
            });
        });
    }

    /// [`App::exec_model_card`] for the plan view.
    pub(crate) fn exec_model_card_pub(&mut self, ui: &mut egui::Ui) {
        self.exec_model_card(ui);
    }

    /// Execution-model selector and its parameters (edits the GPU configuration).
    fn exec_model_card(&mut self, ui: &mut egui::Ui) {
        section_help(
            ui,
            "Execution model",
            "How threads are scheduled for issue. The same kernel gives the same results under every model; only \
             the timing and the statistics change. Every parameter is also in the GPU configuration editor.",
        );
        const MODELS: [(&str, &str); 3] = [
            ("simt", "SIMT: each Sub-Group (SG) issues in lockstep with one PC; divergent paths run one after the other on a reconvergence stack."),
            ("its", "Independent thread scheduling: every thread has its own PC; lanes that share a PC issue together and reconverge at convergence barriers."),
            ("mimd", "MIMD: every thread is an independent scalar context on an array of in-order cores per CU; no SGs issue together and nothing is coalesced across threads."),
        ];
        let v = &mut self.gpu_cfg_value;
        let cur = v.get("exec_model").and_then(|m| m.as_str()).unwrap_or("simt").to_string();
        let sel = MODELS.iter().position(|m| m.0 == cur).unwrap_or(0);
        if let Some(i) = widgets::segmented(ui, "exec_model", &["SIMT", "ITS", "MIMD"], sel, 30.0) {
            v["exec_model"] = serde_json::json!(MODELS[i].0);
        }
        ui.add_space(4.0);
        ui.label(theme::dim(MODELS[sel].1));
        ui.add_space(4.0);
        let num = |ui: &mut egui::Ui, v: &mut serde_json::Value, label: &str, tip: &str, max: u64| {
            ui.label(theme::dim(label)).on_hover_text(tip);
            let mut x = v.as_u64().unwrap_or(0);
            if ui.add(egui::DragValue::new(&mut x).range(0..=max)).changed() {
                *v = serde_json::json!(x);
            }
            ui.end_row();
        };
        match MODELS[sel].0 {
            "its" => {
                egui::Grid::new("its_params").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                    num(
                        ui,
                        &mut v["its"]["yield_backedges"],
                        "Yield after back-edges",
                        "Waiting threads are released when the running threads of their SG spin: this many backward branches of a loop whose exit depends on memory, with unchanged registers and no thread arriving at the barrier in between (forward progress for spin locks).",
                        1 << 20,
                    );
                });
            }
            "mimd" => {
                egui::Grid::new("mimd_params").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                    num(
                        ui,
                        &mut v["mimd"]["cores_per_sm"],
                        "Cores per CU",
                        "0 = one per ALU lane (alu.units x alu.lanes).",
                        4096,
                    );
                    num(
                        ui,
                        &mut v["mimd"]["threads_per_core"],
                        "Threads per core",
                        "Hardware thread contexts per core (0 = the SIMT thread capacity spread over the cores).",
                        4096,
                    );
                    ui.label(theme::dim("Thread policy"))
                        .on_hover_text("rr: fine-grained round robin; gto: switch on stall.");
                    let pol = v["mimd"]["thread_policy"].as_str().unwrap_or("rr").to_string();
                    egui::ComboBox::from_id_salt("mimd_policy").selected_text(&pol).show_ui(ui, |ui| {
                        for p in ["rr", "gto"] {
                            if ui.selectable_label(pol == p, p).clicked() {
                                v["mimd"]["thread_policy"] = serde_json::json!(p);
                            }
                        }
                    });
                    ui.end_row();
                    num(
                        ui,
                        &mut v["mimd"]["coalesce_window"],
                        "Coalescing window",
                        "Merge global requests to a sector another core requested within this many cycles (0 = off).",
                        1024,
                    );
                });
                if let Ok(c) = self.gpu_cfg() {
                    let (cores, tpc) = c.mimd_shape();
                    ui.label(theme::hint(format!(
                        "{cores} cores x {tpc} threads = {} thread contexts per CU",
                        widgets::fmt_sep(cores as u64 * tpc as u64)
                    )));
                }
            }
            _ => {}
        }
    }

    pub(crate) fn gpu_dashboard(&mut self, ui: &mut egui::Ui) {
        let launching = self.gpu_first_issue_pending();
        let Some(r) = self.gpu_result.take() else {
            ui.add_space(70.0);
            ui.vertical_centered(|ui| {
                widgets::icon(ui, Icon::Gpu, 34.0, theme::TEXT_3);
                ui.label(theme::h1("No launch yet"));
                ui.label(theme::dim("Launch a kernel (Cmd+Enter) to see its statistics."));
            });
            return;
        };
        // Held out of `self` while the views (which take `&mut self`) draw.
        self.gpu_dashboard_with(ui, &r, launching);
        if self.gpu_result.is_none() {
            self.gpu_result = Some(r);
            self.sync_plan_stats();
        }
    }

    fn gpu_dashboard_with(&mut self, ui: &mut egui::Ui, r: &crate::worker::GpuResult, launching: Option<u64>) {
        // Shared, so the copy is cheap.
        let mut s = r.stats.clone();
        let plan = r.plan.clone();
        let mimd = s.exec_model == "mimd";
        let launching = if plan.is_some() { None } else { launching };
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            if let Some(view) = &plan {
                match self.plan_dashboard_card(ui, view) {
                    Some(i) => s = std::sync::Arc::clone(&view.kernels[i].1),
                    None => {
                        ui.add_space(30.0);
                        ui.vertical_centered(|ui| {
                            ui.label(theme::h1("Copying the inputs to the device"));
                            ui.label(theme::dim("The statistics of the first launch appear when it starts."));
                        });
                        return;
                    }
                }
                ui.add_space(12.0);
            }
            let mimd = mimd || s.exec_model == "mimd";
            ui.label(theme::dim(format!(
                "Kernel {}  ·  {} model  ·  grid {:?}  ·  WG {:?}  ·  {} {} per WG  ·  {} registers per thread",
                s.kernel,
                s.exec_model.to_uppercase(),
                s.grid,
                s.block,
                s.warps_per_block,
                if mimd { "threads" } else { "SGs" },
                s.regs_per_thread
            )));
            if let Some(first) = launching {
                // The launch overhead: every issue slot is idle until then.
                ui.label(
                    theme::hint(format!(
                        "Launching  ·  the first WGs issue at cycle {} (kernel and WG launch latency)",
                        widgets::fmt_sep(first)
                    ))
                    .color(theme::ACCENT),
                );
            }
            ui.add_space(6.0);
            kpi_grid(
                ui,
                vec![
                    Kpi::new("Cycles", fmt_count(s.cycles)).hint(widgets::fmt_sep(s.cycles)),
                    Kpi::new("IPC", format!("{:.2}", s.ipc)).color(theme::ACCENT_2).hint(if mimd {
                        "Thread instructions issued per cycle (every issue slot holds one thread), all CUs"
                    } else {
                        "SG instructions issued per cycle, all CUs"
                    }),
                    Kpi::new("Thread IPC", format!("{:.2}", s.thread_ipc))
                        .hint("Thread instructions (active lanes, guard true) per cycle, all CUs"),
                    Kpi::new("Thread instructions", fmt_count(s.thread_insts)),
                    Kpi::new("Achieved occupancy", format!("{:.0}%", s.achieved_occupancy * 100.0)).hint(format!(
                        "Theoretical {:.0}%, limited by {}",
                        s.theoretical_occupancy * 100.0,
                        limiter_label(&s.occupancy_limiter, mimd)
                    )),
                    if mimd {
                        Kpi::new("Core utilization", format!("{:.0}%", s.issue_utilization * 100.0))
                            .hint("Issue slots of the MIMD cores that issued an instruction")
                    } else {
                        Kpi::new("SIMD efficiency", format!("{:.0}%", s.simd_efficiency * 100.0))
                            .hint("Average active lanes / SG size")
                    },
                    Kpi::new("Coalescing", format!("{:.0}%", s.coalescing_efficiency * 100.0))
                        .hint("Requested / transferred bytes"),
                    Kpi::new("Bank conflicts", fmt_count(s.shared_bank_conflicts)).hint("Extra local-memory cycles"),
                    Kpi::new(
                        "Divergent branches",
                        format!("{} of {}", fmt_count(s.divergent_branches), fmt_count(s.branches)),
                    ),
                ],
            );
            let w = ui.available_width();
            let colw = (w - 14.0) / 2.0;
            // Two columns of cards, placed so they end at about the same
            // height (see `DashLayout`).
            let mut cards =
                vec![DashCard::Issue, DashCard::Timeline, DashCard::Occupancy, DashCard::Exec, DashCard::Mix];
            cards.push(DashCard::Roofline);
            if s.barrier.executed > 0 {
                cards.push(DashCard::Barrier);
            }
            cards.extend([DashCard::Ipc, DashCard::Memory]);
            let left = DashLayout::place(ui, &cards, colw);
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 14.0;
                for side in [true, false] {
                    ui.vertical(|ui| {
                        ui.set_width(colw);
                        let mut first = true;
                        for (c, _) in cards.iter().zip(&left).filter(|(_, l)| **l == side) {
                            if !first {
                                ui.add_space(DASH_GAP);
                            }
                            first = false;
                            dash_card(ui, c.name(), colw - 30.0, |ui| dash_card_body(ui, *c, &s, r, mimd));
                        }
                    });
                }
            });
            ui.add_space(12.0);
            dash_card(ui, "profile", w - 30.0, |ui| {
                crate::gpu_profile::pc_profile_card(ui, &s);
            });
        });
    }

    pub(crate) fn buffers_tab(&mut self, ui: &mut egui::Ui) {
        let Some(r) = &self.gpu_result else {
            ui.add_space(70.0);
            ui.vertical_centered(|ui| {
                widgets::icon(ui, Icon::Gpu, 34.0, theme::TEXT_3);
                ui.label(theme::h1("No buffers yet"));
                ui.label(theme::dim("Launch a kernel to inspect its device buffers."));
            });
            return;
        };
        ui.horizontal(|ui| {
            ui.label(theme::dim("Show first"));
            ui.add(egui::DragValue::new(&mut self.buffer_show).range(8..=4096).suffix(" elements"));
            ui.add_space(10.0);
            if let Some(i) =
                widgets::segmented(ui, "buffmt", &["Values", "Hex"], if self.buffer_hex { 1 } else { 0 }, 28.0)
            {
                self.buffer_hex = i == 1;
            }
        });
        ui.add_space(8.0);
        let n = self.buffer_show;
        let hex = self.buffer_hex;
        let last = r.buffers.len().saturating_sub(1);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for (i, (spec, words)) in r.buffers.iter().enumerate() {
                theme::card_frame().show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        // A plan's buffers go by their names.
                        let name = match r.plan.as_ref().and_then(|p| p.buffer_names.get(i)) {
                            Some(n) => n.clone(),
                            None => format!("param [{i}]"),
                        };
                        ui.label(theme::h(&format!(
                            "{name}  {}[{}]",
                            spec.ty.name(),
                            widgets::fmt_sep(spec.count as u64)
                        )));
                        ui.label(theme::hint(format!("initial: {}", spec.init)));
                        if i == last && spec.init == "zero" && r.plan.is_none() {
                            ui.label(RichText::new("output").family(theme::semibold()).color(theme::ACCENT_2));
                        }
                    });
                    // Only the rows in view are laid out: "Show first 4096"
                    // of three buffers is some 1,500 rows.
                    let cols = 8;
                    let shown = &words[..words.len().min(n)];
                    let mono = egui::TextStyle::Monospace.resolve(ui.style());
                    let gap = 14.0;
                    let index_w = widgets::text_width(ui, "000000", mono.clone());
                    let value_w = widgets::text_width(ui, &"0".repeat(widest_word(shown, spec.ty, hex)), mono)
                        .max(widgets::text_width(ui, "+0", egui::TextStyle::Small.resolve(ui.style())));
                    let width = index_w + cols as f32 * (gap + value_w);
                    let row_h = ui.text_style_height(&egui::TextStyle::Monospace) + 3.0;
                    let rows = shown.len().div_ceil(cols);
                    ui.push_id(("buf", i), |ui| {
                        widgets::visible_rows(ui, width, rows + 1, row_h, true, |ui, k| {
                            widgets::cell(ui, index_w, gap, |ui| {
                                if k > 0 {
                                    ui.label(
                                        RichText::new(format!("{:>6}", (k - 1) * cols))
                                            .monospace()
                                            .color(theme::TEXT_3),
                                    );
                                }
                            });
                            if k == 0 {
                                for c in 0..cols {
                                    widgets::cell(ui, value_w, gap, |ui| ui.label(theme::caption(&format!("+{c}"))));
                                }
                                return;
                            }
                            let start = (k - 1) * cols;
                            for &w in &shown[start..(start + cols).min(shown.len())] {
                                widgets::cell(ui, value_w, gap, |ui| {
                                    ui.label(RichText::new(fmt_word(w, spec.ty, hex)).monospace().color(theme::TEXT))
                                });
                            }
                        });
                    });
                });
                ui.add_space(10.0);
            }
        });
    }
}

/// A buffer element as the Buffers tab shows it.
fn fmt_word(w: u32, ty: BufType, hex: bool) -> String {
    if hex {
        return format!("{w:08x}");
    }
    match ty {
        BufType::F32 => format!("{:.4}", f32::from_bits(w)),
        BufType::I32 => (w as i32).to_string(),
        BufType::U32 => w.to_string(),
    }
}

/// The characters of the longest [`fmt_word`] of `words`, without writing
/// them all: the extremes have the longest forms.
fn widest_word(words: &[u32], ty: BufType, hex: bool) -> usize {
    let len = |w: u32| fmt_word(w, ty, hex).len();
    if hex {
        return 8;
    }
    match ty {
        BufType::U32 => words.iter().copied().max().map_or(1, len),
        BufType::I32 => {
            let lo = words.iter().map(|&w| w as i32).min().unwrap_or(0);
            let hi = words.iter().map(|&w| w as i32).max().unwrap_or(0);
            len(lo as u32).max(len(hi as u32))
        }
        BufType::F32 => {
            let (mut lo, mut hi, mut special) = (0f32, 0f32, 0usize);
            for &w in words {
                let v = f32::from_bits(w);
                if v.is_finite() {
                    // -0.0 is written with its sign.
                    if v < lo || (v == lo && v.is_sign_negative()) {
                        lo = v;
                    }
                    hi = hi.max(v);
                } else {
                    special = special.max(len(w));
                }
            }
            special.max(len(lo.to_bits())).max(len(hi.to_bits()))
        }
    }
}

/// A GPU Dashboard card whose contents are `inner` points wide (the frame
/// adds its margins). A card scrolled out of view keeps its place (its
/// height of the last frame it was drawn) without being laid out. In
/// screenshot mode the card `SIMPIPE_UI_GPU_DASH_SCROLL` names is scrolled
/// into view, and a card wider than its column is reported on standard
/// error (once per card), for layout checks.
fn dash_card(ui: &mut egui::Ui, name: &str, inner: f32, add: impl FnOnce(&mut egui::Ui)) {
    let known = card_height(ui, name);
    let scroll_target = shot_layout().is_some_and(|s| s.scroll_to.as_deref() == Some(name));
    if known > 0.0 && !scroll_target {
        let place = egui::Rect::from_min_size(ui.cursor().min, vec2(inner + CARD_MARGINS, known));
        // A margin of a card's height: one about to scroll in is ready.
        if !ui.clip_rect().expand2(vec2(0.0, known.min(400.0))).intersects(place) {
            ui.allocate_space(place.size());
            return;
        }
    }
    let card = theme::card_frame().show(ui, |ui| {
        ui.set_width(inner);
        add(ui)
    });
    let h = card.response.rect.height();
    ui.data_mut(|d| d.insert_temp(egui::Id::unique(("gpu_dash_card_h", name)), h));
    if let Some(shot) = shot_layout() {
        let r = card.response.rect;
        if shot.scroll_to.as_deref() == Some(name) {
            ui.scroll_to_rect(r, Some(egui::Align::Center));
        }
        let allowed = inner + CARD_MARGINS;
        if r.width() > allowed + 0.5 && shot.reported.lock().is_ok_and(|mut s| s.insert(name.to_string())) {
            eprintln!("overflow: GPU Dashboard card {name} is {:.0} points wide, {allowed:.0} allowed", r.width());
        }
    }
}

/// The cards of the GPU Dashboard's two columns, in reading order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DashCard {
    Issue,
    Timeline,
    Occupancy,
    Exec,
    Mix,
    Roofline,
    Barrier,
    Ipc,
    Memory,
}

impl DashCard {
    /// The card's name (`SIMPIPE_UI_GPU_DASH_SCROLL`, layout reports).
    fn name(self) -> &'static str {
        match self {
            DashCard::Issue => "issue",
            DashCard::Timeline => "timeline",
            DashCard::Occupancy => "occupancy",
            DashCard::Exec => "exec",
            DashCard::Mix => "mix",
            DashCard::Roofline => "roofline",
            DashCard::Barrier => "barrier",
            DashCard::Ipc => "ipc",
            DashCard::Memory => "memory",
        }
    }
}

/// Space between two cards of a column.
const DASH_GAP: f32 = 12.0;

/// Where the dashboard's cards go: each, in reading order, into the column
/// that ends higher, by the heights the cards had in the last frame, so
/// both columns end at about the same height. The placement is kept until
/// the cards, the column width or a card's height change markedly, so a
/// live launch never makes cards jump between columns.
#[derive(Clone, Default)]
struct DashLayout {
    cards: Vec<DashCard>,
    colw: f32,
    heights: Vec<f32>,
    left: Vec<bool>,
}

impl DashLayout {
    /// A card's height changes by more than this before the cards move.
    const SLACK: f32 = 48.0;

    /// The column of each of `cards` (true: the left one).
    fn place(ui: &egui::Ui, cards: &[DashCard], colw: f32) -> Vec<bool> {
        let id = egui::Id::unique("gpu_dash_layout");
        let heights: Vec<f32> = cards.iter().map(|c| card_height(ui, c.name())).collect();
        let mut lay: DashLayout = ui.data(|d| d.get_temp(id)).unwrap_or_default();
        let known = heights.iter().all(|h| *h > 0.0);
        let stale = lay.cards != cards
            || (lay.colw - colw).abs() > 1.0
            || lay.heights.iter().zip(&heights).any(|(a, b)| (a - b).abs() > Self::SLACK)
            || (known && lay.heights.iter().any(|h| *h <= 0.0));
        if stale {
            lay =
                DashLayout { cards: cards.to_vec(), colw, heights: heights.clone(), left: balance(&heights, DASH_GAP) };
            ui.data_mut(|d| d.insert_temp(id, lay.clone()));
        }
        lay.left
    }
}

/// Greedy two-column placement: each item, in order, goes into the column
/// that ends higher (the left one on a tie). Unknown heights (0) count as
/// an average card. Returns true for the left column.
fn balance(heights: &[f32], gap: f32) -> Vec<bool> {
    let known: Vec<f32> = heights.iter().copied().filter(|h| *h > 0.0).collect();
    let typical = if known.is_empty() { 300.0 } else { known.iter().sum::<f32>() / known.len() as f32 };
    let (mut l, mut r) = (0.0f32, 0.0f32);
    heights
        .iter()
        .map(|&h| {
            let h = if h > 0.0 { h } else { typical };
            let left = l <= r;
            if left {
                l += h + gap;
            } else {
                r += h + gap;
            }
            left
        })
        .collect()
}

/// The height a dashboard card had in the last frame (0 before it was drawn).
fn card_height(ui: &egui::Ui, name: &str) -> f32 {
    ui.data(|d| d.get_temp(egui::Id::unique(("gpu_dash_card_h", name)))).unwrap_or(0.0)
}

/// One card of the GPU Dashboard's columns.
fn dash_card_body(
    ui: &mut egui::Ui,
    card: DashCard,
    s: &Arc<simpipe_core::gpu::LaunchStats>,
    r: &crate::worker::GpuResult,
    mimd: bool,
) {
    match card {
        DashCard::Issue => {
            section_help(
                ui,
                "Issue-slot breakdown",
                "What each scheduler issue slot did: issued an instruction, or why it could not.",
            );
            let f = s.stalls.fractions();
            let parts: Vec<(&str, f64, Color32)> =
                f.iter().enumerate().map(|(i, (n, v))| (*n, *v, theme::SERIES[i % 8])).collect();
            stacked_bar(ui, &parts, None);
        }
        DashCard::Occupancy => {
            section(ui, "Occupancy and efficiency");
            gauge(ui, "Achieved occupancy", s.achieved_occupancy, theme::ACCENT);
            gauge(ui, "Theoretical occupancy", s.theoretical_occupancy, theme::mix(theme::CARD, theme::ACCENT, 0.55));
            if mimd {
                gauge(ui, "Core utilization", s.issue_utilization, theme::SERIES[2]);
            } else {
                gauge(ui, "SIMD efficiency", s.simd_efficiency, theme::SERIES[2]);
            }
            gauge(ui, "Coalescing", s.coalescing_efficiency, theme::SERIES[1]);
            gauge(ui, "L1 hit rate", s.l1_hit_rate, theme::SERIES[4]);
            gauge(ui, "L2 hit rate", s.l2_hit_rate, theme::SERIES[6]);
            ui.label(theme::hint(format!(
                "Limited by {}  ·  {}",
                limiter_label(&s.occupancy_limiter, mimd),
                wgs_per_cu(s.blocks_per_sm)
            )));
            if s.l1_hit_rate == 0.0 {
                ui.label(theme::hint("L1 hit rate 0%: this kernel has no data reuse in L1."));
            }
        }
        DashCard::Mix => {
            section(ui, "Instruction mix (SG instructions)");
            let u = &s.unit_mix;
            let mut items = vec![
                ("ALU".to_string(), u.alu as f64, theme::ACCENT),
                ("SFU".to_string(), u.sfu as f64, theme::ACCENT),
                ("Load / store".to_string(), u.ldst as f64, theme::ACCENT),
                ("Control".to_string(), u.ctrl as f64, theme::ACCENT),
                ("Matrix".to_string(), u.matrix as f64, theme::ACCENT),
            ];
            items.retain(|i| i.1 > 0.0 || i.0 != "Matrix");
            items.sort_by(|a, b| b.1.total_cmp(&a.1));
            bar_list(ui, &items, None, &|v| fmt_count(v as u64));
        }
        DashCard::Barrier => {
            barrier_panel(ui, s);
        }
        DashCard::Timeline => {
            section(ui, "Timeline (all CUs)");
            if s.timeline.is_empty() {
                ui.label(theme::hint("Set timeline_interval > 0 in the GPU configuration."));
            } else {
                // Grouped and decimated once per snapshot of the launch shown
                // (in a plan, the selected launch's statistics).
                let series = widgets::derived(
                    ui.ctx(),
                    egui::Id::unique("gpu_timeline_series"),
                    s,
                    (s.timeline.len(), s.cycles),
                    TimelineSeries::new,
                );
                // Under MIMD every lane is a thread of its own: the SG slots are thread groups.
                let (resident, waiting) = if mimd {
                    ("Resident thread groups", "Thread groups waiting at barriers")
                } else {
                    ("Active SGs", "SGs waiting at barriers")
                };
                let plots: Vec<(&str, &[[f64; 2]], Color32)> = [
                    (resident, &series.resident[..], theme::SERIES[0]),
                    ("Issued per interval", &series.issued[..], theme::SERIES[2]),
                    ("Memory stalls per interval", &series.mem[..], theme::SERIES[1]),
                    (waiting, &series.at_barrier[..], theme::SERIES[5]),
                ]
                .into_iter()
                .filter(|p| !p.1.is_empty())
                .collect();
                let last = plots.len().saturating_sub(1);
                for (k, (name, pts, c)) in plots.into_iter().enumerate() {
                    ui.label(theme::caption(name));
                    let mut plot = crate::views::time_plot(&format!("gpu_{name}"), if k == last { 96.0 } else { 80.0 })
                        .include_y(widgets::plot_top(pts))
                        .y_axis_formatter(|m, _| widgets::fmt_axis_fine(m.value));
                    // The bottom plot carries the shared time axis's title.
                    if k == last {
                        plot = plot.x_axis_label(RichText::new("cycles").size(11.0).color(theme::TEXT_3));
                    }
                    plot.show(ui, |p| {
                        p.line(Line::new(name, pts.to_vec()).color(c).width(1.5));
                    });
                }
            }
        }
        DashCard::Exec => {
            exec_model_panel(ui, s);
        }
        DashCard::Roofline => {
            crate::gpu_profile::roofline_card(ui, s);
        }
        DashCard::Ipc => {
            let cores = r.cores.as_deref();
            crate::gpu_ipc::card(ui, &crate::gpu_ipc::Input { stats: s, cores });
        }
        DashCard::Memory => crate::gpu_profile::memory_card(ui, s),
    }
}

/// The Timeline card's series: every CU's samples summed per cycle, then
/// decimated to about [`widgets::PLOT_POINTS`] points each.
#[derive(Debug, Default, PartialEq)]
struct TimelineSeries {
    resident: Vec<[f64; 2]>,
    issued: Vec<[f64; 2]>,
    mem: Vec<[f64; 2]>,
    /// Empty when no SG ever waited at a barrier.
    at_barrier: Vec<[f64; 2]>,
}

impl TimelineSeries {
    fn new(s: &simpipe_core::gpu::LaunchStats) -> TimelineSeries {
        // The simulator sorts the timeline by (cycle, CU): one pass groups
        // it. An unsorted one (an older results file) is sorted first.
        let sorted;
        let tl: &[simpipe_core::gpu::TimelineSample] = if s.timeline.is_sorted_by_key(|t| t.cycle) {
            &s.timeline
        } else {
            let mut v = s.timeline.clone();
            v.sort_by_key(|t| (t.cycle, t.sm));
            sorted = v;
            &sorted
        };
        let mut out = TimelineSeries::default();
        let mut any_barrier = false;
        for t in tl {
            let x = t.cycle as f64;
            let vals = [t.active_warps, t.issued as f64, t.stalls.memory as f64, t.barrier_warps];
            any_barrier |= t.barrier_warps != 0.0;
            let same = out.resident.last().is_some_and(|p| p[0] == x);
            for (series, v) in
                [&mut out.resident, &mut out.issued, &mut out.mem, &mut out.at_barrier].into_iter().zip(vals)
            {
                match series.last_mut() {
                    Some(p) if same => p[1] += v,
                    _ => series.push([x, v]),
                }
            }
        }
        if !any_barrier {
            out.at_barrier.clear();
        }
        for series in [&mut out.resident, &mut out.issued, &mut out.mem, &mut out.at_barrier] {
            // Long launches: about PLOT_POINTS points per plot.
            if series.len() > widgets::PLOT_POINTS {
                *series = widgets::decimate(series, widgets::PLOT_POINTS);
            }
        }
        out
    }
}

/// The horizontal margins and border of `theme::card_frame`.
const CARD_MARGINS: f32 = 30.0;

/// Screenshot-mode layout checks (read once; `None` outside screenshot mode).
struct ShotLayout {
    scroll_to: Option<String>,
    reported: std::sync::Mutex<std::collections::BTreeSet<String>>,
}

fn shot_layout() -> Option<&'static ShotLayout> {
    static S: std::sync::OnceLock<Option<ShotLayout>> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        std::env::var_os("SIMPIPE_UI_SHOTS").map(|_| ShotLayout {
            scroll_to: std::env::var("SIMPIPE_UI_GPU_DASH_SCROLL").ok(),
            reported: Default::default(),
        })
    })
    .as_ref()
}

/// Extract "line N" from an assembler error message.
/// Display name of an occupancy limiter reported by the simulator.
/// The occupancy limiter in the UI's words; under MIMD the slots are thread
/// contexts (the simulator says so itself; older results said "SGs").
pub(crate) fn limiter_label(lim: &str, mimd: bool) -> &str {
    match lim {
        "warps" | "SGs" if mimd => "thread contexts",
        "warps" => "SGs",
        "blocks" => "WGs",
        "shared_memory" => "local memory",
        other => other,
    }
}

/// "1 WG per CU", "4 WGs per CU".
pub(crate) fn wgs_per_cu(n: u32) -> String {
    if n == 1 {
        "1 WG per CU".to_string()
    } else {
        format!("{n} WGs per CU")
    }
}

/// Execution-model statistics: counters, the lane-activity histogram
/// (SIMT/ITS) and a heatmap of every scheduler's or core's issue utilization.
fn exec_model_panel(ui: &mut egui::Ui, s: &simpipe_core::gpu::LaunchStats) {
    let mimd = s.exec_model == "mimd";
    let unit = if mimd { "core" } else { "scheduler" };
    section_help(
        ui,
        &format!("Execution model: {}", s.exec_model.to_uppercase()),
        "Compare the same kernel under SIMT, ITS and MIMD (Launch tab, or simpipe gpu --model all).",
    );
    let pills: Vec<(&str, String)> = match s.exec_model.as_str() {
        "mimd" => vec![
            ("cores / CU", s.issue_units_per_sm.to_string()),
            ("threads / core", s.threads_per_issue_unit.to_string()),
            ("collectives", fmt_count(s.collectives)),
            ("merged requests", fmt_count(s.coalesce_merges)),
        ],
        "its" => vec![
            ("divergent branches", fmt_count(s.divergent_branches)),
            ("reconvergences", fmt_count(s.reconvergences)),
            ("yields", fmt_count(s.its_yields)),
        ],
        _ => vec![
            ("divergent branches", fmt_count(s.divergent_branches)),
            ("schedulers / CU", s.issue_units_per_sm.to_string()),
        ],
    };
    ui.horizontal_wrapped(|ui| {
        for (c, v) in &pills {
            widgets::stat_pill(ui, c, v, theme::TEXT);
        }
    });
    ui.add_space(8.0);
    if !mimd && s.lane_activity.len() > 1 {
        ui.label(theme::caption("Active lanes per issued SG instruction"));
        lane_histogram(ui, &s.lane_activity);
        ui.add_space(8.0);
    }
    let per_sm = s.issue_units_per_sm.max(1) as usize;
    if !s.scheduler_stalls.is_empty() {
        ui.label(theme::caption(&format!("Issue utilization per {unit} (rows: CUs)")));
        let rows: Vec<&[simpipe_core::gpu::StallBreakdown]> = s.scheduler_stalls.chunks(per_sm).collect();
        let shown = rows.len().min(32);
        let w = ui.available_width();
        let cell = ((w - 44.0) / per_sm as f32).clamp(3.0, 18.0);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, cell * shown as f32 + 2.0), egui::Sense::hover());
        let p = ui.painter();
        let mut hover = None;
        for (r, row) in rows.iter().take(shown).enumerate() {
            let y = rect.top() + r as f32 * cell;
            p.text(
                egui::pos2(rect.left(), y + cell / 2.0),
                egui::Align2::LEFT_CENTER,
                format!("CU{r}"),
                FontId::monospace(9.5),
                theme::TEXT_3,
            );
            for (c, b) in row.iter().enumerate() {
                let u = b.issued as f64 / b.total().max(1) as f64;
                let cr = egui::Rect::from_min_size(
                    egui::pos2(rect.left() + 40.0 + c as f32 * cell, y),
                    egui::vec2(cell - 1.0, cell - 1.0),
                );
                p.rect_filled(cr, 1.5, theme::mix(theme::BG, theme::ACCENT_2, (0.12 + 0.88 * u) as f32));
                if resp.hovered() && resp.hover_pos().is_some_and(|h| cr.contains(h)) {
                    hover = Some((r, c, *b));
                }
            }
        }
        if let Some((r, c, b)) = hover {
            let f = b.fractions();
            let txt = f.iter().map(|(n, v)| format!("{n} {:.1}%", v * 100.0)).collect::<Vec<_>>().join("\n");
            resp.on_hover_text(format!("CU {r} {unit} {c}\n{txt}"));
        }
        if rows.len() > shown {
            ui.label(theme::hint(format!("First {shown} of {} CUs", rows.len())));
        }
    }
}

/// Work-group barrier timing: instances, arrival skew, the SG-cycles spent
/// waiting (by SG index in the WG), release latency and fence drain.
fn barrier_panel(ui: &mut egui::Ui, s: &simpipe_core::gpu::LaunchStats) {
    let b = &s.barrier;
    section_help(
        ui,
        "Work-group barriers",
        "How long SGs wait at barrier.wait. The arrival skew is the time from the first to the last SG of a barrier \
         instance (load imbalance inside a WG); the waiting SGs then resume after barrier.release_latency and, \
         for a barrier with a fence (barrier.wait.dev), once the WG's outstanding global memory operations are done. WG collectives and grid.sync count in the SG wait.",
    );
    let mut pills = vec![
        ("instances", fmt_count(b.executed)),
        ("arrival skew", format!("{:.1} avg / {} max", b.wait_mean, fmt_count(b.wait_max))),
        ("SG wait", format!("{} cyc", fmt_count(b.sg_wait_cycles))),
    ];
    if b.release_latency_cycles > 0 {
        pills.push(("release latency", format!("{} cyc", fmt_count(b.release_latency_cycles))));
    }
    if b.fenced > 0 {
        pills.push(("fence drain", format!("{} cyc", fmt_count(b.fence_drain_cycles))));
    }
    ui.horizontal_wrapped(|ui| {
        for (c, v) in &pills {
            widgets::stat_pill(ui, c, v, theme::TEXT);
        }
    });
    if b.wait_by_sg.iter().any(|&w| w > 0) {
        ui.add_space(8.0);
        let who = if s.exec_model == "mimd" { "thread" } else { "SG" };
        ui.label(theme::caption(&format!("Wait by {who} index in the WG (cycles, all WGs)")));
        const SHOWN: usize = 64;
        let items: Vec<(String, f64, Color32)> = b
            .wait_by_sg
            .iter()
            .take(SHOWN)
            .enumerate()
            .map(|(i, &w)| (format!("{who} {i}"), w as f64, theme::SERIES[5]))
            .collect();
        egui::ScrollArea::vertical().id_salt("bar_wait").max_height(180.0).show(ui, |ui| {
            bar_list(ui, &items, None, &|v| fmt_count(v as u64));
        });
        if b.wait_by_sg.len() > SHOWN {
            ui.label(theme::hint(format!("First {SHOWN} of {} {who}s", b.wait_by_sg.len())));
        }
    }
}

/// Bars of the lane-activity histogram (index = active lanes).
fn lane_histogram(ui: &mut egui::Ui, hist: &[u64]) {
    let w = ui.available_width();
    let h = 64.0;
    let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, h + 14.0), egui::Sense::hover());
    let p = ui.painter();
    let n = hist.len();
    let max = hist.iter().copied().max().unwrap_or(1).max(1) as f32;
    let total = hist.iter().sum::<u64>().max(1);
    let bw = w / n as f32;
    let mut hover = None;
    for (i, &v) in hist.iter().enumerate() {
        let bh = h * v as f32 / max;
        let x = rect.left() + i as f32 * bw;
        let r = egui::Rect::from_min_max(
            egui::pos2(x + 0.5, rect.top() + h - bh),
            egui::pos2(x + bw - 0.5, rect.top() + h),
        );
        p.rect_filled(r, 1.0, theme::SERIES[2]);
        if resp.hover_pos().is_some_and(|q| q.x >= x && q.x < x + bw) {
            hover = Some((i, v));
        }
    }
    for i in [1, n / 2, n - 1] {
        p.text(
            egui::pos2(rect.left() + (i as f32 + 0.5) * bw, rect.bottom()),
            egui::Align2::CENTER_BOTTOM,
            i.to_string(),
            FontId::monospace(9.5),
            theme::TEXT_3,
        );
    }
    if let Some((i, v)) = hover {
        resp.on_hover_text(format!("{i} active lanes: {} instructions ({:.1}%)", v, v as f64 * 100.0 / total as f64));
    }
}

pub fn parse_err_line(e: &str) -> Option<usize> {
    let i = e.find("line ")?;
    e[i + 5..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok()
}

/// Re-assemble quietly while typing (errors shown in the side pane).
fn gpu_quick_check(src: &str) -> Result<simpipe_core::gpu::Kernel, String> {
    simpipe_core::gpu::Gpu::assemble(src).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Buffers tab's column width fits the longest value, found from
    /// the extremes instead of writing every value.
    #[test]
    fn widest_buffer_value_matches_writing_them_all() {
        let mut x: u32 = 0x1234_5678;
        let mut words: Vec<u32> = (0..4096)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x
            })
            .collect();
        let floats = [1.5f32, -0.0, -0.00001, 9.99996, -123456.7, f32::NAN, f32::NEG_INFINITY, 3.4e38];
        words.extend(floats.map(f32::to_bits));
        for ty in [BufType::F32, BufType::I32, BufType::U32] {
            for hex in [false, true] {
                for set in [&words[..], &words[4096..], &words[..10], &words[4097..4099], &words[4096..4098]] {
                    let all = set.iter().map(|&w| fmt_word(w, ty, hex).len()).max().unwrap();
                    assert_eq!(widest_word(set, ty, hex), all, "{ty:?} hex {hex} {set:x?}");
                }
            }
        }
    }

    /// The Timeline series sum every CU's samples per cycle, in cycle
    /// order, sorted or not; the barrier series is left out when no SG waited.
    #[test]
    fn timeline_series_sum_the_cus_per_cycle() {
        use simpipe_core::gpu::{LaunchStats, TimelineSample};
        let sample = |cycle: u64, sm: u32, warps: f64, issued: u64, bar: f64| {
            let mut t =
                TimelineSample { cycle, sm, active_warps: warps, issued, barrier_warps: bar, ..Default::default() };
            t.stalls.memory = issued * 2;
            t
        };
        let mut s = LaunchStats {
            timeline: vec![sample(100, 0, 1.0, 3, 0.0), sample(100, 1, 2.0, 4, 0.0), sample(200, 0, 4.0, 5, 0.0)],
            ..Default::default()
        };
        let a = TimelineSeries::new(&s);
        assert_eq!(a.resident, vec![[100.0, 3.0], [200.0, 4.0]]);
        assert_eq!(a.issued, vec![[100.0, 7.0], [200.0, 5.0]]);
        assert_eq!(a.mem, vec![[100.0, 14.0], [200.0, 10.0]]);
        assert!(a.at_barrier.is_empty());
        s.timeline.swap(0, 2);
        s.timeline[1].barrier_warps = 0.5;
        let b = TimelineSeries::new(&s);
        assert_eq!(b.resident, a.resident, "an unsorted timeline gives the same series");
        assert_eq!(b.at_barrier, vec![[100.0, 0.5], [200.0, 0.0]]);
        // Long launches are decimated.
        s.timeline = (0..20_000).map(|i| sample(i * 10, (i % 4) as u32, 1.0, 1, 0.0)).collect();
        let c = TimelineSeries::new(&s);
        assert!(c.resident.len() <= widgets::PLOT_POINTS + 1 && c.resident.len() > 100);
        assert_eq!(c.resident.last(), Some(&[199_990.0, 1.0]));
    }

    /// The dashboard's columns end at about the same height: each card
    /// goes, in order, into the column that ends higher.
    #[test]
    fn dashboard_cards_balance_the_columns() {
        // issue, timeline, occupancy, exec, mix, roofline, ipc, memory
        let h = [110.0, 520.0, 330.0, 240.0, 210.0, 380.0, 330.0, 300.0];
        let left = balance(&h, DASH_GAP);
        let col = |side: bool| h.iter().zip(&left).filter(|(_, l)| **l == side).map(|(h, _)| h + DASH_GAP).sum::<f32>();
        let (l, r) = (col(true), col(false));
        assert!((l - r).abs() <= 330.0, "left {l}, right {r}: {left:?}");
        // The fixed order, left before right on a tie.
        assert!(left[0]);
        assert!(!left[1]);
        // Unknown heights alternate the columns.
        assert_eq!(balance(&[0.0; 4], DASH_GAP), vec![true, false, true, false]);
    }

    #[test]
    fn occupancy_wording() {
        assert_eq!(wgs_per_cu(1), "1 WG per CU");
        assert_eq!(wgs_per_cu(4), "4 WGs per CU");
        assert_eq!(limiter_label("SGs", false), "SGs");
        assert_eq!(limiter_label("SGs", true), "thread contexts", "MIMD has no SGs to run out of");
        assert_eq!(limiter_label("thread contexts", true), "thread contexts");
        assert_eq!(limiter_label("local memory", true), "local memory");
    }

    #[test]
    fn highlighter_classifies_tokens() {
        let toks = tokenize_line("loop:  @p0 add.f32 r1, r2, %lid.x  // comment");
        let kinds: Vec<Tok> = toks.iter().filter(|t| t.2 != Tok::Plain).map(|t| t.2).collect();
        assert_eq!(
            kinds,
            vec![Tok::Label, Tok::Guard, Tok::Opcode, Tok::Register, Tok::Register, Tok::Special, Tok::Comment]
        );
        let toks = tokenize_line(".kernel foo");
        assert_eq!(toks[0].2, Tok::Directive);
        // Spans cover the whole line exactly once.
        let line = "  ld.global.f32 r12, [r9+4]";
        let total: usize = tokenize_line(line).iter().map(|t| t.1 - t.0).sum();
        assert_eq!(total, line.len());
    }

    #[test]
    fn error_line_parsing() {
        assert_eq!(parse_err_line("assembler error: line 12: unknown opcode"), Some(12));
        assert_eq!(parse_err_line("nothing"), None);
    }

    #[test]
    fn builtin_gpu_demo_assembles() {
        for d in crate::demos::DEMOS.iter().filter(|d| d.kind == crate::demos::DemoKind::Simt) {
            simpipe_core::gpu::Gpu::assemble(d.source).unwrap();
        }
        for d in crate::demos::DEMOS.iter().filter(|d| d.kind == crate::demos::DemoKind::RiscvAsm) {
            simpipe_core::isa::riscv::asm::assemble(d.source).unwrap();
        }
    }
}
