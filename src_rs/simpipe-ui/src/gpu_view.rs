//! GPU-mode tabs: kernel editor, launch setup, dashboard and buffers.

use std::collections::BTreeMap;
use std::sync::Arc;

use eframe::egui::{self, text::LayoutJob, Color32, FontId, RichText, Stroke, TextFormat};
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

fn tok_color(t: Tok) -> Color32 {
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
        if c.is_whitespace() || ",[]()+".contains(c) {
            out.push((i, i + 1, Tok::Plain));
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && !(bytes[i] as char).is_whitespace() && !",[]()+".contains(bytes[i] as char) {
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

impl App {
    pub(crate) fn kernel_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            widgets::icon(ui, Icon::Gpu, 16.0, theme::TEXT_2);
            ui.label(theme::h(&self.kernel_name));
            ui.add_space(8.0);
            match &self.kernel {
                Ok(k) => {
                    widgets::icon(ui, Icon::Check, 14.0, theme::SUCCESS);
                    ui.label(theme::dim(format!(
                        "{}  ·  {} instructions  ·  {} registers  ·  {} B shared  ·  {} params",
                        k.name,
                        k.instrs.len(),
                        k.regs_used,
                        k.shared_bytes,
                        k.params_used
                    )));
                }
                Err(_) => {
                    widgets::icon(ui, Icon::Warn, 14.0, theme::ERROR);
                    ui.label(RichText::new("Assembly failed").color(theme::ERROR));
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if widgets::button(ui, Some(Icon::Save), "Save", Kind::Secondary).clicked() {
                    if let Some(p) =
                        rfd::FileDialog::new().add_filter("SIMT", &["simt"]).set_file_name("kernel.simt").save_file()
                    {
                        if let Err(e) = std::fs::write(&p, &self.kernel_src) {
                            self.log(crate::app::Level::Error, e.to_string());
                        }
                    }
                }
                if widgets::button(ui, Some(Icon::Check), "Assemble", Kind::Secondary).clicked() {
                    self.assemble();
                }
            });
        });
        ui.add_space(8.0);
        let err_line = self.kernel.as_ref().err().and_then(|e| parse_err_line(e));
        let w = ui.available_width();
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(w * 0.5 - 8.0);
                ui.label(theme::caption("Source"));
                theme::card_frame().fill(theme::BG).inner_margin(egui::Margin::same(6)).show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("kernel_src")
                        .auto_shrink([false, false])
                        .max_height(ui.available_height() - 70.0)
                        .show(ui, |ui| {
                            ui.horizontal_top(|ui| {
                                let lines = self.kernel_src.lines().count().max(1);
                                let mut job = egui::text::LayoutJob::default();
                                for i in 1..=lines {
                                    let c = if Some(i) == err_line { theme::ERROR } else { theme::TEXT_3 };
                                    job.append(
                                        &format!("{i:>3}\n"),
                                        0.0,
                                        TextFormat::simple(FontId::monospace(13.0), c),
                                    );
                                }
                                ui.label(job);
                                let mut layouter =
                                    |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap: f32| -> Arc<egui::Galley> {
                                        let mut job = highlight(buf.as_str());
                                        job.wrap.max_width = wrap;
                                        ui.fonts_mut(|f| f.layout_job(job))
                                    };
                                let resp = ui.add(
                                    egui::TextEdit::multiline(&mut self.kernel_src)
                                        .code_editor()
                                        .frame(egui::Frame::NONE)
                                        .desired_width(f32::INFINITY)
                                        .desired_rows(30)
                                        .layouter(&mut layouter),
                                );
                                if resp.changed() {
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
                ui.label(theme::caption("Assembled listing with automatic reconvergence points"));
                theme::card_frame().inner_margin(egui::Margin::same(10)).show(ui, |ui| {
                    egui::ScrollArea::vertical().id_salt("kernel_listing").auto_shrink([false, false]).show(ui, |ui| {
                        match &self.kernel {
                            Ok(k) => {
                                ui.label(highlight(&k.disasm()));
                            }
                            Err(_) => {
                                ui.label(theme::hint("Fix the error to see the listing."));
                            }
                        }
                    });
                });
            });
        });
    }

    pub(crate) fn launch_tab(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                section(ui, "Launch geometry");
                egui::Grid::new("dims").num_columns(4).spacing([10.0, 8.0]).show(ui, |ui| {
                    for (name, dims) in [("Grid (blocks)", &mut self.grid), ("Block (threads)", &mut self.block)] {
                        ui.label(theme::dim(name));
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
                    "{} threads  ·  {} blocks  ·  {} warps",
                    widgets::fmt_sep(blocks * tpb),
                    widgets::fmt_sep(blocks),
                    widgets::fmt_sep(blocks * tpb.div_ceil(warp))
                )).color(theme::ACCENT_2));
            });
            ui.add_space(12.0);
            theme::card_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                section_help(ui, "Kernel arguments", "Buffers are allocated in device memory and passed first (as 32-bit addresses), followed by the scalars. Read them with ld.param rD, [i].");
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
            ui.add_enabled_ui(!self.gpu_busy && self.kernel.is_ok(), |ui| {
                let label = if self.gpu_busy { "Running..." } else { "Launch kernel" };
                if widgets::button_sized(ui, Some(Icon::Play), label, Kind::Run, 38.0).clicked() {
                    self.launch_gpu();
                }
            });
        });
    }

    pub(crate) fn gpu_dashboard(&mut self, ui: &mut egui::Ui) {
        let Some(r) = &self.gpu_result else {
            ui.add_space(70.0);
            ui.vertical_centered(|ui| {
                widgets::icon(ui, Icon::Gpu, 34.0, theme::TEXT_3);
                ui.label(theme::h1("No launch yet"));
                ui.label(theme::dim("Launch a kernel (Cmd+Enter) to see its statistics."));
            });
            return;
        };
        let s = r.stats.clone();
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.label(theme::dim(format!(
                "Kernel {}  ·  grid {:?}  ·  block {:?}  ·  {} warps per block  ·  {} registers per thread",
                s.kernel, s.grid, s.block, s.warps_per_block, s.regs_per_thread
            )));
            ui.add_space(6.0);
            kpi_grid(
                ui,
                vec![
                    Kpi::new("Cycles", fmt_count(s.cycles)).hint(widgets::fmt_sep(s.cycles)),
                    Kpi::new("IPC", format!("{:.2}", s.ipc))
                        .color(theme::ACCENT_2)
                        .hint("Warp instructions issued per cycle, all SMs"),
                    Kpi::new("Thread instructions", fmt_count(s.thread_insts)),
                    Kpi::new("Achieved occupancy", format!("{:.0}%", s.achieved_occupancy * 100.0)).hint(format!(
                        "Theoretical {:.0}%, limited by {}",
                        s.theoretical_occupancy * 100.0,
                        s.occupancy_limiter
                    )),
                    Kpi::new("SIMD efficiency", format!("{:.0}%", s.simd_efficiency * 100.0))
                        .hint("Average active lanes / warp size"),
                    Kpi::new("Coalescing", format!("{:.0}%", s.coalescing_efficiency * 100.0))
                        .hint("Requested / transferred bytes"),
                    Kpi::new("Bank conflicts", fmt_count(s.shared_bank_conflicts)).hint("Extra shared-memory cycles"),
                    Kpi::new(
                        "Divergent branches",
                        format!("{} of {}", fmt_count(s.divergent_branches), fmt_count(s.branches)),
                    ),
                ],
            );
            let w = ui.available_width();
            let colw = (w - 14.0) / 2.0;
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 14.0;
                ui.vertical(|ui| {
                    ui.set_width(colw);
                    theme::card_frame().show(ui, |ui| {
                        ui.set_width(colw - 30.0);
                        section_help(
                            ui,
                            "Issue-slot breakdown",
                            "What each scheduler issue slot did: issued an instruction, or why it could not.",
                        );
                        let f = s.stalls.fractions();
                        let parts: Vec<(&str, f64, Color32)> =
                            f.iter().enumerate().map(|(i, (n, v))| (*n, *v, theme::SERIES[i % 8])).collect();
                        stacked_bar(ui, &parts, None);
                    });
                    ui.add_space(12.0);
                    theme::card_frame().show(ui, |ui| {
                        ui.set_width(colw - 30.0);
                        section(ui, "Occupancy and efficiency");
                        gauge(ui, "Achieved occupancy", s.achieved_occupancy, theme::ACCENT);
                        gauge(
                            ui,
                            "Theoretical occupancy",
                            s.theoretical_occupancy,
                            theme::mix(theme::CARD, theme::ACCENT, 0.55),
                        );
                        gauge(ui, "SIMD efficiency", s.simd_efficiency, theme::SERIES[2]);
                        gauge(ui, "Coalescing", s.coalescing_efficiency, theme::SERIES[1]);
                        gauge(ui, "L1 hit rate", s.l1_hit_rate, theme::SERIES[4]);
                        gauge(ui, "L2 hit rate", s.l2_hit_rate, theme::SERIES[6]);
                        ui.label(theme::hint(format!(
                            "Limited by {}  ·  {} blocks per SM",
                            s.occupancy_limiter, s.blocks_per_sm
                        )));
                        if s.l1_hit_rate == 0.0 {
                            ui.label(theme::hint("L1 hit rate 0%: this kernel has no data reuse in L1."));
                        }
                    });
                    ui.add_space(12.0);
                    theme::card_frame().show(ui, |ui| {
                        ui.set_width(colw - 30.0);
                        section(ui, "Instruction mix (warp instructions)");
                        let u = &s.unit_mix;
                        let mut items = vec![
                            ("ALU".to_string(), u.alu as f64, theme::ACCENT),
                            ("SFU".to_string(), u.sfu as f64, theme::ACCENT),
                            ("Load / store".to_string(), u.ldst as f64, theme::ACCENT),
                            ("Control".to_string(), u.ctrl as f64, theme::ACCENT),
                        ];
                        items.sort_by(|a, b| b.1.total_cmp(&a.1));
                        bar_list(ui, &items, None, &|v| fmt_count(v as u64));
                    });
                });
                ui.vertical(|ui| {
                    ui.set_width(colw);
                    theme::card_frame().show(ui, |ui| {
                        ui.set_width(colw - 30.0);
                        section(ui, "Timeline (all SMs)");
                        if s.timeline.is_empty() {
                            ui.label(theme::hint("Set timeline_interval > 0 in the GPU configuration."));
                        } else {
                            let mut warps: BTreeMap<u64, f64> = BTreeMap::new();
                            let mut issued: BTreeMap<u64, f64> = BTreeMap::new();
                            let mut mem: BTreeMap<u64, f64> = BTreeMap::new();
                            for t in &s.timeline {
                                *warps.entry(t.cycle).or_default() += t.active_warps;
                                *issued.entry(t.cycle).or_default() += t.issued as f64;
                                *mem.entry(t.cycle).or_default() += t.stalls.memory as f64;
                            }
                            let to_pts =
                                |m: &BTreeMap<u64, f64>| m.iter().map(|(&c, &v)| [c as f64, v]).collect::<Vec<_>>();
                            for (name, m, c) in [
                                ("Active warps", &warps, theme::SERIES[0]),
                                ("Issued per interval", &issued, theme::SERIES[2]),
                                ("Memory stalls per interval", &mem, theme::SERIES[1]),
                            ] {
                                ui.label(theme::caption(name));
                                crate::views::time_plot(&format!("gpu_{name}"), 80.0).show(ui, |p| {
                                    p.line(Line::new(name, to_pts(m)).color(c).width(1.5));
                                });
                            }
                        }
                    });
                    ui.add_space(12.0);
                    theme::card_frame().show(ui, |ui| {
                        ui.set_width(colw - 30.0);
                        section(ui, "IPC per SM");
                        let items: Vec<(String, f64, Color32)> = s
                            .ipc_per_sm
                            .iter()
                            .enumerate()
                            .map(|(i, v)| (format!("SM {i}"), *v, theme::ACCENT_2))
                            .collect();
                        egui::ScrollArea::vertical().id_salt("sm_ipc").max_height(240.0).show(ui, |ui| {
                            bar_list(ui, &items, None, &|v| format!("{v:.2}"));
                        });
                    });
                    ui.add_space(12.0);
                    theme::card_frame().show(ui, |ui| {
                        ui.set_width(colw - 30.0);
                        section(ui, "Memory");
                        egui::Grid::new("gmem").num_columns(4).spacing([16.0, 5.0]).show(ui, |ui| {
                            let rows: [(&str, u64, &str, u64); 6] = [
                                (
                                    "Global load insts",
                                    s.global_load_insts,
                                    "Load transactions",
                                    s.global_load_transactions,
                                ),
                                (
                                    "Global store insts",
                                    s.global_store_insts,
                                    "Store transactions",
                                    s.global_store_transactions,
                                ),
                                (
                                    "Requested bytes",
                                    s.global_requested_bytes,
                                    "Transferred bytes",
                                    s.global_transferred_bytes,
                                ),
                                ("Shared insts", s.shared_insts, "Bank conflicts", s.shared_bank_conflicts),
                                ("Atomics", s.atomic_insts, "Barriers", s.barriers),
                                ("DRAM reads", s.dram.reads, "DRAM writes", s.dram.writes),
                            ];
                            for (a, av, b, bv) in rows {
                                ui.label(theme::dim(a));
                                ui.label(RichText::new(fmt_count(av)).monospace());
                                ui.label(theme::dim(b));
                                ui.label(RichText::new(fmt_count(bv)).monospace());
                                ui.end_row();
                            }
                        });
                        ui.add_space(8.0);
                        egui::Grid::new("gcache").num_columns(5).spacing([16.0, 5.0]).show(ui, |ui| {
                            for h in ["Cache", "Accesses", "Hits", "Misses", "MSHR merges"] {
                                ui.label(theme::caption(h));
                            }
                            ui.end_row();
                            for (n, c) in [("L1 (all SMs)", &s.l1), ("L2", &s.l2)] {
                                ui.label(RichText::new(n).family(theme::semibold()).color(theme::TEXT));
                                ui.label(RichText::new(fmt_count(c.accesses)).monospace());
                                ui.label(RichText::new(fmt_count(c.hits)).monospace());
                                ui.label(RichText::new(fmt_count(c.misses)).monospace());
                                ui.label(RichText::new(fmt_count(c.mshr_merges)).monospace());
                                ui.end_row();
                            }
                        });
                        let d = &s.dram;
                        let rows = (d.row_hits + d.row_misses + d.row_conflicts).max(1);
                        ui.label(theme::hint(format!(
                            "DRAM row-hit rate {:.1}%  ·  average read latency {:.0} cycles",
                            d.row_hits as f64 * 100.0 / rows as f64,
                            d.total_latency as f64 / d.reads.max(1) as f64
                        )));
                    });
                });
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
                        ui.label(theme::h(&format!(
                            "param [{i}]  {}[{}]",
                            spec.ty.name(),
                            widgets::fmt_sep(spec.count as u64)
                        )));
                        ui.label(theme::hint(format!("initial: {}", spec.init)));
                        if i == last && spec.init == "zero" {
                            ui.label(RichText::new("output").family(theme::semibold()).color(theme::ACCENT_2));
                        }
                    });
                    let cols = 8;
                    egui::Grid::new(("buf", i)).num_columns(cols + 1).spacing([14.0, 3.0]).striped(true).show(
                        ui,
                        |ui| {
                            ui.label("");
                            for c in 0..cols {
                                ui.label(theme::caption(&format!("+{c}")));
                            }
                            ui.end_row();
                            for (row, chunk) in words.iter().take(n).collect::<Vec<_>>().chunks(cols).enumerate() {
                                ui.label(RichText::new(format!("{:>6}", row * cols)).monospace().color(theme::TEXT_3));
                                for &&w in chunk {
                                    let s = if hex {
                                        format!("{w:08x}")
                                    } else {
                                        match spec.ty {
                                            BufType::F32 => format!("{:.4}", f32::from_bits(w)),
                                            BufType::I32 => (w as i32).to_string(),
                                            BufType::U32 => w.to_string(),
                                        }
                                    };
                                    ui.label(RichText::new(s).monospace().color(theme::TEXT));
                                }
                                ui.end_row();
                            }
                        },
                    );
                });
                ui.add_space(10.0);
            }
        });
    }
}

/// Extract "line N" from an assembler error message.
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

    #[test]
    fn highlighter_classifies_tokens() {
        let toks = tokenize_line("loop:  @p0 add.f32 r1, r2, %tid.x  // comment");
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
