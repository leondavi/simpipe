//! GPU dashboard cards for the kernel profile: a roofline plot with the
//! operation counts, and the per-instruction table.

use eframe::egui::{self, Color32, RichText};
use egui_plot::{Line, Plot, Points};
use simpipe_core::gpu::LaunchStats;

use crate::theme;
use crate::widgets::{fmt_count, section_help};

/// Roofline plot (log-log, operations per cycle against operations per
/// DRAM byte) with the kernel's point, and the counts behind it.
pub fn roofline_card(ui: &mut egui::Ui, s: &LaunchStats) {
    let r = &s.roofline;
    section_help(
        ui,
        "Roofline",
        "Achieved operations per cycle against arithmetic intensity (operations per DRAM byte). \
         The slanted roof is the DRAM bandwidth, the flat one the peak of the kernel's main \
         operation class; the kernel is memory bound left of their meeting point (the ridge).",
    );
    if r.class.is_empty() && r.achieved_dram_bytes_per_cycle == 0.0 {
        ui.label(theme::hint("No arithmetic and no DRAM traffic in this launch."));
        return;
    }
    let bw = r.peak_dram_bytes_per_cycle.max(1e-9);
    let peak = r.peak_ops_per_cycle.max(1e-9);
    let ridge = peak / bw;
    let ai = r.arithmetic_intensity;
    // Intensity range: two decades either side of the ridge and the kernel.
    let lo = (ridge / 100.0).min(if ai > 0.0 { ai / 4.0 } else { f64::MAX }).log10().floor();
    let hi = (ridge * 100.0).max(ai * 4.0).log10().ceil();
    let roof = |x: f64| (x * bw).min(peak);
    let steps = 64;
    let pts: Vec<[f64; 2]> = (0..=steps)
        .map(|i| {
            let lx = lo + (hi - lo) * i as f64 / steps as f64;
            [lx, roof(10f64.powf(lx)).log10()]
        })
        .collect();
    let fmt = |v: f64| {
        let p = 10f64.powf(v);
        if !(0.01..1000.0).contains(&p) {
            format!("{p:.0e}")
        } else {
            format!("{p:.3}").trim_end_matches('0').trim_end_matches('.').to_string()
        }
    };
    Plot::new("gpu_roofline")
        .height(170.0)
        .show_background(true)
        .allow_scroll(false)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_boxed_zoom(false)
        .x_axis_formatter(move |m, _| fmt(m.value))
        .y_axis_formatter(move |m, _| fmt(m.value))
        .y_axis_min_width(40.0)
        .show(ui, |p| {
            p.line(Line::new("roof", pts).color(theme::TEXT_3).width(2.0));
            p.points(Points::new("ridge", vec![[ridge.log10(), peak.log10()]]).radius(3.0).color(theme::TEXT_3));
            if ai > 0.0 && r.achieved_ops_per_cycle > 0.0 {
                let c = if r.bound == "memory" { theme::SERIES[1] } else { theme::SERIES[2] };
                p.points(
                    Points::new("kernel", vec![[ai.log10(), r.achieved_ops_per_cycle.log10()]]).radius(6.0).color(c),
                );
            }
        });
    ui.label(theme::hint("x: operations per DRAM byte  ·  y: operations per cycle (both log scale)"));
    let bound = match r.bound.as_str() {
        "memory" => RichText::new("memory bound").color(theme::SERIES[1]),
        "compute" => RichText::new("compute bound").color(theme::SERIES[2]),
        _ => RichText::new("no bound").color(theme::TEXT_3),
    };
    ui.horizontal(|ui| {
        ui.label(bound.strong());
        ui.label(theme::dim(format!(
            "·  {:.0}% of attainable  ·  intensity {:.3} op/B (ridge {:.2})",
            r.efficiency * 100.0,
            ai,
            ridge
        )));
    });
    egui::Grid::new("roof_rates").num_columns(3).spacing([16.0, 4.0]).show(ui, |ui| {
        for h in ["", "Achieved", "Peak"] {
            ui.label(theme::caption(h));
        }
        ui.end_row();
        let class = if r.class.is_empty() { "operations".to_string() } else { r.class.replace('_', " ") };
        ui.label(theme::dim(format!("Compute ({class})")));
        ui.label(RichText::new(format!("{:.1} GOP/s", r.achieved_gops)).monospace());
        ui.label(RichText::new(format!("{:.1} GOP/s", r.peak_gops)).monospace());
        ui.end_row();
        ui.label(theme::dim("DRAM bandwidth"));
        ui.label(RichText::new(format!("{:.1} GB/s", r.achieved_dram_gbs)).monospace());
        ui.label(RichText::new(format!("{:.1} GB/s", r.peak_dram_gbs)).monospace());
        ui.end_row();
    });
    ui.add_space(6.0);
    let f = &s.flops;
    let b = &s.mem_bytes;
    egui::Grid::new("roof_counts").num_columns(4).spacing([16.0, 4.0]).show(ui, |ui| {
        let rows: [(&str, u64, &str, u64); 4] = [
            ("fp32 ops", f.fp32, "Local memory bytes", b.local),
            ("fp16 / bf16 ops", f.fp16 + f.bf16, "L1 bytes", b.l1),
            ("Matrix ops (fp16 / int8)", f.matrix_fp16 + f.matrix_int8, "L2 bytes", b.l2),
            ("int8 dot4 ops", f.int8, "DRAM bytes", b.dram),
        ];
        for (a, av, c, cv) in rows {
            ui.label(theme::dim(a));
            ui.label(RichText::new(fmt_count(av)).monospace());
            ui.label(theme::dim(c));
            ui.label(RichText::new(fmt_count(cv)).monospace());
            ui.end_row();
        }
    });
    if s.l2_flush_lines > 0 {
        ui.label(theme::hint(format!(
            "DRAM bytes include the L2 write-back at the end: {} lines in {} cycles.",
            fmt_count(s.l2_flush_lines),
            fmt_count(s.l2_flush_cycles)
        )));
    }
}

/// The instructions that took the most issue slots, with their stalls.
pub fn pc_profile_card(ui: &mut egui::Ui, s: &LaunchStats) {
    section_help(
        ui,
        "Per-instruction profile",
        "Issue slots spent on each instruction: the slots that issued it plus the slots lost while the \
         first waiting SG of a scheduler was stalled at it, by reason. Sorted by slots; the bar shows the share.",
    );
    let slots = |p: &simpipe_core::gpu::PcProfile| p.execs + p.stalls.total();
    let mut rows: Vec<_> = s.pc_profile.iter().filter(|p| slots(p) > 0).collect();
    if rows.is_empty() {
        ui.label(theme::hint("No instruction issued."));
        return;
    }
    rows.sort_by_key(|p| (std::cmp::Reverse(slots(p)), p.pc));
    let total = rows.iter().map(|p| slots(p)).sum::<u64>().max(1) as f64;
    egui::ScrollArea::vertical().id_salt("pc_profile").max_height(330.0).show(ui, |ui| {
        egui::Grid::new("pc_profile_grid").num_columns(11).spacing([12.0, 3.0]).striped(true).show(ui, |ui| {
            for h in [
                "Line",
                "Instruction",
                "Slots",
                "SG insts",
                "Lanes",
                "Scoreboard",
                "Memory",
                "Pipeline",
                "Throttle",
                "Barrier",
                "Sectors",
            ] {
                ui.label(theme::caption(h));
            }
            ui.end_row();
            for p in rows.iter().take(40) {
                let share = slots(p) as f64 / total;
                ui.label(RichText::new(p.line.to_string()).monospace().color(theme::TEXT_3));
                let mut text = p.text.clone();
                if text.chars().count() > 34 {
                    text = text.chars().take(33).collect::<String>() + "~";
                }
                ui.label(RichText::new(text).monospace().color(theme::TEXT));
                share_bar(ui, share);
                let num = |ui: &mut egui::Ui, v: u64| ui.label(RichText::new(fmt_count(v)).monospace());
                num(ui, p.execs);
                ui.label(RichText::new(format!("{:.1}", p.thread_execs as f64 / p.execs.max(1) as f64)).monospace());
                num(ui, p.stalls.scoreboard);
                num(ui, p.stalls.memory);
                num(ui, p.stalls.pipeline);
                num(ui, p.stalls.mem_throttle);
                num(ui, p.stalls.barrier);
                let sec = if p.bank_conflicts > 0 {
                    format!("{} ({} bank)", fmt_count(p.sectors), fmt_count(p.bank_conflicts))
                } else {
                    fmt_count(p.sectors)
                };
                ui.label(RichText::new(sec).monospace());
                ui.end_row();
            }
        });
    });
    if rows.len() > 40 {
        ui.label(theme::hint(format!("{} more instructions not shown.", rows.len() - 40)));
    }
}

/// A small horizontal bar with the percentage.
fn share_bar(ui: &mut egui::Ui, share: f64) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(90.0, 14.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 2.0, theme::mix(theme::CARD, theme::TEXT_3, 0.18));
    let mut fill = rect;
    fill.set_width((rect.width() * share as f32).max(1.0));
    p.rect_filled(fill, 2.0, theme::ACCENT);
    p.text(
        rect.right_center() - egui::vec2(3.0, 0.0),
        egui::Align2::RIGHT_CENTER,
        format!("{:.1}%", share * 100.0),
        egui::FontId::monospace(10.5),
        Color32::WHITE,
    );
}
