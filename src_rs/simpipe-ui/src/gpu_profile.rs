//! GPU dashboard cards for the kernel profile: a roofline plot with the
//! operation counts, the memory counters, and the per-instruction table.
//!
//! Every card fits the width it is given: numbers sit in fixed slots, label
//! and value columns fold to one column, tables shorten their titles or drop
//! their least important columns (shown on hover), and long lines wrap.

use eframe::egui::{self, Color32, RichText};
use egui_plot::{Line, Plot, Points};
use simpipe_core::gpu::LaunchStats;

use crate::theme;
use crate::widgets::{fmt_count, metric_pairs, section, section_help, stat_table, StatCol, StatRow};

/// The widest count `fmt_count` writes: values from 10K up have two
/// decimals with a suffix ("123.46M", "999.99G").
const COUNT_TEMPLATE: &str = "999.99G";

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
    // Wraps on a narrow card.
    ui.horizontal_wrapped(|ui| {
        ui.label(bound.strong());
        ui.label(theme::dim(format!(
            "·  {:.0}% of attainable  ·  intensity {:.3} op/B (ridge {:.2})",
            r.efficiency * 100.0,
            ai,
            ridge
        )));
    });
    ui.add_space(4.0);
    let class = if r.class.is_empty() { "operations".to_string() } else { r.class.replace('_', " ") };
    let compute = format!("Compute ({class})");
    stat_table(
        ui,
        &[StatCol { title: "Achieved", short: "Achieved" }, StatCol { title: "Peak", short: "Peak" }],
        &[
            StatRow {
                name: &compute,
                short: "Compute",
                values: vec![format!("{:.1} GOP/s", r.achieved_gops), format!("{:.1} GOP/s", r.peak_gops)],
            },
            StatRow {
                name: "DRAM bandwidth",
                short: "DRAM",
                values: vec![format!("{:.1} GB/s", r.achieved_dram_gbs), format!("{:.1} GB/s", r.peak_dram_gbs)],
            },
        ],
        "9999.9 GOP/s",
    );
    ui.add_space(6.0);
    let f = &s.flops;
    let b = &s.mem_bytes;
    metric_pairs(
        ui,
        &[
            ("fp32 ops", fmt_count(f.fp32)),
            ("Local memory bytes", fmt_count(b.local)),
            ("fp16 / bf16 ops", fmt_count(f.fp16 + f.bf16)),
            ("L1 bytes", fmt_count(b.l1)),
            ("Matrix ops (fp16 / int8)", fmt_count(f.matrix_fp16 + f.matrix_int8)),
            ("L2 bytes", fmt_count(b.l2)),
            ("int8 dot4 ops", fmt_count(f.int8)),
            ("DRAM bytes", fmt_count(b.dram)),
        ],
        COUNT_TEMPLATE,
        2,
    );
    if s.l2_flush_lines > 0 {
        ui.label(theme::hint(format!(
            "DRAM bytes include the L2 write-back at the end: {} lines in {} cycles.",
            fmt_count(s.l2_flush_lines),
            fmt_count(s.l2_flush_cycles)
        )));
    }
}

/// Global memory, local memory, the caches and DRAM.
pub fn memory_card(ui: &mut egui::Ui, s: &LaunchStats) {
    section(ui, "Memory");
    metric_pairs(
        ui,
        &[
            ("Global load insts", fmt_count(s.global_load_insts)),
            ("Load transactions", fmt_count(s.global_load_transactions)),
            ("Global store insts", fmt_count(s.global_store_insts)),
            ("Store transactions", fmt_count(s.global_store_transactions)),
            ("Requested bytes", fmt_count(s.global_requested_bytes)),
            ("Transferred bytes", fmt_count(s.global_transferred_bytes)),
            ("Local-memory insts", fmt_count(s.shared_insts)),
            ("Bank conflicts", fmt_count(s.shared_bank_conflicts)),
            ("Atomics", fmt_count(s.atomic_insts)),
            ("Barriers", fmt_count(s.barriers)),
            ("DRAM reads", fmt_count(s.dram.reads)),
            ("DRAM writes", fmt_count(s.dram.writes)),
        ],
        COUNT_TEMPLATE,
        2,
    );
    ui.add_space(8.0);
    let cache = |name, short, c: &simpipe_core::mem::cache::CacheStats| StatRow {
        name,
        short,
        values: vec![fmt_count(c.accesses), fmt_count(c.hits), fmt_count(c.misses), fmt_count(c.mshr_merges)],
    };
    stat_table(
        ui,
        &[
            StatCol { title: "Accesses", short: "Access" },
            StatCol { title: "Hits", short: "Hits" },
            StatCol { title: "Misses", short: "Misses" },
            StatCol { title: "MSHR merges", short: "Merges" },
        ],
        &[cache("L1 (all CUs)", "L1", &s.l1), cache("L2", "L2", &s.l2)],
        COUNT_TEMPLATE,
    );
    ui.add_space(4.0);
    let d = &s.dram;
    let rows = (d.row_hits + d.row_misses + d.row_conflicts).max(1);
    ui.label(theme::hint(format!(
        "DRAM row-hit rate {:.1}%  ·  average read latency {:.0} cycles",
        d.row_hits as f64 * 100.0 / rows as f64,
        d.total_latency as f64 / d.reads.max(1) as f64
    )));
    if s.memory_model == "relaxed" {
        ui.label(theme::hint(format!(
            "Relaxed memory model: {} loads returned stale L1 data.",
            fmt_count(s.stale_loads)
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
    let shown = &rows[..rows.len().min(PROFILE_ROWS)];
    // Every cell's text, measured to fit the table to the card.
    let cells: Vec<[String; PROFILE_COLS]> = shown.iter().map(|p| profile_cells(p, slots(p) as f64 / total)).collect();
    let mono = egui::TextStyle::Monospace.resolve(ui.style());
    let char_w = crate::widgets::text_width(ui, "0", mono.clone());
    let mut widths = [0.0f32; PROFILE_COLS];
    for (k, w) in widths.iter_mut().enumerate() {
        let head = caption_w(ui, PROFILE_TITLES[k]);
        let body = match k {
            INSTR => 0.0,
            SLOTS => SHARE_BAR_W,
            _ => cells.iter().map(|c| crate::widgets::text_width(ui, &c[k], mono.clone())).fold(0.0, f32::max),
        };
        *w = head.max(body);
    }
    let instr_full = cells.iter().map(|c| c[INSTR].chars().count()).max().unwrap_or(0).min(INSTR_MAX_CHARS);
    let gap = 12.0;
    let (visible, instr_chars) = profile_columns(ui.available_width(), &widths, char_w, instr_full, gap);
    // No scroll area of its own: nested in the dashboard's, it showed only
    // its first row. The card grows with its rows and the page scrolls.
    // A grid sizes its columns from the last frame: a new layout (another
    // width, columns dropped) is a new grid, sized in a discarded pass,
    // rather than one frame laid out with the old widths.
    let grid_id = ("pc_profile_grid", instr_chars, visible);
    egui::Grid::new(grid_id).spacing([gap, 3.0]).min_col_width(0.0).striped(true).show(ui, |ui| {
        for (k, title) in PROFILE_TITLES.iter().enumerate().filter(|(k, _)| visible[*k]) {
            if k > SLOTS {
                // Numbers and their titles align right, in fixed slots.
                right_cell(ui, widths[k], |ui| ui.label(theme::caption(title)).on_hover_text(PROFILE_HELP[k]));
            } else {
                ui.label(theme::caption(title)).on_hover_text(PROFILE_HELP[k]);
            }
        }
        ui.end_row();
        for (p, c) in shown.iter().zip(&cells) {
            for k in (0..PROFILE_COLS).filter(|&k| visible[k]) {
                match k {
                    LINE => {
                        ui.label(RichText::new(&c[k]).monospace().color(theme::TEXT_3));
                    }
                    INSTR => {
                        let text = clip_chars(&c[k], instr_chars);
                        let r = ui.label(RichText::new(text).monospace().color(theme::TEXT));
                        // Every column of the row, hidden ones included.
                        r.on_hover_ui(|ui| {
                            ui.label(profile_tooltip(c));
                        });
                    }
                    SLOTS => share_bar(ui, slots(p) as f64 / total),
                    _ => right_cell(ui, widths[k], |ui| ui.label(RichText::new(&c[k]).monospace())),
                }
            }
            ui.end_row();
        }
    });
    let hidden: Vec<&str> = (0..PROFILE_COLS).filter(|&k| !visible[k]).map(|k| PROFILE_TITLES[k]).collect();
    if !hidden.is_empty() {
        ui.label(theme::hint(format!(
            "{} not shown at this width: hover an instruction for every column.",
            join_names(&hidden)
        )));
    }
    if rows.len() > PROFILE_ROWS {
        ui.label(theme::hint(format!("{} more instructions not shown.", rows.len() - PROFILE_ROWS)));
    }
}

/// Instructions listed in the profile table.
const PROFILE_ROWS: usize = 40;
const PROFILE_COLS: usize = 11;
const LINE: usize = 0;
const INSTR: usize = 1;
const SLOTS: usize = 2;
const SHARE_BAR_W: f32 = 90.0;
/// Characters of an instruction at most, and at least before columns go.
const INSTR_MAX_CHARS: usize = 34;
const INSTR_MIN_CHARS: usize = 14;
/// Below this many characters, columns are dropped before the instruction
/// is shortened further.
const INSTR_SOFT_CHARS: usize = 22;
const PROFILE_TITLES: [&str; PROFILE_COLS] = [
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
];
const PROFILE_HELP: [&str; PROFILE_COLS] = [
    "Source line",
    "The instruction (hover for every column of its row)",
    "Share of all issue slots: the slots that issued it plus those lost while it stalled",
    "SG instructions issued",
    "Average active lanes per issue",
    "Slots lost waiting on a register result",
    "Slots lost waiting on memory",
    "Slots lost to a busy pipeline",
    "Slots lost to memory back-pressure (MSHRs, cache ports)",
    "Slots lost at barriers",
    "Memory sectors moved (local-memory bank conflicts in parentheses)",
];
/// The order in which columns give way on a narrow card (least important
/// first); Line, Instruction and Slots always stay.
const PROFILE_DROP: [usize; 8] = [8, 4, 10, 9, 7, 5, 3, 6];

/// The visible columns and the instruction's characters for a table
/// `avail` points wide. `widths` holds every column's width (the
/// instruction's is its title's), `char_w` a monospace character's width.
/// The instruction shortens to `INSTR_SOFT_CHARS` first, then columns go in
/// `PROFILE_DROP` order, then the instruction shortens to
/// `INSTR_MIN_CHARS`.
pub fn profile_columns(
    avail: f32,
    widths: &[f32; PROFILE_COLS],
    char_w: f32,
    instr_full: usize,
    gap: f32,
) -> ([bool; PROFILE_COLS], usize) {
    let mut visible = [true; PROFILE_COLS];
    let mut chars = instr_full;
    let total = |visible: &[bool; PROFILE_COLS], chars: usize| {
        let mut t = 0.0;
        let mut n = 0;
        for k in (0..PROFILE_COLS).filter(|&k| visible[k]) {
            t += if k == INSTR { widths[k].max(chars as f32 * char_w) } else { widths[k] };
            n += 1;
        }
        t + gap * (n as f32 - 1.0)
    };
    let shrink_to = |visible: &[bool; PROFILE_COLS], chars: usize, floor: usize| {
        let over = total(visible, chars) - avail;
        let less = (over / char_w.max(1.0)).ceil().max(0.0) as usize;
        chars.saturating_sub(less).max(floor.min(chars))
    };
    if total(&visible, chars) > avail {
        chars = shrink_to(&visible, chars, INSTR_SOFT_CHARS);
    }
    for &k in &PROFILE_DROP {
        if total(&visible, chars) <= avail {
            break;
        }
        visible[k] = false;
    }
    if total(&visible, chars) > avail {
        chars = shrink_to(&visible, chars, INSTR_MIN_CHARS);
    }
    (visible, chars)
}

/// The texts of one row (the Slots column holds its percentage).
fn profile_cells(p: &simpipe_core::gpu::PcProfile, share: f64) -> [String; PROFILE_COLS] {
    let sec = if p.bank_conflicts > 0 {
        format!("{} ({} bank)", fmt_count(p.sectors), fmt_count(p.bank_conflicts))
    } else {
        fmt_count(p.sectors)
    };
    [
        p.line.to_string(),
        p.text.clone(),
        format!("{:.1}%", share * 100.0),
        fmt_count(p.execs),
        format!("{:.1}", p.thread_execs as f64 / p.execs.max(1) as f64),
        fmt_count(p.stalls.scoreboard),
        fmt_count(p.stalls.memory),
        fmt_count(p.stalls.pipeline),
        fmt_count(p.stalls.mem_throttle),
        fmt_count(p.stalls.barrier),
        sec,
    ]
}

/// Every column of a row, one per line.
fn profile_tooltip(c: &[String; PROFILE_COLS]) -> String {
    let mut t = c[INSTR].clone();
    for k in (0..PROFILE_COLS).filter(|&k| k != INSTR) {
        t.push_str(&format!("\n{}: {}", PROFILE_TITLES[k], c[k]));
    }
    t
}

/// `text` cut to `n` characters with an ellipsis.
fn clip_chars(text: &str, n: usize) -> String {
    if text.chars().count() <= n {
        text.to_string()
    } else {
        text.chars().take(n.saturating_sub(1)).collect::<String>() + "\u{2026}"
    }
}

/// "A", "A and B", "A, B and C".
fn join_names(names: &[&str]) -> String {
    match names {
        [] => String::new(),
        [a] => a.to_string(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// `add` right-aligned in a cell exactly `w` points wide.
fn right_cell(ui: &mut egui::Ui, w: f32, add: impl FnOnce(&mut egui::Ui) -> egui::Response) {
    let h = egui::TextStyle::Body.resolve(ui.style()).size + 4.0;
    ui.allocate_ui_with_layout(egui::vec2(w, h), egui::Layout::right_to_left(egui::Align::Center), |ui| {
        ui.set_min_size(egui::vec2(w, h));
        add(ui)
    });
}

/// Width of a table title in the caption style.
fn caption_w(ui: &egui::Ui, title: &str) -> f32 {
    let g = egui::WidgetText::from(theme::caption(title)).into_galley(
        ui,
        Some(egui::TextWrapMode::Extend),
        f32::INFINITY,
        egui::TextStyle::Body,
    );
    g.size().x
}

/// A small horizontal bar with the percentage.
fn share_bar(ui: &mut egui::Ui, share: f64) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(SHARE_BAR_W, 14.0), egui::Sense::hover());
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Content widths of the dashboard's cards: the half-width cards and the
    /// full-width one, for 1280 and 1600 point windows at interface scales
    /// 0.9, 1.0 and 1.25 (the configuration panel and margins take 392
    /// points; the columns are 14 apart; the card frame takes 30).
    fn dashboard_widths() -> Vec<(f32, f32)> {
        let mut out = vec![];
        for window in [1280.0f32, 1600.0] {
            for scale in [0.9f32, 1.0, 1.25] {
                let w = window / scale - 392.0;
                out.push(((w - 14.0) / 2.0 - 30.0, w - 30.0));
            }
        }
        out
    }

    /// Statistics with wide values everywhere (counts of 987.7K, long
    /// instructions, bank conflicts) and a roofline to draw.
    fn wide_stats() -> LaunchStats {
        let big = 987_654;
        let mut s = LaunchStats {
            global_load_insts: big,
            global_store_insts: big,
            global_load_transactions: big,
            global_store_transactions: big,
            global_requested_bytes: big,
            global_transferred_bytes: big,
            shared_insts: big,
            shared_bank_conflicts: big,
            atomic_insts: big,
            barriers: big,
            memory_model: "relaxed".into(),
            stale_loads: big,
            l2_flush_lines: big,
            l2_flush_cycles: big,
            ..Default::default()
        };
        s.dram.reads = big;
        s.dram.writes = big;
        for c in [&mut s.l1, &mut s.l2] {
            c.accesses = big;
            c.hits = big;
            c.misses = big;
            c.mshr_merges = big;
        }
        s.flops.fp32 = big;
        s.flops.matrix_fp16 = big;
        s.mem_bytes.local = big;
        s.mem_bytes.dram = big;
        let r = &mut s.roofline;
        r.class = "matrix_fp16".into();
        r.peak_dram_bytes_per_cycle = 290.0;
        r.peak_ops_per_cycle = 4096.0;
        r.arithmetic_intensity = 0.5;
        r.achieved_ops_per_cycle = 40.0;
        r.achieved_dram_bytes_per_cycle = 80.0;
        r.achieved_gops = 9876.5;
        r.peak_gops = 9876.5;
        r.achieved_dram_gbs = 1523.2;
        r.peak_dram_gbs = 1523.2;
        r.bound = "memory".into();
        for k in 0..12 {
            let mut p = simpipe_core::gpu::PcProfile {
                pc: k,
                line: 1000 + k,
                text: format!("@!p3 ld.global.v4.f32 r{k}, [r12+0x1f40]  // tile load {k}"),
                execs: big,
                thread_execs: big * 31,
                sectors: big,
                bank_conflicts: big,
                ..Default::default()
            };
            p.stalls.scoreboard = big;
            p.stalls.memory = big;
            p.stalls.pipeline = big;
            p.stalls.mem_throttle = big;
            p.stalls.barrier = big;
            s.pc_profile.push(p);
        }
        s
    }

    /// The size `draw` takes when given `w` points (headless, with the
    /// app's fonts and style).
    fn drawn_size(w: f32, mut draw: impl FnMut(&mut egui::Ui)) -> egui::Vec2 {
        let ctx = egui::Context::default();
        crate::theme::apply(&ctx);
        let mut got = egui::Vec2::ZERO;
        // The first frame loads the fonts; measure the second.
        for _ in 0..2 {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(2400.0, 4000.0))),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                ui.allocate_ui(egui::vec2(w, 4000.0), |ui| {
                    ui.set_max_width(w);
                    draw(ui);
                    got = ui.min_rect().size();
                });
            });
            out.textures_delta.clear();
        }
        got
    }

    /// Like `no_row_is_clipped` for the IPC card: the Memory card, the
    /// Roofline card and the profile never grow wider than their column,
    /// at every dashboard size and scale and across a sweep of widths.
    #[test]
    fn dashboard_cards_fit_their_columns() {
        let s = wide_stats();
        let mut half: Vec<f32> = dashboard_widths().iter().map(|w| w.0).collect();
        half.extend((200..=900).step_by(50).map(|w| w as f32));
        for &w in &half {
            let m = drawn_size(w, |ui| memory_card(ui, &s)).x;
            assert!(m <= w + 0.5, "Memory card {m} wide in {w}");
            let r = drawn_size(w, |ui| roofline_card(ui, &s)).x;
            assert!(r <= w + 0.5, "Roofline card {r} wide in {w}");
        }
        let mut full: Vec<f32> = dashboard_widths().iter().map(|w| w.1).collect();
        full.extend((450..=1400).step_by(50).map(|w| w as f32));
        for &w in &full {
            let p = drawn_size(w, |ui| pc_profile_card(ui, &s));
            assert!(p.x <= w + 0.5, "profile {} wide in {w}", p.x);
            // Every row shows: the card grows with them (no inner scroll).
            assert!(p.y >= 13.0 * 18.0, "profile {} tall in {w}: rows hidden", p.y);
        }
    }

    #[test]
    fn profile_columns_give_way_in_order() {
        let widths = [30.0, 90.0, 90.0, 60.0, 50.0, 80.0, 60.0, 70.0, 70.0, 60.0, 60.0];
        let (all, chars) = profile_columns(2000.0, &widths, 7.5, 34, 12.0);
        assert!(all.iter().all(|&v| v) && chars == 34, "a wide card shows everything");
        // A little narrower: the instruction shortens before any column goes.
        let full_w: f32 = widths.iter().sum::<f32>() - 90.0 + 34.0 * 7.5 + 12.0 * 10.0;
        let (v, chars) = profile_columns(full_w - 30.0, &widths, 7.5, 34, 12.0);
        assert!(v.iter().all(|&v| v) && (INSTR_SOFT_CHARS..34).contains(&chars));
        // Narrower still: Throttle goes first, then Lanes.
        let (v, _) = profile_columns(full_w - 140.0, &widths, 7.5, 34, 12.0);
        assert!(!v[8], "{v:?}");
        let (v, _) = profile_columns(full_w - 250.0, &widths, 7.5, 34, 12.0);
        assert!(!v[8] && !v[4], "{v:?}");
        // Line, Instruction and Slots always stay.
        let (v, chars) = profile_columns(100.0, &widths, 7.5, 34, 12.0);
        assert!(v[LINE] && v[INSTR] && v[SLOTS] && chars == INSTR_MIN_CHARS);
    }

    #[test]
    fn text_helpers() {
        assert_eq!(clip_chars("abcdef", 4), "abc\u{2026}");
        assert_eq!(clip_chars("abc", 4), "abc");
        assert_eq!(join_names(&["Lanes"]), "Lanes");
        assert_eq!(join_names(&["Throttle", "Lanes", "Sectors"]), "Throttle, Lanes and Sectors");
    }
}
