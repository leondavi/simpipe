//! Shared visuals of the Cores tabs (CPU and GPU): the thread-state
//! palette, thread chips, a state legend, a heat-tinted IPC ring, aligned
//! PC lines, occupancy sparkbars, badges, card shells and small live charts.
//!
//! Everything is painter-drawn on the `theme` tokens, so the CPU and GPU
//! views look the same. Colours carry meaning only together with a label or
//! a legend (never colour alone).

use eframe::egui::{
    self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Painter, Pos2, Rect, Sense, Shape, Stroke, StrokeKind,
};

use crate::theme;

// ------------------------------------------------------------- state palette
/// Executing.
pub const STATE_RUNNING: Color32 = theme::SUCCESS;
/// Runnable, waiting for a context.
pub const STATE_READY: Color32 = theme::ACCENT;
/// Waiting on a lock, futex, barrier or memory.
pub const STATE_BLOCKED: Color32 = theme::WARN;
/// Waiting for time to pass.
pub const STATE_SLEEPING: Color32 = Color32::from_rgb(0xC9, 0x9B, 0xFF);
/// A context with nothing to run.
pub const STATE_IDLE: Color32 = Color32::from_rgb(0x5C, 0x6B, 0x7F);
/// Finished.
pub const STATE_EXITED: Color32 = theme::TEXT_3;

/// Colour and label of a CPU thread state.
pub fn thread_state_style(s: simpipe_core::cores::ThreadState) -> (Color32, &'static str) {
    use simpipe_core::cores::ThreadState as T;
    match s {
        T::Running => (STATE_RUNNING, "Running"),
        T::Ready => (STATE_READY, "Ready"),
        T::Blocked => (STATE_BLOCKED, "Blocked"),
        T::Sleeping => (STATE_SLEEPING, "Sleeping"),
        T::Exited => (STATE_EXITED, "Exited"),
        T::Idle => (STATE_IDLE, "Idle"),
        T::Other => (theme::SERIES[7], "Other"),
    }
}

/// Colour of a stall class: the top-down palette where one applies.
pub fn stall_color(k: simpipe_core::cores::StallKind) -> Color32 {
    use simpipe_core::cores::StallKind as S;
    match k {
        S::Retiring => theme::TOPDOWN[0],
        S::BadSpeculation => theme::TOPDOWN[1],
        S::Frontend => theme::TOPDOWN[2],
        S::Memory => theme::TOPDOWN[3],
        S::Core | S::Serialize => theme::TOPDOWN[4],
        S::Idle => STATE_IDLE,
        S::Done => STATE_EXITED,
        S::Other => theme::SERIES[7],
    }
}

/// Colour of an in-flight instruction state.
pub fn inst_state_color(s: simpipe_core::cores::InstState) -> Color32 {
    use simpipe_core::cores::InstState as I;
    match s {
        I::Queued => theme::STAGE[1],
        I::WaitingOperands => theme::TOPDOWN[4],
        I::ReadyToIssue => theme::ACCENT,
        I::Executing => theme::STAGE[3],
        I::WaitingMemory => theme::STAGE_LONG,
        I::ReadyToCommit => theme::SUCCESS,
        I::Serializing => theme::TOPDOWN[1],
        I::Other => theme::TEXT_3,
    }
}

/// Heat colour for a utilization in [0, 1] (the Architecture tab's ramp,
/// in its vivid variant so it reads on dark cards).
pub fn heat(u: f32) -> Color32 {
    crate::arch::heat::glow(u.clamp(0.0, 1.0))
}

// ------------------------------------------------------------------- helpers
/// `text` cut to fit `max_w` points in `font`, with an ellipsis.
pub fn fit_text(p: &Painter, text: &str, font: &FontId, max_w: f32) -> String {
    let w = |s: &str| p.layout_no_wrap(s.to_string(), font.clone(), theme::TEXT).size().x;
    if max_w <= 0.0 {
        return String::new();
    }
    if w(text) <= max_w {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let (mut lo, mut hi) = (0usize, chars.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let s: String = chars[..mid].iter().collect::<String>() + "\u{2026}";
        if w(&s) <= max_w {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0 {
        String::new()
    } else {
        chars[..lo].iter().collect::<String>() + "\u{2026}"
    }
}

/// Width of `text` in `font`.
pub fn text_w(p: &Painter, text: &str, font: &FontId) -> f32 {
    p.layout_no_wrap(text.to_string(), font.clone(), theme::TEXT).size().x
}

// --------------------------------------------------------------------- cards
/// The background of a selectable card: hover lifts the border, selection
/// draws an accent outline over a faint accent wash, keyboard focus a ring.
pub fn card_shell(p: &Painter, r: Rect, hovered: bool, selected: bool, focused: bool) {
    let fill = if selected {
        theme::mix(theme::CARD, theme::ACCENT, 0.07)
    } else if hovered {
        theme::mix(theme::CARD, theme::RAISED, 0.6)
    } else {
        theme::CARD
    };
    let stroke = if selected {
        Stroke::new(1.5, theme::ACCENT)
    } else if hovered {
        Stroke::new(1.0, theme::BORDER_STRONG)
    } else {
        Stroke::new(1.0, theme::BORDER)
    };
    p.rect(r, CornerRadius::same(10), fill, stroke, StrokeKind::Inside);
    if focused {
        p.rect_stroke(r.expand(2.0), CornerRadius::same(12), Stroke::new(2.0, theme::ACCENT), StrokeKind::Outside);
    }
}

// --------------------------------------------------------------- chips, badges
/// Height of a thread chip.
pub const CHIP_H: f32 = 20.0;

/// Width of a chip labelled `text`.
pub fn chip_width(p: &Painter, text: &str) -> f32 {
    text_w(p, text, &FontId::new(11.0, theme::semibold())) + 26.0
}

/// A thread chip: a status dot and a short label (`T3`, `tid 4102`) on a
/// tint of the state colour. `strong` outlines it (the selected thread).
pub fn paint_chip(p: &Painter, r: Rect, text: &str, color: Color32, strong: bool) {
    let fill = theme::mix(theme::CARD, color, 0.16);
    let stroke = if strong { Stroke::new(1.5, color) } else { Stroke::new(1.0, theme::mix(theme::CARD, color, 0.42)) };
    p.rect(r, CornerRadius::same((r.height() / 2.0) as u8), fill, stroke, StrokeKind::Inside);
    let c = pos2(r.left() + 10.0, r.center().y);
    p.circle_filled(c, 3.5, color);
    p.text(
        pos2(r.left() + 18.0, r.center().y),
        Align2::LEFT_CENTER,
        text,
        FontId::new(11.0, theme::semibold()),
        theme::TEXT,
    );
}

/// Width of a badge labelled `text`.
pub fn badge_width(p: &Painter, text: &str) -> f32 {
    text_w(p, text, &FontId::new(10.5, theme::semibold())) + 14.0
}

/// A small label on a tint of `color`, left-centred at `at`. Returns its rectangle.
pub fn paint_badge(p: &Painter, at: Pos2, text: &str, color: Color32) -> Rect {
    let w = badge_width(p, text);
    let r = Rect::from_min_size(pos2(at.x, at.y - 9.0), vec2(w, 18.0));
    p.rect(
        r,
        CornerRadius::same(5),
        theme::mix(theme::CARD, color, 0.18),
        Stroke::new(1.0, theme::mix(theme::CARD, color, 0.45)),
        StrokeKind::Inside,
    );
    p.text(
        r.center(),
        Align2::CENTER_CENTER,
        text,
        FontId::new(10.5, theme::semibold()),
        theme::mix(color, theme::TEXT, 0.35),
    );
    r
}

/// A badge right-aligned so that it ends at `right`.
pub fn paint_badge_right(p: &Painter, right: Pos2, text: &str, color: Color32) -> Rect {
    let w = badge_width(p, text);
    paint_badge(p, pos2(right.x - w, right.y), text, color)
}

/// A row of legend entries (dot, label, count); it wraps when narrow.
pub fn state_legend(ui: &mut egui::Ui, items: &[(&str, Color32, usize)]) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 14.0;
        for (label, c, n) in items {
            let font = FontId::proportional(12.0);
            let mono = FontId::monospace(12.0);
            let lw = text_w(ui.painter(), label, &font);
            let cnt = n.to_string();
            let nw = text_w(ui.painter(), &cnt, &mono);
            let (r, resp) = ui.allocate_exact_size(vec2(14.0 + lw + 6.0 + nw, 20.0), Sense::hover());
            let p = ui.painter();
            p.circle_filled(pos2(r.left() + 4.5, r.center().y), 4.0, *c);
            p.text(pos2(r.left() + 14.0, r.center().y), Align2::LEFT_CENTER, *label, font, theme::TEXT_2);
            p.text(
                pos2(r.right(), r.center().y),
                Align2::RIGHT_CENTER,
                cnt,
                mono,
                if *n > 0 { theme::TEXT } else { theme::TEXT_3 },
            );
            resp.on_hover_text(format!("{label}: {n}"));
        }
    });
}

// ------------------------------------------------------------------- gauges
/// A ring gauge: a track and an arc filled to `frac` in the heat colour of
/// `frac`, with `value` (large) and `caption` (small) in the middle.
pub fn ring_gauge(p: &Painter, center: Pos2, radius: f32, frac: f32, value: &str, caption: &str) {
    let frac = frac.clamp(0.0, 1.0);
    let w = (radius * 0.2).clamp(3.0, 6.0);
    let start = std::f32::consts::PI * 0.75;
    let sweep = std::f32::consts::PI * 1.5;
    let arc = |from: f32, to: f32| -> Vec<Pos2> {
        let n = ((to - from).abs() / sweep * 48.0).ceil().max(2.0) as usize;
        (0..=n)
            .map(|i| {
                let a = from + (to - from) * i as f32 / n as f32;
                pos2(center.x + radius * a.cos(), center.y + radius * a.sin())
            })
            .collect()
    };
    p.add(Shape::line(arc(start, start + sweep), Stroke::new(w, theme::BG)));
    if frac > 0.002 {
        let c = heat(frac);
        p.add(Shape::line(arc(start, start + sweep * frac), Stroke::new(w, c)));
        let end = start + sweep * frac;
        p.circle_filled(pos2(center.x + radius * end.cos(), center.y + radius * end.sin()), w * 0.5, c);
    }
    let vs = (radius * 0.52).clamp(11.0, 22.0);
    p.text(
        center - vec2(0.0, if caption.is_empty() { 0.0 } else { vs * 0.24 }),
        Align2::CENTER_CENTER,
        value,
        FontId::new(vs, theme::semibold()),
        theme::TEXT,
    );
    if !caption.is_empty() {
        p.text(
            center + vec2(0.0, vs * 0.82),
            Align2::CENTER_CENTER,
            caption.to_uppercase(),
            FontId::new((vs * 0.48).max(8.5), theme::semibold()),
            theme::TEXT_3,
        );
    }
}

/// A thin horizontal gauge in the heat colour of `frac`.
pub fn bar_gauge(p: &Painter, r: Rect, frac: f32) {
    let frac = frac.clamp(0.0, 1.0);
    let cr = CornerRadius::same((r.height() / 2.0).min(4.0) as u8);
    p.rect_filled(r, cr, theme::BG);
    if frac > 0.0 {
        let f = Rect::from_min_size(r.min, vec2((r.width() * frac).max(r.height()), r.height()));
        p.rect_filled(f, cr, heat(frac));
    }
}

/// An occupancy sparkbar: caption, a track filled to `fill` (in [0, 1];
/// the caller may animate it towards `used / cap`), a marker for the
/// whole-run average when given, and `used/cap` on the right.
#[allow(clippy::too_many_arguments)]
pub fn sparkbar(
    p: &Painter,
    r: Rect,
    caption: &str,
    used: u32,
    cap: u32,
    fill: f32,
    color: Color32,
    avg: Option<f32>,
    label_w: f32,
) {
    let font = FontId::new(10.0, theme::semibold());
    p.text(pos2(r.left(), r.center().y), Align2::LEFT_CENTER, caption.to_uppercase(), font, theme::TEXT_3);
    let value = if cap > 0 { format!("{used}/{cap}") } else { used.to_string() };
    let vfont = FontId::monospace(10.5);
    let vw = text_w(p, &value, &vfont).max(text_w(p, "000/000", &vfont));
    p.text(pos2(r.right(), r.center().y), Align2::RIGHT_CENTER, value, vfont, theme::TEXT_2);
    let track = Rect::from_min_max(
        pos2(r.left() + label_w, r.center().y - 3.0),
        pos2((r.right() - vw - 8.0).max(r.left() + label_w + 8.0), r.center().y + 3.0),
    );
    p.rect_filled(track, CornerRadius::same(3), theme::BG);
    let frac = if cap > 0 { fill.clamp(0.0, 1.0) } else { 0.0 };
    if frac > 0.002 {
        let f = Rect::from_min_size(track.min, vec2((track.width() * frac).max(3.0), track.height()));
        p.rect_filled(f, CornerRadius::same(3), color);
    }
    if let Some(a) = avg {
        let x = track.left() + track.width() * a.clamp(0.0, 1.0);
        p.line_segment([pos2(x, track.top() - 3.0), pos2(x, track.bottom() + 3.0)], Stroke::new(1.5, theme::TEXT));
    }
}

// ------------------------------------------------------------------ PC lines
/// Draw a PC line: the address (dim), the mnemonic and its operands in
/// aligned monospace columns, cut to `width`. `addr_digits` fixes the
/// address column so that lines of a list align.
#[allow(clippy::too_many_arguments)]
pub fn paint_pc_line(
    p: &Painter,
    at: Pos2,
    width: f32,
    pc: u64,
    disasm: &str,
    size: f32,
    addr_digits: usize,
    bright: bool,
) {
    let font = FontId::monospace(size);
    let cw = text_w(p, "0", &font);
    let addr = format!("{pc:0addr_digits$x}");
    p.text(at, Align2::LEFT_CENTER, &addr, font.clone(), theme::TEXT_3);
    let x0 = at.x + cw * (addr_digits as f32 + 1.5);
    let (mn, ops) = disasm.split_once(' ').unwrap_or((disasm, ""));
    let mn_col = cw * 8.0;
    let room = at.x + width - x0;
    if room <= cw {
        return;
    }
    let mn_fit = fit_text(p, mn, &font, room);
    p.text(
        pos2(x0, at.y),
        Align2::LEFT_CENTER,
        &mn_fit,
        font.clone(),
        if bright { theme::TEXT } else { theme::TEXT_2 },
    );
    let ops_room = room - mn_col;
    if !ops.is_empty() && ops_room > cw * 2.0 && mn_fit == mn {
        let ops_fit = fit_text(p, ops.trim(), &font, ops_room);
        p.text(pos2(x0 + mn_col, at.y), Align2::LEFT_CENTER, ops_fit, font, theme::TEXT_2);
    }
}

/// Hex digits that show every address of a program (at least 5).
pub fn addr_digits(max_pc: u64) -> usize {
    (((64 - max_pc.max(1).leading_zeros()) as usize).div_ceil(4)).max(5)
}

// ------------------------------------------------------------------- charts
/// A small live chart: each series is a line (the first also filled
/// below), scaled to `max` (or the largest value), on faint grid lines.
pub fn mini_chart(p: &Painter, r: Rect, series: &[(&[f32], Color32)], max: Option<f32>) {
    p.rect_filled(r, CornerRadius::same(6), theme::BG);
    for k in 1..4 {
        let y = r.top() + r.height() * k as f32 / 4.0;
        p.line_segment(
            [pos2(r.left() + 4.0, y), pos2(r.right() - 4.0, y)],
            Stroke::new(1.0, theme::mix(theme::BG, theme::BORDER, 0.6)),
        );
    }
    let hi = max.unwrap_or_else(|| series.iter().flat_map(|s| s.0.iter().copied()).fold(0.0f32, f32::max)).max(1e-6);
    let inner = r.shrink2(vec2(4.0, 5.0));
    for (i, (vals, c)) in series.iter().enumerate() {
        if vals.len() < 2 {
            continue;
        }
        let n = vals.len();
        let pts: Vec<Pos2> = vals
            .iter()
            .enumerate()
            .map(|(k, &v)| {
                pos2(
                    inner.left() + inner.width() * k as f32 / (n - 1) as f32,
                    inner.bottom() - inner.height() * (v / hi).clamp(0.0, 1.0),
                )
            })
            .collect();
        if i == 0 {
            // A soft area under the first series, as vertical strips (convex pieces).
            let fill = theme::mix(theme::BG, *c, 0.16);
            for w in pts.windows(2) {
                let quad = vec![w[0], w[1], pos2(w[1].x, inner.bottom()), pos2(w[0].x, inner.bottom())];
                p.add(Shape::convex_polygon(quad, fill, Stroke::NONE));
            }
        }
        p.add(Shape::line(pts.clone(), Stroke::new(1.6, *c)));
        if let Some(last) = pts.last() {
            p.circle_filled(*last, 2.5, *c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn address_columns_fit_the_largest_pc() {
        assert_eq!(addr_digits(0x1_0000), 5);
        assert_eq!(addr_digits(0x40_1000), 6);
        assert_eq!(addr_digits(0x7fff_ffff_f000), 12);
        assert_eq!(addr_digits(0), 5);
    }

    #[test]
    fn every_state_has_a_distinct_colour() {
        use simpipe_core::cores::ThreadState as T;
        let all = [T::Running, T::Ready, T::Blocked, T::Sleeping, T::Exited, T::Idle];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(thread_state_style(*a).0, thread_state_style(*b).0, "{a:?} and {b:?}");
            }
        }
    }
}
