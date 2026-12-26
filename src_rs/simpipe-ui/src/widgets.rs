//! Reusable widgets: a painter-drawn icon set, styled buttons, segmented
//! controls, KPI tiles with sparklines, bar lists and stacked bars.

use eframe::egui::{
    self, pos2, vec2, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Response, Sense, Shape, Stroke, StrokeKind,
    Vec2,
};

use crate::theme;

// --------------------------------------------------------------------- icons
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Icon {
    Play,
    Pause,
    Step,
    Reset,
    Open,
    Save,
    Export,
    Search,
    Close,
    Plus,
    Check,
    Warn,
    Chevron,
    Copy,
    Cpu,
    Gpu,
    Sliders,
    Info,
    Dot,
    File,
    Upload,
    ArrowRight,
    ArrowLeft,
    Clock,
    Terminal,
    Code,
    Wave,
    Book,
    /// Settings: an outlined gear with eight teeth around a hole.
    Gear,
    /// Appearance: a circle, half filled.
    Contrast,
    Keyboard,
    /// Privacy: a shield.
    Shield,
}

/// Draw `icon` centred in `r` with colour `c`.
pub fn paint_icon(p: &egui::Painter, r: Rect, icon: Icon, c: Color32) {
    let (cx, cy) = (r.center().x, r.center().y);
    let s = r.width().min(r.height()) * 0.5;
    let st = Stroke::new(1.6, c);
    let pt = |x: f32, y: f32| pos2(cx + x * s, cy + y * s);
    match icon {
        Icon::Play => {
            p.add(Shape::convex_polygon(vec![pt(-0.5, -0.72), pt(0.72, 0.0), pt(-0.5, 0.72)], c, Stroke::NONE));
        }
        Icon::Pause => {
            for dx in [-0.36, 0.36] {
                p.rect_filled(Rect::from_center_size(pt(dx, 0.0), vec2(s * 0.34, s * 1.36)), 1.0, c);
            }
        }
        Icon::Step => {
            p.add(Shape::convex_polygon(vec![pt(-0.72, -0.66), pt(0.28, 0.0), pt(-0.72, 0.66)], c, Stroke::NONE));
            p.rect_filled(Rect::from_center_size(pt(0.56, 0.0), vec2(s * 0.28, s * 1.32)), 1.0, c);
        }
        Icon::Reset => {
            // A counter-clockwise circular arrow around a dot (back to the start).
            let st = Stroke::new(st.width.max(1.8), c);
            let (r0, a0, a1) = (0.66, -0.35f32, 4.45f32);
            let at = |a: f32| pt(r0 * a.cos(), r0 * a.sin());
            let pts: Vec<Pos2> = (0..=28).map(|k| at(a0 + k as f32 / 28.0 * (a1 - a0))).collect();
            p.add(Shape::line(pts, st));
            // Round cap at the tail.
            p.circle_filled(at(a1), st.width * 0.5, c);
            // Arrowhead at the head, aligned with the arc: it points against
            // the drawing direction (angles grow clockwise on screen).
            let e = at(a0);
            let dir = vec2(a0.sin(), -a0.cos());
            let nrm = vec2(a0.cos(), a0.sin());
            let h = s * 0.46;
            p.add(Shape::convex_polygon(
                vec![e + dir * h * 0.95, e - dir * h * 0.25 + nrm * h * 0.62, e - dir * h * 0.25 - nrm * h * 0.62],
                c,
                Stroke::NONE,
            ));
            p.circle_filled(pt(0.0, 0.0), s * 0.15, c);
        }
        Icon::Open => {
            let pts = vec![
                pt(-0.8, -0.55),
                pt(-0.25, -0.55),
                pt(-0.1, -0.35),
                pt(0.8, -0.35),
                pt(0.8, 0.6),
                pt(-0.8, 0.6),
                pt(-0.8, -0.55),
            ];
            p.add(Shape::line(pts, st));
        }
        Icon::Save => {
            let rr = Rect::from_center_size(pt(0.0, 0.0), vec2(s * 1.5, s * 1.5));
            p.rect_stroke(rr, 2.0, st, StrokeKind::Middle);
            p.rect_filled(Rect::from_min_max(pt(-0.42, -0.75), pt(0.42, -0.25)), 1.0, c);
            p.rect_stroke(Rect::from_min_max(pt(-0.45, 0.15), pt(0.45, 0.75)), 1.0, st, StrokeKind::Middle);
        }
        Icon::Export => {
            p.line_segment([pt(0.0, -0.8), pt(0.0, 0.25)], st);
            p.add(Shape::line(vec![pt(-0.38, -0.1), pt(0.0, 0.3), pt(0.38, -0.1)], st));
            p.add(Shape::line(vec![pt(-0.8, 0.25), pt(-0.8, 0.75), pt(0.8, 0.75), pt(0.8, 0.25)], st));
        }
        Icon::Search => {
            p.circle_stroke(pt(-0.15, -0.15), s * 0.52, st);
            p.line_segment([pt(0.24, 0.24), pt(0.75, 0.75)], Stroke::new(2.0, c));
        }
        Icon::Close => {
            let d = 0.55;
            p.line_segment([pt(-d, -d), pt(d, d)], st);
            p.line_segment([pt(-d, d), pt(d, -d)], st);
        }
        Icon::Plus => {
            p.line_segment([pt(-0.65, 0.0), pt(0.65, 0.0)], st);
            p.line_segment([pt(0.0, -0.65), pt(0.0, 0.65)], st);
        }
        Icon::Check => {
            p.add(Shape::line(vec![pt(-0.65, 0.05), pt(-0.18, 0.5), pt(0.7, -0.5)], Stroke::new(2.0, c)));
        }
        Icon::Warn => {
            p.add(Shape::closed_line(vec![pt(0.0, -0.8), pt(0.85, 0.7), pt(-0.85, 0.7)], st));
            p.line_segment([pt(0.0, -0.3), pt(0.0, 0.2)], Stroke::new(1.8, c));
            p.circle_filled(pt(0.0, 0.45), s * 0.1, c);
        }
        Icon::Info => {
            p.circle_stroke(pt(0.0, 0.0), s * 0.8, st);
            p.line_segment([pt(0.0, -0.1), pt(0.0, 0.45)], Stroke::new(1.8, c));
            p.circle_filled(pt(0.0, -0.38), s * 0.1, c);
        }
        Icon::Chevron => {
            p.add(Shape::line(vec![pt(-0.5, -0.22), pt(0.0, 0.3), pt(0.5, -0.22)], st));
        }
        Icon::Copy => {
            p.rect_stroke(Rect::from_min_max(pt(-0.35, -0.35), pt(0.75, 0.75)), 2.0, st, StrokeKind::Middle);
            p.add(Shape::line(vec![pt(-0.75, 0.35), pt(-0.75, -0.75), pt(0.35, -0.75)], st));
        }
        Icon::Cpu => {
            p.rect_stroke(Rect::from_center_size(pt(0.0, 0.0), vec2(s * 1.1, s * 1.1)), 2.0, st, StrokeKind::Middle);
            p.rect_filled(Rect::from_center_size(pt(0.0, 0.0), vec2(s * 0.45, s * 0.45)), 1.0, c);
            for k in [-0.3, 0.0, 0.3] {
                p.line_segment([pt(k, -0.55), pt(k, -0.85)], st);
                p.line_segment([pt(k, 0.55), pt(k, 0.85)], st);
                p.line_segment([pt(-0.55, k), pt(-0.85, k)], st);
                p.line_segment([pt(0.55, k), pt(0.85, k)], st);
            }
        }
        Icon::Gpu => {
            p.rect_stroke(Rect::from_min_max(pt(-0.85, -0.5), pt(0.85, 0.5)), 2.0, st, StrokeKind::Middle);
            for k in [-0.45, 0.0, 0.45] {
                p.rect_filled(Rect::from_center_size(pt(k, 0.0), vec2(s * 0.26, s * 0.5)), 1.0, c);
            }
        }
        Icon::Sliders => {
            for (y, x) in [(-0.5, -0.3), (0.0, 0.35), (0.5, -0.05)] {
                p.line_segment([pt(-0.8, y), pt(0.8, y)], st);
                p.circle_filled(pt(x, y), s * 0.18, c);
            }
        }
        Icon::Dot => {
            p.circle_filled(pt(0.0, 0.0), s * 0.42, c);
        }
        Icon::File => {
            p.add(Shape::line(
                vec![
                    pt(0.25, -0.85),
                    pt(-0.65, -0.85),
                    pt(-0.65, 0.85),
                    pt(0.65, 0.85),
                    pt(0.65, -0.45),
                    pt(0.25, -0.85),
                ],
                st,
            ));
            p.add(Shape::line(vec![pt(0.25, -0.85), pt(0.25, -0.45), pt(0.65, -0.45)], st));
        }
        Icon::Upload => {
            p.line_segment([pt(0.0, 0.35), pt(0.0, -0.75)], st);
            p.add(Shape::line(vec![pt(-0.42, -0.33), pt(0.0, -0.75), pt(0.42, -0.33)], st));
            p.add(Shape::line(vec![pt(-0.85, 0.2), pt(-0.85, 0.8), pt(0.85, 0.8), pt(0.85, 0.2)], st));
        }
        Icon::ArrowRight => {
            p.line_segment([pt(-0.7, 0.0), pt(0.65, 0.0)], st);
            p.add(Shape::line(vec![pt(0.2, -0.45), pt(0.7, 0.0), pt(0.2, 0.45)], st));
        }
        Icon::ArrowLeft => {
            p.line_segment([pt(0.7, 0.0), pt(-0.65, 0.0)], st);
            p.add(Shape::line(vec![pt(-0.2, -0.45), pt(-0.7, 0.0), pt(-0.2, 0.45)], st));
        }
        Icon::Clock => {
            p.circle_stroke(pt(0.0, 0.0), s * 0.82, st);
            p.add(Shape::line(vec![pt(0.0, -0.5), pt(0.0, 0.0), pt(0.38, 0.22)], st));
        }
        Icon::Terminal => {
            p.rect_stroke(Rect::from_min_max(pt(-0.85, -0.7), pt(0.85, 0.7)), 2.0, st, StrokeKind::Middle);
            p.add(Shape::line(vec![pt(-0.5, -0.25), pt(-0.18, 0.02), pt(-0.5, 0.29)], st));
            p.line_segment([pt(0.0, 0.32), pt(0.45, 0.32)], st);
        }
        Icon::Code => {
            p.add(Shape::line(vec![pt(-0.35, -0.55), pt(-0.85, 0.0), pt(-0.35, 0.55)], st));
            p.add(Shape::line(vec![pt(0.35, -0.55), pt(0.85, 0.0), pt(0.35, 0.55)], st));
            p.line_segment([pt(0.15, -0.75), pt(-0.15, 0.75)], st);
        }
        Icon::Wave => {
            // A signal trace: one and a half periods of a sine.
            let pts: Vec<Pos2> = (0..=36)
                .map(|k| {
                    let t = k as f32 / 36.0;
                    pt(-0.9 + 1.8 * t, -0.5 * (t * 3.0 * std::f32::consts::PI).sin())
                })
                .collect();
            p.add(Shape::line(pts, st));
        }
        Icon::Gear => paint_gear(p, r, c),
        Icon::Contrast => {
            p.circle_stroke(pt(0.0, 0.0), s * 0.78, st);
            let pts: Vec<Pos2> = (0..=16)
                .map(|k| {
                    let a = std::f32::consts::FRAC_PI_2 + k as f32 / 16.0 * std::f32::consts::PI;
                    pt(0.78 * a.cos(), 0.78 * a.sin())
                })
                .collect();
            p.add(Shape::convex_polygon(pts, c, Stroke::NONE));
        }
        Icon::Keyboard => {
            p.rect_stroke(Rect::from_min_max(pt(-0.9, -0.58), pt(0.9, 0.58)), 2.5, st, StrokeKind::Middle);
            for (y, xs) in [(-0.22, [-0.52, -0.17, 0.17, 0.52])] {
                for x in xs {
                    p.circle_filled(pt(x, y), s * 0.1, c);
                }
            }
            p.line_segment([pt(-0.42, 0.24), pt(0.42, 0.24)], st);
        }
        Icon::Shield => {
            let mut pts = vec![pt(0.0, -0.86), pt(0.74, -0.6), pt(0.74, -0.05)];
            // The lower sides curve in to the point.
            for k in 1..=8 {
                let t = k as f32 / 8.0;
                let x = 0.74 * (1.0 - t * t);
                let y = -0.05 + 0.93 * t;
                pts.push(pt(x, y));
            }
            let right: Vec<Pos2> = pts.clone();
            for q in right.iter().rev().skip(1).take(right.len() - 2) {
                pts.push(pos2(2.0 * cx - q.x, q.y));
            }
            p.add(Shape::closed_line(pts, st));
        }
        Icon::Book => {
            p.add(Shape::line(vec![pt(0.0, -0.6), pt(-0.85, -0.75), pt(-0.85, 0.7), pt(0.0, 0.85)], st));
            p.add(Shape::line(vec![pt(0.0, -0.6), pt(0.85, -0.75), pt(0.85, 0.7), pt(0.0, 0.85)], st));
            p.line_segment([pt(0.0, -0.6), pt(0.0, 0.85)], st);
        }
    }
}

/// The settings gear in `r`, outlined like the app's other icons: one
/// closed stroke around eight slim, tapered teeth with rounded tips and
/// open valleys, and a round centre hole. The centre sits on the pixel
/// grid and the stroke is a whole number of pixels wide, so the outline
/// stays crisp at small scales.
fn paint_gear(p: &egui::Painter, r: Rect, c: Color32) {
    use std::f32::consts::{FRAC_PI_2, TAU};
    let ppp = p.ctx().pixels_per_point();
    let snap = |v: f32| (v * ppp).round() / ppp;
    let ctr = pos2(snap(r.center().x), snap(r.center().y));
    let s = r.width().min(r.height()) * 0.5;
    // About 1.5 points, rounded to whole pixels (1.5 px at 1x is soft).
    let width = ((1.5 * ppp).round().max(1.0)) / ppp;
    let (r_tip, r_root, r_hole) = (s * 0.94, s * 0.68, s * 0.27);
    const TEETH: usize = 8;
    let step = TAU / TEETH as f32;
    // Half-angles of a tooth at its tip and at its root (it tapers).
    let (a_tip, a_root) = (step * 0.15, step * 0.26);
    let at = |rad: f32, a: f32| ctr + vec2(a.cos(), a.sin()) * rad;
    let mut pts: Vec<Pos2> = Vec::with_capacity(TEETH * 16);
    for k in 0..TEETH {
        let a = k as f32 * step - FRAC_PI_2;
        pts.push(at(r_root, a - a_root));
        for i in 0..=4 {
            pts.push(at(r_tip, a - a_tip + 2.0 * a_tip * i as f32 / 4.0));
        }
        pts.push(at(r_root, a + a_root));
        // The valley follows the root circle to the next tooth.
        let (v0, v1) = (a + a_root, a + step - a_root);
        for i in 1..4 {
            pts.push(at(r_root, v0 + (v1 - v0) * i as f32 / 4.0));
        }
    }
    // Round every corner (tips and valleys) with two passes of corner
    // cutting.
    for _ in 0..2 {
        let n = pts.len();
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let (a0, a1) = (pts[i], pts[(i + 1) % n]);
            out.push(a0 + (a1 - a0) * 0.25);
            out.push(a0 + (a1 - a0) * 0.75);
        }
        pts = out;
    }
    p.add(Shape::closed_line(pts, Stroke::new(width, c)));
    p.circle_stroke(ctr, r_hole, Stroke::new(width, c));
}

/// An icon-only widget of `size` points.
pub fn icon(ui: &mut egui::Ui, i: Icon, size: f32, c: Color32) -> Response {
    let (r, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    paint_icon(ui.painter(), r, i, c);
    resp
}

// ------------------------------------------------------------------- buttons
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Primary,
    Run,
    Secondary,
    Ghost,
    /// Orange: resets the simulation.
    Reset,
}

/// A styled button with an optional leading icon.
pub fn button(ui: &mut egui::Ui, icon: Option<Icon>, label: &str, kind: Kind) -> Response {
    button_sized(ui, icon, label, kind, 28.0)
}

pub fn button_sized(ui: &mut egui::Ui, icon: Option<Icon>, label: &str, kind: Kind, height: f32) -> Response {
    let font = FontId::new(13.5, theme::semibold());
    let galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), theme::TEXT);
    let isz = 13.0;
    let pad = 12.0;
    let gap = if icon.is_some() && !label.is_empty() { 7.0 } else { 0.0 };
    let w = pad * 2.0 + if icon.is_some() { isz } else { 0.0 } + gap + galley.size().x;
    let (rect, resp) = ui.allocate_exact_size(vec2(w.max(height), height), Sense::click());
    let enabled = ui.is_enabled();
    let hovered = resp.hovered() && enabled;
    let pressed = resp.is_pointer_button_down_on() && enabled;
    let (mut fill, mut fg, stroke) = match kind {
        Kind::Primary => (theme::ACCENT_FILL, theme::ON_FILL, Stroke::NONE),
        Kind::Run => (theme::SUCCESS_FILL, theme::ON_FILL, Stroke::NONE),
        Kind::Reset => (theme::RESET_FILL, theme::ON_LIGHT, Stroke::NONE),
        Kind::Secondary => (theme::RAISED, theme::TEXT, Stroke::new(1.0, theme::BORDER)),
        Kind::Ghost => (Color32::TRANSPARENT, theme::TEXT_2, Stroke::NONE),
    };
    if hovered {
        fill = match kind {
            Kind::Ghost => theme::HOVER,
            Kind::Secondary => theme::HOVER,
            _ => theme::mix(fill, Color32::WHITE, 0.12),
        };
        if kind == Kind::Ghost {
            fg = theme::TEXT;
        }
    }
    if pressed {
        fill = theme::mix(fill, Color32::BLACK, 0.15);
    }
    if !enabled {
        fill = if kind == Kind::Ghost { Color32::TRANSPARENT } else { theme::RAISED };
        fg = theme::TEXT_3;
    }
    let p = ui.painter();
    p.rect(rect, CornerRadius::same(6), fill, stroke, StrokeKind::Inside);
    let mut x = rect.left() + pad;
    if let Some(i) = icon {
        let ir = Rect::from_center_size(pos2(x + isz / 2.0, rect.center().y), Vec2::splat(isz));
        paint_icon(p, ir, i, fg);
        x += isz + gap;
    }
    if !label.is_empty() {
        p.text(pos2(x, rect.center().y), Align2::LEFT_CENTER, label, font, fg);
    }
    if resp.has_focus() {
        p.rect_stroke(rect.expand(2.0), CornerRadius::same(8), Stroke::new(2.0, theme::ACCENT), StrokeKind::Outside);
    }
    resp.on_hover_cursor(if enabled { egui::CursorIcon::PointingHand } else { egui::CursorIcon::Default })
}

/// A split button: the main action on the left and, sharing its rounded
/// shape behind a thin divider, a chevron segment that opens a menu.
/// `caption` (e.g. the current step size) is shown small in the chevron
/// segment. Returns (main, chevron) responses.
pub fn split_button(
    ui: &mut egui::Ui,
    icon: Option<Icon>,
    label: &str,
    kind: Kind,
    height: f32,
    caption: &str,
) -> (Response, Response) {
    let font = FontId::new(13.5, theme::semibold());
    let cfont = FontId::new(10.5, theme::semibold());
    let galley = ui.painter().layout_no_wrap(label.to_string(), font.clone(), theme::TEXT);
    let cgal = ui.painter().layout_no_wrap(caption.to_string(), cfont.clone(), theme::TEXT);
    let isz = 13.0;
    let pad = 12.0;
    let gap = if icon.is_some() && !label.is_empty() { 7.0 } else { 0.0 };
    let main_w = pad * 2.0 + if icon.is_some() { isz } else { 0.0 } + gap + galley.size().x;
    let chev_w = 26.0 + if caption.is_empty() { 0.0 } else { cgal.size().x + 6.0 };
    let (rect, _) = ui.allocate_exact_size(vec2(main_w + chev_w, height), Sense::hover());
    let main_r = Rect::from_min_size(rect.min, vec2(main_w, height));
    let chev_r = Rect::from_min_max(pos2(main_r.right(), rect.top()), rect.max);
    let main = ui.interact(main_r, ui.next_auto_id().with("split_main"), Sense::click());
    let chev = ui.interact(chev_r, ui.next_auto_id().with("split_chev"), Sense::click());
    ui.skip_ahead_auto_ids(2);
    let enabled = ui.is_enabled();
    let (base, mut fg, stroke) = match kind {
        Kind::Primary => (theme::ACCENT_FILL, theme::ON_FILL, Stroke::NONE),
        Kind::Run => (theme::SUCCESS_FILL, theme::ON_FILL, Stroke::NONE),
        Kind::Reset => (theme::RESET_FILL, theme::ON_LIGHT, Stroke::NONE),
        Kind::Secondary => (theme::RAISED, theme::TEXT, Stroke::new(1.0, theme::BORDER)),
        Kind::Ghost => (Color32::TRANSPARENT, theme::TEXT_2, Stroke::NONE),
    };
    let shade = |r: &Response| {
        let mut f = base;
        if r.hovered() && enabled {
            f = match kind {
                Kind::Ghost | Kind::Secondary => theme::HOVER,
                _ => theme::mix(f, Color32::WHITE, 0.12),
            };
        }
        if r.is_pointer_button_down_on() && enabled {
            f = theme::mix(f, Color32::BLACK, 0.15);
        }
        if !enabled {
            f = if kind == Kind::Ghost { Color32::TRANSPARENT } else { theme::RAISED };
        }
        f
    };
    if !enabled {
        fg = theme::TEXT_3;
    }
    let p = ui.painter();
    let cr = 6u8;
    p.rect_filled(main_r, CornerRadius { nw: cr, sw: cr, ne: 0, se: 0 }, shade(&main));
    p.rect_filled(chev_r, CornerRadius { nw: 0, sw: 0, ne: cr, se: cr }, shade(&chev));
    if stroke != Stroke::NONE {
        p.rect_stroke(rect, CornerRadius::same(cr), stroke, StrokeKind::Inside);
    }
    // Divider.
    let div = if matches!(kind, Kind::Run | Kind::Primary | Kind::Reset) {
        Color32::from_black_alpha(70)
    } else {
        theme::BORDER
    };
    p.line_segment(
        [pos2(main_r.right(), rect.top() + 6.0), pos2(main_r.right(), rect.bottom() - 6.0)],
        Stroke::new(1.0, div),
    );
    let mut x = main_r.left() + pad;
    if let Some(i) = icon {
        let ir = Rect::from_center_size(pos2(x + isz / 2.0, rect.center().y), Vec2::splat(isz));
        paint_icon(p, ir, i, fg);
        x += isz + gap;
    }
    if !label.is_empty() {
        p.text(pos2(x, rect.center().y), Align2::LEFT_CENTER, label, font, fg);
    }
    let mut cx = chev_r.left() + 8.0;
    if !caption.is_empty() {
        let cc = if matches!(kind, Kind::Run | Kind::Primary | Kind::Reset) && enabled {
            theme::mix(fg, base, 0.18)
        } else {
            theme::TEXT_2
        };
        p.text(pos2(cx, rect.center().y), Align2::LEFT_CENTER, caption, cfont, cc);
        cx += cgal.size().x + 5.0;
    }
    let ir = Rect::from_center_size(pos2(cx + 5.0, rect.center().y), Vec2::splat(10.0));
    paint_icon(p, ir, Icon::Chevron, fg);
    for r in [&main, &chev] {
        if r.has_focus() {
            p.rect_stroke(
                r.rect.expand(2.0),
                CornerRadius::same(8),
                Stroke::new(2.0, theme::ACCENT),
                StrokeKind::Outside,
            );
        }
    }
    let cursor = if enabled { egui::CursorIcon::PointingHand } else { egui::CursorIcon::Default };
    (main.on_hover_cursor(cursor), chev.on_hover_cursor(cursor))
}

/// Menu row with a painter-drawn check mark for the selected option.
pub fn check_row(ui: &mut egui::Ui, label: &str, checked: bool, shortcut: &str) -> Response {
    let font = FontId::proportional(13.0);
    let w = ui.available_width().max(180.0);
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 24.0), Sense::click());
    let p = ui.painter();
    if resp.hovered() || resp.has_focus() {
        p.rect_filled(rect, CornerRadius::same(5), theme::HOVER);
    }
    if checked {
        let ir = Rect::from_center_size(pos2(rect.left() + 12.0, rect.center().y), Vec2::splat(11.0));
        paint_icon(p, ir, Icon::Check, theme::ACCENT);
    }
    p.text(
        pos2(rect.left() + 26.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        font,
        if checked { theme::TEXT } else { theme::TEXT_2 },
    );
    if !shortcut.is_empty() {
        p.text(
            pos2(rect.right() - 8.0, rect.center().y),
            Align2::RIGHT_CENTER,
            shortcut,
            FontId::monospace(11.0),
            theme::TEXT_3,
        );
    }
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// An on/off switch: a track with a sliding knob. Click it, or focus it
/// and press Space or Enter, to toggle `on`; the response reports the change.
pub fn switch(ui: &mut egui::Ui, on: &mut bool) -> Response {
    let (rect, mut resp) = ui.allocate_exact_size(vec2(30.0, 17.0), Sense::click());
    let enabled = ui.is_enabled();
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    let state = *on;
    resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, enabled, state, ""));
    let t = ui.ctx().animate_bool_responsive(resp.id, state);
    let hovered = resp.hovered() && enabled;
    let off = if hovered { theme::HOVER } else { theme::RAISED };
    let fill = if enabled { theme::mix(off, theme::ACCENT_FILL, t) } else { theme::CARD };
    let edge = theme::mix(if hovered { theme::BORDER_STRONG } else { theme::BORDER }, theme::ACCENT_FILL, t);
    let p = ui.painter();
    p.rect(rect, CornerRadius::same(9), fill, Stroke::new(1.0, edge), StrokeKind::Inside);
    let k = rect.height() / 2.0 - 3.0;
    let x = egui::lerp((rect.left() + 3.0 + k)..=(rect.right() - 3.0 - k), t);
    let knob = if !enabled {
        theme::TEXT_3
    } else if state {
        theme::ON_FILL
    } else {
        theme::TEXT_2
    };
    p.circle_filled(pos2(x, rect.center().y), k, knob);
    if resp.has_focus() {
        p.rect_stroke(rect.expand(2.0), CornerRadius::same(11), Stroke::new(2.0, theme::ACCENT), StrokeKind::Outside);
    }
    resp.on_hover_cursor(if enabled { egui::CursorIcon::PointingHand } else { egui::CursorIcon::Default })
}

/// A large on/off switch (Settings' main toggles): an animated knob with a
/// soft shadow, clear on and off fills, the focus ring, and while `busy` a
/// spinning arc in the knob with clicks ignored.
pub fn switch_large(ui: &mut egui::Ui, on: &mut bool, busy: bool) -> Response {
    let (rect, mut resp) = ui.allocate_exact_size(vec2(46.0, 26.0), Sense::click());
    let enabled = ui.is_enabled() && !busy;
    if resp.clicked() && enabled {
        *on = !*on;
        resp.mark_changed();
    }
    let state = *on;
    resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, enabled, state, ""));
    let t = ui.ctx().animate_bool_responsive(resp.id, state);
    let hovered = resp.hovered() && enabled;
    let off = if hovered { theme::HOVER } else { theme::RAISED };
    let on_fill = if hovered { theme::mix(theme::ACCENT_FILL, Color32::WHITE, 0.1) } else { theme::ACCENT_FILL };
    let fill = if busy { theme::mix(theme::RAISED, theme::ACCENT_FILL, 0.55) } else { theme::mix(off, on_fill, t) };
    let edge = theme::mix(if hovered { theme::BORDER_STRONG } else { theme::BORDER }, theme::ACCENT_FILL, t);
    let p = ui.painter();
    p.rect(rect, CornerRadius::same(13), fill, Stroke::new(1.0, edge), StrokeKind::Inside);
    let k = rect.height() / 2.0 - 3.0;
    let x = egui::lerp((rect.left() + 3.0 + k)..=(rect.right() - 3.0 - k), t);
    let c = pos2(x, rect.center().y);
    p.circle_filled(c + vec2(0.0, 1.0), k + 0.5, Color32::from_black_alpha(70));
    let knob = if state || busy { theme::ON_FILL } else { theme::TEXT_2 };
    p.circle_filled(c, k, knob);
    if busy {
        // A short arc turning inside the knob.
        let a0 = ui.input(|i| i.time) as f32 * 5.0;
        let pts: Vec<Pos2> = (0..=12)
            .map(|i| {
                let a = a0 + i as f32 / 12.0 * 4.2;
                c + vec2(a.cos(), a.sin()) * (k - 3.5)
            })
            .collect();
        p.add(Shape::line(pts, Stroke::new(1.8, theme::ACCENT_FILL)));
        ui.ctx().request_repaint();
    }
    if resp.has_focus() {
        p.rect_stroke(rect.expand(2.0), CornerRadius::same(15), Stroke::new(2.0, theme::ACCENT), StrokeKind::Outside);
    }
    resp.on_hover_cursor(if enabled { egui::CursorIcon::PointingHand } else { egui::CursorIcon::Default })
}

/// A square icon-only button of the top bar, `height` points, styled like
/// its ghost buttons: hover and pressed fills, the focus ring, and while
/// `active` (what it opens is open) a raised fill with the icon in the
/// accent colour. `label` names it for screen readers.
pub fn toolbar_icon(ui: &mut egui::Ui, i: Icon, label: &str, height: f32, icon_size: f32, active: bool) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(height), Sense::click());
    let enabled = ui.is_enabled();
    let hovered = resp.hovered() && enabled;
    let pressed = resp.is_pointer_button_down_on() && enabled;
    let (mut fill, mut fg, mut stroke) = (Color32::TRANSPARENT, theme::TEXT_2, Stroke::NONE);
    if active {
        fill = theme::RAISED;
        fg = theme::ACCENT;
        stroke = Stroke::new(1.0, theme::BORDER_STRONG);
    }
    if hovered {
        fill = theme::HOVER;
        if !active {
            fg = theme::TEXT;
        }
    }
    if pressed {
        fill = theme::mix(theme::HOVER, Color32::BLACK, 0.18);
    }
    if !enabled {
        fg = theme::TEXT_3;
    }
    let p = ui.painter();
    p.rect(rect, CornerRadius::same(6), fill, stroke, StrokeKind::Inside);
    // Pressed: the glyph settles half a point, as a physical key would.
    let off = if pressed { vec2(0.0, 0.5) } else { Vec2::ZERO };
    paint_icon(p, Rect::from_center_size(rect.center() + off, Vec2::splat(icon_size)), i, fg);
    if resp.has_focus() {
        p.rect_stroke(rect.expand(2.0), CornerRadius::same(8), Stroke::new(2.0, theme::ACCENT), StrokeKind::Outside);
    }
    resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, enabled, active, label));
    resp.on_hover_cursor(if enabled { egui::CursorIcon::PointingHand } else { egui::CursorIcon::Default })
}

/// Square icon-only ghost button.
pub fn icon_button(ui: &mut egui::Ui, i: Icon, tooltip: &str) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(26.0), Sense::click());
    let hovered = resp.hovered();
    let p = ui.painter();
    if hovered {
        p.rect_filled(rect, CornerRadius::same(6), theme::HOVER);
    }
    let c = if hovered { theme::TEXT } else { theme::TEXT_2 };
    paint_icon(p, rect.shrink(6.5), i, c);
    if resp.has_focus() {
        p.rect_stroke(rect, CornerRadius::same(6), Stroke::new(2.0, theme::ACCENT), StrokeKind::Inside);
    }
    resp.on_hover_text(tooltip)
}

/// Segmented control. Returns the newly selected index if it changed.
pub fn segmented(ui: &mut egui::Ui, id: &str, items: &[&str], selected: usize, height: f32) -> Option<usize> {
    segmented_ex(ui, id, items, selected, height).0
}

/// Segmented control that also returns each segment's rectangle.
pub fn segmented_ex(
    ui: &mut egui::Ui,
    id: &str,
    items: &[&str],
    selected: usize,
    height: f32,
) -> (Option<usize>, Vec<Rect>) {
    let font = FontId::new(12.5, theme::semibold());
    let widths: Vec<f32> = items
        .iter()
        .map(|t| ui.painter().layout_no_wrap(t.to_string(), font.clone(), theme::TEXT).size().x + 22.0)
        .collect();
    let total: f32 = widths.iter().sum::<f32>() + 4.0;
    let (rect, _) = ui.allocate_exact_size(vec2(total, height), Sense::hover());
    let p = ui.painter().clone();
    p.rect(rect, CornerRadius::same(7), theme::BG, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
    let mut x = rect.left() + 2.0;
    let mut out = None;
    let mut rects = Vec::with_capacity(items.len());
    for (i, (t, w)) in items.iter().zip(widths.iter()).enumerate() {
        let r = Rect::from_min_size(pos2(x, rect.top() + 2.0), vec2(*w, height - 4.0));
        rects.push(r);
        let resp = ui.interact(r, ui.scope_id().with((id, i)), Sense::click());
        let sel = i == selected;
        if sel {
            p.rect_filled(r, CornerRadius::same(5), theme::ACCENT_FILL);
        } else if resp.hovered() {
            p.rect_filled(r, CornerRadius::same(5), theme::HOVER);
        }
        p.text(r.center(), Align2::CENTER_CENTER, *t, font.clone(), if sel { theme::ON_FILL } else { theme::TEXT_2 });
        if resp.has_focus() {
            p.rect_stroke(r, CornerRadius::same(5), Stroke::new(2.0, theme::ACCENT), StrokeKind::Inside);
        }
        if resp.clicked() && !sel {
            out = Some(i);
        }
        x += w;
    }
    (out, rects)
}

/// A small rounded pill with a caption and a monospace value.
pub fn stat_pill(ui: &mut egui::Ui, caption: &str, value: &str, value_color: Color32) -> Response {
    stat_pill_slot(ui, caption, value, 0.0, value_color)
}

/// Font of a stat pill's value.
pub const PILL_VALUE_FONT: f32 = 12.5;

/// A stat pill whose value sits right-aligned in a slot at least
/// `value_w` wide, so the pill keeps its width while a live value changes.
pub fn stat_pill_slot(ui: &mut egui::Ui, caption: &str, value: &str, value_w: f32, value_color: Color32) -> Response {
    let fc = FontId::new(10.0, theme::semibold());
    let fv = FontId::monospace(PILL_VALUE_FONT);
    let gc = ui.painter().layout_no_wrap(caption.to_uppercase(), fc.clone(), theme::TEXT_3);
    let gv = ui.painter().layout_no_wrap(value.to_string(), fv.clone(), value_color);
    let w = gc.size().x + gv.size().x.max(value_w) + 26.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 28.0), Sense::hover());
    let p = ui.painter();
    p.rect(rect, CornerRadius::same(14), theme::BG, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
    p.galley(pos2(rect.left() + 10.0, rect.center().y - gc.size().y / 2.0), gc, theme::TEXT_3);
    p.galley(pos2(rect.right() - 10.0 - gv.size().x, rect.center().y - gv.size().y / 2.0), gv, value_color);
    resp
}

/// Card title (semibold) with an optional info tooltip.
pub fn section(ui: &mut egui::Ui, title: &str) {
    ui.label(theme::h(title));
    ui.add_space(6.0);
}

pub fn section_help(ui: &mut egui::Ui, title: &str, help: &str) {
    ui.horizontal(|ui| {
        ui.label(theme::h(title));
        let r = icon(ui, Icon::Info, 14.0, theme::TEXT_3);
        r.on_hover_text(help);
    });
    ui.add_space(6.0);
}

// ----------------------------------------------------------------------- KPI
pub struct Kpi<'a> {
    pub caption: &'a str,
    pub value: String,
    pub color: Color32,
    pub hint: String,
    pub spark: Vec<f64>,
}

impl<'a> Kpi<'a> {
    pub fn new(caption: &'a str, value: impl Into<String>) -> Self {
        Kpi { caption, value: value.into(), color: theme::TEXT, hint: String::new(), spark: vec![] }
    }
    pub fn color(mut self, c: Color32) -> Self {
        self.color = c;
        self
    }
    pub fn hint(mut self, h: impl Into<String>) -> Self {
        self.hint = h.into();
        self
    }
    pub fn spark(mut self, s: Vec<f64>) -> Self {
        self.spark = s;
        self
    }
}

/// Responsive grid of KPI tiles (equal widths, no orphans).
pub fn kpi_grid(ui: &mut egui::Ui, tiles: Vec<Kpi>) {
    let gap = 10.0;
    let w = ui.available_width();
    let min_w = 168.0;
    let fit = (((w + gap) / (min_w + gap)).floor() as usize).clamp(1, tiles.len().max(1));
    // As few rows as fit, balanced: nine tiles in rows of four would leave
    // one alone, so they go in rows of three.
    let cols = tiles.len().max(1).div_ceil(tiles.len().max(1).div_ceil(fit));
    let tile_w = (w - gap * (cols as f32 - 1.0)) / cols as f32;
    for row in tiles.chunks(cols) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for t in row {
                kpi_tile(ui, t, tile_w);
            }
        });
        ui.add_space(gap - 6.0);
    }
}

fn kpi_tile(ui: &mut egui::Ui, t: &Kpi, w: f32) {
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 78.0), Sense::hover());
    let p = ui.painter();
    p.rect(rect, CornerRadius::same(10), theme::CARD, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
    p.text(
        rect.min + vec2(14.0, 12.0),
        Align2::LEFT_TOP,
        t.caption.to_uppercase(),
        FontId::new(10.5, theme::semibold()),
        theme::TEXT_3,
    );
    p.text(rect.min + vec2(14.0, 32.0), Align2::LEFT_TOP, &t.value, FontId::new(24.0, theme::semibold()), t.color);
    if t.spark.len() >= 2 {
        let sr = Rect::from_min_size(pos2(rect.right() - 82.0, rect.bottom() - 30.0), vec2(68.0, 18.0));
        sparkline(p, sr, &t.spark, theme::ACCENT);
    }
    if !t.hint.is_empty() {
        resp.on_hover_text(&t.hint);
    }
}

/// Tiny line chart in `r`.
pub fn sparkline(p: &egui::Painter, r: Rect, vals: &[f64], c: Color32) {
    let n = vals.len().min(64);
    let vals = &vals[vals.len() - n..];
    let (lo, hi) = vals.iter().fold((f64::MAX, f64::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
    let span = (hi - lo).max(1e-9);
    let pts: Vec<Pos2> = vals
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            pos2(
                r.left() + r.width() * i as f32 / (n - 1).max(1) as f32,
                r.bottom() - r.height() * ((v - lo) / span) as f32,
            )
        })
        .collect();
    let mut fillp = pts.clone();
    fillp.push(r.right_bottom());
    fillp.push(r.left_bottom());
    p.add(Shape::line(pts, Stroke::new(1.5, c)));
}

// ------------------------------------------------------------------- charts
/// Horizontal labelled bars normalised to the largest value (or `max`).
pub fn bar_list(ui: &mut egui::Ui, items: &[(String, f64, Color32)], max: Option<f64>, fmt: &dyn Fn(f64) -> String) {
    let maxv = max.unwrap_or_else(|| items.iter().map(|i| i.1).fold(0.0, f64::max)).max(1e-12);
    let label_w = 140.0;
    let value_w = 76.0;
    for (name, v, c) in items {
        let w = ui.available_width().max(label_w + value_w + 40.0);
        let (rect, resp) = ui.allocate_exact_size(vec2(w, 20.0), Sense::hover());
        let p = ui.painter();
        if resp.hovered() {
            p.rect_filled(rect.expand2(vec2(4.0, 0.0)), CornerRadius::same(4), theme::RAISED);
        }
        p.text(rect.left_center(), Align2::LEFT_CENTER, name, FontId::proportional(12.5), theme::TEXT_2);
        let track = Rect::from_min_max(
            pos2(rect.left() + label_w, rect.top() + 6.0),
            pos2(rect.right() - value_w, rect.bottom() - 6.0),
        );
        p.rect_filled(track, CornerRadius::same(4), theme::BG);
        let frac = (v / maxv).clamp(0.0, 1.0) as f32;
        if frac > 0.0 {
            let fill = Rect::from_min_size(track.min, vec2((track.width() * frac).max(3.0), track.height()));
            p.rect_filled(fill, CornerRadius::same(4), *c);
        }
        p.text(rect.right_center(), Align2::RIGHT_CENTER, fmt(*v), FontId::monospace(12.0), theme::TEXT);
        resp.on_hover_text(format!("{name}: {}", fmt(*v)));
    }
}

/// A stacked horizontal bar with labels inside wide segments and a legend grid.
pub fn stacked_bar(ui: &mut egui::Ui, parts: &[(&str, f64, Color32)], help: Option<&[&str]>) {
    let total: f64 = parts.iter().map(|p| p.1).sum::<f64>().max(1e-12);
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 30.0), Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(6), theme::BG);
    let mut x = rect.left();
    let mut hover = String::new();
    let n = parts.len();
    for (i, (name, v, c)) in parts.iter().enumerate() {
        let fw = (v / total) as f32 * rect.width();
        if fw <= 0.0 {
            continue;
        }
        let seg = Rect::from_min_max(pos2(x, rect.top()), pos2(x + fw, rect.bottom()));
        let cr = CornerRadius {
            nw: if i == 0 { 6 } else { 0 },
            sw: if i == 0 { 6 } else { 0 },
            ne: if i == n - 1 { 6 } else { 0 },
            se: if i == n - 1 { 6 } else { 0 },
        };
        p.rect_filled(seg, cr, *c);
        let pct = v / total * 100.0;
        let font = FontId::new(11.5, theme::semibold());
        if fw > 120.0 {
            p.text(seg.center(), Align2::CENTER_CENTER, format!("{name}  {pct:.0}%"), font, theme::ON_LIGHT);
        } else if fw > 36.0 {
            p.text(seg.center(), Align2::CENTER_CENTER, format!("{pct:.0}%"), font, theme::ON_LIGHT);
        }
        hover.push_str(&format!("{name}: {pct:.1}%\n"));
        x += fw;
        if i + 1 < n {
            p.line_segment([pos2(x, rect.top()), pos2(x, rect.bottom())], Stroke::new(1.0, theme::BG));
        }
    }
    resp.on_hover_text(hover.trim_end().to_string());
    ui.add_space(6.0);
    let avail = ui.available_width();
    let cols = if avail > 640.0 { 3 } else { 2 };
    let item_w = (avail / cols as f32).floor();
    for row in parts.chunks(cols).enumerate() {
        let (ri, items) = row;
        let (rr, _) = ui.allocate_exact_size(vec2(avail, 20.0), Sense::hover());
        for (ci, (name, v, c)) in items.iter().enumerate() {
            let i = ri * cols + ci;
            let cell = Rect::from_min_size(pos2(rr.left() + ci as f32 * item_w, rr.top()), vec2(item_w - 12.0, 20.0));
            let resp = ui.interact(cell, ui.scope_id().with(("legend", i)), Sense::hover());
            let p = ui.painter();
            p.rect_filled(
                Rect::from_center_size(pos2(cell.left() + 5.0, cell.center().y), Vec2::splat(10.0)),
                CornerRadius::same(3),
                *c,
            );
            p.text(
                pos2(cell.left() + 18.0, cell.center().y),
                Align2::LEFT_CENTER,
                *name,
                FontId::proportional(12.5),
                theme::TEXT_2,
            );
            p.text(
                cell.right_center(),
                Align2::RIGHT_CENTER,
                format!("{:.1}%", v / total * 100.0),
                FontId::monospace(12.0),
                theme::TEXT,
            );
            if let Some(h) = help.and_then(|h| h.get(i)) {
                resp.on_hover_text(*h);
            }
        }
    }
}

/// A thin gauge 0..1 with caption.
pub fn gauge(ui: &mut egui::Ui, caption: &str, frac: f64, color: Color32) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(vec2(w, 22.0), Sense::hover());
    let p = ui.painter();
    let label_w = 170.0;
    p.text(rect.left_center(), Align2::LEFT_CENTER, caption, FontId::proportional(12.5), theme::TEXT_2);
    let track = Rect::from_min_max(
        pos2(rect.left() + label_w, rect.top() + 7.0),
        pos2(rect.right() - 60.0, rect.bottom() - 7.0),
    );
    p.rect_filled(track, CornerRadius::same(4), theme::BG);
    let f = Rect::from_min_size(track.min, vec2(track.width() * frac.clamp(0.0, 1.0) as f32, track.height()));
    p.rect_filled(f, CornerRadius::same(4), color);
    p.text(
        rect.right_center(),
        Align2::RIGHT_CENTER,
        format!("{:.1}%", frac * 100.0),
        FontId::monospace(12.0),
        theme::TEXT,
    );
}

// ------------------------------------------------------------- live values
/// Width of `text` in `font`, laid out on one line.
pub fn text_width(ui: &egui::Ui, text: &str, font: FontId) -> f32 {
    ui.painter().layout_no_wrap(text.to_string(), font, theme::TEXT).size().x
}

/// The rows of a long table, laid out only where they can be seen: the
/// table takes the height of all `n` rows (so a surrounding scroll area
/// sizes and scrolls it), and `row` fills those that meet the clip
/// rectangle, each in a left-to-right child of its own. With `striped`,
/// odd rows get the stripe of egui's striped grids.
pub fn visible_rows(
    ui: &mut egui::Ui,
    width: f32,
    n: usize,
    row_h: f32,
    striped: bool,
    mut row: impl FnMut(&mut egui::Ui, usize),
) {
    let (rect, _) = ui.allocate_exact_size(vec2(width, n as f32 * row_h), Sense::hover());
    let clip = ui.clip_rect();
    if n == 0 || !clip.intersects(rect) {
        return;
    }
    let first = (((clip.top() - rect.top()) / row_h).floor().max(0.0) as usize).min(n);
    let last = (((clip.bottom() - rect.top()) / row_h).ceil().max(0.0) as usize).min(n);
    let stripe = ui.visuals().grid_stripe_fill();
    for i in first..last {
        let r = Rect::from_min_size(pos2(rect.left(), rect.top() + i as f32 * row_h), vec2(width, row_h));
        if striped && i % 2 == 1 {
            ui.painter().rect_filled(r.expand2(vec2(2.0, 0.0)), 2.0, stripe);
        }
        let mut child = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(r)
                .id_salt(("visible_row", i))
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        child.spacing_mut().item_spacing.x = 0.0;
        row(&mut child, i);
    }
}

/// One cell of a [`visible_rows`] row: what `add` lays out, left-aligned,
/// then space up to `w` and `gap` past the cell's start. No child `Ui` per
/// cell: a long table's visible rows hold hundreds of cells.
pub fn cell<R>(ui: &mut egui::Ui, w: f32, gap: f32, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let start = ui.cursor().min.x;
    let r = add(ui);
    let used = ui.cursor().min.x - start;
    ui.add_space((w + gap - used).max(0.0));
    r
}

/// Lays `add` out right-aligned in a slot exactly `w` wide (a live value
/// that must not move what follows it).
pub fn fixed_slot(ui: &mut egui::Ui, w: f32, add: impl FnOnce(&mut egui::Ui)) {
    let h = ui.spacing().interact_size.y;
    ui.allocate_ui_with_layout(vec2(w, h), egui::Layout::right_to_left(egui::Align::Center), |ui| {
        ui.set_min_size(vec2(w, h));
        add(ui);
    });
}

/// Fixed-width slots for live numbers, kept between frames. Each slot is at
/// least as wide as a template of its widest realistic value and only grows
/// (a high-water mark), so the items after it keep their place while the
/// numbers change: an unusually long value widens its slot once, not every
/// frame. The slots start over when the run's progress goes backwards (a
/// reset or a new run).
#[derive(Clone, Default)]
pub struct Slots {
    progress: u64,
    widths: Vec<f32>,
}

impl Slots {
    /// The slots stored under `id`, started over if `progress` (a cycle
    /// count) went backwards.
    pub fn load(ui: &egui::Ui, id: egui::Id, progress: u64) -> Slots {
        let mut s: Slots = ui.data(|d| d.get_temp(id)).unwrap_or_default();
        if progress < s.progress {
            s.widths.clear();
        }
        s.progress = progress;
        s
    }

    pub fn store(self, ui: &egui::Ui, id: egui::Id) {
        ui.data_mut(|d| d.insert_temp(id, self));
    }

    /// The width slot `i` needs for a value `value` wide, without growing it.
    pub fn need(&self, i: usize, template: f32, value: f32) -> f32 {
        self.widths.get(i).copied().unwrap_or(0.0).max(template).max(value)
    }

    /// The width of slot `i` showing a value `value` wide (it grows to fit).
    pub fn fit(&mut self, i: usize, template: f32, value: f32) -> f32 {
        let w = self.need(i, template, value);
        if self.widths.len() <= i {
            self.widths.resize(i + 1, 0.0);
        }
        self.widths[i] = w;
        w
    }
}

// ---------------------------------------------------------- metric lists
/// Gap between the columns of [`metric_pairs`].
pub const METRIC_COL_GAP: f32 = 24.0;
/// Row height of [`metric_pairs`] and [`stat_table`].
pub const METRIC_ROW_H: f32 = 26.0;
/// Gap between a label and its value.
const METRIC_LABEL_GAP: f32 = 12.0;
/// Narrowest and widest gap between the columns of [`stat_table`].
pub const STAT_MIN_GAP: f32 = 14.0;
pub const STAT_MAX_GAP: f32 = 32.0;

/// Columns of label/value pairs that fit `w` points (1 to `max_cols`):
/// every column holds the widest label, a gap and the value slot.
pub fn pairs_cols(w: f32, label_w: f32, value_w: f32, max_cols: usize) -> usize {
    (1..=max_cols.max(1))
        .rev()
        .find(|&c| (w - METRIC_COL_GAP * (c as f32 - 1.0)) / c as f32 >= label_w + METRIC_LABEL_GAP + value_w)
        .unwrap_or(1)
}

/// Label/value pairs in as many columns as fit, row by row (pairs listed
/// side by side stay on one row while two columns fit). Every value sits
/// right-aligned in a slot at least as wide as `template`, so live values
/// do not move; in a single column too narrow for a label, the label is
/// shortened with an ellipsis and shown whole on hover.
pub fn metric_pairs(ui: &mut egui::Ui, items: &[(&str, String)], template: &str, max_cols: usize) -> Response {
    let lf = egui::TextStyle::Body.resolve(ui.style());
    let vf = egui::TextStyle::Monospace.resolve(ui.style());
    let w = ui.available_width();
    let label_w = items.iter().map(|i| text_width(ui, i.0, lf.clone())).fold(0.0, f32::max);
    let value_w =
        items.iter().map(|i| text_width(ui, &i.1, vf.clone())).fold(text_width(ui, template, vf.clone()), f32::max);
    let cols = pairs_cols(w, label_w, value_w, max_cols);
    let col_w = (w - METRIC_COL_GAP * (cols as f32 - 1.0)) / cols as f32;
    let rows = items.len().div_ceil(cols);
    let (rect, resp) = ui.allocate_exact_size(vec2(w, rows as f32 * METRIC_ROW_H), Sense::hover());
    let p = ui.painter();
    let mut tip = None;
    for (k, (label, value)) in items.iter().enumerate() {
        let (r, c) = (k / cols, k % cols);
        let cell = Rect::from_min_size(
            pos2(rect.left() + c as f32 * (col_w + METRIC_COL_GAP), rect.top() + r as f32 * METRIC_ROW_H),
            vec2(col_w, METRIC_ROW_H),
        );
        let vw = text_width(ui, value, vf.clone());
        let room = col_w - vw.max(value_w) - METRIC_LABEL_GAP;
        let shown = crate::cores_widgets::fit_text(p, label, &lf, room);
        p.text(cell.left_center(), Align2::LEFT_CENTER, &shown, lf.clone(), theme::TEXT_2);
        p.text(cell.right_center(), Align2::RIGHT_CENTER, value, vf.clone(), theme::TEXT);
        if shown != *label && resp.hover_pos().is_some_and(|q| cell.contains(q)) {
            tip = Some(format!("{label}: {value}"));
        }
    }
    match tip {
        Some(t) => resp.on_hover_text(t),
        None => resp,
    }
}

/// A column of [`stat_table`]: its title, and a shorter one for narrow
/// cards.
pub struct StatCol<'a> {
    pub title: &'a str,
    pub short: &'a str,
}

/// A row of [`stat_table`]: its name (and a shorter one) and one value per
/// column.
pub struct StatRow<'a> {
    pub name: &'a str,
    pub short: &'a str,
    pub values: Vec<String>,
}

/// The widths [`stat_table`] lays out: the name column, every value column
/// and the gap between columns. `None` when even the short titles and names
/// do not fit `w` (the table then stacks every row as label/value pairs).
#[derive(Clone, Debug, PartialEq)]
pub struct StatLayout {
    pub short: bool,
    pub name_w: f32,
    pub col_w: Vec<f32>,
    pub gap: f32,
}

/// Picks the full or the short titles for a table `w` points wide, given
/// the measured widths of the names and of every column (title and values)
/// in both variants: `[full, short]`.
pub fn stat_layout(w: f32, name_w: [f32; 2], col_w: &[[f32; 2]]) -> Option<StatLayout> {
    for (v, short) in [(0, false), (1, true)] {
        let cols: Vec<f32> = col_w.iter().map(|c| c[v]).collect();
        let used = name_w[v] + cols.iter().sum::<f32>();
        let n = cols.len() as f32;
        if used + STAT_MIN_GAP * n <= w {
            // The spare width widens the gaps, up to STAT_MAX_GAP.
            let gap = (STAT_MIN_GAP + (w - used - STAT_MIN_GAP * n) / n.max(1.0)).min(STAT_MAX_GAP);
            return Some(StatLayout { short, name_w: name_w[v], col_w: cols, gap });
        }
    }
    None
}

/// The caption style of table headers (`theme::caption`) as a galley.
fn caption_galley(p: &egui::Painter, text: &str) -> std::sync::Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::default();
    job.append(
        &text.to_uppercase(),
        0.0,
        egui::TextFormat {
            font_id: FontId::proportional(10.5),
            extra_letter_spacing: 0.7,
            color: theme::TEXT_3,
            ..Default::default()
        },
    );
    p.layout_job(job)
}

/// A small table of numbers: names on the left, value columns right-aligned
/// under their titles, each column at least as wide as `template`. Titles
/// and names shorten on narrow cards; where even those do not fit, every
/// row becomes a heading over its label/value pairs. Never wider than the
/// available width.
pub fn stat_table(ui: &mut egui::Ui, cols: &[StatCol], rows: &[StatRow], template: &str) {
    let w = ui.available_width();
    let nf = FontId::new(egui::TextStyle::Body.resolve(ui.style()).size, theme::semibold());
    let vf = egui::TextStyle::Monospace.resolve(ui.style());
    let p = ui.painter().clone();
    let tw = text_width(ui, template, vf.clone());
    let name_w = [
        rows.iter().map(|r| text_width(ui, r.name, nf.clone())).fold(0.0, f32::max),
        rows.iter().map(|r| text_width(ui, r.short, nf.clone())).fold(0.0, f32::max),
    ];
    let col_w: Vec<[f32; 2]> = cols
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let values = rows.iter().filter_map(|r| r.values.get(i)).map(|v| text_width(ui, v, vf.clone()));
            let vw = values.fold(tw, f32::max);
            [caption_galley(&p, c.title).size().x.max(vw), caption_galley(&p, c.short).size().x.max(vw)]
        })
        .collect();
    let Some(l) = stat_layout(w, name_w, &col_w) else {
        for r in rows {
            ui.label(egui::RichText::new(r.name).family(theme::semibold()).color(theme::TEXT));
            let items: Vec<(&str, String)> = cols.iter().zip(&r.values).map(|(c, v)| (c.title, v.clone())).collect();
            metric_pairs(ui, &items, template, 2);
            ui.add_space(4.0);
        }
        return;
    };
    let head_h = 20.0;
    let (rect, _) = ui.allocate_exact_size(vec2(w, head_h + rows.len() as f32 * METRIC_ROW_H), Sense::hover());
    // Right edge of every value column.
    let mut x = rect.left() + l.name_w;
    let rights: Vec<f32> = l
        .col_w
        .iter()
        .map(|cw| {
            x += l.gap + cw;
            x
        })
        .collect();
    for (c, &right) in cols.iter().zip(&rights) {
        let g = caption_galley(&p, if l.short { c.short } else { c.title });
        p.galley(pos2(right - g.size().x, rect.top() + (head_h - g.size().y) / 2.0), g, theme::TEXT_3);
    }
    for (k, r) in rows.iter().enumerate() {
        let y = rect.top() + head_h + (k as f32 + 0.5) * METRIC_ROW_H;
        let name = if l.short { r.short } else { r.name };
        p.text(pos2(rect.left(), y), Align2::LEFT_CENTER, name, nf.clone(), theme::TEXT);
        for (v, &right) in r.values.iter().zip(&rights) {
            p.text(pos2(right, y), Align2::RIGHT_CENTER, v, vf.clone(), theme::TEXT);
        }
    }
}

// ------------------------------------------------------------------- format
pub fn fmt_count(v: u64) -> String {
    let f = v as f64;
    if f >= 1e9 {
        format!("{:.2}G", f / 1e9)
    } else if f >= 1e6 {
        format!("{:.2}M", f / 1e6)
    } else if f >= 1e4 {
        format!("{:.1}K", f / 1e3)
    } else {
        v.to_string()
    }
}

thread_local! {
    /// The digit grouping of [`fmt_sep`] (Settings > Appearance).
    static DIGIT_GROUPS: std::cell::Cell<crate::settings::DigitGroups> =
        const { std::cell::Cell::new(crate::settings::DigitGroups::Comma) };
}

/// Set how [`fmt_sep`] groups digits (on the UI thread).
pub fn set_digit_groups(g: crate::settings::DigitGroups) {
    DIGIT_GROUPS.with(|d| d.set(g));
}

/// Thousands separators: 8142109 -> "8,142,109" (or as Settings groups them).
pub fn fmt_sep(v: u64) -> String {
    let s = v.to_string();
    let Some(sep) = DIGIT_GROUPS.with(|d| d.get()).separator() else { return s };
    let mut out = String::with_capacity(s.len() + s.len() / 3 * sep.len_utf8());
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(sep);
        }
        out.push(ch);
    }
    out
}

/// Axis formatter for small values: 1200000 -> "1.2M", 2.5 -> "2.5",
/// 0.25 -> "0.25", 3 -> "3".
pub fn fmt_axis_fine(v: f64) -> String {
    let a = v.abs();
    if a < 1e-12 {
        // Also -0.
        "0".to_string()
    } else if a >= 1e3 {
        fmt_axis(v)
    } else if (v - v.round()).abs() < 1e-9 {
        format!("{v:.0}")
    } else if a >= 10.0 {
        format!("{v:.1}")
    } else {
        let s = format!("{v:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Points kept of a time series for plotting (see [`decimate`]).
pub const PLOT_POINTS: usize = 2048;

/// At most about `max` points of a time series, for plotting: past that,
/// each bucket of consecutive points keeps its minimum and its maximum, in
/// time order, so peaks and dips stay visible; the last point is kept so
/// the line reaches the end. Deterministic.
pub fn decimate(pts: &[[f64; 2]], max: usize) -> Vec<[f64; 2]> {
    let max = max.max(4);
    if pts.len() <= max {
        return pts.to_vec();
    }
    let buckets = max / 2;
    let mut out = Vec::with_capacity(max + 1);
    for b in 0..buckets {
        let lo = b * pts.len() / buckets;
        let hi = ((b + 1) * pts.len() / buckets).max(lo + 1);
        let s = &pts[lo..hi];
        let (mut lo_i, mut hi_i) = (0, 0);
        for (i, p) in s.iter().enumerate() {
            if p[1] < s[lo_i][1] {
                lo_i = i;
            }
            if p[1] > s[hi_i][1] {
                hi_i = i;
            }
        }
        let (a, c) = (lo_i.min(hi_i), lo_i.max(hi_i));
        out.push(s[a]);
        if c != a {
            out.push(s[c]);
        }
    }
    if let (Some(l), Some(e)) = (out.last(), pts.last()) {
        if l != e {
            out.push(*e);
        }
    }
    out
}

/// A value derived from shared data (series to plot, aggregated tables),
/// computed again only when the data changes: when `src` is another
/// allocation, or `key` differs. It lives in egui's temporary memory under
/// `id`. `src` is held weakly there, so its address is not reused while the
/// entry exists, and nothing is kept alive.
pub fn derived<S, K, T>(
    ctx: &egui::Context,
    id: egui::Id,
    src: &std::sync::Arc<S>,
    key: K,
    make: impl FnOnce(&S) -> T,
) -> std::sync::Arc<T>
where
    S: Send + Sync + 'static,
    K: PartialEq + Clone + Send + Sync + 'static,
    T: Send + Sync + 'static,
{
    type Entry<S, K, T> = (std::sync::Weak<S>, K, std::sync::Arc<T>);
    if let Some((w, k, v)) = ctx.data(|d| d.get_temp::<Entry<S, K, T>>(id)) {
        if k == key && std::ptr::eq(w.as_ptr(), std::sync::Arc::as_ptr(src)) {
            return v;
        }
    }
    let v = std::sync::Arc::new(make(src));
    ctx.data_mut(|d| d.insert_temp::<Entry<S, K, T>>(id, (std::sync::Arc::downgrade(src), key, v.clone())));
    v
}

/// The top of a plot's y range for these points: a little above the
/// largest value, and 1 when every value is zero (or there are none), so a
/// flat series still gets a readable axis.
pub fn plot_top(pts: &[[f64; 2]]) -> f64 {
    let top = pts.iter().map(|p| p[1]).filter(|v| v.is_finite()).fold(0.0, f64::max);
    if top > 0.0 {
        top * 1.08
    } else {
        1.0
    }
}

/// Axis formatter: 1200000 -> "1.2M".
pub fn fmt_axis(v: f64) -> String {
    let a = v.abs();
    if a >= 1e9 {
        format!("{:.1}G", v / 1e9)
    } else if a >= 1e6 {
        format!("{:.1}M", v / 1e6)
    } else if a >= 1e3 {
        format!("{:.0}K", v / 1e3)
    } else {
        format!("{v:.0}")
    }
}

// ------------------------------------------------------- wrapping and layout

/// Lay out `add` as one unit of a wrapping row (`horizontal_wrapped`): it
/// starts a new row when the width it took last frame does not fit in what
/// is left of this one, so a label never ends a row without its control.
/// `id` names the group in the whole app.
pub fn wrap_group<R>(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    add: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    let id = egui::Id::unique(("wrap_group", id));
    let w: f32 = ui.data(|d| d.get_temp(id)).unwrap_or(0.0);
    let at_start = ui.cursor().left() <= ui.max_rect().left() + 0.5;
    if !at_start && w > ui.available_size_before_wrap().x + 0.5 {
        ui.end_row();
    }
    let r = ui.horizontal(add);
    let w = r.response.rect.width();
    ui.data_mut(|d| d.insert_temp(id, w));
    r.inner
}

/// The width a [`wrap_group`] with this id took last frame (0 before its first).
pub fn wrap_group_width(ui: &egui::Ui, id: impl std::hash::Hash + std::fmt::Debug) -> f32 {
    ui.data(|d| d.get_temp(egui::Id::unique(("wrap_group", id)))).unwrap_or(0.0)
}

/// Remember the viewport of a horizontally scrolling area for
/// [`horizontal_overflows`]: what it clips at its sides is meant to scroll.
pub fn note_hscroll(ctx: &egui::Context, viewport: Rect) {
    let pass = ctx.cumulative_pass_nr();
    ctx.data_mut(|d| {
        let v: &mut (u64, Vec<Rect>) = d.get_temp_mut_or_default(egui::Id::unique("hscroll_viewports"));
        if v.0 != pass {
            *v = (pass, Vec::new());
        }
        v.1.push(viewport);
    });
}

/// A widget of the last finished frame that its panel or container clips on
/// the right: it does not fit the width it was given.
#[derive(Clone, Debug, PartialEq)]
pub struct Overflow {
    /// The widget's full rectangle.
    pub rect: Rect,
    /// Where its container clips it.
    pub visible: Rect,
    /// Its text, when egui recorded it (debug builds with
    /// `debug.show_interactive_widgets`).
    pub label: Option<String>,
}

/// Widgets of the last finished frame (in the panels and windows, not in
/// popups and tooltips) that run past the right edge of the area that
/// clips them, outside horizontally scrolling areas (see [`note_hscroll`]).
/// Screenshot mode reports them and the layout tests require none.
pub fn horizontal_overflows(ctx: &egui::Context) -> Vec<Overflow> {
    let pass = ctx.cumulative_pass_nr();
    let scrollers: Vec<Rect> = ctx
        .data(|d| d.get_temp::<(u64, Vec<Rect>)>(egui::Id::unique("hscroll_viewports")))
        .filter(|v| v.0 + 1 >= pass)
        .map(|v| v.1)
        .unwrap_or_default();
    ctx.viewport(|vp| {
        let mut out = Vec::new();
        for (layer, rects) in vp.prev_pass.widgets.layers() {
            if !matches!(layer.order, egui::Order::Background | egui::Order::Middle) {
                continue;
            }
            for w in rects {
                let (r, v) = (w.rect, w.interact_rect);
                let clipped = v.is_positive() && r.right() > v.right() + 1.0 && r.left() < v.right();
                // Inside a horizontal scroller: its content is clipped a few
                // points outside it (`clip_rect_margin`, a striped grid's
                // rows), and its scroll bar may take some of its height, so
                // only the sides count, with a margin.
                let scrolls = |s: &Rect| {
                    // A scroller at the bottom edge of the view can be clipped
                    // to an empty, even inverted, rectangle.
                    let (top, bottom) = (s.top().min(s.bottom()), s.top().max(s.bottom()));
                    s.left() <= v.left() + 12.0
                        && v.right() <= s.right() + 12.0
                        && v.top() <= bottom + 4.0
                        && v.bottom() >= top - 4.0
                };
                if clipped && !scrollers.iter().any(scrolls) && !out.iter().any(|o: &Overflow| o.rect == r) {
                    let label = vp.prev_pass.widgets.info(w.id).and_then(|i| i.label.clone());
                    out.push(Overflow { rect: r, visible: v, label });
                }
            }
        }
        out
    })
}

/// Two texts of a frame painted over each other.
#[derive(Clone, Debug, PartialEq)]
pub struct TextOverlap {
    pub a: String,
    pub b: String,
    /// Where they overlap.
    pub rect: Rect,
}

/// Texts of a frame's shapes that run into each other: two visible rows
/// of text whose glyphs overlap by more than a sliver (2 points across and
/// half the height of the shorter one, so the lines above and below do not
/// count). This catches what [`horizontal_overflows`] cannot see: texts
/// drawn by a painter in one row, such as a label under a right-aligned
/// value. Where an opaque rectangle painted after the first of the two
/// covers the place they meet (the panel of a window, a menu or a sheet
/// over the view), the text under it is hidden and the pair does not count.
pub fn text_overlaps(shapes: &[egui::epaint::ClippedShape]) -> Vec<TextOverlap> {
    /// Text rows (with their paint order) and opaque rectangles large
    /// enough to be panels, windows, menus or sheets.
    struct Found<'a> {
        texts: Vec<(Rect, &'a str, usize)>,
        covers: Vec<(Rect, usize)>,
        order: usize,
    }
    fn collect<'a>(shape: &'a Shape, clip: Rect, out: &mut Found<'a>) {
        match shape {
            Shape::Vec(v) => v.iter().for_each(|s| collect(s, clip, out)),
            Shape::Text(t) if t.angle == 0.0 && t.opacity_factor > 0.0 => {
                // Row by row: a label wrapped in a flowing layout starts its
                // first row after what precedes it and the next at the left.
                for row in &t.galley.rows {
                    let r = row.visuals.mesh_bounds.translate(t.pos.to_vec2() + row.pos.to_vec2()).intersect(clip);
                    if r.is_positive() {
                        out.texts.push((r, t.galley.text(), out.order));
                    }
                }
            }
            Shape::Rect(r) if r.fill.a() == 255 => {
                let c = r.rect.intersect(clip);
                if c.width() >= 120.0 && c.height() >= 40.0 {
                    out.covers.push((c, out.order));
                }
            }
            _ => {}
        }
        out.order += 1;
    }
    let mut found = Found { texts: Vec::new(), covers: Vec::new(), order: 0 };
    for s in shapes {
        collect(&s.shape, s.clip_rect, &mut found);
    }
    let Found { mut texts, covers, .. } = found;
    texts.sort_by(|a, b| a.0.top().total_cmp(&b.0.top()));
    let mut out = Vec::new();
    for (i, (a, ta, oa)) in texts.iter().enumerate() {
        for (b, tb, ob) in &texts[i + 1..] {
            if b.top() >= a.bottom() {
                break;
            }
            let x = a.intersect(*b);
            if x.width() > 2.0
                && x.height() > 0.5 * a.height().min(b.height())
                && !covers.iter().any(|&(c, oc)| oc > (*oa).min(*ob) && c.contains_rect(x))
            {
                out.push(TextOverlap { a: ta.to_string(), b: tb.to_string(), rect: x });
            }
        }
    }
    out
}

/// Records the [`text_overlaps`] of every frame (screenshot mode reports
/// them; see [`last_text_overlaps`]).
pub struct TextOverlapCheck;

impl egui::plugin::Plugin for TextOverlapCheck {
    fn debug_name(&self) -> &'static str {
        "text overlap check"
    }

    fn output_hook(&mut self, ctx: &egui::Context, output: &mut egui::FullOutput) {
        let found = text_overlaps(&output.shapes);
        ctx.data_mut(|d| d.insert_temp(egui::Id::unique("text_overlaps"), found));
    }
}

/// The text overlaps of the last frame, when [`TextOverlapCheck`] runs.
pub fn last_text_overlaps(ctx: &egui::Context) -> Vec<TextOverlap> {
    ctx.data(|d| d.get_temp(egui::Id::unique("text_overlaps"))).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two texts painted over each other in a row are found; texts side by
    /// side or one above the other are not.
    #[test]
    fn overlapping_texts_are_found() {
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(Default::default(), |ui| {
            let p = ui.painter();
            let f = FontId::proportional(12.0);
            let c = Color32::WHITE;
            p.text(pos2(10.0, 10.0), Align2::LEFT_TOP, "context 5 · hardware thread 0", f.clone(), c);
            p.text(pos2(120.0, 10.0), Align2::LEFT_TOP, "88.0K instructions", f.clone(), c);
            p.text(pos2(10.0, 40.0), Align2::LEFT_TOP, "left", f.clone(), c);
            p.text(pos2(60.0, 40.0), Align2::LEFT_TOP, "right", f.clone(), c);
            p.text(pos2(10.0, 56.0), Align2::LEFT_TOP, "below", f, c);
        });
        out.textures_delta.clear();
        let found = text_overlaps(&out.shapes);
        assert_eq!(found.len(), 1, "{found:?}");
        let mut pair = [found[0].a.as_str(), found[0].b.as_str()];
        pair.sort();
        assert_eq!(pair, ["88.0K instructions", "context 5 · hardware thread 0"]);
    }

    /// Texts under an opaque panel painted after them (a window or a menu
    /// over the view) are hidden: they do not overlap the panel's texts.
    #[test]
    fn texts_under_an_opaque_panel_are_hidden() {
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(Default::default(), |ui| {
            let p = ui.painter();
            let f = FontId::proportional(12.0);
            p.text(pos2(-40.0, 20.0), Align2::LEFT_TOP, "partly behind the window", f.clone(), Color32::WHITE);
            p.rect_filled(Rect::from_min_size(pos2(10.0, 10.0), vec2(300.0, 100.0)), 4.0, Color32::from_gray(30));
            p.text(pos2(30.0, 20.0), Align2::LEFT_TOP, "Settings", f.clone(), Color32::WHITE);
            // A translucent backdrop hides nothing.
            p.text(pos2(20.0, 200.0), Align2::LEFT_TOP, "under a backdrop", f.clone(), Color32::WHITE);
            p.rect_filled(
                Rect::from_min_size(pos2(0.0, 190.0), vec2(400.0, 60.0)),
                0.0,
                Color32::from_black_alpha(160),
            );
            p.text(pos2(40.0, 200.0), Align2::LEFT_TOP, "over it", f, Color32::WHITE);
        });
        out.textures_delta.clear();
        let found = text_overlaps(&out.shapes);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].a.as_str().min(found[0].b.as_str()), "over it");
    }

    #[test]
    fn metric_columns_fold_to_fit() {
        // Two columns of "Transferred bytes  999.9K" need about 2 x 170 + gap.
        assert_eq!(pairs_cols(500.0, 120.0, 45.0, 2), 2);
        assert_eq!(pairs_cols(300.0, 120.0, 45.0, 2), 1);
        assert_eq!(pairs_cols(100.0, 120.0, 45.0, 2), 1, "one column at least");
        assert_eq!(pairs_cols(2000.0, 120.0, 45.0, 1), 1);
    }

    #[test]
    fn stat_tables_shorten_then_stack() {
        let cols = [[80.0, 50.0], [45.0, 45.0], [60.0, 45.0], [90.0, 50.0]];
        let full = stat_layout(600.0, [90.0, 20.0], &cols).unwrap();
        assert!(!full.short && full.gap >= STAT_MIN_GAP && full.gap <= STAT_MAX_GAP);
        let used = full.name_w + full.col_w.iter().sum::<f32>() + full.gap * 4.0;
        assert!(used <= 600.0 + 0.01);
        let short = stat_layout(320.0, [90.0, 20.0], &cols).unwrap();
        assert!(short.short);
        assert!(short.name_w + short.col_w.iter().sum::<f32>() + short.gap * 4.0 <= 320.0 + 0.01);
        assert_eq!(stat_layout(250.0, [90.0, 20.0], &cols), None, "too narrow: rows stack");
    }
    #[test]
    fn formatting() {
        assert_eq!(fmt_sep(8142109), "8,142,109");
        assert_eq!(fmt_sep(12), "12");
        assert_eq!(fmt_sep(1000), "1,000");
        assert_eq!(fmt_axis(1_200_000.0), "1.2M");
        assert_eq!(fmt_count(12_345), "12.3K");
    }

    #[test]
    fn decimation_keeps_extremes_and_bounds_the_size() {
        let pts: Vec<[f64; 2]> = (0..100_000).map(|i| [i as f64, ((i * 7919) % 1000) as f64]).collect();
        let d = decimate(&pts, PLOT_POINTS);
        assert!(d.len() <= PLOT_POINTS + 1, "{}", d.len());
        assert!(d.windows(2).all(|w| w[0][0] < w[1][0]), "time order");
        let max = |v: &[[f64; 2]]| v.iter().map(|p| p[1]).fold(f64::MIN, f64::max);
        let min = |v: &[[f64; 2]]| v.iter().map(|p| p[1]).fold(f64::MAX, f64::min);
        assert_eq!((max(&d), min(&d)), (max(&pts), min(&pts)));
        assert_eq!(d.last(), pts.last());
        // A spike survives.
        let mut spiky = vec![[0.0, 1.0]; 50_000];
        for (i, p) in spiky.iter_mut().enumerate() {
            p[0] = i as f64;
        }
        spiky[31_337][1] = 99.0;
        assert!(decimate(&spiky, 512).iter().any(|p| p[1] == 99.0));
        // Short series are unchanged.
        assert_eq!(decimate(&pts[..10], PLOT_POINTS), pts[..10].to_vec());
    }

    #[test]
    fn kpi_rows_are_balanced() {
        // (tiles, columns that fit) -> columns used
        let cols = |n: usize, fit: usize| n.div_ceil(n.div_ceil(fit));
        assert_eq!(cols(9, 4), 3);
        assert_eq!(cols(9, 9), 9);
        assert_eq!(cols(10, 4), 4);
        assert_eq!(cols(8, 3), 3);
        assert_eq!(cols(6, 4), 3);
        assert_eq!(cols(1, 4), 1);
    }

    #[test]
    fn fine_axis_labels() {
        assert_eq!(fmt_axis_fine(0.0), "0");
        assert_eq!(fmt_axis_fine(-0.0), "0");
        assert_eq!(fmt_axis_fine(3.0), "3");
        assert_eq!(fmt_axis_fine(0.25), "0.25");
        assert_eq!(fmt_axis_fine(0.5), "0.5");
        assert_eq!(fmt_axis_fine(12.5), "12.5");
        assert_eq!(fmt_axis_fine(2_500_000.0), "2.5M");
    }

    #[test]
    fn flat_series_get_a_readable_range() {
        assert_eq!(plot_top(&[[0.0, 0.0], [1.0, 0.0]]), 1.0);
        assert_eq!(plot_top(&[]), 1.0);
        assert!((plot_top(&[[0.0, 2.0]]) - 2.16).abs() < 1e-9);
    }
}
