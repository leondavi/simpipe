//! Painting the die: package and silicon, grouping regions, routed wires
//! with animated flow, heat-mapped blocks with their labels, and the legend.

use std::f32::consts::FRAC_PI_2;

use eframe::egui::{
    self, epaint::TextShape, pos2, vec2, Align2, Color32, CornerRadius, FontId, Mesh, Painter, Pos2, Rect, Shape,
    Stroke, StrokeKind,
};

use super::heat;
use super::model::{point_at, Block, Kind, Label, Probe, Scene};
use crate::theme;

/// Per-frame drawing state of a scene (parallel to its blocks and wires).
#[derive(Clone, Debug, Default)]
pub struct Heat {
    /// Smoothed utilization of each block.
    pub block: Vec<f32>,
    /// Smoothed secondary indicator of each block (MSHR, mispredicts).
    pub extra: Vec<Option<(f32, super::metrics::Extra)>>,
    /// Smoothed traffic of each wire.
    pub wire: Vec<f32>,
    /// Flow animation phase of each wire (points along it).
    pub phase: Vec<f32>,
    /// The figure each block prints: its reading, not the eased colour.
    pub figure: Vec<f32>,
    /// Wires drawn emphasized (the busiest links of the interconnect).
    pub emph: Vec<bool>,
    /// Blocks drawn hatched (compute units with no resident WG).
    pub idle: Vec<bool>,
}

impl Heat {
    pub fn fit(&mut self, s: &Scene) {
        self.block.resize(s.blocks.len(), 0.0);
        self.extra.resize(s.blocks.len(), None);
        self.wire.resize(s.wires.len(), 0.0);
        self.phase.resize(s.wires.len(), 0.0);
        self.figure.resize(s.blocks.len(), 0.0);
        self.emph.resize(s.wires.len(), false);
        self.idle.resize(s.blocks.len(), false);
    }
}

/// Drawing options of one frame.
#[derive(Clone, Copy, Debug)]
pub struct Opts {
    /// Screen pixels per layout point (camera zoom): labels too small to
    /// read at this scale are left out.
    pub zoom: f32,
    /// Animation clock in seconds (pulsing of saturated blocks).
    pub time: f32,
    pub hover: Option<usize>,
    pub hover_wire: Option<usize>,
    pub pinned: Option<usize>,
    /// Frames (tiles around a miniature) print their own figure: off in the
    /// Power mode, where a frame has no power of its own.
    pub frame_figures: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { zoom: 1.0, time: 0.0, hover: None, hover_wire: None, pinned: None, frame_figures: true }
    }
}

/// Smallest on-screen text size drawn.
const MIN_TEXT_PX: f32 = 7.0;

const CANVAS: Color32 = Color32::from_rgb(0x08, 0x0B, 0x10);
const DIE_TOP: Color32 = Color32::from_rgb(0x13, 0x1A, 0x24);
const DIE_BOTTOM: Color32 = Color32::from_rgb(0x0E, 0x13, 0x1B);
const PACKAGE: Color32 = Color32::from_rgb(0x10, 0x15, 0x1C);
const WIRE: Color32 = Color32::from_rgb(0x33, 0x40, 0x52);
const NEUTRAL: Color32 = Color32::from_rgb(0x16, 0x1E, 0x29);
const NEUTRAL_EDGE: Color32 = Color32::from_rgb(0x2B, 0x37, 0x47);

fn alpha(c: Color32, a: f32) -> Color32 {
    let a = a.clamp(0.0, 1.0);
    Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), (a * 255.0) as u8)
}

fn vgradient(p: &Painter, r: Rect, top: Color32, bottom: Color32) {
    let mut m = Mesh::default();
    m.colored_vertex(r.left_top(), top);
    m.colored_vertex(r.right_top(), top);
    m.colored_vertex(r.right_bottom(), bottom);
    m.colored_vertex(r.left_bottom(), bottom);
    m.add_triangle(0, 1, 2);
    m.add_triangle(0, 2, 3);
    p.add(Shape::mesh(m));
}

/// The instrument backdrop behind the package: near-black canvas, a faint
/// lithography grid, a soft light behind the die and a vignette.
pub fn backdrop(p: &Painter, canvas: Rect, die: Rect) {
    p.rect_filled(canvas, CornerRadius::same(10), CANVAS);
    // Lithography grid: minor and major rules.
    for (step, a) in [(16.0, 4u8), (80.0, 9u8)] {
        let st = Stroke::new(1.0, Color32::from_rgba_unmultiplied(0x6A, 0xA6, 0xFF, a));
        let mut x = canvas.left() + (die.center().x - canvas.left()).rem_euclid(step);
        while x < canvas.right() {
            p.line_segment([pos2(x, canvas.top()), pos2(x, canvas.bottom())], st);
            x += step;
        }
        let mut y = canvas.top() + (die.center().y - canvas.top()).rem_euclid(step);
        while y < canvas.bottom() {
            p.line_segment([pos2(canvas.left(), y), pos2(canvas.right(), y)], st);
            y += step;
        }
    }
    // Soft light behind the die: stacked translucent ellipses.
    let c = die.center();
    for i in 0..10 {
        let k = i as f32 / 9.0;
        let r = vec2(die.width() * (0.75 - 0.35 * k), die.height() * (0.75 - 0.35 * k));
        let rect = Rect::from_center_size(c, r * 2.0);
        p.rect_filled(
            rect,
            CornerRadius::same((r.y.min(r.x) * 0.9).min(255.0) as u8),
            Color32::from_rgba_unmultiplied(0x3A, 0x6E, 0xC8, 3),
        );
    }
    // Vignette: darken towards the edges.
    let dark = Color32::from_black_alpha(150);
    let clear = Color32::from_black_alpha(0);
    let band = canvas.width().min(canvas.height()) * 0.18;
    let edges = [
        (Rect::from_min_size(canvas.min, vec2(canvas.width(), band)), true, true),
        (Rect::from_min_max(pos2(canvas.left(), canvas.bottom() - band), canvas.max), true, false),
        (Rect::from_min_size(canvas.min, vec2(band, canvas.height())), false, true),
        (Rect::from_min_max(pos2(canvas.right() - band, canvas.top()), canvas.max), false, false),
    ];
    for (r, vertical, dark_first) in edges {
        let (a, b) = if dark_first { (dark, clear) } else { (clear, dark) };
        let mut m = Mesh::default();
        if vertical {
            m.colored_vertex(r.left_top(), a);
            m.colored_vertex(r.right_top(), a);
            m.colored_vertex(r.right_bottom(), b);
            m.colored_vertex(r.left_bottom(), b);
        } else {
            m.colored_vertex(r.left_top(), a);
            m.colored_vertex(r.right_top(), b);
            m.colored_vertex(r.right_bottom(), b);
            m.colored_vertex(r.left_bottom(), a);
        }
        m.add_triangle(0, 1, 2);
        m.add_triangle(0, 2, 3);
        p.add(Shape::mesh(m));
    }
}

/// HUD frame of an engineering instrument: corner brackets around the
/// package and fine scale ticks along its top and left edges.
pub fn hud(p: &Painter, s: &Scene, zoom: f32) {
    let r = s.package.expand(5.0);
    let c = alpha(theme::ACCENT, 0.55);
    let st = Stroke::new(1.2, c);
    let m = 14.0;
    for (corner, sx, sy) in [
        (r.left_top(), 1.0, 1.0),
        (r.right_top(), -1.0, 1.0),
        (r.left_bottom(), 1.0, -1.0),
        (r.right_bottom(), -1.0, -1.0),
    ] {
        p.line_segment([corner, corner + vec2(m * sx, 0.0)], st);
        p.line_segment([corner, corner + vec2(0.0, m * sy)], st);
    }
    let tick = Stroke::new(1.0, alpha(theme::TEXT_3, 0.35));
    let major = Stroke::new(1.0, alpha(theme::TEXT_3, 0.6));
    let step = 10.0;
    let mut i = 0;
    let mut x = s.package.left() + 20.0;
    while x < s.package.right() - 20.0 {
        let big = i % 10 == 0;
        p.line_segment(
            [pos2(x, r.top() + 1.0), pos2(x, r.top() + if big { 5.0 } else { 3.0 })],
            if big { major } else { tick },
        );
        x += step;
        i += 1;
    }
    let mut i = 0;
    let mut y = s.package.top() + 20.0;
    while y < s.package.bottom() - 20.0 {
        let big = i % 10 == 0;
        p.line_segment(
            [pos2(r.left() + 1.0, y), pos2(r.left() + if big { 5.0 } else { 3.0 }, y)],
            if big { major } else { tick },
        );
        y += step;
        i += 1;
    }
    let _ = zoom;
}

/// Package substrate, bump field, die with seal ring, cell-row texture and
/// the I/O pad ring.
pub fn package(p: &Painter, s: &Scene) {
    let pk = s.package;
    p.rect(pk, CornerRadius::same(14), PACKAGE, Stroke::new(1.0, theme::BORDER), StrokeKind::Inside);
    // Bump field: a regular dot lattice in the band around the die.
    let band = s.die.left() - pk.left();
    let step = 9.0;
    let dot = Color32::from_rgb(0x22, 0x2B, 0x37);
    let mut y = pk.top() + band * 0.5;
    let mut row = 0;
    while y < pk.bottom() - band * 0.3 {
        let off = if row % 2 == 0 { 0.0 } else { step * 0.5 };
        let mut x = pk.left() + band * 0.5 + off;
        while x < pk.right() - band * 0.3 {
            let q = pos2(x, y);
            if !s.die.expand(3.0).contains(q) && pk.shrink(5.0).contains(q) {
                p.circle_filled(q, 1.3, dot);
            }
            x += step;
        }
        y += step * 0.87;
        row += 1;
    }
    // Die: soft drop shadow, gradient silicon.
    let shadow = egui::epaint::Shadow { offset: [0, 4], blur: 18, spread: 0, color: Color32::from_black_alpha(140) };
    p.add(shadow.as_shape(s.die, CornerRadius::same(3)));
    vgradient(p, s.die, DIE_TOP, DIE_BOTTOM);
    // Standard-cell rows: very faint horizontal rules.
    let rows = s.die.shrink(6.0);
    let rule = Color32::from_white_alpha(5);
    let mut y = rows.top();
    while y < rows.bottom() {
        p.line_segment([pos2(rows.left(), y), pos2(rows.right(), y)], Stroke::new(1.0, rule));
        y += 6.0;
    }
    // Machined edge: a light top-left bevel and a darker bottom-right.
    let d = s.die;
    p.line_segment(
        [d.left_top() + vec2(1.0, 0.5), d.right_top() + vec2(-1.0, 0.5)],
        Stroke::new(1.0, Color32::from_white_alpha(34)),
    );
    p.line_segment(
        [d.left_top() + vec2(0.5, 1.0), d.left_bottom() + vec2(0.5, -1.0)],
        Stroke::new(1.0, Color32::from_white_alpha(18)),
    );
    p.line_segment(
        [d.left_bottom() + vec2(1.0, -0.5), d.right_bottom() + vec2(-1.0, -0.5)],
        Stroke::new(1.0, Color32::from_black_alpha(160)),
    );
    // Seal ring.
    for (inset, a) in [(2.5, 0.55), (5.0, 0.3)] {
        p.rect_stroke(
            s.die.shrink(inset),
            CornerRadius::same(2),
            Stroke::new(1.0, alpha(theme::BORDER_STRONG, a)),
            StrokeKind::Inside,
        );
    }
    // I/O pad ring between the seal ring and the floor.
    let ring = s.die.shrink(8.0);
    let pad = Color32::from_rgb(0x26, 0x31, 0x40);
    let pitch = 13.0;
    let (pw, ph) = (6.0, 3.0);
    let mut x = ring.left() + pitch;
    while x < ring.right() - pitch * 0.5 {
        p.rect_filled(Rect::from_center_size(pos2(x, ring.top() + ph * 0.5), vec2(pw, ph)), CornerRadius::same(1), pad);
        p.rect_filled(
            Rect::from_center_size(pos2(x, ring.bottom() - ph * 0.5), vec2(pw, ph)),
            CornerRadius::same(1),
            pad,
        );
        x += pitch;
    }
    let mut y = ring.top() + pitch;
    while y < ring.bottom() - pitch * 0.5 {
        p.rect_filled(
            Rect::from_center_size(pos2(ring.left() + ph * 0.5, y), vec2(ph, pw)),
            CornerRadius::same(1),
            pad,
        );
        p.rect_filled(
            Rect::from_center_size(pos2(ring.right() - ph * 0.5, y), vec2(ph, pw)),
            CornerRadius::same(1),
            pad,
        );
        y += pitch;
    }
    // Corner alignment marks.
    let m = 9.0;
    let c = alpha(theme::TEXT_3, 0.45);
    let st = Stroke::new(1.0, c);
    let d = s.die.shrink(11.0);
    for (corner, sx, sy) in [
        (d.left_top(), 1.0, 1.0),
        (d.right_top(), -1.0, 1.0),
        (d.left_bottom(), 1.0, -1.0),
        (d.right_bottom(), -1.0, -1.0),
    ] {
        p.line_segment([corner, corner + vec2(m * sx, 0.0)], st);
        p.line_segment([corner, corner + vec2(0.0, m * sy)], st);
    }
    // Marking, printed on the package below the die's right corner.
    if !s.marking.is_empty() {
        let g = p.layout_no_wrap(s.marking.clone(), FontId::monospace(8.5), alpha(theme::TEXT_3, 0.8));
        let at = pos2(s.die.right() - g.size().x, s.die.bottom() + (pk.bottom() - s.die.bottom() - g.size().y) * 0.5);
        p.rect_filled(
            Rect::from_min_size(at - vec2(6.0, 0.0), g.size() + vec2(12.0, 0.0)),
            CornerRadius::same(2),
            PACKAGE,
        );
        p.galley(at, g, alpha(theme::TEXT_3, 0.8));
    }
}

/// Dashed outlines of the grouping regions (below the wires).
pub fn regions(p: &Painter, s: &Scene) {
    let c = alpha(theme::BORDER_STRONG, 0.95);
    for rg in &s.regions {
        let r = rg.rect;
        let pts = [r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom(), r.left_top()];
        p.extend(Shape::dashed_line(&pts, Stroke::new(1.0, c), 4.0, 3.0));
    }
}

/// Region captions, in the strip the layout reserves inside each outline,
/// on a small tab drawn over any wire that crosses the strip.
pub fn region_captions(p: &Painter, s: &Scene, zoom: f32) {
    if 8.5 * zoom < MIN_TEXT_PX {
        return;
    }
    for rg in &s.regions {
        if rg.label.is_empty() {
            continue;
        }
        let r = rg.rect;
        let font = FontId::new(8.5, theme::semibold());
        let g = p.layout_no_wrap(spaced(&rg.label.to_uppercase()), font, theme::TEXT_3);
        if g.size().x + 12.0 <= r.width() {
            let at = pos2(r.left() + 6.0, r.top() + 2.5);
            let tab = Rect::from_min_size(at - vec2(3.0, 1.0), g.size() + vec2(6.0, 2.0));
            p.rect_filled(tab, CornerRadius::same(2), DIE_TOP);
            p.galley(at, g, theme::TEXT_3);
        }
    }
}

/// Letter-spaced caption text.
fn spaced(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for (i, c) in s.chars().enumerate() {
        if i > 0 {
            out.push('\u{200A}');
        }
        out.push(c);
    }
    out
}

/// Offset a Manhattan polyline sideways by `d` (for parallel bus lines).
fn offset_poly(pts: &[Pos2], d: f32) -> Vec<Pos2> {
    if d == 0.0 || pts.len() < 2 {
        return pts.to_vec();
    }
    let n = pts.len();
    let normal = |a: Pos2, b: Pos2| {
        let v = (b - a).normalized();
        vec2(-v.y, v.x)
    };
    (0..n)
        .map(|i| {
            let nv = if i == 0 {
                normal(pts[0], pts[1])
            } else if i == n - 1 {
                normal(pts[n - 2], pts[n - 1])
            } else {
                let (a, b) = (normal(pts[i - 1], pts[i]), normal(pts[i], pts[i + 1]));
                // Manhattan corner: the offset point lies on both offset segments.
                a + b
            };
            pts[i] + nv * d
        })
        .collect()
}

/// Wires: base metal, activity glow, arrowheads; `focus` highlights the
/// wires of a hovered block.
pub fn wires(p: &Painter, s: &Scene, h: &Heat, focus: Option<usize>, hover_wire: Option<usize>) {
    for (i, w) in s.wires.iter().enumerate() {
        let t = h.wire.get(i).copied().unwrap_or(0.0);
        let connected = focus.is_some_and(|f| w.from == f || w.to == f) || hover_wire == Some(i);
        let dim = focus.is_some() && !connected;
        let base = theme::mix(WIRE, heat::glow(t), (t * 0.55).min(0.55));
        let col = if connected { theme::ACCENT } else { base };
        let a = if dim { 0.45 } else { 1.0 };
        let width = if connected { 1.6 } else { 1.15 };
        let n = w.lines.max(1) as usize;
        if h.emph.get(i).copied().unwrap_or(false) && !dim {
            // One of the busiest links: a halo along it.
            p.add(Shape::line(w.pts.clone(), Stroke::new(width + 4.5, alpha(heat::glow(t.max(0.5)), 0.28))));
        }
        for li in 0..n {
            let d = (li as f32 - (n - 1) as f32 * 0.5) * 2.4;
            let pts = offset_poly(&w.pts, d);
            if w.feedback {
                p.extend(Shape::dashed_line(&pts, Stroke::new(width, alpha(col, a * 0.9)), 3.0, 3.0));
            } else {
                // Soft glow under busy links.
                if t > 0.15 && !dim {
                    p.add(Shape::line(pts.clone(), Stroke::new(width + 2.5, alpha(heat::glow(t), 0.10 + 0.12 * t))));
                }
                p.add(Shape::line(pts, Stroke::new(width, alpha(col, a))));
            }
        }
        // Vias where the trace meets its blocks (a network link starts at
        // its router, which covers its end).
        if !dim && !matches!(w.probe, Probe::NocLink(_)) {
            let via = alpha(theme::mix(WIRE, heat::glow(t), 0.4 + 0.5 * t), 0.9);
            if let Some(&q) = w.pts.first() {
                p.circle_filled(q, 1.9, via);
                if t > 0.3 {
                    p.circle_filled(q, 4.0, alpha(heat::glow(t), 0.10 * t));
                }
            }
        }
        // Arrowhead at the destination.
        if let [.., a0, b0] = w.pts[..] {
            let dir = (b0 - a0).normalized();
            if dir.length_sq() > 0.5 {
                let nrm = vec2(-dir.y, dir.x);
                let sz = 3.4 + n as f32 * 0.6;
                let tip = b0;
                let tri = vec![tip, tip - dir * sz * 1.4 + nrm * sz, tip - dir * sz * 1.4 - nrm * sz];
                p.add(Shape::convex_polygon(tri, alpha(col, a), Stroke::NONE));
            }
        }
    }
}

/// Flow pulses travelling along busy wires.
pub fn flow(p: &Painter, s: &Scene, h: &Heat) {
    // (Pulses are drawn in layout units; they scale with the camera.)
    for (i, w) in s.wires.iter().enumerate() {
        let t = h.wire.get(i).copied().unwrap_or(0.0);
        if t < 0.02 || w.len < 12.0 {
            continue;
        }
        let phase = h.phase.get(i).copied().unwrap_or(0.0);
        let c = heat::glow(t);
        if matches!(w.probe, Probe::NocLink(_)) {
            // A network has hundreds of links: light beads, no comet tails.
            let spacing = 96.0 - 56.0 * t;
            let mut d = phase.rem_euclid(spacing);
            while d < w.len {
                p.circle_filled(point_at(&w.pts, d), 1.5, alpha(c, 0.55 + 0.4 * t));
                d += spacing;
            }
            continue;
        }
        let spacing = 64.0 - 44.0 * t;
        let mut d = phase.rem_euclid(spacing);
        let tail = 10.0 + 10.0 * t;
        while d < w.len {
            // A comet: a fading tail of short segments and a bright head.
            let segs = 5;
            for k in 0..segs {
                let a0 = d - tail * k as f32 / segs as f32;
                let a1 = d - tail * (k + 1) as f32 / segs as f32;
                if a0 <= 0.0 {
                    break;
                }
                let (q0, q1) = (point_at(&w.pts, a0), point_at(&w.pts, a1.max(0.0)));
                let f = 1.0 - k as f32 / segs as f32;
                p.add(Shape::line_segment([q1, q0], Stroke::new(2.6 * f + 0.6, alpha(c, (0.18 + 0.4 * t) * f))));
            }
            let q = point_at(&w.pts, d);
            p.circle_filled(q, 3.2, alpha(c, 0.18 + 0.2 * t));
            p.circle_filled(q, 1.4, alpha(Color32::WHITE, 0.6 + 0.35 * t));
            d += spacing;
        }
    }
}

/// Traffic-dependent speed of the flow pulses (points per second).
pub fn flow_speed(t: f32) -> f32 {
    if t < 0.02 {
        0.0
    } else {
        24.0 + 150.0 * t
    }
}

fn radius(b: &Block) -> u8 {
    if b.mini {
        1
    } else if b.kind == Kind::Port {
        2
    } else {
        4
    }
}

/// Internal texture of a heated block (bit cells, entries, lanes, PHYs).
fn texture(p: &Painter, b: &Block, fill: Color32) {
    let r = b.rect.shrink(2.0);
    if r.width() < 4.0 || r.height() < 4.0 {
        return;
    }
    let ink = heat::text_on(fill);
    let fine = Stroke::new(1.0, alpha(ink, 0.06));
    let strong = Stroke::new(1.0, alpha(ink, 0.16));
    match b.kind {
        Kind::Cache => {
            if !b.mini {
                let mut x = r.left() + 3.0;
                while x < r.right() {
                    p.line_segment([pos2(x, r.top()), pos2(x, r.bottom())], fine);
                    x += 4.0;
                }
            }
            let (cols, rows) = b.grid;
            for c in 1..cols.max(1) {
                let x = r.left() + r.width() * c as f32 / cols as f32;
                p.line_segment([pos2(x, r.top()), pos2(x, r.bottom())], strong);
            }
            for rr in 1..rows.max(1) {
                let y = r.top() + r.height() * rr as f32 / rows as f32;
                p.line_segment([pos2(r.left(), y), pos2(r.right(), y)], strong);
            }
        }
        Kind::Queue => {
            let n = b.stripes.max(1) as usize;
            if r.height() >= r.width() {
                let step = r.height() / n as f32;
                if step >= 2.5 {
                    for i in 1..n {
                        let y = r.top() + i as f32 * step;
                        p.line_segment([pos2(r.left() + 2.0, y), pos2(r.right() - 2.0, y)], strong);
                    }
                }
            } else {
                let step = r.width() / n as f32;
                if step >= 2.5 {
                    for i in 1..n {
                        let x = r.left() + i as f32 * step;
                        p.line_segment([pos2(x, r.top() + 2.0), pos2(x, r.bottom() - 2.0)], strong);
                    }
                }
            }
        }
        Kind::Port => {
            let n = b.stripes as usize;
            if n > 1 {
                let step = r.width() / n as f32;
                if step >= 2.0 {
                    for i in 1..n {
                        let x = r.left() + i as f32 * step;
                        p.line_segment([pos2(x, r.top() + 2.0), pos2(x, r.bottom() - 2.0)], fine);
                    }
                }
            }
        }
        Kind::Io => {
            // PHY lanes: small pads along the block.
            let (cols, _) = b.grid;
            let n = cols.max(1) as usize;
            let vertical = b.vertical || r.height() > r.width() * 1.5;
            for i in 0..n {
                let f = (i as f32 + 0.5) / n as f32;
                let q = if vertical {
                    Rect::from_center_size(
                        pos2(r.right() - 4.0, r.top() + r.height() * f),
                        vec2(4.0, (r.height() / n as f32 * 0.5).min(8.0)),
                    )
                } else {
                    Rect::from_center_size(
                        pos2(r.left() + r.width() * f, r.bottom() - 4.0),
                        vec2((r.width() / n as f32 * 0.5).min(8.0), 4.0),
                    )
                };
                p.rect_filled(q, CornerRadius::same(1), alpha(ink, 0.22));
            }
        }
        _ => {}
    }
}

/// Draw the blocks. `hover` / `pinned` get an outline.
pub fn blocks(p: &Painter, s: &Scene, h: &Heat, o: &Opts) {
    let (hover, pinned, zoom) = (o.hover, o.pinned, o.zoom);
    // Pass 1: frames of tiles (their miniatures are drawn on top).
    for (i, b) in s.blocks.iter().enumerate() {
        if b.frame {
            let u = h.figure.get(i).or(h.block.get(i)).copied().filter(|_| o.frame_figures);
            container(p, b, u, hover == Some(i), pinned == Some(i), zoom);
            if h.idle.get(i).copied().unwrap_or(false) {
                hatch(p, b.rect.shrink(1.0));
            }
        }
    }
    // Pass 2: bloom around hot blocks; saturated ones breathe slowly.
    for (i, b) in s.blocks.iter().enumerate() {
        if b.probe == Probe::None || b.kind == Kind::Caption || b.frame {
            continue;
        }
        let u = h.block.get(i).copied().unwrap_or(0.0);
        if u > 0.4 {
            let k = ((u - 0.4) / 0.6).clamp(0.0, 1.0);
            let breathe = if u > 0.75 { 1.0 + 0.18 * (o.time * 2.4 + i as f32 * 0.7).sin() } else { 1.0 };
            let scale = if b.mini { 0.45 } else { 1.0 };
            let sh = egui::epaint::Shadow {
                offset: [0, 0],
                blur: ((6.0 + 18.0 * k) * scale) as u8,
                spread: (k * 2.0 * scale) as u8,
                color: alpha(heat::glow(u), (0.16 + 0.3 * k) * breathe * scale.max(0.7)),
            };
            p.add(sh.as_shape(b.rect, CornerRadius::same(radius(b))));
        }
    }
    // Pass 3: bodies, inner light, textures and labels.
    for (i, b) in s.blocks.iter().enumerate() {
        let u = h.block.get(i).copied().unwrap_or(0.0);
        match b.kind {
            _ if b.frame => continue,
            Kind::Caption => {
                caption(p, b, zoom);
                continue;
            }
            _ if b.probe == Probe::None => {
                container(p, b, None, hover == Some(i), pinned == Some(i), zoom);
                continue;
            }
            _ => {}
        }
        let fill = heat::color(u);
        let cr = CornerRadius::same(radius(b));
        p.rect_filled(b.rect, cr, fill);
        if u > 0.3 {
            inner_light(p, b.rect.shrink(1.0), heat::glow(u), ((u - 0.3) / 0.7).clamp(0.0, 1.0) * 0.32);
        }
        texture(p, b, fill);
        if h.idle.get(i).copied().unwrap_or(false) {
            hatch(p, b.rect.shrink(1.0));
        }
        if !b.mini {
            // Machined bevel: light top edge, darker frame.
            let top = [b.rect.left_top() + vec2(2.0, 0.5), b.rect.right_top() + vec2(-2.0, 0.5)];
            p.line_segment(top, Stroke::new(1.0, Color32::from_white_alpha(26)));
            p.rect_stroke(b.rect, cr, Stroke::new(1.0, theme::mix(fill, Color32::BLACK, 0.45)), StrokeKind::Inside);
        }
        if let Some((x, kind)) = h.extra.get(i).copied().flatten().filter(|_| !b.mini) {
            indicator(p, b, x, kind);
        }
        labels(p, b, fill, h.figure.get(i).copied().unwrap_or(u), zoom);
        if let Some((c, badge)) = b.accent {
            custom_accent(p, b, c, badge, zoom);
        }
        if hover == Some(i) || pinned == Some(i) {
            let c = if pinned == Some(i) { theme::ACCENT_2 } else { theme::ACCENT };
            p.rect_stroke(
                b.rect.expand(1.5),
                CornerRadius::same(radius(b) + 1),
                Stroke::new(1.6, c),
                StrokeKind::Outside,
            );
        }
    }
}

/// Diagonal hatching over `r`: a unit with nothing resident (different from
/// one with little to do).
fn hatch(p: &Painter, r: Rect) {
    if r.width() < 4.0 || r.height() < 4.0 {
        return;
    }
    p.rect_filled(r, CornerRadius::same(2), Color32::from_black_alpha(70));
    let st = Stroke::new(1.0, Color32::from_white_alpha(22));
    let clip = p.with_clip_rect(r.intersect(p.clip_rect()));
    let step = 6.0;
    let mut d = step * 0.5;
    while d < r.width() + r.height() {
        clip.line_segment([pos2(r.left(), r.top() + d), pos2(r.left() + d, r.top())], st);
        d += step;
    }
}

/// A custom unit's accent: a coloured frame and, with room, its badge
/// ("RS" built in, "PY" Python) in a small capsule at the bottom.
fn custom_accent(p: &Painter, b: &Block, c: Color32, badge: &str, zoom: f32) {
    let cr = CornerRadius::same(radius(b));
    p.rect_stroke(b.rect, cr, Stroke::new(if b.mini { 1.0 } else { 1.6 }, c), StrokeKind::Inside);
    let r = b.rect;
    // A wide, short block (a row of a CU's custom units) has its badge at
    // the right end; a column, at the bottom.
    let row = r.width() >= r.height() * 1.6 && r.width() * zoom >= 60.0 && r.height() * zoom >= 16.0;
    if b.mini || (!row && (r.width() * zoom < 16.0 || r.height() * zoom < 34.0)) {
        return;
    }
    let size = (9.0 / zoom.max(0.5)).clamp(6.0, 11.0);
    let font = egui::FontId::new(size, theme::semibold());
    let g = p.layout_no_wrap(badge.to_string(), font, theme::ON_LIGHT);
    let pad = vec2(3.0, 1.0) / zoom.max(0.5);
    let w = (g.size().x + 2.0 * pad.x).min(r.width() - 2.0);
    let h = g.size().y + 2.0 * pad.y;
    let at = if row {
        pos2(r.right() - 4.0 / zoom.max(0.5) - w / 2.0, r.center().y)
    } else {
        pos2(r.center().x, r.bottom() - 3.0 - h / 2.0)
    };
    let br = Rect::from_center_size(at, vec2(w, h));
    p.rect_filled(br, CornerRadius::same(3), c);
    p.galley(pos2(br.center().x - g.size().x / 2.0, br.center().y - g.size().y / 2.0), g, theme::ON_LIGHT);
}

/// Light from within a hot block: bright at the centre, fading to the edges.
fn inner_light(p: &Painter, r: Rect, c: Color32, a: f32) {
    if a <= 0.01 || r.width() < 3.0 || r.height() < 3.0 {
        return;
    }
    let mut m = Mesh::default();
    let center = alpha(c, a);
    let edge = alpha(c, 0.0);
    m.colored_vertex(r.center(), center);
    let corners = [
        r.left_top(),
        r.center_top(),
        r.right_top(),
        r.right_center(),
        r.right_bottom(),
        r.center_bottom(),
        r.left_bottom(),
        r.left_center(),
    ];
    for q in corners {
        m.colored_vertex(q, edge);
    }
    for k in 0..8u32 {
        m.add_triangle(0, 1 + k, 1 + (k + 1) % 8);
    }
    p.add(Shape::mesh(m));
}

/// A caption: its title, or when that does not fit the shorter `sub`, then
/// the start of it.
fn caption(p: &Painter, b: &Block, zoom: f32) {
    if b.title.is_empty() || 9.5 * zoom < MIN_TEXT_PX {
        return;
    }
    let font = FontId::new(9.5, theme::semibold());
    let short: String = b.sub.chars().take(2).collect();
    for text in [&b.title, &b.sub, &short] {
        if text.is_empty() {
            continue;
        }
        let g = p.layout_no_wrap(text.clone(), font.clone(), theme::TEXT_3);
        if g.size().x <= b.rect.width() + 2.0 {
            p.galley(pos2(b.rect.left() + 1.0, b.rect.top()), g, theme::TEXT_3);
            return;
        }
    }
}

/// A neutral frame with its title; `util` (frames of heated probes) is shown
/// as a figure at the top right.
fn container(p: &Painter, b: &Block, util: Option<f32>, hover: bool, pinned: bool, zoom: f32) {
    let cr = CornerRadius::same(radius(b));
    if b.mini {
        p.rect_filled(b.rect, cr, NEUTRAL);
        return;
    }
    p.rect(b.rect, cr, NEUTRAL, Stroke::new(1.0, NEUTRAL_EDGE), StrokeKind::Inside);
    let top = [b.rect.left_top() + vec2(3.0, 0.5), b.rect.right_top() + vec2(-3.0, 0.5)];
    p.line_segment(top, Stroke::new(1.0, Color32::from_white_alpha(14)));
    if b.label != Label::None && 10.5 * zoom >= MIN_TEXT_PX {
        let font = FontId::new(10.5, theme::semibold());
        let g = p.layout_no_wrap(b.title.clone(), font, theme::TEXT_2);
        let tw = g.size().x;
        if tw + 10.0 <= b.rect.width() {
            p.galley(b.rect.left_top() + vec2(5.0, 3.0), g, theme::TEXT_2);
            if let Some(u) = util.filter(|_| b.probe != Probe::None) {
                let gp = p.layout_no_wrap(format!("{:.0}%", u * 100.0), FontId::monospace(9.5), theme::TEXT_2);
                if tw + gp.size().x + 30.0 <= b.rect.width() {
                    let pos = pos2(b.rect.right() - gp.size().x - 5.0, b.rect.top() + 4.0);
                    let dot = Rect::from_center_size(pos2(pos.x - 8.0, pos.y + gp.size().y * 0.5), vec2(7.0, 7.0));
                    p.rect_filled(dot, CornerRadius::same(2), heat::color(u));
                    p.galley(pos, gp, theme::TEXT_2);
                }
            } else if !b.sub.is_empty() {
                let gs = p.layout_no_wrap(b.sub.clone(), FontId::monospace(9.0), theme::TEXT_3);
                if tw + gs.size().x + 18.0 <= b.rect.width() {
                    p.galley(pos2(b.rect.right() - gs.size().x - 5.0, b.rect.top() + 4.0), gs, theme::TEXT_3);
                }
            }
        }
    }
    if hover || pinned {
        let c = if pinned { theme::ACCENT_2 } else { theme::ACCENT };
        p.rect_stroke(b.rect.expand(1.5), CornerRadius::same(radius(b) + 1), Stroke::new(1.4, c), StrokeKind::Outside);
    }
}

/// Colour of a secondary indicator bar.
pub fn extra_color(kind: super::metrics::Extra) -> Color32 {
    use super::metrics::Extra;
    match kind {
        Extra::Mshr => Color32::from_rgb(0x8F, 0xC2, 0xFF),
        Extra::Mispredict => Color32::from_rgb(0xFF, 0x6B, 0x6B),
        Extra::Redirect => Color32::from_rgb(0xF2, 0xB8, 0x4B),
        Extra::Contention => Color32::from_rgb(0xC3, 0x9B, 0xFF),
    }
}

/// Secondary indicator: a thin bar along the bottom (MSHR occupancy in the
/// accent blue, mispredicts in red, decode redirects in amber, waiting for
/// busy links in violet).
fn indicator(p: &Painter, b: &Block, x: f32, kind: super::metrics::Extra) {
    if b.rect.width() < 14.0 || b.rect.height() < 12.0 {
        return;
    }
    let track = Rect::from_min_size(b.rect.left_bottom() + vec2(3.0, -5.5), vec2(b.rect.width() - 6.0, 3.0));
    p.rect_filled(track, CornerRadius::same(1), Color32::from_black_alpha(110));
    let c = extra_color(kind);
    let w = track.width() * x.clamp(0.0, 1.0);
    if w > 0.5 {
        p.rect_filled(Rect::from_min_size(track.min, vec2(w, track.height())), CornerRadius::same(1), c);
    }
}

fn labels(p: &Painter, b: &Block, fill: Color32, u: f32, zoom: f32) {
    if b.label == Label::None || b.mini || 10.0 * zoom < MIN_TEXT_PX {
        return;
    }
    let ink = heat::text_on(fill);
    let soft = heat::subtext_on(fill);
    let r = b.rect;
    if b.vertical && r.height() > r.width() {
        let font = FontId::new(if r.width() >= 16.0 { 10.0 } else { 9.0 }, theme::semibold());
        let g = p.layout_no_wrap(b.title.clone(), font, ink);
        if g.size().x + 6.0 <= r.height() && g.size().y <= r.width() + 2.0 {
            let pos = r.center() - g.size() * 0.5;
            p.add(TextShape::new(pos, g, ink).with_angle_and_anchor(-FRAC_PI_2, Align2::CENTER_CENTER));
        }
        return;
    }
    let big = r.height() >= 30.0 && r.width() >= 46.0;
    let tsize = if big { 11.5 } else { 10.0 };
    let g = p.layout_no_wrap(b.title.clone(), FontId::new(tsize, theme::semibold()), ink);
    if g.size().x + 8.0 > r.width() || g.size().y + 2.0 > r.height() {
        return;
    }
    let small = !big || b.label == Label::Title;
    if small && b.sub.is_empty() || b.label == Label::Title {
        // Centered title only.
        let pos = r.center() - g.size() * 0.5;
        p.galley(pos, g, ink);
        return;
    }
    let tsz = g.size();
    p.galley(r.left_top() + vec2(6.0, 4.0), g, ink);
    let gs = p.layout_no_wrap(b.sub.clone(), FontId::monospace(9.5), soft);
    let sub_h = gs.size().y;
    if gs.size().x + 10.0 <= r.width() && tsz.y + gs.size().y + 8.0 <= r.height() {
        p.galley(r.left_top() + vec2(6.0, 5.0 + tsz.y), gs, soft);
    }
    // Utilization figure in the bottom-right corner, when it fits below
    // the title and sub-title.
    let gp = p.layout_no_wrap(format!("{:.0}%", u * 100.0), FontId::monospace(10.0), ink);
    if gp.size().x + 12.0 <= r.width() && tsz.y + sub_h + gp.size().y + 14.0 <= r.height() {
        p.galley(r.right_bottom() - gp.size() - vec2(6.0, 8.0), gp, ink);
    }
}

/// Heat legend: gradient bar with ticks, the title with the keys of the
/// indicator bars after it, and the metric definition below.
/// The heat scale, the title and the keys of the bars on the first line, the
/// note below. `badges` explains the custom units' badges the view shows
/// (colour, badge, meaning), after the keys.
pub fn legend(
    p: &Painter,
    rect: Rect,
    title: &str,
    note: &str,
    keys: &[(super::metrics::Extra, &str)],
    badges: &[(Color32, &str, &str)],
) {
    let bar_w = (rect.width() * 0.26).clamp(130.0, 300.0);
    let bar = Rect::from_min_size(pos2(rect.left(), rect.top() + 4.0), vec2(bar_w, 9.0));
    let mut m = Mesh::default();
    let n = 48;
    for i in 0..=n {
        let t = i as f32 / n as f32;
        let x = bar.left() + bar.width() * t;
        let c = heat::color(t);
        m.colored_vertex(pos2(x, bar.top()), c);
        m.colored_vertex(pos2(x, bar.bottom()), c);
        if i > 0 {
            let k = (i * 2) as u32;
            m.add_triangle(k - 2, k - 1, k);
            m.add_triangle(k - 1, k + 1, k);
        }
    }
    p.add(Shape::mesh(m));
    p.rect_stroke(bar, CornerRadius::same(2), Stroke::new(1.0, theme::BORDER), StrokeKind::Outside);
    for (i, t) in ["0%", "25%", "50%", "75%", "100%"].iter().enumerate() {
        let x = bar.left() + bar.width() * i as f32 / 4.0;
        p.line_segment([pos2(x, bar.bottom()), pos2(x, bar.bottom() + 3.0)], Stroke::new(1.0, theme::TEXT_3));
        let align = match i {
            0 => Align2::LEFT_TOP,
            4 => Align2::RIGHT_TOP,
            _ => Align2::CENTER_TOP,
        };
        p.text(pos2(x, bar.bottom() + 4.0), align, *t, FontId::monospace(9.5), theme::TEXT_3);
    }
    let tx = bar.right() + 16.0;
    // Keys of the bars: a short swatch and its meaning each, after the
    // title; a narrow legend drops the title's parenthesis to make room.
    let key_font = FontId::proportional(10.5);
    let title_font = FontId::new(11.5, theme::semibold());
    let badge_font = FontId::new(8.5, theme::semibold());
    let badge_w = |b: &str| p.layout_no_wrap(b.to_string(), badge_font.clone(), theme::ON_LIGHT).size().x + 6.0;
    let keys_w: f32 = keys
        .iter()
        .map(|(_, t)| p.layout_no_wrap(t.to_string(), key_font.clone(), theme::TEXT_3).size().x + 38.0)
        .chain(badges.iter().map(|(_, b, t)| {
            p.layout_no_wrap(t.to_string(), key_font.clone(), theme::TEXT_3).size().x + badge_w(b) + 22.0
        }))
        .sum();
    let full_w = p.layout_no_wrap(title.to_string(), title_font.clone(), theme::TEXT_2).size().x;
    let title = match title.split_once(" (") {
        Some((short, _)) if tx + full_w + 18.0 + keys_w > rect.right() - 4.0 => short,
        _ => title,
    };
    let tr = p.text(pos2(tx, rect.top() + 1.0), Align2::LEFT_TOP, title, title_font, theme::TEXT_2);
    let mut x = tr.right() + 18.0;
    for (kind, text) in keys {
        let g = p.layout_no_wrap(text.to_string(), key_font.clone(), theme::TEXT_3);
        if x + 22.0 + g.size().x > rect.right() - 4.0 {
            break;
        }
        let sw = Rect::from_min_size(pos2(x, tr.center().y - 1.5), vec2(14.0, 3.0));
        p.rect_filled(sw, CornerRadius::same(1), extra_color(*kind));
        p.galley(pos2(sw.right() + 6.0, tr.center().y - g.size().y * 0.5), g.clone(), theme::TEXT_3);
        x = sw.right() + 6.0 + g.size().x + 16.0;
    }
    for (c, badge, text) in badges {
        let g = p.layout_no_wrap(text.to_string(), key_font.clone(), theme::TEXT_3);
        let bw = badge_w(badge);
        if x + bw + 6.0 + g.size().x > rect.right() - 4.0 {
            break;
        }
        let bg = p.layout_no_wrap(badge.to_string(), badge_font.clone(), theme::ON_LIGHT);
        let br = Rect::from_min_size(pos2(x, tr.center().y - (bg.size().y + 2.0) * 0.5), vec2(bw, bg.size().y + 2.0));
        p.rect_filled(br, CornerRadius::same(3), *c);
        p.galley(br.center() - bg.size() * 0.5, bg, theme::ON_LIGHT);
        p.galley(pos2(br.right() + 6.0, tr.center().y - g.size().y * 0.5), g.clone(), theme::TEXT_3);
        x = br.right() + 6.0 + g.size().x + 16.0;
    }
    let mut job = egui::text::LayoutJob::simple_singleline(note.to_string(), FontId::proportional(10.5), theme::TEXT_3);
    job.wrap = egui::text::TextWrapping {
        max_width: (rect.right() - tx - 4.0).max(40.0),
        max_rows: 1,
        break_anywhere: false,
        overflow_character: Some('…'),
    };
    let g = p.layout_job(job);
    p.galley(pos2(tx, rect.top() + 17.0), g, theme::TEXT_3);
}
