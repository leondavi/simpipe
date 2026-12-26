//! SVG output of a laid-out figure.
//!
//! Plain presentation attributes only: no `<style>` element, no ids, no
//! filters, so figures can be inlined next to each other (notebooks, web
//! pages) and render the same in browsers, `rsvg` and `resvg`.

use std::fmt::Write;

use super::layout::{micro_fit, Node, Rect};
use super::model::{Kind, NetTile, Shape};
use super::route::Wire;
use super::theme::{fit, text_width, Palette, FONT, MONO};
use super::{Scene, MARGIN};

/// A number with at most one decimal (coordinates are on a 0.5 px grid).
fn n(x: f64) -> String {
    let r = (x * 10.0).round() / 10.0;
    if (r - r.round()).abs() < 1e-9 {
        format!("{}", r.round() as i64)
    } else {
        format!("{r:.1}")
    }
}

/// -1, 0 or 1 (`f64::signum` gives 1 for 0).
fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Whether `s` was cut (ends with an ellipsis) and still holds a number: a
/// number whose digits or unit may be missing, which a figure never shows.
pub fn truncates_a_number(s: &str) -> bool {
    s.ends_with('…') && s.split_whitespace().any(|t| t.starts_with(|c: char| c.is_ascii_digit()))
}

/// XML text and attribute escaping.
pub fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            '\'' => o.push_str("&#39;"),
            _ => o.push(c),
        }
    }
    o
}

struct Svg<'p> {
    out: String,
    p: &'p Palette,
}

/// Text style.
#[derive(Clone, Copy)]
struct T<'c> {
    size: f64,
    weight: u32,
    color: &'c str,
    mono: bool,
    anchor: &'static str,
    spacing: f64,
}

impl<'c> T<'c> {
    fn new(size: f64, weight: u32, color: &'c str) -> T<'c> {
        T { size, weight, color, mono: false, anchor: "start", spacing: 0.0 }
    }
    fn mono(mut self) -> Self {
        self.mono = true;
        self
    }
    fn middle(mut self) -> Self {
        self.anchor = "middle";
        self
    }
    fn end(mut self) -> Self {
        self.anchor = "end";
        self
    }
    fn spaced(mut self, s: f64) -> Self {
        self.spacing = s;
        self
    }
}

impl<'p> Svg<'p> {
    fn rect(&mut self, r: &Rect, rx: f64, fill: &str, stroke: Option<&str>) {
        let _ = write!(
            self.out,
            r#"<rect x="{}" y="{}" width="{}" height="{}" rx="{}" fill="{fill}""#,
            n(r.x),
            n(r.y),
            n(r.w.max(0.0)),
            n(r.h.max(0.0)),
            n(rx.min(r.w / 2.0).min(r.h / 2.0).max(0.0))
        );
        if let Some(s) = stroke {
            let _ = write!(self.out, r#" stroke="{s}""#);
        }
        self.out.push_str("/>");
    }

    fn text(&mut self, x: f64, y: f64, s: &str, t: T) {
        if s.is_empty() {
            return;
        }
        let _ = write!(self.out, r#"<text x="{}" y="{}" font-size="{}""#, n(x), n(y), n(t.size));
        if t.mono {
            let _ = write!(self.out, r#" font-family="{}""#, esc(MONO));
        }
        if t.weight != 400 {
            let _ = write!(self.out, r#" font-weight="{}""#, t.weight);
        }
        if t.anchor != "start" {
            let _ = write!(self.out, r#" text-anchor="{}""#, t.anchor);
        }
        if t.spacing != 0.0 {
            let _ = write!(self.out, r#" letter-spacing="{}""#, n(t.spacing));
        }
        let _ = write!(self.out, r#" fill="{}">{}</text>"#, t.color, esc(s));
    }

    /// `s` fitted to `w`, then drawn.
    /// `s` fitted to `w`, then drawn; a text whose numbers would be cut is
    /// left out instead (see [`truncates_a_number`]).
    fn text_fit(&mut self, x: f64, y: f64, s: &str, t: T, w: f64) {
        let s = fit(s, t.size, t.mono, w);
        if !truncates_a_number(&s) {
            self.text(x, y, &s, t);
        }
    }

    /// The first of `labels` that fits `w`, else the last one fitted.
    fn text_alts(&mut self, x: f64, y: f64, labels: &[&str], t: T, w: f64) {
        let pick = labels.iter().find(|l| text_width(l, t.size, t.mono) <= w).or(labels.last());
        if let Some(l) = pick {
            self.text_fit(x, y, l, t, w);
        }
    }

    fn line(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, color: &str, width: f64) {
        let _ = write!(
            self.out,
            r#"<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="{color}" stroke-width="{}" stroke-linecap="round"/>"#,
            n(x1),
            n(y1),
            n(x2),
            n(y2),
            n(width)
        );
    }

    fn circle(&mut self, cx: f64, cy: f64, r: f64, fill: &str, stroke: Option<(&str, f64)>) {
        let _ = write!(self.out, r#"<circle cx="{}" cy="{}" r="{}" fill="{fill}""#, n(cx), n(cy), n(r));
        if let Some((s, w)) = stroke {
            let _ = write!(self.out, r#" stroke="{s}" stroke-width="{}""#, n(w));
        }
        self.out.push_str("/>");
    }

    /// A small badge (`RS`, `PY`) with its top-right corner at (`x`, `y`).
    fn badge(&mut self, x: f64, y: f64, s: &str, k: Kind) {
        let w = text_width(s, 8.5, false) + 9.0;
        let r = Rect::new(x - w, y, w, 13.0);
        self.rect(&r, 6.5, self.p.accent(k), None);
        let fg = if self.p.dark { self.p.bg } else { "#ffffff" };
        self.text(r.cx(), y + 9.5, s, T::new(8.5, 700, fg).middle().spaced(0.4));
    }

    fn wire(&mut self, w: &Wire) {
        let color = super::theme::blend(self.p.accent(w.kind), self.p.bg, if self.p.dark { 0.62 } else { 0.55 });
        let mut d = String::new();
        let pts = &w.pts;
        let _ = write!(d, "M{} {}", n(pts[0].0), n(pts[0].1));
        for i in 1..pts.len() {
            let (x, y) = pts[i];
            if i + 1 < pts.len() {
                // Round the corner at pts[i].
                let (px, py) = pts[i - 1];
                let (nx, ny) = pts[i + 1];
                let l1 = ((x - px).abs() + (y - py).abs()) / 2.0;
                let l2 = ((nx - x).abs() + (ny - y).abs()) / 2.0;
                let rr = 6.0f64.min(l1).min(l2);
                let (ax, ay) = (x - sign(x - px) * rr, y - sign(y - py) * rr);
                let (bx, by) = (x + sign(nx - x) * rr, y + sign(ny - y) * rr);
                let _ = write!(d, " L{} {} Q{} {} {} {}", n(ax), n(ay), n(x), n(y), n(bx), n(by));
            } else {
                let _ = write!(d, " L{} {}", n(x), n(y));
            }
        }
        let _ = write!(
            self.out,
            r#"<path d="{d}" fill="none" stroke="{color}" stroke-width="{}" stroke-linejoin="round" stroke-linecap="round"/>"#,
            n(w.width)
        );
        let (a, b) = (pts[0], pts[pts.len() - 1]);
        let dot = (w.width / 2.0 + 1.5).max(2.5);
        self.circle(a.0, a.1, dot, &color, None);
        self.circle(b.0, b.1, dot, &color, None);
    }

    /// A card's title, with the note at its right when both fit (the title
    /// wins when they don't).
    fn header(&mut self, r: &Rect, label: &str, aside: &str, dy: f64) {
        let p = self.p;
        let (lw, aw) = (text_width(label, 12.5, false), text_width(aside, 10.5, true));
        let room = r.w - 26.0;
        self.text_fit(r.x + 14.0, r.y + dy, label, T::new(12.5, 650, p.text), room);
        if !aside.is_empty() && lw + aw + 16.0 <= room {
            self.text(r.right() - 12.0, r.y + dy, aside, T::new(10.5, 400, p.text3).mono().end());
        }
    }

    /// Label and sub-lines of a card, vertically centred when it has room.
    fn card_text(&mut self, r: &Rect, label: &str, alt: &[String], sub: &[String], badge: bool) {
        let p = self.p;
        let natural = 24.0 + 14.0 * sub.len() as f64;
        let dy = if r.h > natural + 6.0 { ((r.h - natural) / 2.0).floor() } else { 0.0 };
        // Narrow cards (compact tiles) pad less.
        let padx = if r.w < 56.0 { 5.0 } else { 10.0 };
        let tw = r.w - 2.0 * padx - if badge { 24.0 } else { 0.0 };
        let mut labels: Vec<&str> = vec![label];
        labels.extend(alt.iter().map(String::as_str));
        self.text_alts(r.x + padx, r.y + dy + 17.0, &labels, T::new(12.0, 600, p.text), tw);
        for (i, s) in sub.iter().enumerate() {
            if 31.0 + 14.0 * i as f64 > r.h - 4.0 {
                break;
            }
            self.text_fit(
                r.x + padx,
                r.y + dy + 31.0 + 14.0 * i as f64,
                s,
                T::new(10.5, 400, p.text2).mono(),
                r.w - 2.0 * padx,
            );
        }
    }

    fn node(&mut self, nd: &Node) {
        let p = self.p;
        let b = nd.block;
        let r = nd.rect;
        match &b.shape {
            Shape::Plain => {}
            Shape::Section => {
                let cap = b.label.to_uppercase();
                self.text_fit(r.x + 1.0, r.y + 9.5, &cap, T::new(9.0, 700, p.text3).spaced(1.1), r.w);
            }
            Shape::Group => {
                self.rect(&r, 10.0, p.card, Some(p.border));
                self.rect(&Rect::new(r.x, r.y + 10.0, 3.0, (r.h - 20.0).max(0.0)), 1.5, p.accent(b.kind), None);
                self.header(&r, &b.label, b.sub.first().map(String::as_str).unwrap_or(""), 22.0);
            }
            Shape::Unit => {
                self.rect(&r, 7.0, &p.fill(b.kind), Some(&p.stroke(b.kind)));
                self.card_text(&r, &b.label, &b.alt, &b.sub, b.badge.is_some());
                if let Some(s) = b.badge {
                    self.badge(r.right() - 6.0, r.y + 6.0, s, b.kind);
                }
            }
            Shape::Pill => {
                self.rect(&r, r.h / 2.0, &p.fill(b.kind), Some(&p.stroke(b.kind)));
                self.text_fit(r.cx(), r.y + r.h / 2.0 + 3.8, &b.label, T::new(10.5, 600, p.text).middle(), r.w - 8.0);
            }
            Shape::Meter { frac } => {
                let value = b.sub.first().map(String::as_str).unwrap_or("");
                let vw = text_width(value, 10.5, true);
                self.text_fit(r.x + 1.0, r.y + 11.0, &b.label, T::new(10.5, 500, p.text2), r.w - vw - 8.0);
                self.text(r.right() - 1.0, r.y + 11.0, value, T::new(10.5, 500, p.text).mono().end());
                let bar = Rect::new(r.x, r.y + 16.0, r.w, 5.0);
                self.rect(&bar, 2.5, &p.track(b.kind), None);
                self.rect(
                    &Rect::new(r.x, r.y + 16.0, super::layout::r(r.w * frac).max(5.0), 5.0),
                    2.5,
                    p.accent(b.kind),
                    None,
                );
            }
            Shape::Lanes { units, lanes } => {
                self.lanes(&r, &b.label, b.sub.first().map(String::as_str), *units, *lanes, b.kind)
            }
            Shape::Deck { .. } => {
                let back = Rect::new(r.x + 6.0, r.y, r.w - 6.0, r.h - 6.0);
                let mid = Rect::new(r.x + 3.0, r.y + 3.0, r.w - 6.0, r.h - 6.0);
                let front = Rect::new(r.x, r.y + 6.0, r.w - 6.0, r.h - 6.0);
                for q in [back, mid] {
                    self.rect(&q, 7.0, p.card2, Some(&p.stroke(b.kind)));
                }
                self.rect(&front, 7.0, &p.fill(b.kind), Some(&p.stroke(b.kind)));
                self.card_text(&front, &b.label, &b.alt, &b.sub, false);
            }
            Shape::Micro { count } => {
                self.rect(&r, 10.0, p.card, Some(p.border));
                self.rect(&Rect::new(r.x, r.y + 10.0, 3.0, (r.h - 20.0).max(0.0)), 1.5, p.accent(b.kind), None);
                self.header(&r, &b.label, b.sub.first().map(String::as_str).unwrap_or(""), 20.0);
                let (cols, rows, cell, gap, top, ah) = micro_fit(*count, r.w, r.h);
                let gw = cols as f64 * (cell + gap) - gap;
                let gh = rows as f64 * (cell + gap) - gap;
                let x0 = super::layout::r(r.x + (r.w - gw) / 2.0);
                let y0 = super::layout::r(r.y + top + (ah - gh) / 2.0);
                let rc = (cell * 0.18).clamp(0.0, 4.0);
                let mut d = String::new();
                for i in 0..*count as usize {
                    let (cx, cy) = (x0 + (i % cols) as f64 * (cell + gap), y0 + (i / cols) as f64 * (cell + gap));
                    if rc >= 1.0 {
                        let (a, s) = (rc, cell - 2.0 * rc);
                        let _ = write!(
                            d,
                            "M{} {}h{}a{a} {a} 0 0 1 {a} {a}v{}a{a} {a} 0 0 1 -{a} {a}h-{}a{a} {a} 0 0 1 -{a} -{a}v-{}a{a} {a} 0 0 1 {a} -{a}z",
                            n(cx + a),
                            n(cy),
                            n(s),
                            n(s),
                            n(s),
                            n(s),
                            a = n(a)
                        );
                    } else {
                        let _ = write!(d, "M{} {}h{}v{}h-{}z", n(cx), n(cy), n(cell), n(cell), n(cell));
                    }
                }
                let _ = write!(self.out, r#"<path d="{d}" fill="{}"/>"#, p.fill_strong(b.kind));
            }
            Shape::Bar => {
                self.rect(&r, 8.0, &p.fill(b.kind), Some(&p.stroke(b.kind)));
                let sub = b.sub.join("  ·  ");
                let (wl, ws) = (text_width(&b.label, 11.5, false), text_width(&sub, 10.5, true));
                let total = wl + if sub.is_empty() { 0.0 } else { 14.0 + ws };
                let y = r.y + r.h / 2.0 + 4.0;
                if total <= r.w - 16.0 {
                    let x = r.cx() - total / 2.0;
                    self.text(x, y, &b.label, T::new(11.5, 650, p.text));
                    self.text(x + wl + 14.0, y, &sub, T::new(10.5, 400, p.text2).mono());
                } else {
                    self.text_fit(r.cx(), y, &b.label, T::new(11.5, 650, p.text).middle(), r.w - 12.0);
                }
            }
            Shape::Ring => {
                if let (Some(a), Some(z)) = (nd.children.first(), nd.children.last()) {
                    // Stops sit on the upper track; the label runs inside.
                    let cy = a.rect.y + 8.0;
                    let lw = super::route::line_width(b.sub.first().and_then(|v| v.parse().ok()).unwrap_or(32.0));
                    let loop_r = Rect::new(a.rect.cx() - 22.0, cy, z.rect.cx() - a.rect.cx() + 44.0, 26.0);
                    let _ = write!(
                        self.out,
                        r#"<rect x="{}" y="{}" width="{}" height="{}" rx="13" fill="{}" stroke="{}" stroke-width="{}"/>"#,
                        n(loop_r.x),
                        n(loop_r.y),
                        n(loop_r.w),
                        n(loop_r.h),
                        p.fill(Kind::Interconnect),
                        p.stroke(Kind::Interconnect),
                        n(lw)
                    );
                    let t = T::new(9.5, 600, p.accent(Kind::Interconnect)).middle().spaced(0.3);
                    self.text_fit(loop_r.cx(), cy + 18.5, &b.label, t, loop_r.w - 30.0);
                }
            }
            Shape::Stop(t) => self.stop(&r, t),
            Shape::Mesh { cols } => {
                let c = (*cols as usize).max(1);
                let color = super::theme::blend(p.accent(Kind::Interconnect), p.bg, if p.dark { 0.6 } else { 0.5 });
                let lw = super::route::line_width(b.sub.first().and_then(|v| v.parse().ok()).unwrap_or(32.0));
                let tiles: Vec<&Rect> = nd.children.iter().map(|t| &t.rect).collect();
                for (i, t) in tiles.iter().enumerate() {
                    if (i + 1) % c != 0 {
                        if let Some(nx) = tiles.get(i + 1) {
                            self.line(t.right(), t.y + t.h / 2.0, nx.x, nx.y + nx.h / 2.0, &color, lw);
                        }
                    }
                    if let Some(dn) = tiles.get(i + c) {
                        self.line(t.cx(), t.bottom(), dn.cx(), dn.y, &color, lw);
                    }
                }
            }
            Shape::Tile(t) => self.tile(&r, t),
        }
        for c in &nd.children {
            self.node(c);
        }
    }

    fn lanes(&mut self, r: &Rect, label: &str, value: Option<&str>, units: u32, lanes: u32, k: Kind) {
        let p = self.p;
        let value = value.unwrap_or("");
        let vw = text_width(value, 10.5, true);
        self.text_fit(r.x + 1.0, r.y + 11.0, label, T::new(10.5, 600, p.text), r.w - vw - 8.0);
        self.text(r.right() - 1.0, r.y + 11.0, value, T::new(10.5, 400, p.text2).mono().end());
        let (y, h) = (r.y + 16.0, (r.h - 18.0).clamp(6.0, 10.0));
        let units = units.max(1) as usize;
        let gap = 3.0;
        let sw = (r.w - gap * (units - 1) as f64) / units as f64;
        let fill = p.fill_strong(k);
        if sw < 3.0 {
            self.rect(&Rect::new(r.x, y, r.w, h), 2.0, &fill, None);
            return;
        }
        let mut ticks = String::new();
        for u in 0..units {
            let x = super::layout::r(r.x + u as f64 * (sw + gap));
            let w = super::layout::r(r.x + u as f64 * (sw + gap) + sw) - x;
            self.rect(&Rect::new(x, y, w, h), 2.0, &fill, None);
            if lanes > 1 && sw / lanes as f64 >= 3.0 {
                for l in 1..lanes {
                    let _ = write!(
                        ticks,
                        "M{} {}v{}",
                        n(super::layout::r(x + w * l as f64 / lanes as f64)),
                        n(y + 2.0),
                        n(h - 4.0)
                    );
                }
            }
        }
        if !ticks.is_empty() {
            let _ = write!(self.out, r#"<path d="{ticks}" stroke="{}" stroke-width="1"/>"#, p.card);
        }
    }

    fn stop(&mut self, r: &Rect, t: &NetTile) {
        let p = self.p;
        let cy = r.y + 8.0;
        self.circle(r.cx(), cy, 7.5, p.bg, Some((p.accent(Kind::Interconnect), 2.0)));
        let label = t.parts.join(" ");
        if r.w >= 26.0 {
            self.text_fit(r.cx(), r.y + 48.0, &label, T::new(9.5, 600, p.text2).middle(), r.w);
        }
        if !t.mc.is_empty() {
            let mc = format!("MC{}", t.mc.iter().map(|m| m.to_string()).collect::<Vec<_>>().join(","));
            self.circle(r.cx(), cy, 3.0, p.accent(Kind::Dram), None);
            if r.w >= 26.0 {
                self.text_fit(r.cx(), r.y + 60.0, &mc, T::new(9.0, 700, p.accent(Kind::Dram)).middle(), r.w);
            }
        }
    }

    fn tile(&mut self, r: &Rect, t: &NetTile) {
        let p = self.p;
        self.rect(r, (r.w.min(r.h) / 4.0).min(8.0), p.card, Some(p.border));
        let size = if r.w >= 80.0 { 10.5 } else { 9.5 };
        let small = r.w < 34.0 || r.h < 26.0;
        // Room left of the router.
        let room = r.w - if small { 6.0 } else { 22.0 };
        let gap = 6.0;
        let full: f64 = t.parts.iter().map(|q| text_width(q, size, false)).sum::<f64>()
            + gap * t.parts.len().saturating_sub(1) as f64;
        let ty = r.y + if small { r.h / 2.0 + 3.5 } else { 15.0 };
        if !t.parts.is_empty() && full <= room {
            // Every part, coloured by kind: C3 S3.
            let mut x = r.x + 8.0;
            for part in &t.parts {
                let k = if part.starts_with('C') { Kind::Compute } else { Kind::Memory };
                self.text(x, ty, part, T::new(size, 650, p.accent(k)));
                x += text_width(part, size, false) + gap;
            }
        } else if let Some(first) = t.parts.first() {
            // Then the bare number of the first part, then a dot, so a real
            // tile never looks like an empty one.
            let num = first.trim_start_matches(|c: char| c.is_ascii_alphabetic());
            let k = if first.starts_with('C') { Kind::Compute } else { Kind::Memory };
            let sz = if small { 8.5 } else { size };
            if text_width(num, sz, false) <= r.w - 6.0 {
                let x = if small { r.cx() } else { r.x + 8.0 };
                let tt = T::new(sz, 650, p.accent(k));
                self.text(x, ty, num, if small { tt.middle() } else { tt });
            } else {
                self.circle(r.cx(), r.y + r.h / 2.0, (r.w.min(r.h) / 5.0).clamp(1.0, 2.5), p.accent(k), None);
            }
        }
        if !small {
            // The router.
            let (rx, ry) = (r.right() - 11.0, r.bottom() - 11.0);
            let s = 4.5;
            let _ = write!(
                self.out,
                r#"<path d="M{} {}l{s} {s}l-{s} {s}l-{s} -{s}z" fill="{}" stroke="{}" stroke-width="1.5"/>"#,
                n(rx),
                n(ry - s),
                p.fill(Kind::Interconnect),
                p.accent(Kind::Interconnect)
            );
        }
        if !t.mc.is_empty() {
            let mc = format!("MC{}", t.mc.iter().map(|m| m.to_string()).collect::<Vec<_>>().join(","));
            let tt = T::new(9.0, 700, p.accent(Kind::Dram));
            if r.h >= 40.0 && text_width(&mc, 9.0, false) <= r.w - 26.0 {
                self.text(r.x + 8.0, r.bottom() - 8.0, &mc, tt);
            } else {
                let d = (r.w.min(r.h) / 6.0).clamp(1.5, 3.0);
                self.circle(r.x + d + 3.0, r.bottom() - d - 3.0, d, p.accent(Kind::Dram), None);
            }
        }
    }
}

/// The SVG document of a scene.
pub fn render(sc: &Scene, p: &Palette) -> String {
    let mut s = Svg { out: String::with_capacity(64 * 1024), p };
    let (w, h) = (sc.w, sc.h);
    let chip = sc.chip;
    let _ = write!(
        s.out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{0}" height="{1}" viewBox="0 0 {0} {1}" role="img" font-family="{2}">"#,
        n(w),
        n(h),
        esc(FONT)
    );
    let _ = write!(s.out, "<title>{}</title>", esc(&format!("{}: {}", chip.title, chip.subtitle)));
    s.rect(&Rect::new(0.5, 0.5, w - 1.0, h - 1.0), 14.0, p.bg, Some(p.border));

    // Header: title, subtitle and the headline numbers.
    let hd = &sc.header;
    let (mut sx, sy) = if hd.stats_below {
        let total: f64 = chip.stats.iter().map(|st| super::stat_width(st) + 28.0).sum::<f64>() - 28.0;
        (MARGIN + total, MARGIN + hd.rule_y - 28.0)
    } else {
        (w - MARGIN, MARGIN + 18.0)
    };
    for st in chip.stats.iter().rev() {
        let sw = super::stat_width(st);
        s.text(sx, sy, &st.value, T::new(17.0, 600, p.text).mono().end());
        s.text(sx, sy + 18.0, &st.label.to_uppercase(), T::new(9.5, 700, p.text3).end().spaced(0.9));
        sx -= sw + 28.0;
    }
    let stats_w: f64 =
        if hd.stats_below { 0.0 } else { chip.stats.iter().map(|st| super::stat_width(st) + 28.0).sum() };
    let tw = w - 2.0 * MARGIN - stats_w - if hd.stats_below { 0.0 } else { 12.0 };
    s.text_fit(MARGIN, MARGIN + 20.0, &chip.title, T::new(hd.title_size, 700, p.text), tw);
    for (i, l) in hd.sub_lines.iter().enumerate() {
        s.text_fit(MARGIN, MARGIN + 41.0 + 16.0 * i as f64, l, T::new(12.5, 400, p.text2), tw);
    }
    s.line(MARGIN, MARGIN + hd.rule_y, w - MARGIN, MARGIN + hd.rule_y, p.border, 1.0);

    // Rails: band captions.
    for m in &sc.rails {
        let x = MARGIN + 2.0;
        let color = p.accent(m.kind);
        s.line(x, m.y0 + 2.0, x, m.y1 - 2.0, &super::theme::blend(color, p.bg, 0.5), 2.0);
        let cy = (m.y0 + m.y1) / 2.0;
        let t = T::new(9.5, 700, color).middle().spaced(1.3);
        let cap = m.caption.to_uppercase();
        if text_width(&cap, 9.5, false) + cap.len() as f64 * 1.3 <= m.y1 - m.y0 - 4.0 {
            let _ = write!(s.out, r#"<g transform="translate({} {}) rotate(-90)">"#, n(x + 13.0), n(cy));
            s.text(0.0, 0.0, &cap, t);
            s.out.push_str("</g>");
        }
    }

    for b in &sc.bands {
        s.node(b);
    }
    if let Some(side) = &sc.side {
        s.node(side);
    }
    for wr in &sc.wires {
        s.wire(wr);
    }

    // Footer: the clock, the configuration and the version; the legend.
    let fy = sc.footer_y;
    s.line(MARGIN, fy, w - MARGIN, fy, p.border, 1.0);
    let ty = fy + 27.0;
    let mut lx = w - MARGIN;
    let mut legend_w = 0.0;
    for k in chip.kinds().iter().rev() {
        let label = k.legend();
        let lw = text_width(label, 11.0, false);
        s.text(lx, ty, label, T::new(11.0, 400, p.text2).end());
        lx -= lw + 8.0;
        s.rect(&Rect::new(lx - 10.0, ty - 9.5, 10.0, 10.0), 3.0, &p.fill_strong(*k), Some(p.accent(*k)));
        lx -= 10.0 + 18.0;
        legend_w += lw + 36.0;
    }
    s.text_fit(MARGIN, ty, &chip.footer, T::new(11.0, 400, p.text3), w - 2.0 * MARGIN - legend_w - 12.0);
    s.out.push_str("</svg>\n");
    s.out
}
