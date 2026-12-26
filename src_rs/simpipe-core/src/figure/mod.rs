//! Architecture figures: an SVG drawing of a CPU or GPU configuration.
//!
//! The figure is built from the configuration's connectivity and compute
//! amounts: cores (or CUs) with their functional-unit pools and custom
//! units, the private caches, the interconnect (bus, crossbar, ring or
//! mesh), the shared cache or its slices, and the DRAM channels. Widths
//! follow the compute or capacity each block stands for, links are drawn
//! as orthogonal connectors whose width follows their bytes per cycle, and
//! custom units are highlighted by implementation (Rust or Python).
//!
//! The output is deterministic (same bytes for the same configuration and
//! options), uses no fonts or images beyond the usual font stacks, and has
//! no `<style>` element or global ids, so several figures can sit inline in
//! one notebook or page.
//!
//! ```
//! use simpipe_core::figure::{cpu_figure, FigureOptions};
//! let cfg = simpipe_core::config::preset("ooo-medium").unwrap();
//! let svg = cpu_figure(&cfg, &FigureOptions::default());
//! assert!(svg.starts_with("<svg"));
//! ```

mod cpu;
mod gpu;
pub(crate) mod layout;
pub(crate) mod model;
pub(crate) mod route;
mod svg;
mod theme;

#[cfg(test)]
mod tests;

use crate::config::SimConfig;
use crate::gpu::config::GpuConfig;
use layout::{measure, place, Node, Rect};
use model::{Chip, Kind};
use route::{GutterLink, Wire};

/// Colour theme of a figure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Theme {
    #[default]
    Light,
    Dark,
}

impl Theme {
    /// Parse `light` or `dark`.
    pub fn from_name(s: &str) -> Option<Theme> {
        match s {
            "light" => Some(Theme::Light),
            "dark" => Some(Theme::Dark),
            _ => None,
        }
    }
}

/// How much of each core (or CU) is drawn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Detail {
    /// Up to 4 cores (16 CUs) in full detail; beyond that one detailed
    /// exemplar next to compact tiles, or a summary tile for large counts.
    #[default]
    Auto,
    /// The system view: every core or CU is a compact tile, no internals.
    Chip,
    /// One core (or CU) in full detail across the width, with the shared
    /// levels below it.
    Core,
}

impl Detail {
    /// Parse `auto`, `chip` or `core`.
    pub fn from_name(s: &str) -> Option<Detail> {
        match s {
            "auto" => Some(Detail::Auto),
            "chip" => Some(Detail::Chip),
            "core" => Some(Detail::Core),
            _ => None,
        }
    }
}

/// Options of [`cpu_figure`] and [`gpu_figure`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FigureOptions {
    pub theme: Theme,
    pub detail: Detail,
    /// Width in pixels (default 1200; clamped to 480..=4000). The height
    /// follows from the content.
    pub width: u32,
    /// Title (default: the configuration's name).
    pub title: Option<String>,
}

impl Default for FigureOptions {
    fn default() -> Self {
        FigureOptions { theme: Theme::Light, detail: Detail::Auto, width: 1200, title: None }
    }
}

/// The figure of a CPU configuration, as an SVG document. An attached GPU
/// (`gpu.preset`, heterogeneous mode) is drawn as a side column.
pub fn cpu_figure(cfg: &SimConfig, o: &FigureOptions) -> String {
    render(cpu::chip(cfg, o), o)
}

/// The figure of a GPU configuration, as an SVG document.
pub fn gpu_figure(cfg: &GpuConfig, o: &FigureOptions) -> String {
    render(gpu::chip(cfg, o), o)
}

fn render(mut chip: Chip, o: &FigureOptions) -> String {
    if let Some(t) = &o.title {
        chip.title = t.clone();
    }
    let scene = Scene::build(&chip, o);
    svg::render(&scene, theme::Palette::of(o.theme))
}

// Page geometry.
pub(crate) const MARGIN: f64 = 28.0;
const HEADER: f64 = 78.0;
pub(crate) const RAIL: f64 = 26.0;
pub(crate) const SIDE_GAP: f64 = 36.0;
const FOOTER: f64 = 52.0;

/// A rail caption: the band's caption and vertical extent.
#[derive(Clone, Debug)]
pub(crate) struct RailMark {
    pub caption: String,
    pub kind: Kind,
    pub y0: f64,
    pub y1: f64,
}

/// The header's layout: the title's size, the subtitle's lines (wrapped at
/// ` · ` rather than cut) and whether the headline numbers move under them
/// (narrow figures).
#[derive(Clone, Debug)]
pub(crate) struct Header {
    pub title_size: f64,
    pub sub_lines: Vec<String>,
    pub stats_below: bool,
    /// Height from the top margin to the separator line.
    pub rule_y: f64,
    pub h: f64,
}

/// Width of a headline number with its label.
pub(crate) fn stat_width(st: &model::Stat) -> f64 {
    let label = st.label.to_uppercase();
    theme::text_width(&st.value, 17.0, true).max(theme::text_width(&label, 9.5, false) + label.len() as f64 * 0.9)
}

impl Header {
    fn layout(chip: &Chip, w: f64) -> Header {
        let full = w - 2.0 * MARGIN;
        let stats_w: f64 = chip.stats.iter().map(|s| stat_width(s) + 28.0).sum();
        let stats_below = !chip.stats.is_empty() && full - stats_w - 12.0 < 240.0;
        let tw = if stats_below { full } else { full - stats_w - 12.0 };
        let title_size = [21.0, 19.0, 17.0, 15.0]
            .into_iter()
            .find(|&z| theme::text_width(&chip.title, z, false) <= tw)
            .unwrap_or(15.0);
        // The subtitle, wrapped at its items.
        let mut sub_lines: Vec<String> = Vec::new();
        for item in chip.subtitle.split(" · ") {
            match sub_lines.last_mut() {
                Some(l) if theme::text_width(&format!("{l} · {item}"), 12.5, false) <= tw => {
                    l.push_str(" · ");
                    l.push_str(item);
                }
                _ => sub_lines.push(item.to_string()),
            }
        }
        let extra = 16.0 * sub_lines.len().saturating_sub(1) as f64 + if stats_below { 46.0 } else { 0.0 };
        Header { title_size, sub_lines, stats_below, rule_y: 56.0 + extra, h: HEADER + extra }
    }
}

/// A laid-out figure.
pub(crate) struct Scene<'a> {
    pub chip: &'a Chip,
    pub header: Header,
    pub w: f64,
    pub h: f64,
    pub bands: Vec<Node<'a>>,
    pub rails: Vec<RailMark>,
    pub side: Option<Node<'a>>,
    pub wires: Vec<Wire>,
    /// Top of the footer.
    pub footer_y: f64,
}

impl<'a> Scene<'a> {
    pub fn build(chip: &'a Chip, o: &FigureOptions) -> Scene<'a> {
        let w = o.width.clamp(480, 4000) as f64;
        let x0 = MARGIN + RAIL;
        let full = w - x0 - MARGIN;
        let side_w = if chip.side.is_some() { side_width(full) } else { 0.0 };
        let cw = if chip.side.is_some() { full - side_w - SIDE_GAP } else { full };

        // Widths first: the x layout of every band, at y = 0.
        let heights: Vec<f64> = chip.bands.iter().map(|b| measure(&b.block, cw)).collect();
        let mut bands: Vec<Node<'a>> =
            chip.bands.iter().zip(&heights).map(|(b, &h)| place(&b.block, x0, 0.0, cw, h)).collect();

        // Gutters: route the links between each pair of adjacent bands.
        let band_of = |id: &str| bands.iter().position(|n| n.find(id).is_some());
        let mut gutters: Vec<(Vec<GutterLink>, Vec<route::Course>, usize)> = Vec::new();
        let mut prefixes: Vec<Vec<Vec<(f64, f64)>>> = Vec::new();
        for i in 0..bands.len().saturating_sub(1) {
            let mut ls = Vec::new();
            let mut pre = Vec::new();
            for l in chip.links.iter().filter(|l| band_of(&l.from) == Some(i) && band_of(&l.to) == Some(i + 1)) {
                let (Some(from), Some(to)) =
                    (bands.iter().find_map(|n| n.find(&l.from)), bands.iter().find_map(|n| n.find(&l.to)))
                else {
                    continue;
                };
                // A memory controller above the bottom row of a mesh: along
                // a margin lane to the bottom of the mesh, then on as usual.
                let (from_rect, prefix) = match (l.exit, bands.iter().find_map(|n| n.find("mesh"))) {
                    (model::Exit::Down, _) | (_, None) => (from.rect, Vec::new()),
                    (e, Some(mesh)) => {
                        let path = mesh_exit(&from.rect, &mesh.rect, e);
                        let (lx, by) = *path.last().expect("an exit path");
                        (Rect::new(lx, by - 1.0, 0.0, 1.0), path)
                    }
                };
                ls.push(GutterLink {
                    from: from_rect,
                    to: to.rect,
                    to_center: matches!(to.block.shape, model::Shape::Stop(_)),
                    from_center: matches!(from.block.shape, model::Shape::Stop(_)),
                    bytes_per_cycle: l.bytes_per_cycle,
                    kind: l.kind,
                });
                pre.push(prefix);
            }
            let (courses, tracks) = route::route(&ls);
            gutters.push((ls, courses, tracks));
            prefixes.push(pre);
        }

        // Heights: stack the bands with their gutters.
        let header = Header::layout(chip, w);
        let top = MARGIN + header.h;
        let mut y = top;
        let mut offsets = Vec::with_capacity(bands.len());
        for (i, h) in heights.iter().enumerate() {
            offsets.push(y);
            y += h;
            if let Some((_, _, t)) = gutters.get(i) {
                y += route::gutter_height(*t);
            }
        }
        let mut wires = Vec::new();
        for (i, n) in bands.iter_mut().enumerate() {
            n.shift(0.0, offsets[i]);
        }
        for (i, (ls, cs, t)) in gutters.iter().enumerate() {
            let gt = offsets[i] + heights[i];
            let gh = route::gutter_height(*t);
            for ((l, c), pre) in ls.iter().zip(cs).zip(&prefixes[i]) {
                let l =
                    GutterLink { from: l.from.shifted(0.0, offsets[i]), to: l.to.shifted(0.0, offsets[i + 1]), ..*l };
                let mut w = route::wire(&l, c, gt, gh, *t);
                if !pre.is_empty() {
                    let mut pts: Vec<(f64, f64)> = pre.iter().map(|&(x, y)| (x, y + offsets[i])).collect();
                    pts.pop();
                    pts.extend(w.pts);
                    // Merge collinear points (the lane runs on into the gutter).
                    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
                    for p in pts {
                        let n = merged.len();
                        if n >= 2 {
                            let (a, b) = (merged[n - 2], merged[n - 1]);
                            if (a.0 == b.0 && b.0 == p.0) || (a.1 == b.1 && b.1 == p.1) {
                                merged[n - 1] = p;
                                continue;
                            }
                        }
                        merged.push(p);
                    }
                    w.pts = merged;
                }
                wires.push(w);
            }
        }
        let rails = chip
            .bands
            .iter()
            .zip(&bands)
            .map(|(b, n)| RailMark { caption: b.caption.clone(), kind: b.kind, y0: n.rect.y, y1: n.rect.bottom() })
            .collect();

        // The side column, joined to its attach block.
        let mut bottom = y;
        let side = chip.side.as_ref().map(|s| {
            let sx = x0 + cw + SIDE_GAP;
            let sh = measure(&s.block, side_w);
            let node = place(&s.block, sx, top, side_w, sh);
            bottom = bottom.max(top + sh);
            if let Some(a) = bands.iter().find_map(|n| n.find(&s.attach)).map(|n| n.rect) {
                wires.push(side_wire(&a, &node.rect, s.bytes_per_cycle));
            }
            node
        });

        let footer_y = bottom + 22.0;
        Scene { chip, header, w, h: footer_y + FOOTER, bands, rails, side, wires, footer_y }
    }

    /// Every placed node.
    #[cfg(test)]
    pub fn nodes(&self) -> Vec<&Node<'a>> {
        let mut v = Vec::new();
        for b in &self.bands {
            b.walk(&mut v);
        }
        if let Some(s) = &self.side {
            s.walk(&mut v);
        }
        v
    }
}

/// Spacing of the lanes in a mesh's margins, and the margin before the
/// first lane.
pub(crate) const LANE: f64 = 7.0;
pub(crate) const LANE_EDGE: f64 = 3.0;

/// The path from a mesh tile `t` to the bottom of the mesh `m` along a
/// margin lane (see [`model::Exit`]); its last point is on the mesh's
/// bottom edge.
fn mesh_exit(t: &Rect, m: &Rect, e: model::Exit) -> Vec<(f64, f64)> {
    let (left, lane, top, nudge) = match e {
        model::Exit::Left { lane, top, nudge } => (true, lane, top, nudge),
        model::Exit::Right { lane, top, nudge } => (false, lane, top, nudge),
        model::Exit::Down => return vec![(t.cx(), t.bottom())],
    };
    let r = layout::r;
    let lx = if left { r(m.x + LANE_EDGE + LANE * lane as f64) } else { r(m.right() - LANE_EDGE - LANE * lane as f64) };
    let dy = 6.0 * nudge as f64;
    match top {
        Some(k) => {
            let ty = r(m.y + LANE_EDGE + LANE * k as f64);
            let x = r(t.cx() + dy);
            vec![(x, t.y), (x, ty), (lx, ty), (lx, m.bottom())]
        }
        None => {
            let y = r(t.y + t.h / 2.0 + dy);
            let x0 = if left { t.x } else { t.right() };
            vec![(x0, y), (lx, y), (lx, m.bottom())]
        }
    }
}

/// Width of the side column for a content area `full` wide.
pub(crate) fn side_width(full: f64) -> f64 {
    (full * 0.27).max(200.0_f64.min(full * 0.4)).round()
}

/// The horizontal link from a band block to the side column.
fn side_wire(a: &Rect, s: &Rect, bpc: f64) -> Wire {
    let y = layout::r((a.y + a.h / 2.0).clamp(s.y + 24.0, s.bottom() - 24.0));
    let ya = layout::r(a.y + a.h / 2.0);
    let xm = layout::r((a.right() + s.x) / 2.0);
    let pts = if (y - ya).abs() < 0.5 {
        vec![(a.right(), y), (s.x, y)]
    } else {
        vec![(a.right(), ya), (xm, ya), (xm, y), (s.x, y)]
    };
    Wire { pts, width: route::line_width(bpc), kind: Kind::Interconnect }
}
