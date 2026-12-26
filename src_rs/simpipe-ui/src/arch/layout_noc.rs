//! Chip views of a ring or mesh interconnect, drawn as the simulator places
//! it: every router where the engine puts it (a mesh's grid of
//! `columns` x rows, a ring's stops in order around a loop), each core and
//! L3 slice on its router's tile, every link a wire of its own (one per
//! direction) and each memory controller next to its router.

use eframe::egui::{pos2, vec2, Pos2, Rect, Vec2};
use simpipe_core::config::SimConfig;
use simpipe_core::mem::coherence::coherent;
use simpipe_core::mem::noc::{Noc, NocStats};

use super::layout_cpu::{cells, frame, gap_for, l3_slices, marking, tile_core, Lay};
use super::model::{kib, r, Block, Kind, Label, Probe, Scene};

/// The engine's placement of a configuration's network (its statistics
/// skeleton: routers, columns, the router of every core, slice and memory
/// controller).
pub fn network(cfg: &SimConfig) -> NocStats {
    let m = &cfg.mem;
    let n = cfg.cores.max(1) as usize;
    Noc::with_mcs(&m.noc, n, l3_slices(cfg) as usize, m.dram.channels.max(1) as usize).stats
}

/// The die edge a memory controller is drawn on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Side {
    Top,
    Right,
    Bottom,
    Left,
}

/// The edge next to mesh router (`x`, `y`) of a `c` x `rows` grid: the
/// left or right column first, then the bottom or top row.
pub fn mesh_side(x: usize, y: usize, c: usize, rows: usize) -> Side {
    if x == 0 {
        Side::Left
    } else if x + 1 == c {
        Side::Right
    } else if y + 1 == rows {
        // (A router sits at its tile's bottom: the bottom edge first, the
        // nearer one in a single row.)
        Side::Bottom
    } else {
        Side::Top
    }
}

/// The core and the slice on router `t` (at most one each: they are spread
/// over `max(cores, slices)` routers).
fn on_router(st: &NocStats, t: usize) -> (Option<usize>, Option<usize>) {
    let core = st.core_tiles.iter().position(|&x| x as usize == t);
    let slice = st.slice_tiles.iter().position(|&x| x as usize == t);
    (core, slice)
}

fn router_name(st: &NocStats, t: usize, at: &str) -> String {
    let what = match on_router(st, t) {
        (Some(c), Some(s)) => format!("core {c} and L3 slice {s}"),
        (Some(c), None) => format!("core {c}"),
        (None, Some(s)) => format!("L3 slice {s}"),
        (None, None) => "no core or slice".into(),
    };
    let mcs: Vec<String> =
        st.mc_tiles.iter().enumerate().filter(|(_, &m)| m as usize == t).map(|(i, _)| format!("MC{i}")).collect();
    let mc = if mcs.is_empty() { String::new() } else { format!(", {}", mcs.join(", ")) };
    format!("Router {at}: {what}{mc}")
}

/// An L3 slice, with the coherence directory's share beside it (its
/// entries for the lines homed there) when the caches are kept coherent.
fn slice_block(l: &mut Lay, cfg: &SimConfig, s: usize, rect: Rect, vertical: bool) {
    let nsl = l3_slices(cfg);
    let size = cfg.mem.l3.as_ref().map_or(0, |c| c.size_kb / nsl.max(1));
    let mut sr = rect;
    if coherent(cfg) {
        let along = if vertical { rect.height() } else { rect.width() };
        let d = (along * 0.24).clamp(6.0, 30.0);
        let dr = if vertical {
            sr = r(rect.left(), rect.top(), rect.width(), rect.height() - d - 1.5);
            r(rect.left(), rect.bottom() - d, rect.width(), d)
        } else {
            sr = r(rect.left(), rect.top(), rect.width() - d - 1.5, rect.height());
            r(rect.right() - d, rect.top(), d, rect.height())
        };
        let lbl = if dr.width() >= 24.0 && dr.height() >= 12.0 { Label::Title } else { Label::None };
        l.add(
            Block::new(dr, "Dir", Kind::Logic, Probe::Directory)
                .name(format!("Coherence directory ({}), the part at slice {s}", cfg.mem.coherence.protocol.name()))
                .label(lbl),
        );
    }
    let fits =
        if vertical { sr.height() >= 34.0 && sr.width() >= 14.0 } else { sr.width() >= 34.0 && sr.height() >= 12.0 };
    let mut b = Block::new(sr, format!("L3.{s}"), Kind::Cache, Probe::L3Slice(s as u16))
        .sub(kib(size))
        .name(format!("L3 slice {s} of {nsl}"))
        .label(if fits { Label::Title } else { Label::None })
        .grid(if vertical { 1 } else { 2 }, if vertical { 2 } else { 1 });
    if vertical {
        b = b.vertical();
    }
    l.add(b);
}

/// A memory controller block on `side`.
fn mc_block(l: &mut Lay, i: usize, rect: Rect, side: Side, at: &str) -> usize {
    let vertical = matches!(side, Side::Left | Side::Right);
    let label = if vertical {
        if rect.height() >= 30.0 && rect.width() >= 12.0 {
            Label::Title
        } else {
            Label::None
        }
    } else if rect.width() >= 70.0 && rect.height() >= 40.0 {
        // Room for the router line clear of the PHY pads.
        Label::Full
    } else if rect.width() >= 34.0 && rect.height() >= 14.0 {
        Label::Title
    } else {
        Label::None
    };
    let mut b = Block::new(rect, format!("MC{i}"), Kind::Io, Probe::DramChannel(i as u16))
        .sub(format!("router {at}"))
        .name(format!("Memory controller and PHY, channel {i}, on router {at}"))
        .label(label);
    b = if vertical { b.grid(1, 4).vertical() } else { b.grid(4, 1) };
    l.add(b)
}

/// Memory controllers behind the L3 slices (no `mc_placement`): a row in
/// `band`, without wires, as DRAM requests take no network hops.
fn behind_mcs(l: &mut Lay, cfg: &SimConfig, band: Rect, gap: f32) {
    let ch = cfg.mem.dram.channels.max(1) as usize;
    let w = (band.width() / ch as f32).min(140.0);
    let row = Rect::from_center_size(band.center(), vec2(w * ch as f32, band.height()));
    for (i, c) in cells(row, ch, gap, true).into_iter().enumerate() {
        let lbl = if c.width() >= 34.0 && c.height() >= 14.0 { Label::Title } else { Label::None };
        l.add(
            Block::new(c, format!("MC{i}"), Kind::Io, Probe::DramChannel(i as u16))
                .name(format!("Memory controller and PHY, channel {i} (behind the L3 slices: no network hops)"))
                .label(lbl)
                .grid(4, 1),
        );
    }
}

/// Spans of `k` items of `each` (at most) centred on `c` within `[lo, hi]`.
fn spread(c: f32, k: usize, each: f32, lo: f32, hi: f32, gap: f32) -> Vec<(f32, f32)> {
    let k = k.max(1);
    let total = (each * k as f32 + gap * (k - 1) as f32).min(hi - lo);
    let w = (total - gap * (k - 1) as f32) / k as f32;
    let start = (c - total * 0.5).clamp(lo, hi - total);
    (0..k).map(|i| (start + i as f32 * (w + gap), w)).collect()
}

/// Move the spans (start, length) apart by `gap` within `[lo, hi]`, each as
/// little as possible, keeping their order; they shrink alike if they cannot
/// all fit.
fn pack(spans: &mut [(f32, f32)], lo: f32, hi: f32, gap: f32) {
    if spans.is_empty() {
        return;
    }
    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by(|&a, &b| spans[a].0.total_cmp(&spans[b].0));
    let total: f32 = spans.iter().map(|s| s.1).sum::<f32>() + gap * (spans.len() - 1) as f32;
    if total > hi - lo {
        let k = ((hi - lo) - gap * (spans.len() - 1) as f32).max(1.0) / (total - gap * (spans.len() - 1) as f32);
        for s in spans.iter_mut() {
            s.1 *= k;
        }
    }
    let mut at = lo;
    for &i in &order {
        spans[i].0 = spans[i].0.max(at);
        at = spans[i].0 + spans[i].1 + gap;
    }
    let mut at = hi;
    for &i in order.iter().rev() {
        spans[i].0 = spans[i].0.min(at - spans[i].1);
        at = spans[i].0 - gap;
    }
}

/// A mesh: routers on the engine's grid, each tile holding its core and its
/// slice, links in the channels between the tiles.
pub fn mesh(cfg: &SimConfig, size: Vec2) -> Scene {
    let (mut s, floor) = frame(size, marking(cfg));
    let gap = gap_for(floor);
    let st = network(cfg);
    let c = st.columns.max(1) as usize;
    let tiles = st.tiles as usize;
    let rows = tiles.div_ceil(c).max(1);
    let at = |t: usize| (t % c, t / c);
    let name_at = |t: usize| {
        let (x, y) = at(t);
        format!("({x},{y})")
    };
    let sides: Vec<Side> = st
        .mc_tiles
        .iter()
        .map(|&t| {
            let (x, y) = at(t as usize);
            mesh_side(x, y, c, rows)
        })
        .collect();
    let on = |sd: Side| sides.contains(&sd);
    let mc_w = (floor.width() * 0.05).clamp(26.0, 48.0);
    let mc_h = (floor.height() * 0.08).clamp(18.0, 40.0);
    // Opposite edges get the same margin, so the grid stays centred.
    let side_m = if on(Side::Left) || on(Side::Right) { mc_w + gap * 1.5 } else { 0.0 };
    let vert_m = if on(Side::Top) || on(Side::Bottom) { mc_h + gap * 1.5 } else { 0.0 };
    // Controllers behind the slices: a row along the bottom edge.
    let behind = st.mc_tiles.is_empty();
    let bottom_m = if behind { mc_h + gap * 1.5 } else { vert_m };
    let area = r(
        floor.left() + side_m,
        floor.top() + vert_m,
        floor.width() - 2.0 * side_m,
        floor.height() - vert_m - bottom_m,
    );
    // Channels right of and below each tile carry the links; the router
    // sits where they cross.
    // Half a channel before the first tiles balances the one after the
    // last.
    let rs = (area.width() / c as f32 * 0.1).min(area.height() / rows as f32 * 0.16).clamp(7.0, 13.0);
    let chw = rs + 6.0;
    let pitch = vec2((area.width() - chw * 0.5) / c as f32, (area.height() - chw * 0.5) / rows as f32);
    let (tw, th) = (pitch.x - chw, pitch.y - chw);
    let origin = area.min + vec2(chw * 0.5, chw * 0.5);
    let cell = |t: usize| {
        let (x, y) = at(t);
        r(origin.x + x as f32 * pitch.x, origin.y + y as f32 * pitch.y, tw, th)
    };
    let centre = |t: usize| {
        let cr = cell(t);
        pos2(cr.right() + chw * 0.5, cr.bottom() + chw * 0.5)
    };
    let mut l = Lay { s: &mut s, mini: false, gap };
    if behind {
        behind_mcs(&mut l, cfg, r(floor.left(), floor.bottom() - mc_h, floor.width(), mc_h), gap);
    }
    // The slice: a strip under the core, or beside it in a wide tile (the
    // core keeps the height for its miniature).
    let beside = tw > th * 2.2;
    let sh = if beside { (tw * 0.16).clamp(14.0, 40.0) } else { (th * 0.24).clamp(9.0, 22.0) };
    for t in 0..tiles {
        let cr = cell(t);
        let (core, slice) = on_router(&st, t);
        let (core_r, slice_r) = match (slice.is_some(), beside) {
            (false, _) => (cr, cr),
            (true, false) => (r(cr.left(), cr.top(), tw, th - sh - 2.0), r(cr.left(), cr.bottom() - sh, tw, sh)),
            (true, true) => (r(cr.left(), cr.top(), tw - sh - 2.0, th), r(cr.right() - sh, cr.top(), sh, th)),
        };
        if let Some(k) = core {
            tile_core(&mut l, cfg, k as u16, core_r, true);
        }
        if let Some(sl) = slice {
            slice_block(&mut l, cfg, sl, slice_r, beside);
        }
    }
    let routers: Vec<usize> = (0..tiles)
        .map(|t| {
            let rr = Rect::from_center_size(centre(t), vec2(rs, rs));
            l.add(
                Block::new(rr, "R", Kind::Logic, Probe::Router(t as u16))
                    .name(router_name(&st, t, &name_at(t)))
                    .label(Label::None),
            )
        })
        .collect();
    // Links: one wire per direction, side by side in the channel.
    let lane = (rs * 0.22).clamp(2.0, 3.0);
    let h = rs * 0.5;
    let link = |l: &mut Lay, from: usize, to: usize, idx: usize, pts: Vec<Pos2>| {
        let name = format!("Link {}: router {} to {}", st.link_name(idx), name_at(from), name_at(to));
        l.wire(routers[from], routers[to], pts, 1, Probe::NocLink(idx as u16), &name);
    };
    for t in 0..tiles {
        let (x, y) = at(t);
        let a = centre(t);
        if x + 1 < c {
            let b = centre(t + 1);
            link(&mut l, t, t + 1, 4 * t, vec![pos2(a.x + h, a.y - lane), pos2(b.x - h, a.y - lane)]);
            link(&mut l, t + 1, t, 4 * (t + 1) + 1, vec![pos2(b.x - h, a.y + lane), pos2(a.x + h, a.y + lane)]);
        }
        if y + 1 < rows {
            let b = centre(t + c);
            link(&mut l, t, t + c, 4 * t + 3, vec![pos2(a.x + lane, a.y + h), pos2(a.x + lane, b.y - h)]);
            link(&mut l, t + c, t, 4 * (t + c) + 2, vec![pos2(a.x - lane, b.y - h), pos2(a.x - lane, a.y + h)]);
        }
    }
    // Memory controllers, beside their routers on the die edge; their wire
    // runs in the router's channel.
    let die = floor;
    // Each controller centred on its router and large enough for its label,
    // then the ones on each edge packed apart within the die.
    let mut rects: Vec<Rect> = Vec::with_capacity(st.mc_tiles.len());
    for (i, &t) in st.mc_tiles.iter().enumerate() {
        let t = t as usize;
        let side = sides[i];
        let rc = centre(t);
        let group: Vec<usize> =
            (0..st.mc_tiles.len()).filter(|&j| st.mc_tiles[j] as usize == t && sides[j] == side).collect();
        let pos = group.iter().position(|&j| j == i).unwrap_or(0);
        // The controllers of one router share its pitch, clear of the next.
        let k = group.len() as f32;
        let share = |pitch: f32, most: f32, least: f32| ((pitch - 6.0 - 3.0 * (k - 1.0)) / k).min(most).max(least);
        rects.push(match side {
            Side::Left | Side::Right => {
                let sp = spread(rc.y, group.len(), share(pitch.y, 56.0, 34.0), f32::MIN, f32::MAX, 3.0)[pos];
                let x = if side == Side::Left { die.left() } else { die.right() - mc_w };
                r(x, sp.0, mc_w, sp.1)
            }
            Side::Top | Side::Bottom => {
                let sp = spread(rc.x, group.len(), share(pitch.x, 110.0, 40.0), f32::MIN, f32::MAX, 3.0)[pos];
                let y = if side == Side::Top { die.top() } else { die.bottom() - mc_h };
                r(sp.0, y, sp.1, mc_h)
            }
        });
    }
    for side in [Side::Left, Side::Right, Side::Top, Side::Bottom] {
        let on: Vec<usize> = (0..rects.len()).filter(|&i| sides[i] == side).collect();
        let vertical = matches!(side, Side::Left | Side::Right);
        let (lo, hi) = if vertical { (die.top(), die.bottom()) } else { (die.left(), die.right()) };
        let mut spans: Vec<(f32, f32)> = on
            .iter()
            .map(|&i| if vertical { (rects[i].top(), rects[i].height()) } else { (rects[i].left(), rects[i].width()) })
            .collect();
        pack(&mut spans, lo, hi, 3.0);
        for (&i, (start, len)) in on.iter().zip(spans) {
            let c = rects[i];
            rects[i] = if vertical { r(c.left(), start, c.width(), len) } else { r(start, c.top(), len, c.height()) };
        }
    }
    for (i, &t) in st.mc_tiles.iter().enumerate() {
        let t = t as usize;
        let side = sides[i];
        let rc = centre(t);
        let rect = rects[i];
        let mc = mc_block(&mut l, i, rect, side, &name_at(t));
        let mid = rect.center();
        let pts = match side {
            Side::Left | Side::Right => {
                let (x0, x1) = if side == Side::Left { (rect.right(), rc.x - h) } else { (rect.left(), rc.x + h) };
                if (mid.y - rc.y).abs() < 0.5 {
                    vec![pos2(x0, rc.y), pos2(x1, rc.y)]
                } else {
                    let xm = if side == Side::Left { x0 + gap * 0.6 } else { x0 - gap * 0.6 };
                    vec![pos2(x0, mid.y), pos2(xm, mid.y), pos2(xm, rc.y), pos2(x1, rc.y)]
                }
            }
            Side::Top | Side::Bottom => {
                let (y0, y1) = if side == Side::Top { (rect.bottom(), rc.y - h) } else { (rect.top(), rc.y + h) };
                if (mid.x - rc.x).abs() < 0.5 {
                    vec![pos2(rc.x, y0), pos2(rc.x, y1)]
                } else {
                    let ym = if side == Side::Top { y0 + gap * 0.6 } else { y0 - gap * 0.6 };
                    vec![pos2(mid.x, y0), pos2(mid.x, ym), pos2(rc.x, ym), pos2(rc.x, y1)]
                }
            }
        };
        l.wire(mc, routers[t], pts, 2, Probe::DramChannel(i as u16), &format!("Memory traffic, channel {i}"));
    }
    s
}

/// Where each of `n` ring stops sits: its side and its tile rectangle,
/// clockwise from the top-left corner (top row left to right, right column
/// down, bottom row right to left, left column up).
fn ring_slots(floor: Rect, n: usize, gap: f32) -> (Vec<(Side, Rect)>, Rect) {
    let (w, h) = (floor.width(), floor.height());
    // Stops on the left and right columns in proportion to the room there;
    // the bands are as deep as their tiles are wide (twice, at most), so
    // many stops make small square tiles rather than thin slivers.
    let split = |d: f32| {
        let (bw, bh) = ((w - 2.0 * d).max(1.0), (h - 2.0 * d).max(1.0));
        let v = if n <= 5 { 0 } else { ((n as f32 * bh / (2.0 * (bw + bh))).round() as usize).min((n - 2) / 2) };
        let top = (n - 2 * v).div_ceil(2);
        (v, top, bw / top.max(1) as f32)
    };
    let mut td = h * 0.27;
    let (mut v, mut top, tw) = split(td);
    if n > 5 {
        td = (tw * 1.8).clamp(36.0, h * 0.3);
        (v, top, _) = split(td);
    } else {
        td = (h * 0.36).clamp(30.0, 220.0);
    }
    let bottom = n - 2 * v - top;
    let sw = if v > 0 { td } else { 0.0 };
    let side_gap = if v > 0 { gap * 2.0 } else { 0.0 };
    let band = |y: f32| r(floor.left() + sw + side_gap, y, w - 2.0 * (sw + side_gap), td);
    let col = |x: f32| r(x, floor.top() + td + gap * 2.0, sw, h - 2.0 * (td + gap * 2.0));
    let mut out = Vec::with_capacity(n);
    out.extend(cells(band(floor.top()), top, gap * 1.5, true).into_iter().map(|c| (Side::Top, c)));
    if v > 0 {
        out.extend(cells(col(floor.right() - sw), v, gap * 1.5, false).into_iter().map(|c| (Side::Right, c)));
    }
    if bottom > 0 {
        let mut b = cells(band(floor.bottom() - td), bottom, gap * 1.5, true);
        b.reverse();
        out.extend(b.into_iter().map(|c| (Side::Bottom, c)));
    }
    if v > 0 {
        let mut c = cells(col(floor.left()), v, gap * 1.5, false);
        c.reverse();
        out.extend(c.into_iter().map(|c| (Side::Left, c)));
    }
    // The track runs inside the stops.
    let inset = gap * 1.6;
    let track = Rect::from_min_max(
        pos2(floor.left() + sw + side_gap * 0.5 + if v > 0 { inset } else { gap * 0.5 }, floor.top() + td + inset),
        pos2(floor.right() - sw - side_gap * 0.5 - if v > 0 { inset } else { gap * 0.5 }, floor.bottom() - td - inset),
    );
    (out, track)
}

/// Offset a Manhattan polyline sideways by `d` (to the right of travel in
/// screen coordinates: inside a clockwise loop).
fn offset_path(pts: &[Pos2], d: f32) -> Vec<Pos2> {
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
                normal(pts[i - 1], pts[i]) + normal(pts[i], pts[i + 1])
            };
            pts[i] + nv * d
        })
        .collect()
}

/// Shorten a polyline by `d` at both ends (to stop at the routers' edges).
fn trim(pts: &mut [Pos2], d: f32) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    for (a, b) in [(0, 1), (n - 1, n - 2)] {
        let v = pts[b] - pts[a];
        if v.length() > d * 2.0 + 1.0 {
            pts[a] += v.normalized() * d;
        }
    }
}

/// A ring: its stops around a loop in the engine's order, each tile with
/// its core and slice, two links (one each way) between neighbours.
pub fn ring(cfg: &SimConfig, size: Vec2) -> Scene {
    let (mut s, floor) = frame(size, marking(cfg));
    let gap = gap_for(floor);
    let st = network(cfg);
    let n = (st.tiles as usize).max(1);
    let (slots, track) = ring_slots(floor, n, gap);
    let mut l = Lay { s: &mut s, mini: false, gap };
    // Each stop's router on the track, facing the middle of its tile.
    let stop = |t: usize| {
        let (side, c) = slots[t];
        match side {
            Side::Top => pos2(c.center().x, track.top()),
            Side::Bottom => pos2(c.center().x, track.bottom()),
            Side::Left => pos2(track.left(), c.center().y),
            Side::Right => pos2(track.right(), c.center().y),
        }
    };
    // Routers as large as the closest pair of neighbours allows.
    let closest = (0..n)
        .filter(|_| n > 1)
        .map(|t| {
            let d = stop((t + 1) % n) - stop(t);
            d.x.abs().max(d.y.abs())
        })
        .fold(f32::MAX, f32::min);
    let rs = (closest * 0.6).clamp(4.0, 10.0);
    for (t, &(side, c)) in slots.iter().enumerate() {
        let (core, slice) = on_router(&st, t);
        let vertical = matches!(side, Side::Left | Side::Right);
        let depth = if vertical { c.width() } else { c.height() };
        let sd = if slice.is_some() { (depth * 0.22).clamp(9.0, 22.0) } else { 0.0 };
        let (core_r, slice_r) = match side {
            Side::Top => {
                (r(c.left(), c.top(), c.width(), c.height() - sd - 2.0), r(c.left(), c.bottom() - sd, c.width(), sd))
            }
            Side::Bottom => {
                (r(c.left(), c.top() + sd + 2.0, c.width(), c.height() - sd - 2.0), r(c.left(), c.top(), c.width(), sd))
            }
            Side::Left => {
                (r(c.left(), c.top(), c.width() - sd - 2.0, c.height()), r(c.right() - sd, c.top(), sd, c.height()))
            }
            Side::Right => (
                r(c.left() + sd + 2.0, c.top(), c.width() - sd - 2.0, c.height()),
                r(c.left(), c.top(), sd, c.height()),
            ),
        };
        if let Some(k) = core {
            tile_core(&mut l, cfg, k as u16, core_r, side != Side::Bottom);
        }
        if let Some(sl) = slice {
            slice_block(&mut l, cfg, sl, slice_r, vertical);
        }
    }
    // The aggregate: the whole ring's utilization, in the middle (above
    // the controllers behind the slices, if any).
    let mid_w = (track.width() * 0.4).clamp(60.0, 240.0);
    let mid_h = (track.height() * 0.22).clamp(16.0, 30.0);
    let behind = st.mc_tiles.is_empty();
    let mid_c = if behind { track.center() - vec2(0.0, mid_h * 0.75) } else { track.center() };
    let mid = Rect::from_center_size(mid_c, vec2(mid_w, mid_h));
    if behind {
        let band = Rect::from_center_size(
            track.center() + vec2(0.0, mid_h * 0.75),
            vec2((track.width() - 40.0).max(20.0), mid_h.min(track.height() * 0.25)),
        );
        behind_mcs(&mut l, cfg, band, gap);
    }
    if track.width() > mid_w + 40.0 && track.height() > mid.height() + 60.0 {
        l.add(
            Block::new(mid, "Ring interconnect", Kind::Port, Probe::Noc)
                .sub(format!("{n} stops"))
                .name(format!("Ring interconnect: {n} stops, two links between neighbours (one each way)"))
                .label(if mid.width() >= 110.0 { Label::Title } else { Label::None }),
        );
    }
    let routers: Vec<usize> = (0..n)
        .map(|t| {
            let rr = Rect::from_center_size(stop(t), vec2(rs, rs));
            l.add(
                Block::new(rr, "R", Kind::Logic, Probe::Router(t as u16))
                    .name(router_name(&st, t, &format!("{t}")))
                    .label(Label::None),
            )
        })
        .collect();
    // The corner after each side, walking clockwise.
    let corner = |sd: Side| match sd {
        Side::Top => track.right_top(),
        Side::Right => track.right_bottom(),
        Side::Bottom => track.left_bottom(),
        Side::Left => track.left_top(),
    };
    let next_side = |sd: Side| match sd {
        Side::Top => Side::Right,
        Side::Right => Side::Bottom,
        Side::Bottom => Side::Left,
        Side::Left => Side::Top,
    };
    let lane = (rs * 0.25).clamp(1.5, 2.5);
    for t in 0..n {
        if n < 2 {
            break;
        }
        let u = (t + 1) % n;
        // Centre line from stop t clockwise to stop u, through the corners.
        let mut pts = vec![stop(t)];
        let (mut sd, end) = (slots[t].0, slots[u].0);
        while sd != end {
            pts.push(corner(sd));
            sd = next_side(sd);
        }
        pts.push(stop(u));
        pts.dedup_by(|a, b| (*a - *b).length() < 0.01);
        if pts.len() < 2 {
            continue;
        }
        trim(&mut pts, rs * 0.5);
        let cw = offset_path(&pts, lane);
        let mut back = pts.clone();
        back.reverse();
        let ccw = offset_path(&back, lane);
        let nm = |l: usize, a: usize, b: usize| format!("Link {}: stop {a} to {b}", st.link_name(l));
        l.wire(routers[t], routers[u], cw, 1, Probe::NocLink(t as u16), &nm(t, t, u));
        let ci = n + u;
        l.wire(routers[u], routers[t], ccw, 1, Probe::NocLink(ci as u16), &nm(ci, u, t));
    }
    // Memory controllers inside the loop, beside their stop's router.
    let (mw, mh) = (34.0f32.min(track.width() * 0.2), 22.0f32.min(track.height() * 0.2));
    for (i, &t) in st.mc_tiles.iter().enumerate() {
        let t = t as usize;
        let Some(&(side, _)) = slots.get(t) else { continue };
        let p = stop(t);
        let group: Vec<usize> = (0..st.mc_tiles.len()).filter(|&j| st.mc_tiles[j] as usize == t).collect();
        let pos = group.iter().position(|&j| j == i).unwrap_or(0);
        let off = gap + rs * 0.5 + lane + 2.0;
        let (rect, mside) = match side {
            Side::Top | Side::Bottom => {
                // Clear of the side columns' routers at the corners.
                let (lo, hi) = (track.left() + off, track.right() - off);
                let sp = spread(p.x, group.len(), mw * 1.4, lo, hi, 3.0)[pos];
                let y = if side == Side::Top { track.top() + off } else { track.bottom() - off - mh };
                (r(sp.0, y, sp.1, mh), Side::Top)
            }
            Side::Left | Side::Right => {
                let (lo, hi) = (track.top() + off + mh, track.bottom() - off - mh);
                let sp = spread(p.y, group.len(), mh * 1.6, lo, hi.max(lo + mh), 3.0)[pos];
                let x = if side == Side::Left { track.left() + off } else { track.right() - off - mw };
                (r(x, sp.0, mw, sp.1), Side::Left)
            }
        };
        let mc = mc_block(&mut l, i, rect, mside, &format!("{t}"));
        let c = rect.center();
        let h = rs * 0.5;
        let pts = match side {
            Side::Top => vec![pos2(c.x, rect.top()), pos2(c.x, p.y + h + 1.0)],
            Side::Bottom => vec![pos2(c.x, rect.bottom()), pos2(c.x, p.y - h - 1.0)],
            Side::Left => vec![pos2(rect.left(), c.y), pos2(p.x + h + 1.0, c.y)],
            Side::Right => vec![pos2(rect.right(), c.y), pos2(p.x - h - 1.0, c.y)],
        };
        // A controller beside the router (not facing it) joins the router
        // through a jog.
        let pts = match side {
            Side::Top | Side::Bottom if (c.x - p.x).abs() > 0.5 => {
                let ym = (pts[0].y + pts[1].y) * 0.5;
                vec![pts[0], pos2(c.x, ym), pos2(p.x, ym), pos2(p.x, pts[1].y)]
            }
            Side::Left | Side::Right if (c.y - p.y).abs() > 0.5 => {
                let xm = (pts[0].x + pts[1].x) * 0.5;
                vec![pts[0], pos2(xm, c.y), pos2(xm, p.y), pos2(pts[1].x, p.y)]
            }
            _ => pts,
        };
        l.wire(mc, routers[t], pts, 2, Probe::DramChannel(i as u16), &format!("Memory traffic, channel {i}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::layout_cpu::tests::check_scene;
    use crate::arch::layout_cpu::{build, CpuView};
    use simpipe_core::config::preset;
    use simpipe_core::mem::noc::{McPlacement, Topology};

    fn cfg(cores: u32, topo: Topology, mc: McPlacement, ch: u32, cols: u32, slices: u32) -> SimConfig {
        let mut c = preset("ooo-medium").unwrap();
        c.cores = cores;
        c.sim.multithreaded = true;
        c.mem.noc.topology = topo;
        c.mem.noc.mc_placement = mc;
        c.mem.noc.mesh_columns = cols;
        c.mem.noc.l3_slices = slices;
        c.mem.dram.channels = ch;
        c
    }

    /// The router a block (router or memory controller) is drawn for.
    fn router_of(s: &Scene, i: usize) -> Option<u16> {
        match s.blocks[i].probe {
            Probe::Router(t) => Some(t),
            _ => None,
        }
    }

    #[test]
    fn networks_are_drawn_as_the_engine_places_them() {
        let sizes = [vec2(1500.0, 760.0), vec2(1200.0, 640.0), vec2(880.0, 520.0), vec2(1100.0, 560.0)];
        let mut cases = Vec::new();
        for mc in [McPlacement::None, McPlacement::Corners, McPlacement::Edges] {
            for ch in [1u32, 2, 4, 6, 8] {
                cases.push(cfg(16, Topology::Mesh, mc, ch, 0, 0));
                cases.push(cfg(32, Topology::Mesh, mc, ch, 6, 0));
                cases.push(cfg(16, Topology::Mesh, mc, ch, 3, 8));
                cases.push(cfg(6, Topology::Mesh, mc, ch, 4, 3));
                cases.push(cfg(64, Topology::Mesh, mc, ch, 0, 0));
                cases.push(cfg(5, Topology::Mesh, mc, ch, 5, 0));
                cases.push(cfg(4, Topology::Ring, mc, ch, 0, 0));
                cases.push(cfg(8, Topology::Ring, mc, ch, 0, 4));
                cases.push(cfg(3, Topology::Ring, mc, ch, 0, 0));
                cases.push(cfg(2, Topology::Ring, mc, ch, 0, 0));
                cases.push(cfg(64, Topology::Ring, mc, ch, 0, 0));
                cases.push(cfg(12, Topology::Ring, mc, ch, 0, 16));
            }
        }
        for c in &cases {
            let st = network(c);
            for size in sizes {
                let what = format!(
                    "{} cores {:?} {:?} {}ch cols {} slices {} {size:?}",
                    c.cores,
                    c.mem.noc.topology,
                    c.mem.noc.mc_placement,
                    c.mem.dram.channels,
                    c.mem.noc.mesh_columns,
                    c.mem.noc.l3_slices
                );
                let s = build(c, CpuView::Chip, size);
                check_scene(&s, &what);
                // Every router, once.
                let routers: Vec<usize> = (0..s.blocks.len()).filter(|&i| router_of(&s, i).is_some()).collect();
                assert_eq!(routers.len(), st.tiles as usize, "{what}: routers");
                // Every real link exactly once, between its two routers.
                let mut seen = vec![0u32; st.link_flits.len()];
                for w in &s.wires {
                    if let Probe::NocLink(l) = w.probe {
                        seen[l as usize] += 1;
                        let (a, b) = (router_of(&s, w.from), router_of(&s, w.to));
                        assert!(a.is_some() && b.is_some() && a != b, "{what}: link {l} ends");
                    }
                }
                assert_eq!(seen.iter().filter(|&&k| k == 1).count(), st.real_links(), "{what}: links drawn");
                assert!(seen.iter().all(|&k| k <= 1), "{what}: a link drawn twice");
                // Each memory controller is wired to the router the engine
                // puts it on, and drawn next to it.
                for (i, &t) in st.mc_tiles.iter().enumerate() {
                    let mc = s
                        .blocks
                        .iter()
                        .position(|b| b.probe == Probe::DramChannel(i as u16))
                        .unwrap_or_else(|| panic!("{what}: MC{i}"));
                    let w = s
                        .wires
                        .iter()
                        .find(|w| w.from == mc && w.probe == Probe::DramChannel(i as u16))
                        .unwrap_or_else(|| panic!("{what}: MC{i} wire"));
                    assert_eq!(router_of(&s, w.to), Some(t as u16), "{what}: MC{i} router");
                    // Labelled, with room for the label, and its router named.
                    let b = &s.blocks[mc];
                    let (along, across) =
                        if b.vertical { (b.rect.height(), b.rect.width()) } else { (b.rect.width(), b.rect.height()) };
                    assert!(
                        b.label != Label::None && b.title == format!("MC{i}") && along >= 30.0 && across >= 12.0,
                        "{what}: MC{i} unlabelled ({:?}, {:?})",
                        b.label,
                        b.rect
                    );
                    assert!(b.name.contains("router"), "{what}: MC{i} tooltip");
                    let rr = s.blocks[w.to].rect;
                    let d = s.blocks[mc].rect.center() - rr.center();
                    let reach = if c.mem.noc.topology == Topology::Mesh { 0.5 } else { 0.3 };
                    assert!(
                        d.x.abs() < s.die.width() * reach && d.y.abs() < s.die.height() * reach,
                        "{what}: MC{i} far from its router"
                    );
                }
                // Controllers behind the slices are labelled too.
                if st.mc_tiles.is_empty() {
                    for b in s.blocks.iter().filter(|b| matches!(b.probe, Probe::DramChannel(_))) {
                        assert!(b.label != Label::None && b.rect.width() >= 34.0, "{what}: {} unlabelled", b.title);
                    }
                }
                // Cores and slices: one block each, on their router's tile.
                for k in 0..c.cores as u16 {
                    assert_eq!(s.blocks.iter().filter(|b| b.probe == Probe::Core(k)).count(), 1, "{what}: core {k}");
                }
                for sl in 0..st.slice_tiles.len() as u16 {
                    assert_eq!(
                        s.blocks.iter().filter(|b| b.probe == Probe::L3Slice(sl)).count(),
                        1,
                        "{what}: slice {sl}"
                    );
                }
            }
        }
    }

    #[test]
    fn mesh_tiles_follow_the_engines_grid() {
        let c = cfg(32, Topology::Mesh, McPlacement::Corners, 4, 6, 0);
        let st = network(&c);
        assert_eq!((st.columns, st.tiles), (6, 36));
        let s = build(&c, CpuView::Chip, vec2(1500.0, 760.0));
        let centre = |t: u16| s.blocks.iter().find(|b| b.probe == Probe::Router(t)).unwrap().rect.center();
        // Routers in a row share a y, in a column an x; four routers carry
        // no core (32 cores on 36 routers).
        for y in 0..6u16 {
            for x in 0..6u16 {
                let p = centre(y * 6 + x);
                assert!((p.y - centre(y * 6).y).abs() < 0.01 && (p.x - centre(x).x).abs() < 0.01);
            }
        }
        assert!(centre(1).x > centre(0).x && centre(6).y > centre(0).y);
        // The memory controllers at the corners: MC0 top-left, MC1
        // bottom-right, MC2 top-right, MC3 bottom-left.
        let mc = |i: u16| s.blocks.iter().find(|b| b.probe == Probe::DramChannel(i)).unwrap().rect.center();
        assert!(mc(0).x < centre(1).x && mc(0).y < centre(6).y);
        assert!(mc(1).x > centre(34).x && mc(1).y > centre(29).y);
        assert!(mc(2).x > centre(4).x && mc(2).y < centre(6).y);
        assert!(mc(3).x < centre(31).x && mc(3).y > centre(24).y);
    }

    #[test]
    fn ring_stops_go_round_in_order() {
        // (Two stops face each other: no way round to check.)
        for n in [3u32, 4, 8, 16, 64] {
            let c = cfg(n, Topology::Ring, McPlacement::Edges, 2, 0, 0);
            let s = build(&c, CpuView::Chip, vec2(1400.0, 700.0));
            let centre: Vec<Pos2> = (0..n as u16)
                .map(|t| s.blocks.iter().find(|b| b.probe == Probe::Router(t)).unwrap().rect.center())
                .collect();
            let mid = s.die.center();
            // The stops turn one way round the middle (clockwise on screen):
            // the angle advances, wrapping once.
            let ang: Vec<f32> = centre.iter().map(|p| (p.y - mid.y).atan2(p.x - mid.x)).collect();
            let mut turns = 0.0;
            for t in 0..n as usize {
                let mut d = ang[(t + 1) % n as usize] - ang[t];
                if d < -std::f32::consts::PI {
                    d += 2.0 * std::f32::consts::PI;
                }
                if d > std::f32::consts::PI {
                    d -= 2.0 * std::f32::consts::PI;
                }
                assert!(d >= -1e-3, "{n} stops: stop {t} goes backwards");
                turns += d;
            }
            assert!((turns - 2.0 * std::f32::consts::PI).abs() < 0.05, "{n} stops: {turns}");
        }
    }
}
