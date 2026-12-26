//! Orthogonal connectors between adjacent bands.
//!
//! A link leaves the bottom edge of its source, runs down into the gutter
//! below the band, across on a horizontal track, and down to the top edge of
//! its target. Ports are spread along the edges so no two links share one,
//! near-straight links are straightened, and horizontal tracks are assigned
//! so that no two horizontal runs overlap and links that keep their order
//! (as every band's links do) never cross: of two overlapping runs to the
//! right, the one further right runs higher, and the mirror image to the
//! left.

use super::layout::Rect;
use super::model::Kind;

/// A link of a gutter, with the rectangles of its ends.
#[derive(Clone, Debug)]
pub struct GutterLink {
    pub from: Rect,
    pub to: Rect,
    /// The link meets the target, or leaves the source, at its centre (a
    /// ring stop).
    pub to_center: bool,
    pub from_center: bool,
    pub bytes_per_cycle: f64,
    pub kind: Kind,
}

/// The horizontal course of a routed link.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Course {
    pub x_from: f64,
    pub x_to: f64,
    /// Track of the horizontal run (None: a straight vertical).
    pub track: Option<usize>,
}

/// A drawn connector.
#[derive(Clone, Debug, PartialEq)]
pub struct Wire {
    pub pts: Vec<(f64, f64)>,
    pub width: f64,
    pub kind: Kind,
}

/// Line width for a link carrying `bpc` bytes per cycle: ∝ log2.
pub fn line_width(bpc: f64) -> f64 {
    super::layout::r((0.8 + 0.4 * bpc.max(1.0).log2()).clamp(1.0, 4.0) * 2.0) / 2.0
}

const INSET: f64 = 10.0;
const MIN_SEP: f64 = 9.0;

/// Ports along an edge `[x0, x0 + w]` for wanted positions `want` (indices
/// into the caller's links, in order): the wanted positions when they are at
/// least `MIN_SEP` apart, else evenly spread in the order of `want`.
fn ports(rect: &Rect, want: &[(usize, f64)]) -> Vec<(usize, f64)> {
    let lo = rect.x + INSET.min(rect.w / 2.0);
    let hi = rect.right() - INSET.min(rect.w / 2.0);
    // A small block takes a link that comes from aside at its centre.
    let aside = |x: f64| rect.w < 160.0 && (x < lo || x > hi);
    let mut v: Vec<(usize, f64)> =
        want.iter().map(|&(i, x)| (i, if aside(x) { super::layout::r(rect.cx()) } else { x.clamp(lo, hi) })).collect();
    v.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let apart = v.windows(2).all(|p| p[1].1 - p[0].1 >= MIN_SEP);
    if apart {
        return v;
    }
    let m = v.len() as f64;
    v.iter().enumerate().map(|(k, &(i, _))| (i, super::layout::r(rect.x + (k as f64 + 0.5) * rect.w / m))).collect()
}

/// Group link indices by an end rectangle (links to the same block share
/// its edge).
fn by_rect(links: &[GutterLink], end: impl Fn(&GutterLink) -> Rect) -> Vec<(Rect, Vec<usize>)> {
    let mut groups: Vec<(Rect, Vec<usize>)> = Vec::new();
    for (i, l) in links.iter().enumerate() {
        let r = end(l);
        match groups.iter_mut().find(|(g, _)| *g == r) {
            Some((_, v)) => v.push(i),
            None => groups.push((r, vec![i])),
        }
    }
    groups
}

/// Route the links of one gutter: their courses and the number of tracks.
pub fn route(links: &[GutterLink]) -> (Vec<Course>, usize) {
    let n = links.len();
    let mut xf = vec![0.0; n];
    let mut xt = vec![0.0; n];
    // A source port goes straight down when its target lies below the
    // source's centre, else it aims at the target's centre; target ports
    // aim at the source ports.
    for (rect, idx) in by_rect(links, |l| l.from) {
        let want: Vec<(usize, f64)> = idx
            .iter()
            .map(|&i| {
                let to = &links[i].to;
                let x = if links[i].from_center || (rect.cx() >= to.x && rect.cx() <= to.right()) {
                    rect.cx()
                } else {
                    to.cx()
                };
                (i, x)
            })
            .collect();
        for (i, x) in ports(&rect, &want) {
            xf[i] = x;
        }
    }
    for (rect, idx) in by_rect(links, |l| l.to) {
        let want: Vec<(usize, f64)> =
            idx.iter().map(|&i| (i, if links[i].to_center { rect.cx() } else { xf[i] })).collect();
        for (i, x) in ports(&rect, &want) {
            xt[i] = x;
        }
    }
    // Straighten small jogs (two verticals a few pixels apart) by moving an
    // end along its edge, when that stays clear of the edge's other ports.
    let clear = |xs: &[f64], same: &dyn Fn(usize) -> bool, i: usize, x: f64| {
        (0..n).all(|j| j == i || !same(j) || (xs[j] - x).abs() >= MIN_SEP)
    };
    for i in 0..n {
        let d = (xf[i] - xt[i]).abs();
        if d <= 0.5 || d >= 2.0 * MIN_SEP {
            continue;
        }
        let (f, t) = (links[i].from, links[i].to);
        let inside = |r: &Rect, x: f64| x >= r.x + INSET.min(r.w / 2.0) && x <= r.right() - INSET.min(r.w / 2.0);
        if !links[i].to_center && inside(&t, xf[i]) && clear(&xt, &|j| links[j].to == t, i, xf[i]) {
            xt[i] = xf[i];
        } else if !links[i].from_center && inside(&f, xt[i]) && clear(&xf, &|j| links[j].from == f, i, xt[i]) {
            xf[i] = xt[i];
        }
    }
    // Links that share an end keep the order of their other ends, so they
    // never cross each other.
    for (_, idx) in by_rect(links, |l| l.from) {
        let mut xs: Vec<f64> = idx.iter().map(|&i| xf[i]).collect();
        xs.sort_by(f64::total_cmp);
        let mut order = idx.clone();
        order.sort_by(|&a, &b| xt[a].total_cmp(&xt[b]).then(a.cmp(&b)));
        for (k, i) in order.into_iter().enumerate() {
            xf[i] = xs[k];
        }
    }
    for (_, idx) in by_rect(links, |l| l.to) {
        let mut xs: Vec<f64> = idx.iter().map(|&i| xt[i]).collect();
        xs.sort_by(f64::total_cmp);
        let mut order = idx.clone();
        order.sort_by(|&a, &b| xf[a].total_cmp(&xf[b]).then(a.cmp(&b)));
        for (k, i) in order.into_iter().enumerate() {
            xt[i] = xs[k];
        }
    }
    // A target port right below another link's source port would run along
    // it: move it aside, towards its own source, within its target.
    for i in 0..n {
        for j in 0..n {
            if i == j || (xt[i] - xf[j]).abs() >= MIN_SEP {
                continue;
            }
            let t = links[i].to;
            let (lo, hi) = (t.x + INSET.min(t.w / 2.0), t.right() - INSET.min(t.w / 2.0));
            let dir = if xf[i] < xf[j] { -1.0 } else { 1.0 };
            for cand in [xf[j] + dir * MIN_SEP, xf[j] - dir * MIN_SEP] {
                let ok = cand >= lo
                    && cand <= hi
                    && (0..n).all(|k| k == i || ((xt[k] - cand).abs() >= MIN_SEP && (xf[k] - cand).abs() >= MIN_SEP));
                if ok && !links[i].to_center {
                    xt[i] = super::layout::r(cand);
                    break;
                }
            }
        }
    }
    // (Again, after the moves.)
    for (_, idx) in by_rect(links, |l| l.from) {
        let mut xs: Vec<f64> = idx.iter().map(|&i| xf[i]).collect();
        xs.sort_by(f64::total_cmp);
        let mut order = idx.clone();
        order.sort_by(|&a, &b| xt[a].total_cmp(&xt[b]).then(a.cmp(&b)));
        for (k, i) in order.into_iter().enumerate() {
            xf[i] = xs[k];
        }
    }
    for (_, idx) in by_rect(links, |l| l.to) {
        let mut xs: Vec<f64> = idx.iter().map(|&i| xt[i]).collect();
        xs.sort_by(f64::total_cmp);
        let mut order = idx.clone();
        order.sort_by(|&a, &b| xf[a].total_cmp(&xf[b]).then(a.cmp(&b)));
        for (k, i) in order.into_iter().enumerate() {
            xt[i] = xs[k];
        }
    }
    // Tracks: runs to the right from the rightmost, runs to the left from
    // the leftmost, each on the first track where it overlaps nothing.
    let mut right: Vec<usize> = (0..n).filter(|&i| xt[i] - xf[i] > 0.5).collect();
    let mut left: Vec<usize> = (0..n).filter(|&i| xf[i] - xt[i] > 0.5).collect();
    right.sort_by(|&a, &b| xf[b].total_cmp(&xf[a]).then(b.cmp(&a)));
    left.sort_by(|&a, &b| xf[a].total_cmp(&xf[b]).then(a.cmp(&b)));
    let span = |i: usize| (xf[i].min(xt[i]), xf[i].max(xt[i]));
    // Each group on its own tracks, in its order: a run goes below every
    // earlier run it overlaps, on the first free track there.
    let place = |group: &[usize], track: &mut Vec<Option<usize>>| -> usize {
        let mut tracks: Vec<Vec<(f64, f64)>> = Vec::new();
        for &i in group {
            let (lo, hi) = span(i);
            let apart = |a: f64, b: f64| hi + MIN_SEP <= a || b + MIN_SEP <= lo;
            let below = tracks
                .iter()
                .enumerate()
                .filter(|(_, t)| t.iter().any(|&(a, b)| !apart(a, b)))
                .map(|(k, _)| k + 1)
                .max()
                .unwrap_or(0);
            let k =
                (below..tracks.len()).find(|&k| tracks[k].iter().all(|&(a, b)| apart(a, b))).unwrap_or(tracks.len());
            if k == tracks.len() {
                tracks.push(Vec::new());
            }
            tracks[k].push((lo, hi));
            track[i] = Some(k);
        }
        tracks.len()
    };
    let mut track = vec![None; n];
    let nr = place(&right, &mut track);
    let nl = place(&left, &mut track);
    // The groups share tracks unless they overlap; then the runs to the
    // left go below.
    let overlap = right.iter().any(|&a| {
        let (a0, a1) = span(a);
        left.iter().any(|&b| {
            let (b0, b1) = span(b);
            a1 + MIN_SEP > b0 && b1 + MIN_SEP > a0
        })
    });
    if overlap {
        for &i in &left {
            track[i] = track[i].map(|k| k + nr);
        }
    }
    let tracks: Vec<()> = vec![(); if overlap { nr + nl } else { nr.max(nl) }];
    let ends = tracks;
    let courses = (0..n).map(|i| Course { x_from: xf[i], x_to: xt[i], track: track[i] }).collect();
    (courses, ends.len())
}

/// Height of a gutter with `tracks` horizontal tracks.
pub fn gutter_height(tracks: usize) -> f64 {
    (14.0 * (tracks + 1) as f64 + 8.0).max(34.0)
}

/// The points of a routed link, once the gutter's vertical position is known.
pub fn wire(l: &GutterLink, c: &Course, gutter_top: f64, gutter_h: f64, tracks: usize) -> Wire {
    let (y0, y1) = (l.from.bottom(), l.to.y);
    let pts = match c.track {
        None => vec![(c.x_from, y0), (c.x_from, y1)],
        Some(k) => {
            let ty = super::layout::r(gutter_top + gutter_h * (k + 1) as f64 / (tracks + 1) as f64);
            vec![(c.x_from, y0), (c.x_from, ty), (c.x_to, ty), (c.x_to, y1)]
        }
    };
    Wire { pts, width: line_width(l.bytes_per_cycle), kind: l.kind }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gl(from: Rect, to: Rect) -> GutterLink {
        GutterLink { from, to, to_center: false, from_center: false, bytes_per_cycle: 64.0, kind: Kind::Memory }
    }

    #[test]
    fn straight_when_aligned() {
        let a = Rect::new(0.0, 0.0, 100.0, 50.0);
        let b = Rect::new(0.0, 80.0, 100.0, 50.0);
        let (c, t) = route(&[gl(a, b)]);
        assert_eq!(t, 0);
        assert_eq!(c[0].x_from, c[0].x_to);
    }

    #[test]
    fn fan_out_spreads_ports_and_tracks_never_overlap() {
        // One wide source above four narrow, offset targets.
        let src = Rect::new(0.0, 0.0, 400.0, 40.0);
        let links: Vec<GutterLink> =
            (0..4).map(|k| gl(src, Rect::new(500.0 + 60.0 * k as f64, 100.0, 50.0, 30.0))).collect();
        let (c, t) = route(&links);
        assert!(t >= 1);
        // Distinct source ports.
        let mut xs: Vec<f64> = c.iter().map(|c| c.x_from).collect();
        xs.dedup();
        assert_eq!(xs.len(), 4);
        // Runs on one track are disjoint.
        for i in 0..c.len() {
            for j in i + 1..c.len() {
                if c[i].track.is_some() && c[i].track == c[j].track {
                    let (a0, a1) = (c[i].x_from.min(c[i].x_to), c[i].x_from.max(c[i].x_to));
                    let (b0, b1) = (c[j].x_from.min(c[j].x_to), c[j].x_from.max(c[j].x_to));
                    assert!(a1 + MIN_SEP <= b0 || b1 + MIN_SEP <= a0, "overlap {i} {j}");
                }
            }
        }
    }

    #[test]
    fn widths_follow_log2() {
        assert!(line_width(8.0) < line_width(64.0));
        assert_eq!(line_width(1.0), 1.0);
        assert_eq!(line_width(1e9), 4.0);
    }
}
