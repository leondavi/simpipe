//! Deterministic layout of a block tree: widths are handed down, heights
//! come back up, and every coordinate is rounded to half a pixel.

use super::model::{Arrange, Block, Shape};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub fn new(x: f64, y: f64, w: f64, h: f64) -> Rect {
        Rect { x, y, w, h }
    }
    pub fn right(&self) -> f64 {
        self.x + self.w
    }
    pub fn bottom(&self) -> f64 {
        self.y + self.h
    }
    pub fn cx(&self) -> f64 {
        self.x + self.w / 2.0
    }
    /// `o` lies inside this rectangle (edges may touch).
    #[cfg(test)]
    pub fn contains(&self, o: &Rect) -> bool {
        o.x >= self.x - 1e-6
            && o.y >= self.y - 1e-6
            && o.right() <= self.right() + 1e-6
            && o.bottom() <= self.bottom() + 1e-6
    }
    /// The interiors intersect.
    #[cfg(test)]
    pub fn overlaps(&self, o: &Rect) -> bool {
        self.x < o.right() - 1e-6
            && o.x < self.right() - 1e-6
            && self.y < o.bottom() - 1e-6
            && o.y < self.bottom() - 1e-6
    }
    pub fn shifted(&self, dx: f64, dy: f64) -> Rect {
        Rect::new(self.x + dx, self.y + dy, self.w, self.h)
    }
}

/// Round to half a pixel.
pub fn r(x: f64) -> f64 {
    (x * 2.0).round() / 2.0
}

/// A placed block.
#[derive(Clone, Debug)]
pub struct Node<'a> {
    pub block: &'a Block,
    pub rect: Rect,
    pub children: Vec<Node<'a>>,
}

impl<'a> Node<'a> {
    #[cfg(test)]
    pub fn walk<'s>(&'s self, out: &mut Vec<&'s Node<'a>>) {
        out.push(self);
        for c in &self.children {
            c.walk(out);
        }
    }

    pub fn shift(&mut self, dx: f64, dy: f64) {
        self.rect = self.rect.shifted(dx, dy);
        for c in self.children.iter_mut() {
            c.shift(dx, dy);
        }
    }

    pub fn find(&self, id: &str) -> Option<&Node<'a>> {
        if self.block.id == id {
            return Some(self);
        }
        self.children.iter().find_map(|c| c.find(id))
    }
}

/// Split `total` among items with widths ∝ sqrt(weight), each at least its
/// minimum and at most its maximum, with `gap` between them. When the
/// minimums don't fit, they are scaled down together; when every item is at
/// its maximum, the widths add up to less than `total`.
pub fn distribute(total: f64, weights: &[f64], mins: &[f64], maxs: &[f64], gap: f64) -> Vec<f64> {
    let n = weights.len();
    if n == 0 {
        return Vec::new();
    }
    let avail = (total - gap * (n - 1) as f64).max(0.0);
    let msum: f64 = mins.iter().sum();
    if msum >= avail {
        let k = if msum > 0.0 { avail / msum } else { 0.0 };
        return mins.iter().map(|m| m * k).collect();
    }
    let s: Vec<f64> = weights.iter().map(|w| w.max(1e-9).sqrt()).collect();
    // None: free; Some(w): pinned at a minimum or maximum.
    let mut pinned: Vec<Option<f64>> = vec![None; n];
    loop {
        let rest = avail - pinned.iter().flatten().sum::<f64>();
        let ssum: f64 = (0..n).filter(|&i| pinned[i].is_none()).map(|i| s[i]).sum();
        if ssum <= 0.0 {
            return pinned.iter().map(|p| p.unwrap_or(0.0)).collect();
        }
        let mut changed = false;
        for i in 0..n {
            if pinned[i].is_none() {
                let w = rest * s[i] / ssum;
                if w < mins[i] {
                    pinned[i] = Some(mins[i]);
                    changed = true;
                } else if w > maxs[i].max(mins[i]) {
                    pinned[i] = Some(maxs[i].max(mins[i]));
                    changed = true;
                }
            }
        }
        if !changed {
            return (0..n).map(|i| pinned[i].unwrap_or(rest * s[i] / ssum)).collect();
        }
    }
}

/// Rows of a flow: indices of the children on each row. The rows are
/// balanced (4 chips on 2 rows are 2 + 2, not 3 + 1) when that still fits.
fn flow_rows(b: &Block, w: f64) -> Vec<Vec<usize>> {
    let greedy = flow_greedy(b, w);
    let r = greedy.len();
    if r <= 1 {
        return greedy;
    }
    let n = b.children.len();
    let per = n.div_ceil(r);
    let balanced: Vec<Vec<usize>> = (0..n).collect::<Vec<_>>().chunks(per).map(|c| c.to_vec()).collect();
    let fits = balanced.len() == r
        && balanced.iter().all(|row| {
            row.iter().map(|&i| b.children[i].min_w).sum::<f64>() + b.gap * (row.len() - 1) as f64 <= w + 1e-6
        });
    if fits {
        balanced
    } else {
        greedy
    }
}

fn flow_greedy(b: &Block, w: f64) -> Vec<Vec<usize>> {
    let mut rows: Vec<Vec<usize>> = Vec::new();
    let mut used = 0.0;
    for (i, c) in b.children.iter().enumerate() {
        let need = c.min_w + if rows.last().is_some_and(|r| !r.is_empty()) { b.gap } else { 0.0 };
        match rows.last_mut() {
            Some(row) if used + need <= w + 1e-6 => {
                row.push(i);
                used += need;
            }
            _ => {
                rows.push(vec![i]);
                used = c.min_w;
            }
        }
    }
    rows
}

/// Geometry of a micro grid: (columns, rows, cell, gap, top).
pub fn micro_geometry(n: u32, w: f64) -> (usize, usize, f64, f64, f64) {
    let n = n.max(1) as usize;
    let (cell, gap, top) = (13.0, 3.0, 30.0);
    let cols = (((w - 20.0 + gap) / (cell + gap)).floor() as usize).clamp(1, n);
    // Balance the rows: no last row much shorter than the others.
    let rows = n.div_ceil(cols);
    let cols = n.div_ceil(rows);
    (cols, rows, cell, gap, top)
}

/// A micro grid fitted to a `w` × `h` card: (columns, rows, cell, gap,
/// top of the grid area, height of the grid area).
pub fn micro_fit(n: u32, w: f64, h: f64) -> (usize, usize, f64, f64, f64, f64) {
    let n = n.max(1) as usize;
    let (top, aw, ah) = (30.0, (w - 28.0).max(1.0), (h - 30.0 - 14.0).max(1.0));
    let mut best = (1usize, n, 0.0f64);
    for cols in 1..=n {
        let rows = n.div_ceil(cols);
        let gap = 4.0;
        let cell = ((aw - gap * (cols - 1) as f64) / cols as f64).min((ah - gap * (rows - 1) as f64) / rows as f64);
        if cell > best.2 + 1e-9 {
            best = (cols, rows, cell);
        }
    }
    let (_, rows, cell) = best;
    let cols = n.div_ceil(rows);
    let cell = r(cell.min(30.0)).max(2.0);
    let gap = r((cell * 0.22).clamp(2.0, 6.0));
    (cols, rows, cell, gap, top, ah)
}

/// Height of `b` laid out at width `w`.
pub fn measure(b: &Block, w: f64) -> f64 {
    if b.children.is_empty() {
        return match &b.shape {
            Shape::Micro { count } => {
                let (_, rows, cell, gap, top) = micro_geometry(*count, w);
                top + rows as f64 * (cell + gap) - gap + 12.0
            }
            _ => b.h,
        };
    }
    let inner = (w - b.pad[1] - b.pad[3]).max(0.0);
    let body = match b.arrange {
        Arrange::Row => {
            let ws = widths(b, inner, &(0..b.children.len()).collect::<Vec<_>>());
            b.children.iter().zip(ws).map(|(c, cw)| measure(c, cw)).fold(0.0, f64::max)
        }
        Arrange::Column => {
            b.children.iter().map(|c| measure(c, inner)).sum::<f64>() + b.gap * (b.children.len() - 1) as f64
        }
        Arrange::Grid(cols) => {
            let cols = (cols as usize).max(1);
            let cw = grid_cell(b, inner, cols);
            let rows: Vec<f64> =
                b.children.chunks(cols).map(|row| row.iter().map(|c| measure(c, cw)).fold(0.0, f64::max)).collect();
            rows.iter().sum::<f64>() + b.gap * (rows.len() - 1) as f64
        }
        Arrange::Flow => {
            let rows = flow_rows(b, inner);
            let hs: Vec<f64> = rows
                .iter()
                .map(|row| {
                    let ws = widths(b, inner, row);
                    row.iter().zip(ws).map(|(&i, cw)| measure(&b.children[i], cw)).fold(0.0, f64::max)
                })
                .collect();
            hs.iter().sum::<f64>() + b.gap * (hs.len() - 1) as f64
        }
    };
    body + b.pad[0] + b.pad[2]
}

/// Width of a grid cell: an equal share of the width, at most the
/// children's widest.
fn grid_cell(b: &Block, inner: f64, cols: usize) -> f64 {
    let share = (inner - b.gap * (cols - 1) as f64) / cols as f64;
    let widest = b.children.iter().map(|c| c.max_w).fold(0.0, f64::max);
    share.min(widest).max(0.0)
}

fn widths(b: &Block, inner: f64, idx: &[usize]) -> Vec<f64> {
    let ws: Vec<f64> = idx.iter().map(|&i| b.children[i].weight).collect();
    let ms: Vec<f64> = idx.iter().map(|&i| b.children[i].min_w).collect();
    let mx: Vec<f64> = idx.iter().map(|&i| b.children[i].max_w).collect();
    distribute(inner, &ws, &ms, &mx, b.gap)
}

/// Place `b` in the rectangle at (`x`, `y`) of width `w` and height `h`.
pub fn place(b: &Block, x: f64, y: f64, w: f64, h: f64) -> Node<'_> {
    let rect = Rect::new(r(x), r(y), r(x + w) - r(x), r(y + h) - r(y));
    let (ix, iy) = (x + b.pad[3], y + b.pad[0]);
    let inner = (w - b.pad[1] - b.pad[3]).max(0.0);
    let ih = (h - b.pad[0] - b.pad[2]).max(0.0);
    let mut children = Vec::with_capacity(b.children.len());
    match b.arrange {
        Arrange::Row => {
            let ws = widths(b, inner, &(0..b.children.len()).collect::<Vec<_>>());
            // Centre a row whose children are all at their widest.
            let used = ws.iter().sum::<f64>() + b.gap * (ws.len().saturating_sub(1)) as f64;
            let mut cx = ix + ((inner - used) / 2.0).max(0.0);
            for (c, cw) in b.children.iter().zip(ws) {
                children.push(place(c, cx, iy, cw, ih));
                cx += cw + b.gap;
            }
        }
        Arrange::Column => {
            let mut cy = iy;
            for c in &b.children {
                let ch = measure(c, inner);
                children.push(place(c, ix, cy, inner, ch));
                cy += ch + b.gap;
            }
        }
        Arrange::Grid(cols) => {
            let cols = (cols as usize).max(1);
            let cw = grid_cell(b, inner, cols);
            // A grid whose cells reach their widest is centred.
            let x0 = ix + ((inner - cols as f64 * cw - b.gap * (cols - 1) as f64) / 2.0).max(0.0);
            let mut cy = iy;
            for row in b.children.chunks(cols) {
                let rh = row.iter().map(|c| measure(c, cw)).fold(0.0, f64::max);
                for (k, c) in row.iter().enumerate() {
                    children.push(place(c, x0 + k as f64 * (cw + b.gap), cy, cw, rh));
                }
                cy += rh + b.gap;
            }
        }
        Arrange::Flow => {
            let mut cy = iy;
            for row in flow_rows(b, inner) {
                let ws = widths(b, inner, &row);
                let rh = row.iter().zip(&ws).map(|(&i, &cw)| measure(&b.children[i], cw)).fold(0.0, f64::max);
                let mut cx = ix;
                for (&i, cw) in row.iter().zip(ws) {
                    children.push(place(&b.children[i], cx, cy, cw, rh));
                    cx += cw + b.gap;
                }
                cy += rh + b.gap;
            }
        }
    }
    Node { block: b, rect, children }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distribute_sqrt_and_minimums() {
        let inf = [f64::INFINITY; 2];
        let w = distribute(206.0, &[1.0, 4.0], &[0.0, 0.0], &inf, 6.0);
        assert!((w[0] - 200.0 / 3.0).abs() < 1e-9 && (w[1] - 400.0 / 3.0).abs() < 1e-9, "{w:?}");
        let w = distribute(106.0, &[1.0, 100.0], &[30.0, 0.0], &inf, 6.0);
        assert_eq!(w, vec![30.0, 70.0]);
        // Minimums that don't fit are scaled together.
        let w = distribute(56.0, &[1.0, 1.0], &[50.0, 50.0], &inf, 6.0);
        assert_eq!(w, vec![25.0, 25.0]);
        // Maximums cap, the rest goes to the others.
        let w = distribute(206.0, &[1.0, 1.0], &[0.0, 0.0], &[50.0, f64::INFINITY], 6.0);
        assert_eq!(w, vec![50.0, 150.0]);
        let w = distribute(206.0, &[1.0, 1.0], &[0.0, 0.0], &[50.0, 60.0], 6.0);
        assert_eq!(w, vec![50.0, 60.0]);
        assert!(distribute(10.0, &[], &[], &[], 6.0).is_empty());
    }

    #[test]
    fn rounding_is_half_pixel() {
        assert_eq!(r(1.26), 1.5);
        assert_eq!(r(1.24), 1.0);
        assert_eq!(r(-0.3), -0.5);
    }
}
