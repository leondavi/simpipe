//! MSHR occupancy per cycle, for the exact MSHR cap of caches with many
//! entries in flight.
//!
//! A segment tree over a window of cycles `[base, base + w)` holds, for
//! every cycle, the number of entries live then: each node the most and the
//! fewest live at a cycle of its range, with an add for its whole range
//! (applied bottom-up, never pushed down). It adds a constant over a range
//! in O(log w), and finds the earliest stretch of `len` cycles from a given
//! cycle in which every cycle holds fewer than `n` entries by alternating
//! two descents: the first cycle below `n` from a point, then the last
//! cycle at `n` or more in the stretch that would start there, after which
//! the stretch starts again. Each step crosses at least one full cycle;
//! MSHR placements leave few.

use crate::types::Cycle;

/// Largest window, in cycles (12 bytes per node, two nodes per cycle: at
/// most 24 MiB; caches use windows of a few times their entries' lifetimes).
pub(super) const MAX_WINDOW: usize = 1 << 20;

#[derive(Clone, Debug)]
pub(super) struct Occupancy {
    /// First cycle of the window.
    pub base: Cycle,
    /// Cycles in the window (a power of two): leaves of the tree.
    w: usize,
    /// The nodes (root at 1, leaves from `w`).
    t: Vec<Node>,
}

/// A node: the most and the fewest entries live at a cycle of its range,
/// counting its own add but not its ancestors', and (internal nodes) the
/// add that applies to its whole range. Range adds go bottom-up and
/// descents add up the ancestors' adds, so nothing is pushed down.
#[derive(Clone, Copy, Debug, Default)]
struct Node {
    mx: i32,
    mn: i32,
    d: i32,
}

impl Occupancy {
    /// A window from `base` of at least `span` cycles, holding the entries
    /// `(alloc, ready)` (clipped to the window). None if the window would
    /// exceed [`MAX_WINDOW`].
    pub fn build(base: Cycle, span: u64, entries: impl Iterator<Item = (Cycle, Cycle)>) -> Option<Occupancy> {
        let w = (span.max(64) as usize).checked_next_power_of_two()?;
        if w > MAX_WINDOW {
            return None;
        }
        let mut diff = vec![0i32; w + 1];
        let mut o = Occupancy { base, w, t: vec![Node::default(); 2 * w] };
        for (a, r) in entries {
            if let Some((l, h)) = o.span(a, r) {
                diff[l] += 1;
                diff[h] -= 1;
            }
        }
        let mut v = 0;
        for (i, d) in diff.iter().take(w).enumerate() {
            v += d;
            o.t[w + i] = Node { mx: v, mn: v, d: 0 };
        }
        for i in (1..w).rev() {
            o.pull(i);
        }
        Some(o)
    }

    /// End of the window.
    pub fn end(&self) -> Cycle {
        self.base + self.w as Cycle
    }

    /// The leaves an entry live over `[a, r)` covers, if any.
    fn span(&self, a: Cycle, r: Cycle) -> Option<(usize, usize)> {
        let l = a.max(self.base).min(self.end()) - self.base;
        let h = r.max(self.base).min(self.end()) - self.base;
        (l < h).then_some((l as usize, h as usize))
    }

    /// Add `v` to the cycles `[a, r)` of the window.
    pub fn add(&mut self, a: Cycle, r: Cycle, v: i32) {
        let Some((l, h)) = self.span(a, r) else { return };
        let (mut l, mut h) = (l + self.w, h + self.w);
        let (l0, h0) = (l, h - 1);
        while l < h {
            if l & 1 == 1 {
                self.apply(l, v);
                l += 1;
            }
            if h & 1 == 1 {
                h -= 1;
                self.apply(h, v);
            }
            l >>= 1;
            h >>= 1;
        }
        // Recompute the ancestors of both ends once, up to the root.
        let (mut x, mut y) = (l0 >> 1, h0 >> 1);
        while x != y {
            self.pull(x);
            self.pull(y);
            x >>= 1;
            y >>= 1;
        }
        while x >= 1 {
            self.pull(x);
            x >>= 1;
        }
    }

    /// The most entries live at a cycle of `[a, r)` (0 beyond the window).
    pub fn max(&mut self, a: Cycle, r: Cycle) -> i32 {
        match self.span(a, r) {
            Some((l, h)) => self.max_rec(1, 0, self.w, l, h, 0),
            None => 0,
        }
    }

    /// The most entries live at a cycle of `[a, end)` (0 beyond the window),
    /// by one descent towards `a`.
    pub fn suffix_max(&self, a: Cycle) -> i32 {
        let l = (a.max(self.base) - self.base) as usize;
        if l >= self.w {
            return 0;
        }
        let (mut i, mut lo, mut hi, mut acc, mut res) = (1usize, 0usize, self.w, 0i32, i32::MIN);
        while hi - lo > 1 && l > lo {
            acc += self.t[i].d;
            let mid = (lo + hi) / 2;
            if l < mid {
                // The right half is all in the range.
                res = res.max(self.t[2 * i + 1].mx + acc);
                i *= 2;
                hi = mid;
            } else {
                i = 2 * i + 1;
                lo = mid;
            }
        }
        res.max(self.t[i].mx + acc)
    }

    /// The most entries live at any cycle.
    pub fn peak(&self) -> i32 {
        self.t[1].mx
    }

    /// The earliest cycle `t >= a` (`a` inside the window) from which `len`
    /// cycles each hold fewer than `n` entries; the cycles after the window
    /// hold none.
    pub fn first_fit(&mut self, a: Cycle, len: Cycle, n: i32) -> Cycle {
        debug_assert!(a >= self.base);
        let mut t = (a - self.base) as usize;
        let len = len.min(u32::MAX as Cycle).max(1) as usize;
        loop {
            if t >= self.w {
                return self.base + t as Cycle;
            }
            let Some(s) = self.first_below(1, 0, self.w, t, n, 0) else { return self.end() };
            let e = (s + len).min(self.w);
            match self.last_at_least(1, 0, self.w, s, e, n, 0) {
                None => return self.base + s as Cycle,
                Some(f) => t = f + 1,
            }
        }
    }

    #[inline]
    fn apply(&mut self, i: usize, v: i32) {
        let n = &mut self.t[i];
        n.mx += v;
        n.mn += v;
        n.d += v;
    }

    #[inline]
    fn pull(&mut self, i: usize) {
        let (l, r) = (self.t[2 * i], self.t[2 * i + 1]);
        let n = &mut self.t[i];
        n.mx = l.mx.max(r.mx) + n.d;
        n.mn = l.mn.min(r.mn) + n.d;
    }

    /// `acc`: the adds of the ancestors of node `i`.
    fn max_rec(&self, i: usize, lo: usize, hi: usize, l: usize, h: usize, acc: i32) -> i32 {
        if h <= lo || hi <= l {
            return i32::MIN;
        }
        if l <= lo && hi <= h {
            return self.t[i].mx + acc;
        }
        let (mid, acc) = ((lo + hi) / 2, acc + self.t[i].d);
        self.max_rec(2 * i, lo, mid, l, h, acc).max(self.max_rec(2 * i + 1, mid, hi, l, h, acc))
    }

    /// The first leaf `>= a` holding fewer than `n`.
    fn first_below(&self, i: usize, lo: usize, hi: usize, a: usize, n: i32, acc: i32) -> Option<usize> {
        if hi <= a || self.t[i].mn + acc >= n {
            return None;
        }
        if hi - lo == 1 {
            return Some(lo);
        }
        let (mid, acc) = ((lo + hi) / 2, acc + self.t[i].d);
        self.first_below(2 * i, lo, mid, a, n, acc).or_else(|| self.first_below(2 * i + 1, mid, hi, a, n, acc))
    }

    /// The last leaf of `[l, h)` holding `n` or more.
    #[allow(clippy::too_many_arguments)]
    fn last_at_least(&self, i: usize, lo: usize, hi: usize, l: usize, h: usize, n: i32, acc: i32) -> Option<usize> {
        if h <= lo || hi <= l || self.t[i].mx + acc < n {
            return None;
        }
        if hi - lo == 1 {
            return Some(lo);
        }
        let (mid, acc) = ((lo + hi) / 2, acc + self.t[i].d);
        self.last_at_least(2 * i + 1, mid, hi, l, h, n, acc)
            .or_else(|| self.last_at_least(2 * i, lo, mid, l, h, n, acc))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute force over a plain array.
    struct Naive(Vec<i32>);

    impl Naive {
        fn fit(&self, a: usize, len: usize, n: i32) -> usize {
            (a..).find(|&t| (t..t + len).all(|c| self.0.get(c).copied().unwrap_or(0) < n)).unwrap()
        }
    }

    #[test]
    fn matches_brute_force_under_random_adds() {
        let mut seed = 99u64;
        let mut rnd = |m: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % m
        };
        for &(w, n) in &[(64usize, 1i32), (256, 3), (1024, 8), (512, 40)] {
            let base = 1000;
            let mut o = Occupancy::build(base, w as u64, std::iter::empty()).unwrap();
            let mut naive = Naive(vec![0; w]);
            let mut held: Vec<(usize, usize)> = Vec::new();
            for step in 0..4000 {
                // Add an entry where it fits under the cap, or free one.
                if held.is_empty() || rnd(3) != 0 {
                    let len = 1 + rnd(w as u64 / 4) as usize;
                    let a = rnd(w as u64 - len as u64) as usize;
                    let t = naive.fit(a, len, n);
                    assert_eq!(
                        o.first_fit(base + a as Cycle, len as Cycle, n),
                        base + t as Cycle,
                        "w {w} n {n} step {step}"
                    );
                    let peak = (t..t + len).map(|c| naive.0.get(c).copied().unwrap_or(0)).max().unwrap();
                    assert_eq!(o.max(base + t as Cycle, (base + (t + len) as Cycle).min(o.end())), peak.max(0));
                    if t + len <= w {
                        o.add(base + t as Cycle, base + (t + len) as Cycle, 1);
                        for v in &mut naive.0[t..t + len] {
                            *v += 1;
                        }
                        held.push((t, t + len));
                    }
                } else {
                    let (a, r) = held.swap_remove(rnd(held.len() as u64) as usize);
                    o.add(base + a as Cycle, base + r as Cycle, -1);
                    for v in &mut naive.0[a..r] {
                        *v -= 1;
                    }
                }
                assert_eq!(o.peak(), naive.0.iter().copied().max().unwrap());
                assert!(o.peak() <= n);
                let a = rnd(w as u64 + 8) as usize;
                let want = naive.0.get(a..).and_then(|s| s.iter().copied().max()).unwrap_or(0);
                assert_eq!(o.suffix_max(base + a as Cycle), want, "w {w} step {step}: suffix max from {a}");
            }
            // A rebuild from the held entries gives the same answers.
            let mut b =
                Occupancy::build(base, w as u64, held.iter().map(|&(a, r)| (base + a as Cycle, base + r as Cycle)))
                    .unwrap();
            for a in (0..w).step_by(7) {
                for len in [1, 5, 33] {
                    assert_eq!(b.first_fit(base + a as Cycle, len, n), o.first_fit(base + a as Cycle, len, n));
                }
            }
        }
    }

    #[test]
    fn windows_clip_and_stay_bounded() {
        let mut o = Occupancy::build(100, 100, [(50, 150), (190, 400)].into_iter()).unwrap();
        assert_eq!(o.end(), 228);
        assert_eq!(o.max(100, 150), 1);
        assert_eq!(o.max(150, 190), 0);
        assert_eq!(o.max(190, 228), 1);
        // One MSHR: free from 150 to 190, then full to the end of the window.
        assert_eq!(o.first_fit(100, 40, 1), 150);
        assert_eq!(o.first_fit(100, 41, 1), 228);
        assert!(Occupancy::build(0, (MAX_WINDOW + 1) as u64, std::iter::empty()).is_none());
    }
}
