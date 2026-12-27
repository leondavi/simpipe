//! Least recently used: every line carries the time of its last use, and
//! the oldest line of a set is replaced.

use super::{Geometry, LineAccess, ReplacementPolicy};

/// Recency stamps shared by LRU and the pseudo-LRU fallback. Ages are
/// compared as `clock - stamp` (wrapping), which is exact while every age
/// is below 2^32. The clock ticks once per touch of any line of the cache:
/// before it wraps, every stamp is rebased (see [`Stamps::rebase`]), so a
/// line untouched for 2^32 touches is not taken for the newest.
#[derive(Clone)]
pub(crate) struct Stamps {
    ways: usize,
    clock: u32,
    stamp: Vec<u32>,
}

impl Stamps {
    pub fn new(g: &Geometry) -> Self {
        Stamps { ways: g.ways, clock: 0, stamp: vec![0; g.lines()] }
    }

    /// Make `(set, way)` the most recently used line.
    #[inline]
    pub fn touch(&mut self, set: usize, way: usize) {
        self.tick();
        self.stamp[set * self.ways + way] = self.clock;
    }

    /// Insert `(set, way)` as if it had been used long ago (prefetched
    /// lines), so it is replaced before the lines in use.
    #[inline]
    pub fn age(&mut self, set: usize, way: usize) {
        self.tick();
        self.stamp[set * self.ways + way] = self.clock.wrapping_sub(1 << 20);
    }

    #[inline]
    fn tick(&mut self) {
        if self.clock == u32::MAX {
            self.rebase();
        }
        self.clock += 1;
    }

    /// Restart the clock at 2^31 with every line keeping its age (ages of
    /// 2^31 and more, lines untouched for that many touches, become 2^31:
    /// the oldest, among themselves in any order).
    #[cold]
    fn rebase(&mut self) {
        const HALF: u32 = 1 << 31;
        let clock = self.clock;
        for s in self.stamp.iter_mut() {
            *s = HALF - clock.wrapping_sub(*s).min(HALF);
        }
        self.clock = HALF;
    }

    /// The least recently used way of `set` (the last of equals).
    #[inline]
    pub fn oldest(&self, set: usize) -> usize {
        let base = set * self.ways;
        (0..self.ways).max_by_key(|&w| self.clock.wrapping_sub(self.stamp[base + w])).unwrap_or(0)
    }

    /// Record a fill: prefetches enter old, other fills most recent.
    #[inline]
    pub fn fill(&mut self, set: usize, way: usize, a: &LineAccess) {
        if a.prefetch {
            self.age(set, way);
        } else {
            self.touch(set, way);
        }
    }
}

#[derive(Clone)]
pub struct Lru(Stamps);

pub fn build(g: &Geometry) -> Box<dyn ReplacementPolicy> {
    Box::new(Lru(Stamps::new(g)))
}

impl ReplacementPolicy for Lru {
    fn on_hit(&mut self, set: usize, way: usize, _: &LineAccess) {
        self.0.touch(set, way);
    }
    fn on_fill(&mut self, set: usize, way: usize, a: &LineAccess) {
        self.0.fill(set, way, a);
    }
    fn victim(&mut self, set: usize, _: &LineAccess) -> usize {
        self.0.oldest(set)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The clock rebases its stamps before it wraps: the order of the
    /// lines' last uses survives it, and a line left untouched across many
    /// periods of the clock stays the oldest.
    #[test]
    fn recency_survives_the_clock_wrapping() {
        let g = Geometry { sets: 2, ways: 4, line_bytes: 64 };
        let mut s = Stamps::new(&g);
        s.touch(0, 3);
        s.clock = u32::MAX - 10;
        for w in 0..3 {
            s.touch(0, w);
        }
        s.touch(0, 0);
        // Set 1 takes the clock across its end.
        for _ in 0..8 {
            s.touch(1, 0);
        }
        assert_eq!(s.oldest(0), 3, "untouched since before the clock's last period");
        s.touch(0, 3);
        assert_eq!(s.oldest(0), 1);
        s.touch(0, 1);
        assert_eq!(s.oldest(0), 2);
        // Many more periods: way 2 of set 0 is never touched again.
        for _ in 0..3 {
            s.clock = u32::MAX - 1;
            s.touch(1, 1);
            s.touch(0, 0);
            s.touch(0, 1);
            s.touch(0, 3);
        }
        assert_eq!(s.oldest(0), 2);
    }
}
