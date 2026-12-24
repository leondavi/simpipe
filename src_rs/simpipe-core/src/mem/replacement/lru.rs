//! Least recently used: every line carries the time of its last use, and
//! the oldest line of a set is replaced.

use super::{Geometry, LineAccess, ReplacementPolicy};

/// Recency stamps shared by LRU and the pseudo-LRU fallback.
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
        self.clock = self.clock.wrapping_add(1);
        self.stamp[set * self.ways + way] = self.clock;
    }

    /// Insert `(set, way)` as if it had been used long ago (prefetched
    /// lines), so it is replaced before the lines in use.
    #[inline]
    pub fn age(&mut self, set: usize, way: usize) {
        self.clock = self.clock.wrapping_add(1);
        self.stamp[set * self.ways + way] = self.clock.wrapping_sub(1 << 20);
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
