//! Tree pseudo-LRU: a binary tree of `ways - 1` bits per set points away
//! from the most recently used ways; the victim is found by following it.
//! Associativities that are not a power of two (or above 64) use LRU.

use super::lru::Stamps;
use super::{Geometry, LineAccess, ReplacementPolicy};

#[derive(Clone)]
pub struct Plru {
    ways: usize,
    tree: bool,
    bits: Vec<u64>,
    stamps: Stamps,
}

pub fn build(g: &Geometry) -> Box<dyn ReplacementPolicy> {
    let tree = g.ways.is_power_of_two() && g.ways <= 64;
    Box::new(Plru { ways: g.ways, tree, bits: vec![0; g.sets], stamps: Stamps::new(g) })
}

impl Plru {
    /// Set the bits along the path to `way` to point away from it.
    #[inline]
    fn point_away(&mut self, set: usize, way: usize) {
        if !self.tree {
            return;
        }
        let mut node = 1usize;
        let bits = &mut self.bits[set];
        for lvl in (0..self.ways.trailing_zeros()).rev() {
            let dir = (way >> lvl) & 1;
            if dir == 0 {
                *bits |= 1 << node;
            } else {
                *bits &= !(1 << node);
            }
            node = node * 2 + dir;
        }
    }
}

impl ReplacementPolicy for Plru {
    fn on_hit(&mut self, set: usize, way: usize, _: &LineAccess) {
        self.stamps.touch(set, way);
        self.point_away(set, way);
    }
    fn on_fill(&mut self, set: usize, way: usize, a: &LineAccess) {
        self.stamps.fill(set, way, a);
        // A prefetched line leaves the tree pointing at its way.
        if !a.prefetch {
            self.point_away(set, way);
        }
    }
    fn victim(&mut self, set: usize, _: &LineAccess) -> usize {
        if !self.tree {
            return self.stamps.oldest(set);
        }
        let bits = self.bits[set];
        let (mut node, mut way) = (1usize, 0usize);
        for _ in 0..self.ways.trailing_zeros() {
            let dir = ((bits >> node) & 1) as usize;
            way = way * 2 + dir;
            node = node * 2 + dir;
        }
        way
    }
}
