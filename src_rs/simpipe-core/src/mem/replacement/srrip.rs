//! Static re-reference interval prediction (Jaleel et al., ISCA 2010) with
//! a 2-bit re-reference prediction value (RRPV) per line: lines enter with
//! a long re-reference prediction, a hit predicts a near re-reference, and
//! the victim is a line predicted distant (the set ages until one is).
//! Prefetched lines enter distant.

use super::rrip::{self, DISTANT, LONG};
use super::{Geometry, LineAccess, ReplacementPolicy};

#[derive(Clone)]
pub struct Srrip {
    ways: usize,
    rrpv: Vec<u8>,
}

pub fn build(g: &Geometry) -> Box<dyn ReplacementPolicy> {
    Box::new(Srrip { ways: g.ways, rrpv: vec![DISTANT; g.lines()] })
}

impl ReplacementPolicy for Srrip {
    fn on_hit(&mut self, set: usize, way: usize, _: &LineAccess) {
        self.rrpv[set * self.ways + way] = 0;
    }
    fn on_fill(&mut self, set: usize, way: usize, a: &LineAccess) {
        self.rrpv[set * self.ways + way] = if a.prefetch { DISTANT } else { LONG };
    }
    fn victim(&mut self, set: usize, _: &LineAccess) -> usize {
        rrip::victim(&mut self.rrpv[set * self.ways..(set + 1) * self.ways])
    }
}
