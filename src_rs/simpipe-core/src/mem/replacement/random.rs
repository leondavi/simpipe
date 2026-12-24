//! Random replacement with a fixed xorshift sequence per cache, so runs are
//! deterministic.

use super::{Geometry, LineAccess, ReplacementPolicy};

#[derive(Clone)]
pub struct Random {
    ways: usize,
    rng: u64,
}

pub fn build(g: &Geometry) -> Box<dyn ReplacementPolicy> {
    Box::new(Random { ways: g.ways, rng: 0x2545_F491_4F6C_DD1D })
}

impl ReplacementPolicy for Random {
    fn on_hit(&mut self, _: usize, _: usize, _: &LineAccess) {}
    fn on_fill(&mut self, _: usize, _: usize, _: &LineAccess) {}
    fn victim(&mut self, _: usize, _: &LineAccess) -> usize {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng as usize) % self.ways
    }
}
