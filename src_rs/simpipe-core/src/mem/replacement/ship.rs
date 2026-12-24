//! Signature-based hit prediction (Wu et al., MICRO 2011) over SRRIP.
//!
//! Each line remembers a signature (a hash of the PC that brought it in, with
//! prefetches hashed apart from demand fills) and whether it was hit since
//! it was filled. A table of saturating counters indexed by signature (the
//! SHCT) learns which signatures bring in lines that get reused: a hit
//! increments the line's counter, and a line evicted without a hit
//! decrements it. A line whose signature's counter is zero is inserted
//! with a distant re-reference prediction (it will be replaced first),
//! others with a long one. Fills with no PC (dirty write-backs) are inserted
//! long and do not train; victims moving into an exclusive level carry the
//! PC that first brought them in, so the policy learns there too (a hit
//! there is the reuse that moves the line back up).

use super::rrip::{self, DISTANT, LONG};
use super::{Geometry, LineAccess, ReplacementPolicy};

/// log2 of the SHCT entries.
pub const SHCT_BITS: u32 = 14;
/// Counter maximum (3-bit counters).
const SHCT_MAX: u8 = 7;
/// Initial counter value: weakly reused.
const SHCT_INIT: u8 = 1;

#[derive(Clone)]
pub struct Ship {
    ways: usize,
    rrpv: Vec<u8>,
    /// Per line: signature, and whether it was hit since its fill
    /// (`u16::MAX` marks a line that does not train, such as a write-back).
    sig: Vec<u16>,
    reused: Vec<bool>,
    shct: Vec<u8>,
}

pub fn build(g: &Geometry) -> Box<dyn ReplacementPolicy> {
    Box::new(Ship {
        ways: g.ways,
        rrpv: vec![DISTANT; g.lines()],
        sig: vec![NO_SIG; g.lines()],
        reused: vec![false; g.lines()],
        shct: vec![SHCT_INIT; 1 << SHCT_BITS],
    })
}

const NO_SIG: u16 = u16::MAX;

/// Signature of a fill: a folded hash of the PC, with prefetches apart.
pub fn signature(a: &LineAccess) -> u16 {
    let mut h = (a.pc >> 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 29;
    let mask = (1u64 << SHCT_BITS) - 1;
    let s = (h & mask) ^ (a.prefetch as u64) << (SHCT_BITS - 1);
    // NO_SIG is outside the table (SHCT_BITS < 16).
    s as u16
}

impl ReplacementPolicy for Ship {
    fn on_hit(&mut self, set: usize, way: usize, _: &LineAccess) {
        let i = set * self.ways + way;
        self.rrpv[i] = 0;
        let s = self.sig[i];
        if s != NO_SIG {
            let c = &mut self.shct[s as usize];
            *c = (*c + 1).min(SHCT_MAX);
        }
        self.reused[i] = true;
    }

    fn on_fill(&mut self, set: usize, way: usize, a: &LineAccess) {
        let i = set * self.ways + way;
        self.reused[i] = false;
        if a.writeback && a.pc == 0 {
            self.sig[i] = NO_SIG;
            self.rrpv[i] = LONG;
            return;
        }
        let s = signature(a);
        self.sig[i] = s;
        self.rrpv[i] = if self.shct[s as usize] == 0 { DISTANT } else { LONG };
    }

    fn victim(&mut self, set: usize, _: &LineAccess) -> usize {
        rrip::victim(&mut self.rrpv[set * self.ways..(set + 1) * self.ways])
    }

    fn on_evict(&mut self, set: usize, way: usize) {
        let i = set * self.ways + way;
        let s = self.sig[i];
        if s != NO_SIG && !self.reused[i] {
            let c = &mut self.shct[s as usize];
            *c = c.saturating_sub(1);
        }
        self.sig[i] = NO_SIG;
    }
}
