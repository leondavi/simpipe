//! Dynamic re-reference interval prediction (Jaleel et al., ISCA 2010).
//!
//! Two insertion policies compete through set dueling:
//! - SRRIP inserts lines with a long re-reference prediction (RRPV 2);
//! - bimodal RRIP (BRRIP) inserts them distant (RRPV 3), and long only once
//!   every [`BIMODAL_PERIOD`] insertions, so a loop larger than the cache
//!   keeps part of itself resident instead of thrashing.
//!
//! A few leader sets always use one policy each; demand misses in them move
//! a saturating selector (PSEL), and the other (follower) sets use the
//! policy whose leaders miss less. Hits, victims and prefetch insertion
//! (distant) are those of SRRIP.

use super::rrip::{self, DISTANT, LONG};
use super::{Geometry, LineAccess, ReplacementPolicy};

/// BRRIP inserts with a long prediction once per this many insertions.
pub const BIMODAL_PERIOD: u32 = 32;
/// Width of the policy selector.
const PSEL_BITS: u32 = 10;
/// Leader sets per policy, at most.
const MAX_LEADERS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    SrripLeader,
    BrripLeader,
    Follower,
}

#[derive(Clone)]
pub struct Drrip {
    ways: usize,
    rrpv: Vec<u8>,
    /// Leader-set spacing: set `k * period` leads SRRIP, `k * period +
    /// period / 2` leads BRRIP.
    period: usize,
    psel: u32,
    bimodal: u32,
}

pub fn build(g: &Geometry) -> Box<dyn ReplacementPolicy> {
    // About one set in 16 leads each policy, at most 32 of each.
    let leaders = (g.sets / 16).clamp(1, MAX_LEADERS);
    Box::new(Drrip {
        ways: g.ways,
        rrpv: vec![DISTANT; g.lines()],
        period: (g.sets / leaders).max(1),
        psel: 1 << (PSEL_BITS - 1),
        bimodal: 0,
    })
}

impl Drrip {
    fn role(&self, set: usize) -> Role {
        let k = set % self.period;
        if k == 0 {
            Role::SrripLeader
        } else if k == self.period / 2 {
            Role::BrripLeader
        } else {
            Role::Follower
        }
    }

    /// Whether followers currently use BRRIP: the SRRIP leaders miss more.
    pub fn followers_use_brrip(&self) -> bool {
        self.psel >= 1 << (PSEL_BITS - 1)
    }

    fn brrip_insertion(&mut self) -> u8 {
        self.bimodal = (self.bimodal + 1) % BIMODAL_PERIOD;
        if self.bimodal == 0 {
            LONG
        } else {
            DISTANT
        }
    }
}

impl ReplacementPolicy for Drrip {
    fn on_hit(&mut self, set: usize, way: usize, _: &LineAccess) {
        self.rrpv[set * self.ways + way] = 0;
    }

    fn on_miss(&mut self, set: usize, _: &LineAccess) {
        // Demand misses of the leaders train the selector (also at an
        // exclusive level, where a miss fills only the level above and the
        // lines arrive later as victims).
        let max = (1 << PSEL_BITS) - 1;
        match self.role(set) {
            Role::SrripLeader => self.psel = (self.psel + 1).min(max),
            Role::BrripLeader => self.psel = self.psel.saturating_sub(1),
            Role::Follower => {}
        }
    }

    fn on_fill(&mut self, set: usize, way: usize, a: &LineAccess) {
        let role = self.role(set);
        // Every fill but this cache's own prefetches follows the set's
        // insertion policy: demand fills, and victims at an exclusive level.
        let v = if a.prefetch {
            DISTANT
        } else {
            let brrip = match role {
                Role::SrripLeader => false,
                Role::BrripLeader => true,
                Role::Follower => self.followers_use_brrip(),
            };
            if brrip {
                self.brrip_insertion()
            } else {
                LONG
            }
        };
        self.rrpv[set * self.ways + way] = v;
    }

    fn victim(&mut self, set: usize, _: &LineAccess) -> usize {
        rrip::victim(&mut self.rrpv[set * self.ways..(set + 1) * self.ways])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaders_are_spread_and_few() {
        let d = Drrip { ways: 8, rrpv: vec![], period: 2048 / 32, psel: 512, bimodal: 0 };
        let roles: Vec<Role> = (0..2048).map(|s| d.role(s)).collect();
        assert_eq!(roles.iter().filter(|&&r| r == Role::SrripLeader).count(), 32);
        assert_eq!(roles.iter().filter(|&&r| r == Role::BrripLeader).count(), 32);
    }
}
