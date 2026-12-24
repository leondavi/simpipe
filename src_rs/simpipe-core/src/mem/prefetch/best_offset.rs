//! Best-offset prefetcher (after Michaud, HPCA 2016).
//!
//! The prefetcher learns one line offset D and prefetches line X + D (and
//! X + 2D, ... up to `degree`) on every trigger X (a demand miss or the
//! first use of a prefetched line).
//!
//! Learning: a recent-requests table (RR) holds base lines whose prefetch
//! has completed: when prefetching, the base X of each prefetched line
//! X + D, entered when its data arrives; with prefetching off, demand-missed
//! lines when they arrive. Each trigger X tests one candidate offset d from
//! a fixed list: if X - d is in the RR table and its data had arrived by
//! now, a prefetch with offset d issued at X - d would have been useful and
//! timely, and d scores a point. A learning phase ends when a candidate
//! reaches [`SCORE_MAX`] or after [`ROUND_MAX`] passes over the list; the
//! best candidate becomes D, or prefetching turns off if no candidate
//! scored more than [`BAD_SCORE`].

use super::{Access, Geometry, Params, PrefetchPolicy, Throttle};
use crate::types::{Addr, Cycle};

/// Score that ends a learning phase.
pub const SCORE_MAX: u32 = 31;
/// Passes over the candidate list per learning phase, at most.
pub const ROUND_MAX: u32 = 100;
/// Best scores at or below this turn prefetching off.
pub const BAD_SCORE: u32 = 1;
/// log2 of the RR table entries.
const RR_BITS: u32 = 8;

/// Candidate offsets: the numbers up to 64 without a prime factor above 5,
/// in both directions.
pub const OFFSETS: [i64; 54] = [
    1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 8, -8, 9, -9, 10, -10, 12, -12, 15, -15, 16, -16, 18, -18, 20, -20, 24,
    -24, 25, -25, 27, -27, 30, -30, 32, -32, 36, -36, 40, -40, 45, -45, 48, -48, 50, -50, 54, -54, 60, -60, 64, -64,
];

#[derive(Clone)]
pub struct BestOffset {
    degree: i64,
    /// Current offset in lines (0 = prefetching off).
    offset: i64,
    scores: [u32; OFFSETS.len()],
    next: usize,
    round: u32,
    /// RR table: (base line, cycle its data arrived).
    rr: Vec<(u64, Cycle)>,
}

pub fn build(p: &Params, _: &Geometry) -> Result<Box<dyn PrefetchPolicy>, String> {
    p.only(&["degree"])?;
    Ok(Box::new(BestOffset::new(p.int("degree", 1, 1, 8)?)))
}

impl BestOffset {
    pub fn new(degree: u32) -> Self {
        BestOffset {
            degree: degree as i64,
            offset: 0,
            scores: [0; OFFSETS.len()],
            next: 0,
            round: 0,
            rr: vec![(u64::MAX, 0); 1 << RR_BITS],
        }
    }

    /// The offset in use (0 when prefetching is off).
    #[cfg(test)]
    pub fn offset(&self) -> i64 {
        self.offset
    }

    #[inline]
    fn slot(line: u64) -> usize {
        ((line ^ (line >> RR_BITS) ^ (line >> (2 * RR_BITS))) & ((1 << RR_BITS) - 1)) as usize
    }

    fn rr_insert(&mut self, line: u64, ready: Cycle) {
        self.rr[Self::slot(line)] = (line, ready);
    }

    fn rr_timely(&self, line: u64, now: Cycle) -> bool {
        let (tag, ready) = self.rr[Self::slot(line)];
        tag == line && ready <= now
    }

    fn end_phase(&mut self) {
        // The first of the best scores (the smallest offset among equals).
        let mut best = 0;
        for k in 1..OFFSETS.len() {
            if self.scores[k] > self.scores[best] {
                best = k;
            }
        }
        self.offset = if self.scores[best] > BAD_SCORE { OFFSETS[best] } else { 0 };
        self.scores = [0; OFFSETS.len()];
        (self.next, self.round) = (0, 0);
    }

    /// One learning step and the prefetches of trigger `line` at `now`.
    pub fn trigger(&mut self, line: u64, now: Cycle, mut prefetch: impl FnMut(u64)) {
        let d = OFFSETS[self.next];
        if let Some(base) = line.checked_add_signed(-d) {
            if self.rr_timely(base, now) {
                self.scores[self.next] += 1;
            }
        }
        let ended = self.scores[self.next] >= SCORE_MAX;
        self.next += 1;
        if self.next == OFFSETS.len() {
            self.next = 0;
            self.round += 1;
        }
        if ended || self.round >= ROUND_MAX {
            self.end_phase();
        }
        if self.offset != 0 {
            for k in 1..=self.degree {
                if let Some(t) = line.checked_add_signed(self.offset * k) {
                    prefetch(t);
                }
            }
        }
    }

    /// Line `line` arrived at `ready`.
    pub fn fill(&mut self, line: u64, ready: Cycle, prefetch: bool) {
        if prefetch {
            if let Some(base) = line.checked_add_signed(-self.offset) {
                if self.offset != 0 {
                    self.rr_insert(base, ready);
                }
            }
        } else if self.offset == 0 {
            self.rr_insert(line, ready);
        }
    }
}

impl PrefetchPolicy for BestOffset {
    fn on_access(&mut self, a: &Access, _: &mut Throttle, out: &mut Vec<Addr>) {
        if a.miss_or_tag {
            let lb = a.line_bytes as u64;
            self.trigger(a.line, a.now, |t| out.push(t.wrapping_mul(lb)));
        }
    }

    fn on_fill(&mut self, line: u64, ready: Cycle, prefetch: bool) {
        self.fill(line, ready, prefetch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed stride of `stride` lines, one trigger every `gap` cycles,
    /// data `latency` cycles after the request: returns the learned offset.
    fn learn(stride: u64, gap: u64, latency: u64) -> i64 {
        let mut bo = BestOffset::new(1);
        let mut issued = std::collections::BTreeSet::new();
        for i in 0..4000u64 {
            let (line, now) = (1_000_000 + i * stride, i * gap);
            if !issued.remove(&line) {
                bo.fill(line, now + latency, false);
            }
            let mut pf = vec![];
            bo.trigger(line, now, |t| pf.push(t));
            for t in pf {
                if issued.insert(t) {
                    bo.fill(t, now + latency, true);
                }
            }
        }
        bo.offset()
    }

    #[test]
    fn finds_a_fixed_stride() {
        // Data arrives before the next trigger: the stride itself.
        assert_eq!(learn(3, 400, 200), 3);
        assert_eq!(learn(1, 400, 200), 1);
        // Triggers every 50 cycles with 200-cycle latency: the smallest
        // multiple of the stride that is timely (4 strides ahead).
        let d = learn(3, 50, 200);
        assert!(d % 3 == 0 && d >= 12, "offset {d}");
    }

    #[test]
    fn turns_off_on_random_lines() {
        let mut bo = BestOffset::new(1);
        let mut x = 12345u64;
        for i in 0..20_000u64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let line = x % (1 << 30);
            bo.fill(line, i * 10 + 100, false);
            bo.trigger(line, i * 10, |_| {});
        }
        assert_eq!(bo.offset(), 0);
    }
}
