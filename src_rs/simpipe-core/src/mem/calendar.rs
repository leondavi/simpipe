//! Per-cycle resource reservation calendar used by the memory timing model.
//!
//! A calendar tracks how many units of a resource (cache ports, a DRAM bank,
//! channel bus bytes) are booked in every cycle. Requests in a
//! latency-returning model arrive out of time order, and under heavy load
//! (DRAM write drains, for example) bookings can reach far into the future,
//! so the structure has two parts:
//!
//! * a dense ring window of `CAL_WINDOW` cycles starting at `base`, with a
//!   per-cycle count and a bitset of fully booked cycles. Searches skip
//!   booked runs 64 cycles at a time;
//! * beyond the window, an ordered set of fully booked intervals plus an
//!   ordered map of partially booked cycles. Long reservations cost
//!   O(log n) whatever their length.
//!
//! The owner advances a *floor* (no query will ever ask for an earlier
//! cycle); the window follows it and forgets the past. Without a floor,
//! bookings older than `PRUNE_AGE` cycles behind the newest one are dropped;
//! with one, bookings far ahead of it never hide the free cycles at it.

use std::collections::BTreeMap;

use crate::types::Cycle;

/// Length of the dense window (cycles, a power of two and a multiple of 64).
const CAL_WINDOW: Cycle = 8192;
/// Without a floor, bookings older than this (relative to the newest one) are dropped.
const PRUNE_AGE: Cycle = 1 << 22;

/// Reservation calendar with `cap` units of capacity per cycle.
#[derive(Clone)]
pub(crate) struct Calendar {
    /// First cycle of the dense window (a multiple of 64).
    base: Cycle,
    /// Units booked per window cycle, ring-indexed (empty when `cap == 1`:
    /// the full bits then say everything).
    used: Vec<u16>,
    /// Ring-indexed bits: set iff the cycle is fully booked.
    full: Vec<u64>,
    /// Fully booked intervals `[start, end)` at or beyond the window end.
    far_runs: BTreeMap<Cycle, Cycle>,
    /// Partially booked cycles at or beyond the window end.
    far_part: BTreeMap<Cycle, u16>,
    /// No query asks for a cycle below this.
    floor: Cycle,
    /// Newest cycle booked.
    newest: Cycle,
    /// Window cycles that may hold bookings: `[dirty_lo, dirty_hi)`.
    dirty_lo: Cycle,
    dirty_hi: Cycle,
    cap: u16,
}

#[inline(always)]
fn slot(c: Cycle) -> usize {
    (c & (CAL_WINDOW - 1)) as usize
}

impl Calendar {
    /// Bookings held beyond the dense window (intervals and partial cycles):
    /// the part of the calendar that can grow.
    #[cfg(test)]
    pub(crate) fn far_entries(&self) -> usize {
        self.far_runs.len() + self.far_part.len()
    }

    pub(crate) fn new(cap: u32) -> Self {
        let cap = cap.clamp(1, u16::MAX as u32) as u16;
        Calendar {
            base: 0,
            used: if cap == 1 { Vec::new() } else { vec![0; CAL_WINDOW as usize] },
            full: vec![0; CAL_WINDOW as usize / 64],
            far_runs: BTreeMap::new(),
            far_part: BTreeMap::new(),
            floor: 0,
            newest: 0,
            dirty_lo: 0,
            dirty_hi: 0,
            cap,
        }
    }

    /// Declare that no future query asks for a cycle below `floor`. Cheap:
    /// the window only moves once the floor is half a window ahead of it.
    #[inline]
    pub(crate) fn set_floor(&mut self, floor: Cycle) {
        if floor > self.floor {
            self.floor = floor;
            if floor >= self.base + CAL_WINDOW / 2 {
                self.follow();
            }
        }
    }

    #[inline(always)]
    fn mark_dirty(&mut self, a: Cycle, b: Cycle) {
        if self.dirty_lo >= self.dirty_hi {
            (self.dirty_lo, self.dirty_hi) = (a, b);
        } else {
            self.dirty_lo = self.dirty_lo.min(a);
            self.dirty_hi = self.dirty_hi.max(b);
        }
    }

    #[inline(always)]
    fn end(&self) -> Cycle {
        self.base + CAL_WINDOW
    }

    /// Move the window up to the oldest cycle that can still be observed:
    /// the floor once the owner sets one (bookings far ahead of it never
    /// move the window past it: cycles from the floor on stay free unless
    /// booked), else `PRUNE_AGE` behind the newest booking.
    fn follow(&mut self) {
        let dead = if self.floor > 0 { self.floor } else { self.newest.saturating_sub(PRUNE_AGE) } & !63;
        if dead > self.base {
            self.slide(dead);
        }
    }

    #[cold]
    fn slide(&mut self, new_base: Cycle) {
        let old_end = self.end();
        // Clear the ring slots of dropped cycles that may hold bookings.
        let mut c = self.dirty_lo & !63;
        let stop = self.dirty_hi.min(new_base);
        while c < stop {
            self.full[slot(c) >> 6] = 0;
            if !self.used.is_empty() {
                let s = slot(c);
                self.used[s..s + 64].fill(0);
            }
            c += 64;
        }
        self.dirty_lo = self.dirty_lo.max(new_base);
        if self.dirty_lo >= self.dirty_hi {
            (self.dirty_lo, self.dirty_hi) = (new_base, new_base);
        }
        if new_base >= old_end {
            // Far bookings now below the window are dead.
            let mut keep = self.far_runs.split_off(&new_base);
            if let Some((_, &e)) = self.far_runs.iter().next_back() {
                if e > new_base {
                    keep.insert(new_base, e);
                }
            }
            self.far_runs = keep;
            self.far_part = self.far_part.split_off(&new_base);
            self.base = new_base;
            self.materialize(new_base, self.end());
        } else {
            // Ring slots of [base, new_base) are reused for [old_end, new_end).
            self.base = new_base;
            self.materialize(old_end, self.end());
        }
    }

    /// Move far bookings in `[lo, hi)` (inside the window) into the ring.
    fn materialize(&mut self, lo: Cycle, hi: Cycle) {
        while let Some((&s, &e)) = self.far_runs.range(..hi).next() {
            self.far_runs.remove(&s);
            let s = s.max(lo);
            self.fill_dense(s, e.min(hi));
            if e > hi {
                self.far_runs.insert(hi, e);
            }
        }
        if self.far_part.range(..hi).next().is_some() {
            let rest = self.far_part.split_off(&hi);
            let moved = std::mem::replace(&mut self.far_part, rest);
            for (c, v) in moved {
                if c >= lo {
                    self.used[slot(c)] = v;
                    self.mark_dirty(c, c + 1);
                }
            }
        }
    }

    /// Mark `[a, b)` (inside the window) fully booked.
    fn fill_dense(&mut self, a: Cycle, b: Cycle) {
        self.mark_dirty(a, b);
        let mut c = a;
        while c < b {
            let lo = c & 63;
            let n = (64 - lo).min(b - c);
            let mask = (u64::MAX >> (64 - n)) << lo;
            self.full[slot(c) >> 6] |= mask;
            if !self.used.is_empty() {
                let s = slot(c);
                self.used[s..s + n as usize].fill(self.cap);
            }
            c += n;
        }
    }

    #[inline(always)]
    fn dense_full(&self, c: Cycle) -> bool {
        (self.full[slot(c) >> 6] >> (c & 63)) & 1 == 1
    }

    fn far_run_containing(&self, c: Cycle) -> Option<(Cycle, Cycle)> {
        self.far_runs.range(..=c).next_back().filter(|(_, &e)| e > c).map(|(&s, &e)| (s, e))
    }

    /// Units booked at `c`.
    #[inline]
    fn get(&self, c: Cycle) -> u16 {
        if c < self.base {
            0
        } else if c < self.end() {
            if self.used.is_empty() {
                self.dense_full(c) as u16
            } else {
                self.used[slot(c)]
            }
        } else if self.far_run_containing(c).is_some() {
            self.cap
        } else {
            self.far_part.get(&c).copied().unwrap_or(0)
        }
    }

    /// Book `v` units at the not fully booked cycle `c`.
    #[inline]
    fn put(&mut self, c: Cycle, v: u16) {
        debug_assert!(c >= self.base);
        self.newest = self.newest.max(c);
        if c < self.end() {
            self.mark_dirty(c, c + 1);
            let bit = 1u64 << (c & 63);
            if v >= self.cap {
                self.full[slot(c) >> 6] |= bit;
            }
            if !self.used.is_empty() {
                self.used[slot(c)] = v;
            }
            return;
        }
        if v >= self.cap {
            self.far_part.remove(&c);
            self.insert_run(c, c + 1);
        } else {
            self.far_part.insert(c, v);
        }
        self.follow();
    }

    /// Add the free (not yet fully booked) interval `[s, e)` to the far runs.
    fn insert_run(&mut self, mut s: Cycle, mut e: Cycle) {
        if let Some((&ps, &pe)) = self.far_runs.range(..s).next_back() {
            if pe == s {
                self.far_runs.remove(&ps);
                s = ps;
            }
        }
        if let Some(ne) = self.far_runs.remove(&e) {
            e = ne;
        }
        self.far_runs.insert(s, e);
    }

    /// Mark `[s, e)`, which holds no fully booked cycle, fully booked.
    fn fill(&mut self, s: Cycle, e: Cycle) {
        debug_assert!(s >= self.base);
        self.newest = self.newest.max(e - 1);
        let end = self.end();
        if s < end {
            self.fill_dense(s, e.min(end));
        }
        if e > end {
            let fs = s.max(end);
            if self.far_part.range(fs..e).next().is_some() {
                let mut tail = self.far_part.split_off(&fs);
                let mut rest = tail.split_off(&e);
                self.far_part.append(&mut rest);
            }
            self.insert_run(fs, e);
            self.follow();
        }
    }

    /// First cycle >= `c` that is not fully booked.
    #[inline]
    fn next_free(&self, c: Cycle) -> Cycle {
        let mut c = c.max(self.base);
        let end = self.end();
        while c < end {
            let w = !self.full[slot(c) >> 6] >> (c & 63);
            if w != 0 {
                return c + w.trailing_zeros() as Cycle;
            }
            c = (c | 63) + 1;
        }
        match self.far_run_containing(c) {
            Some((_, e)) => e,
            None => c,
        }
    }

    /// First fully booked cycle in `[c, stop)`, if any.
    fn next_full(&self, c: Cycle, stop: Cycle) -> Option<Cycle> {
        let mut c = c.max(self.base);
        let end = self.end();
        let lim = stop.min(end);
        while c < lim {
            let w = self.full[slot(c) >> 6] >> (c & 63);
            if w != 0 {
                let f = c + w.trailing_zeros() as Cycle;
                if f < lim {
                    return Some(f);
                }
                break;
            }
            c = (c | 63) + 1;
        }
        if stop > end {
            let c = c.max(end);
            if self.far_run_containing(c).is_some() {
                return Some(c);
            }
            if let Some((&s, _)) = self.far_runs.range(c..).next() {
                if s < stop {
                    return Some(s);
                }
            }
        }
        None
    }

    /// First cycle >= `now` with spare capacity (no reservation).
    #[cfg(test)]
    #[inline]
    pub(crate) fn first_free(&self, now: Cycle) -> Cycle {
        debug_assert!(now >= self.floor, "calendar queried at {now} below its floor {}", self.floor);
        self.next_free(now)
    }

    /// Reserve one unit at the first cycle >= `now` with spare capacity.
    #[inline]
    pub(crate) fn reserve_one(&mut self, now: Cycle) -> Cycle {
        debug_assert!(now >= self.floor, "calendar queried at {now} below its floor {}", self.floor);
        let c = self.next_free(now);
        let u = self.get(c);
        self.put(c, u + 1);
        c
    }

    /// Reserve `amount` units greedily from `now` on; returns the cycle after
    /// the last unit was granted.
    pub(crate) fn reserve_amount(&mut self, now: Cycle, mut amount: u32) -> Cycle {
        debug_assert!(now >= self.floor, "calendar queried at {now} below its floor {}", self.floor);
        let cap = self.cap as u32;
        let mut c = now;
        while amount > 0 {
            c = self.next_free(c);
            let u = self.get(c) as u32;
            let take = (cap - u).min(amount);
            self.put(c, (u + take) as u16);
            amount -= take;
            c += 1;
        }
        c
    }

    /// The cycle [`Calendar::reserve_amount`] would return for the same
    /// request, without reserving anything.
    #[inline]
    pub(crate) fn amount_end(&self, now: Cycle, mut amount: u32) -> Cycle {
        debug_assert!(now >= self.floor, "calendar queried at {now} below its floor {}", self.floor);
        let cap = self.cap as u32;
        let mut c = now;
        while amount > 0 {
            c = self.next_free(c);
            amount -= (cap - self.get(c) as u32).min(amount);
            c += 1;
        }
        c
    }

    /// First start >= `now` of `len` consecutive cycles with spare capacity
    /// (no reservation).
    pub(crate) fn first_span(&self, now: Cycle, len: u32) -> Cycle {
        debug_assert!(now >= self.floor, "calendar queried at {now} below its floor {}", self.floor);
        let len = len.max(1) as Cycle;
        let mut start = self.next_free(now);
        while let Some(f) = self.next_full(start, start + len) {
            start = self.next_free(f);
        }
        start
    }

    /// Reserve `len` consecutive fully free cycles starting at or after `now`.
    pub(crate) fn reserve_span(&mut self, now: Cycle, len: u32) -> Cycle {
        let start = self.first_span(now, len);
        self.fill(start, start + len.max(1) as Cycle);
        start
    }

    /// Units booked at cycles >= `c` (bookings below the window are
    /// forgotten). Walks the window: for statistics snapshots, not for the
    /// timing model's inner loop.
    pub(crate) fn booked_from(&self, c: Cycle) -> u64 {
        let cap = self.cap as u64;
        let mut n = 0u64;
        let (lo, hi) = (c.max(self.base).max(self.dirty_lo), self.dirty_hi.min(self.end()));
        let mut x = lo;
        while x < hi {
            if self.used.is_empty() {
                let k = (64 - (x & 63)).min(hi - x);
                let bits = (self.full[slot(x) >> 6] >> (x & 63)) & (u64::MAX >> (64 - k));
                n += bits.count_ones() as u64;
                x += k;
            } else {
                n += self.used[slot(x)] as u64;
                x += 1;
            }
        }
        let far = c.max(self.end());
        if let Some((s, e)) = self.far_run_containing(far) {
            n += (e - s.max(far)) * cap;
        }
        n += self.far_runs.range(far + 1..).map(|(&s, &e)| (e - s) * cap).sum::<u64>();
        n += self.far_part.range(far..).map(|(_, &v)| v as u64).sum::<u64>();
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn booked_from_counts_units_at_and_after_a_cycle() {
        for cap in [1u32, 8] {
            let mut cal = Calendar::new(cap);
            // In the window, partly booked cycles and a run beyond it.
            cal.reserve_amount(100, 3 * cap + 2.min(cap - 1));
            cal.reserve_span(CAL_WINDOW * 3, 50);
            cal.reserve_amount(CAL_WINDOW * 5, 1);
            let total = (3 * cap + 2.min(cap - 1)) as u64 + 50 * cap as u64 + 1;
            assert_eq!(cal.booked_from(0), total, "cap {cap}");
            assert_eq!(cal.booked_from(101), total - cap as u64, "cap {cap}");
            assert_eq!(cal.booked_from(CAL_WINDOW * 3 + 10), 40 * cap as u64 + 1, "cap {cap}");
            assert_eq!(cal.booked_from(CAL_WINDOW * 5), 1, "cap {cap}");
            assert_eq!(cal.booked_from(CAL_WINDOW * 5 + 1), 0, "cap {cap}");
        }
    }

    /// Straightforward per-cycle reference implementation.
    #[derive(Default)]
    struct Reference {
        used: std::collections::HashMap<Cycle, u32>,
        cap: u32,
    }

    impl Reference {
        fn u(&mut self, c: Cycle) -> &mut u32 {
            self.used.entry(c).or_insert(0)
        }
        fn first_free(&mut self, now: Cycle) -> Cycle {
            let mut c = now;
            while *self.u(c) >= self.cap {
                c += 1;
            }
            c
        }
        fn reserve_one(&mut self, now: Cycle) -> Cycle {
            let c = self.first_free(now);
            *self.u(c) += 1;
            c
        }
        fn reserve_amount(&mut self, now: Cycle, mut amount: u32) -> Cycle {
            let cap = self.cap;
            let mut c = now;
            while amount > 0 {
                let u = self.u(c);
                let take = (cap - (*u).min(cap)).min(amount);
                *u += take;
                amount -= take;
                c += 1;
            }
            c
        }
        fn reserve_span(&mut self, now: Cycle, len: u32) -> Cycle {
            let mut start = now;
            'search: loop {
                for k in 0..len.max(1) as u64 {
                    if *self.u(start + k) >= self.cap {
                        start += k + 1;
                        continue 'search;
                    }
                }
                for k in 0..len.max(1) as u64 {
                    *self.u(start + k) = self.cap;
                }
                return start;
            }
        }
    }

    fn rng(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn matches_reference_under_random_load() {
        for cap in [1u32, 2, 3, 16] {
            for spread in [64u64, 5_000, 40_000] {
                let mut cal = Calendar::new(cap);
                let mut r = Reference { cap, ..Default::default() };
                let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ (cap as u64 * 31 + spread);
                let mut now = 0u64;
                for i in 0..20_000 {
                    now += rng(&mut s) % 48;
                    if i % 64 == 0 {
                        cal.set_floor(now);
                    }
                    let at = now + rng(&mut s) % spread;
                    match rng(&mut s) % 4 {
                        0 => assert_eq!(cal.first_free(at), r.first_free(at)),
                        1 => assert_eq!(cal.reserve_one(at), r.reserve_one(at)),
                        2 => {
                            let a = 1 + (rng(&mut s) % 70) as u32;
                            assert_eq!(cal.reserve_amount(at, a), r.reserve_amount(at, a));
                        }
                        _ => {
                            let l = 1 + (rng(&mut s) % 60) as u32;
                            assert_eq!(cal.reserve_span(at, l), r.reserve_span(at, l), "cap {cap} spread {spread}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn matches_reference_when_overloaded() {
        // Bookings far outpace time: the backlog grows past the dense window.
        for cap in [1u32, 4] {
            let mut cal = Calendar::new(cap);
            let mut r = Reference { cap, ..Default::default() };
            let mut s = 0x2545_F491_4F6C_DD1Du64 ^ cap as u64;
            let mut now = 0u64;
            for _ in 0..1500 {
                now += rng(&mut s) % 3;
                cal.set_floor(now);
                let at = now + rng(&mut s) % 100;
                if rng(&mut s).is_multiple_of(2) {
                    let l = 1 + (rng(&mut s) % 100) as u32;
                    assert_eq!(cal.reserve_span(at, l), r.reserve_span(at, l));
                } else {
                    let a = 1 + (rng(&mut s) % 200) as u32;
                    assert_eq!(cal.reserve_amount(at, a), r.reserve_amount(at, a));
                }
                assert_eq!(cal.first_free(now), r.first_free(now));
            }
        }
    }

    #[test]
    fn matches_reference_with_floor_jumps() {
        for cap in [1u32, 3] {
            let mut cal = Calendar::new(cap);
            let mut r = Reference { cap, ..Default::default() };
            let mut s = 0x1234_5678_9ABC_DEF1u64 ^ cap as u64;
            let mut now = 0u64;
            for i in 0..6000 {
                now += match rng(&mut s) % 10 {
                    0 => rng(&mut s) % 30_000,
                    1 => rng(&mut s) % 9_000,
                    _ => rng(&mut s) % 40,
                };
                if i % 3 == 0 {
                    cal.set_floor(now);
                }
                let at = now + rng(&mut s) % [50, 9000, 20_000][(rng(&mut s) % 3) as usize];
                match rng(&mut s) % 4 {
                    0 => assert_eq!(cal.first_free(at), r.first_free(at)),
                    1 => assert_eq!(cal.reserve_one(at), r.reserve_one(at)),
                    2 => {
                        let a = 1 + (rng(&mut s) % 70) as u32;
                        assert_eq!(cal.reserve_amount(at, a), r.reserve_amount(at, a));
                    }
                    _ => {
                        let l = 1 + (rng(&mut s) % 400) as u32;
                        assert_eq!(cal.reserve_span(at, l), r.reserve_span(at, l), "op {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn long_spans_are_cheap() {
        let mut cal = Calendar::new(1);
        let mut last = 0;
        // Each span is twice as long as the previous one: per-cycle booking
        // would take ~2^40 steps.
        for k in 0..40 {
            last = cal.reserve_span(0, 1u32 << k.min(31));
        }
        assert!(last > 1 << 32);
        assert_eq!(cal.first_free(5), cal.next_free(last));
    }

    #[test]
    fn far_bookings_never_move_the_window_past_the_floor() {
        for cap in [1u32, 4] {
            let mut cal = Calendar::new(cap);
            cal.set_floor(1000);
            // A booking more than `PRUNE_AGE` cycles ahead of the floor.
            let far = 1000 + PRUNE_AGE + 5 * CAL_WINDOW;
            assert_eq!(cal.reserve_one(far), far);
            cal.reserve_span(far + 10, 100);
            cal.set_floor(1001);
            // The cycles at the floor are still free.
            assert_eq!(cal.first_free(1001), 1001);
            assert_eq!(cal.reserve_one(1001), 1001);
            assert_eq!(cal.reserve_span(1002, 4), 1002);
            // And the far bookings are still there.
            assert_eq!(cal.first_free(far + 10), far + 110);
            assert_eq!(cal.booked_from(far), 1 + 100 * cap as u64);
        }
    }

    #[test]
    fn without_a_floor_old_bookings_are_pruned() {
        let mut cal = Calendar::new(1);
        cal.reserve_span(0, 10);
        cal.reserve_one(PRUNE_AGE + CAL_WINDOW * 2);
        // Bookings `PRUNE_AGE` behind the newest one are forgotten.
        assert_eq!(cal.booked_from(0), 1);
    }

    #[test]
    fn long_backlog_never_double_books() {
        let mut cal = Calendar::new(1);
        let mut last = 0;
        for _ in 0..50_000 {
            last = cal.reserve_one(0);
        }
        assert_eq!(last, 49_999);
    }
}
