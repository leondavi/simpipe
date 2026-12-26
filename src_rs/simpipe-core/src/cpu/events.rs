//! Bucketed event queues of the out-of-order core.
//!
//! The core's wake-ups and completions are almost all due within a few
//! dozen cycles. A timing wheel of 64 one-cycle buckets holds those (O(1)
//! insertion, removal by cycle), and a binary heap holds the rest (DRAM
//! misses and other long latencies).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::types::Cycle;

const SLOTS: usize = 64;

/// Micro-op ids due at given cycles. Everything due at or before the last
/// [`WakeWheel::drain`] has been delivered. (`Default` is an empty
/// placeholder without buckets, for `std::mem::take`.)
#[derive(Clone, Default)]
pub(crate) struct WakeWheel {
    /// Ids due at cycle `c`, for `c` in `base .. base + SLOTS`, in bucket `c % SLOTS`.
    slots: Vec<Vec<u64>>,
    /// Bit `i`: bucket `i` is not empty.
    mask: u64,
    /// The earliest cycle not yet drained.
    base: Cycle,
    /// Entries due at or after `base + SLOTS` when they were added.
    far: BinaryHeap<Reverse<(Cycle, u64)>>,
}

impl WakeWheel {
    pub fn with_capacity(far: usize) -> Self {
        WakeWheel { slots: vec![Vec::new(); SLOTS], mask: 0, base: 0, far: BinaryHeap::with_capacity(far) }
    }

    /// Add `id`, due at cycle `at` (a cycle already drained counts as the next).
    #[inline]
    pub fn push(&mut self, at: Cycle, id: u64) {
        let at = at.max(self.base);
        if at - self.base < SLOTS as u64 {
            let i = at as usize % SLOTS;
            self.slots[i].push(id);
            self.mask |= 1 << i;
        } else {
            self.far.push(Reverse((at, id)));
        }
    }

    /// Hand every id due at or before `now` to `f` (in no particular order).
    #[inline]
    pub fn drain(&mut self, now: Cycle, mut f: impl FnMut(u64)) {
        if now < self.base {
            return;
        }
        if self.mask != 0 {
            let span = now - self.base;
            // Buckets of the cycles `base ..= now`, rotated so that bit 0 is `base`.
            let rot = self.mask.rotate_right((self.base % SLOTS as u64) as u32);
            let mut due = if span >= SLOTS as u64 - 1 { rot } else { rot & ((2u64 << span) - 1) };
            while due != 0 {
                let k = due.trailing_zeros() as u64;
                due &= due - 1;
                let i = ((self.base + k) % SLOTS as u64) as usize;
                for id in self.slots[i].drain(..) {
                    f(id);
                }
                self.mask &= !(1 << i);
            }
        }
        while let Some(&Reverse((t, id))) = self.far.peek() {
            if t > now {
                break;
            }
            self.far.pop();
            f(id);
        }
        self.base = now + 1;
    }

    /// The earliest cycle with an entry (an entry added for a cycle already
    /// drained reports the first cycle not drained).
    #[inline]
    pub fn first(&self) -> Option<Cycle> {
        let near = (self.mask != 0).then(|| {
            let rot = self.mask.rotate_right((self.base % SLOTS as u64) as u32);
            self.base + rot.trailing_zeros() as u64
        });
        let far = self.far.peek().map(|r| r.0 .0);
        match (near, far) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Keep only the ids for which `keep` holds.
    pub fn retain(&mut self, mut keep: impl FnMut(u64) -> bool) {
        for i in 0..SLOTS {
            if self.mask & (1 << i) != 0 {
                self.slots[i].retain(|&id| keep(id));
                if self.slots[i].is_empty() {
                    self.mask &= !(1 << i);
                }
            }
        }
        let far = std::mem::take(&mut self.far);
        self.far = far.into_iter().filter(|r| keep(r.0 .1)).collect();
    }
}

/// Completion cycles of issued micro-ops (a multiset). Cycles at or before
/// the last [`CompletionWheel::drop_until`] are gone.
#[derive(Clone)]
pub(crate) struct CompletionWheel {
    counts: [u32; SLOTS],
    mask: u64,
    base: Cycle,
    far: BinaryHeap<Reverse<Cycle>>,
    len: usize,
}

impl CompletionWheel {
    pub fn with_capacity(far: usize) -> Self {
        CompletionWheel { counts: [0; SLOTS], mask: 0, base: 0, far: BinaryHeap::with_capacity(far), len: 0 }
    }

    #[inline]
    pub fn push(&mut self, at: Cycle) {
        let at = at.max(self.base);
        self.len += 1;
        if at - self.base < SLOTS as u64 {
            let i = at as usize % SLOTS;
            self.counts[i] += 1;
            self.mask |= 1 << i;
        } else {
            self.far.push(Reverse(at));
        }
    }

    /// Forget every completion at or before `now`.
    #[inline]
    pub fn drop_until(&mut self, now: Cycle) {
        if now < self.base {
            return;
        }
        if self.mask != 0 {
            let span = now - self.base;
            let rot = self.mask.rotate_right((self.base % SLOTS as u64) as u32);
            let mut due = if span >= SLOTS as u64 - 1 { rot } else { rot & ((2u64 << span) - 1) };
            while due != 0 {
                let k = due.trailing_zeros() as u64;
                due &= due - 1;
                let i = ((self.base + k) % SLOTS as u64) as usize;
                self.len -= self.counts[i] as usize;
                self.counts[i] = 0;
                self.mask &= !(1 << i);
            }
        }
        while self.far.peek().is_some_and(|&Reverse(c)| c <= now) {
            self.far.pop();
            self.len -= 1;
        }
        self.base = now + 1;
    }

    /// The earliest completion still held.
    #[inline]
    pub fn first(&self) -> Option<Cycle> {
        let near = (self.mask != 0).then(|| {
            let rot = self.mask.rotate_right((self.base % SLOTS as u64) as u32);
            self.base + rot.trailing_zeros() as u64
        });
        let far = self.far.peek().map(|r| r.0);
        match (near, far) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }
}
