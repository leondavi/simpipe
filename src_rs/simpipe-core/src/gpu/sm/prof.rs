//! Per-instruction profile of a CU: executions, active lanes, memory
//! transactions, bank conflicts and the issue-slot stalls attributed to the
//! instruction a stalled SG waits at.

use super::Reason;

/// Counters of one instruction on one CU.
#[derive(Clone, Copy, Default)]
pub(super) struct PcCounters {
    pub(super) execs: u64,
    pub(super) threads: u64,
    /// Stalled issue slots by reason (`reason_index`).
    pub(super) stalls: [u64; 5],
    pub(super) sectors: u64,
    pub(super) transactions: u64,
    pub(super) bank_conflicts: u64,
}

#[derive(Clone, Default)]
pub(super) struct SmProfile {
    pub(super) pcs: Vec<PcCounters>,
    /// Per scheduler, in the last evaluated cycle: the instruction the first
    /// stalled candidate SG waited at, the stall reason and the issue slots
    /// it left unused (the slots `StallBreakdown` charges to that reason).
    now: Vec<Option<(u32, u8, u64)>>,
}

/// Index of a stall reason in `PcCounters::stalls` (the field order of
/// `PcStalls`).
pub(super) fn reason_index(r: Reason) -> u8 {
    match r {
        Reason::Scoreboard => 0,
        Reason::Memory => 1,
        Reason::Pipeline => 2,
        Reason::MemThrottle => 3,
        Reason::Barrier => 4,
    }
}

impl SmProfile {
    pub(super) fn new(ninstrs: usize, nsched: usize) -> Self {
        SmProfile { pcs: vec![PcCounters::default(); ninstrs], now: vec![None; nsched] }
    }

    /// Scheduler `s` left `slots` slots unused this cycle because the SG at
    /// `pc` stalled for `r` (None: it issued on every slot, or had no SG).
    #[inline]
    pub(super) fn set(&mut self, s: usize, stall: Option<(u32, Reason, u64)>) {
        self.now[s] = stall.filter(|x| x.2 > 0).map(|(pc, r, n)| (pc, reason_index(r), n));
    }

    /// The CU has no SGs: nothing to attribute.
    #[inline]
    pub(super) fn clear(&mut self) {
        self.now.fill(None);
    }

    /// Account `n` cycles that look like the last evaluated one.
    #[inline]
    pub(super) fn account(&mut self, n: u64) {
        for &(pc, r, slots) in self.now.iter().flatten() {
            self.pcs[pc as usize].stalls[r as usize] += slots * n;
        }
    }
}
