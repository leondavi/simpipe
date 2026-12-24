//! CPU timing models and their shared building blocks.

pub mod inorder;
pub mod ooo;

use std::collections::VecDeque;

use crate::config::FuPool;
use crate::isa::Frontend;
use crate::mem::{AccessKind, MemSystem};
use crate::types::{Addr, Cycle, MicroOp, OpClass, SimError, SimResult};

/// A hardware thread's correct-path micro-op stream, backed by a
/// functional frontend. Squashed micro-ops can be pushed back to the front
/// so they are re-fetched exactly (memory-order violation replay).
pub struct ThreadCtx {
    pub tid: u32,
    pub fe: Box<dyn Frontend>,
    /// Added to this thread's instruction and data addresses (on top of the
    /// core's `addr_offset`) so the private address spaces of hardware
    /// threads sharing a core's caches don't alias.
    pub addr_space: u64,
    pending: VecDeque<MicroOp>,
    scratch: Vec<MicroOp>,
    fe_done: bool,
    /// The frontend itself has finished (exit, error or ROI end).
    fe_ended: bool,
    pub error: Option<SimError>,
    /// Stop pulling after this many macro-instructions (0 = unlimited).
    pub max_insts: u64,
    pulled: u64,
    /// When set, the stream ends at the first ROI-end marker.
    pub stop_at_roi_end: bool,
    roi_seen: usize,
    /// The stream ended at an ROI-end marker: the program itself has not
    /// finished (see [`ThreadCtx::finish_untimed`]).
    roi_ended: bool,
}

impl ThreadCtx {
    pub fn new(tid: u32, fe: Box<dyn Frontend>) -> Self {
        let roi_seen = fe.roi_events().len();
        ThreadCtx {
            tid,
            fe,
            addr_space: 0,
            pending: VecDeque::with_capacity(64),
            scratch: Vec::with_capacity(8),
            fe_done: false,
            fe_ended: false,
            error: None,
            max_insts: 0,
            pulled: 0,
            stop_at_roi_end: false,
            roi_seen,
            roi_ended: false,
        }
    }

    #[inline]
    fn refill(&mut self) {
        while self.pending.is_empty() && !self.fe_done {
            if self.max_insts != 0 && self.pulled >= self.max_insts {
                self.fe_done = true;
                break;
            }
            self.scratch.clear();
            match self.fe.step(&mut self.scratch) {
                Ok(true) => {
                    self.pulled += 1;
                    self.pending.extend(self.scratch.drain(..));
                    if self.stop_at_roi_end {
                        let ev = self.fe.roi_events();
                        if ev.len() > self.roi_seen {
                            self.roi_seen = ev.len();
                            if ev.last().map(|e| !e.1).unwrap_or(false) {
                                self.fe_done = true;
                                self.fe_ended = true;
                                self.roi_ended = true;
                            }
                        }
                    }
                }
                Ok(false) => {
                    self.fe_done = true;
                    self.fe_ended = true;
                }
                Err(e) => {
                    self.error = Some(e);
                    self.fe_done = true;
                    self.fe_ended = true;
                }
            }
        }
    }

    #[inline]
    pub fn peek(&mut self) -> Option<&MicroOp> {
        self.refill();
        self.pending.front()
    }

    #[inline]
    pub fn pop(&mut self) -> Option<MicroOp> {
        self.refill();
        self.pending.pop_front()
    }

    /// Re-inject squashed micro-ops (in program order) ahead of the stream.
    pub fn replay(&mut self, uops: impl DoubleEndedIterator<Item = MicroOp>) {
        for u in uops.rev() {
            self.pending.push_front(u);
        }
    }

    /// Macro-instructions pulled from the frontend so far.
    pub fn pulled(&self) -> u64 {
        self.pulled
    }

    /// Allow the stream to deliver instructions up to `limit` pulled in
    /// total (0 = unlimited). Re-opens a stream stopped by a previous limit.
    pub fn set_limit(&mut self, limit: u64) {
        self.max_insts = limit;
        if !self.fe_ended {
            self.fe_done = false;
        }
    }

    /// After the stream stopped at the end of the region of interest, run
    /// the rest of the program functionally (untimed), so that its output
    /// and exit code are complete. Does nothing otherwise.
    pub fn finish_untimed(&mut self) -> SimResult<()> {
        if std::mem::take(&mut self.roi_ended) {
            crate::isa::run_functional(self.fe.as_mut(), u64::MAX)?;
        }
        Ok(())
    }

    /// The program itself has ended (not just a limit).
    pub fn program_ended(&self) -> bool {
        self.fe_ended && self.pending.is_empty()
    }

    /// True once the stream is exhausted.
    pub fn finished(&mut self) -> bool {
        self.refill();
        self.pending.is_empty() && self.fe_done
    }
}

#[derive(Clone, Copy, Debug)]
struct FuMap {
    pool: usize,
    latency: u32,
    /// Cycles a unit stays busy per operation.
    occupancy: u32,
}

#[derive(Clone, Debug)]
pub struct PoolState {
    pub name: String,
    /// Next cycle each unit can accept an operation.
    units: Vec<Cycle>,
    pub busy: u64,
    /// Busy cycles of each unit (`busy` is their sum).
    pub unit_busy: Vec<u64>,
}

/// Functional-unit availability tracker.
#[derive(Clone, Debug)]
pub struct FuTable {
    map: [Option<FuMap>; OpClass::COUNT],
    pub pools: Vec<PoolState>,
}

impl FuTable {
    pub fn new(pools: &[FuPool]) -> Self {
        let mut map = [None; OpClass::COUNT];
        let mut states = Vec::new();
        for (pi, p) in pools.iter().enumerate() {
            let n = p.count.max(1) as usize;
            states.push(PoolState { name: p.name.clone(), units: vec![0; n], busy: 0, unit_busy: vec![0; n] });
            for op in &p.ops {
                if map[op.class.idx()].is_none() {
                    let latency = op.latency.max(1);
                    let occupancy = match (op.interval, op.pipelined) {
                        (0, true) => 1,
                        (0, false) => latency,
                        (i, _) => i,
                    };
                    map[op.class.idx()] = Some(FuMap { pool: pi, latency, occupancy });
                }
            }
        }
        if states.is_empty() {
            states.push(PoolState { name: "generic".into(), units: vec![0; 1], busy: 0, unit_busy: vec![0; 1] });
        }
        // Unmapped classes fall back to the first pool with latency 1.
        for m in map.iter_mut() {
            if m.is_none() {
                *m = Some(FuMap { pool: 0, latency: 1, occupancy: 1 });
            }
        }
        FuTable { map, pools: states }
    }

    #[inline]
    pub fn latency(&self, c: OpClass) -> u32 {
        self.map[c.idx()].map(|m| m.latency).unwrap_or(1)
    }

    /// Try to start an operation of class `c` at `now`; returns its latency.
    #[inline]
    pub fn try_issue(&mut self, c: OpClass, now: Cycle) -> Option<u32> {
        let m = self.map[c.idx()]?;
        let pool = &mut self.pools[m.pool];
        for (u, b) in pool.units.iter_mut().zip(pool.unit_busy.iter_mut()) {
            if *u <= now {
                let occ = m.occupancy as u64;
                *u = now + occ;
                pool.busy += occ;
                *b += occ;
                return Some(m.latency);
            }
        }
        None
    }

    /// Busy cycles of every unit of every pool (pool order).
    pub fn unit_busy(&self) -> Vec<Vec<u64>> {
        self.pools.iter().map(|p| p.unit_busy.clone()).collect()
    }

    /// Earliest cycle after `now` at which a busy unit of any pool frees
    /// up (`now` if none is busy).
    pub fn next_free_after(&self, now: Cycle) -> Cycle {
        self.pools.iter().filter_map(|p| p.units.iter().copied().filter(|&u| u > now).min()).min().unwrap_or(now)
    }

    /// Earliest cycle any unit serving `c` frees up.
    pub fn next_free(&self, c: OpClass) -> Cycle {
        match self.map[c.idx()] {
            Some(m) => self.pools[m.pool].units.iter().copied().min().unwrap_or(0),
            None => 0,
        }
    }
}

/// Memory-side handles of one core.
#[derive(Clone, Copy, Debug)]
pub struct CoreMemPorts {
    pub l1i: usize,
    pub l1d: usize,
    pub perfect: bool,
    pub l1i_latency: u32,
    pub l1d_latency: u32,
    /// Added to every address so private address spaces don't alias in shared caches.
    pub addr_offset: u64,
}

impl CoreMemPorts {
    #[inline]
    pub fn load(&self, mem: &mut MemSystem, addr: Addr, pc: Addr, now: Cycle) -> Cycle {
        if self.perfect {
            now + self.l1d_latency as u64
        } else {
            mem.access(self.l1d, addr.wrapping_add(self.addr_offset), AccessKind::Read, pc, now)
        }
    }
    #[inline]
    pub fn store(&self, mem: &mut MemSystem, addr: Addr, pc: Addr, now: Cycle) -> Cycle {
        if self.perfect {
            now + 1
        } else {
            mem.access(self.l1d, addr.wrapping_add(self.addr_offset), AccessKind::Write, pc, now)
        }
    }
    /// Instruction fetch; returns the cycle the line is available.
    #[inline]
    pub fn fetch(&self, mem: &mut MemSystem, pc: Addr, now: Cycle) -> Cycle {
        if self.perfect {
            now + self.l1i_latency as u64
        } else {
            mem.access(self.l1i, pc.wrapping_add(self.addr_offset), AccessKind::Fetch, pc, now)
        }
    }
}

#[inline]
pub(crate) fn overlaps(a: Addr, asz: u8, b: Addr, bsz: u8) -> bool {
    a < b.wrapping_add(bsz as u64) && b < a.wrapping_add(asz as u64)
}

#[inline]
pub(crate) fn covers(store: Addr, ssz: u8, load: Addr, lsz: u8) -> bool {
    store <= load && load + lsz as u64 <= store + ssz as u64
}
