//! CPU timing models and their shared building blocks.

pub(crate) mod events;
pub mod inorder;
pub mod ooo;

use std::collections::VecDeque;

use crate::config::FuPool;
use crate::isa::Frontend;
use crate::mem::{AccessKind, MemSystem};
use crate::types::{Addr, Cycle, MicroOp, OpClass, SimError, SimResult};

/// What a hardware thread is doing (see [`HwThreadState`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HwThreadRun {
    /// Fetching and executing its program.
    #[default]
    Active,
    /// Fetch waits for a mispredicted branch to resolve.
    Recovering,
    /// Fetching down the wrong path of a misprediction (`ooo.wrong_path`).
    WrongPath,
    /// A hardware context of a multithreaded process with no software
    /// thread to run.
    Waiting,
    /// Its program ended (or its instruction limit was reached) and every
    /// instruction has left the core.
    Done,
}

/// A snapshot of one hardware thread of a core: where it is and how much of
/// the core it holds. In-order cores report no reorder buffer or queues
/// beyond their fetch queue.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct HwThreadState {
    pub core: u32,
    /// The thread's number within its core.
    pub thread: u32,
    /// Hardware thread id over the whole machine (the hart id programs see).
    pub tid: u32,
    /// Next instruction the thread's frontend executes.
    pub pc: Addr,
    pub state: HwThreadRun,
    /// Instructions committed by this thread.
    pub insts: u64,
    /// Entries the thread holds in the reorder buffer, the issue queue, the
    /// load and store queues, the store buffer and its fetch buffer.
    pub rob: u32,
    pub iq: u32,
    pub lq: u32,
    pub sq: u32,
    pub store_buffer: u32,
    /// Micro-ops fetched and not yet renamed or issued (out-of-order: in
    /// the fetch buffer or still in the frontend pipeline stages).
    pub fetch_queue: u32,
}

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
    /// Fetching down a wrong path (see [`ThreadCtx::begin_wrong_path`]).
    wp_active: bool,
    /// The wrong path stopped (system call, fault, illegal instruction...).
    wp_stalled: bool,
    wp_pending: VecDeque<MicroOp>,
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
            wp_active: false,
            wp_stalled: false,
            wp_pending: VecDeque::new(),
        }
    }

    /// Start delivering a wrong path at `pc`, right after the mispredicted
    /// branch was pulled: [`ThreadCtx::peek`] and [`ThreadCtx::pop`] then
    /// return micro-ops the frontend executes speculatively, until
    /// [`ThreadCtx::end_wrong_path`] restores its state. Returns false (and
    /// changes nothing) when the frontend cannot do it, or when correct-path
    /// micro-ops are still queued (a replay) so its state is not the
    /// branch's.
    pub fn begin_wrong_path(&mut self, pc: Addr) -> bool {
        if self.wp_active || !self.pending.is_empty() || self.fe_ended || !self.fe.spec_enter(pc) {
            return false;
        }
        self.wp_active = true;
        self.wp_stalled = false;
        true
    }

    /// Send the wrong path to `pc` (the branch predictor disagrees with the
    /// direction the speculative execution computed).
    pub fn redirect_wrong_path(&mut self, pc: Addr) {
        if self.wp_active {
            self.wp_pending.clear();
            self.wp_stalled = false;
            self.fe.spec_redirect(pc);
        }
    }

    /// Squash the wrong path: the frontend is back at the state after the
    /// mispredicted branch.
    pub fn end_wrong_path(&mut self) {
        if self.wp_active {
            self.fe.spec_exit();
            self.wp_pending.clear();
            self.wp_active = false;
            self.wp_stalled = false;
        }
    }

    /// Delivering a wrong path.
    #[inline]
    pub fn in_wrong_path(&self) -> bool {
        self.wp_active
    }

    /// The wrong path stopped before an instruction it must not execute.
    #[inline]
    pub fn wrong_path_stalled(&self) -> bool {
        self.wp_active && self.wp_stalled && self.wp_pending.is_empty()
    }

    fn refill_wrong_path(&mut self) {
        while self.wp_pending.is_empty() && !self.wp_stalled {
            self.scratch.clear();
            if self.fe.spec_step(&mut self.scratch) {
                self.wp_pending.extend(self.scratch.drain(..));
            } else {
                self.wp_stalled = true;
            }
        }
    }

    #[inline]
    fn refill(&mut self) {
        while self.pending.is_empty() && !self.fe_done && !self.wp_active {
            if self.max_insts != 0 && self.pulled >= self.max_insts {
                self.fe_done = true;
                break;
            }
            self.scratch.clear();
            match self.fe.step(&mut self.scratch) {
                Ok(true) => {
                    if self.scratch.is_empty() && self.fe.waiting() {
                        // No thread to run on this hardware context yet.
                        break;
                    }
                    self.pulled += 1;
                    if let [u] = self.scratch[..] {
                        self.pending.push_back(u);
                    } else {
                        self.pending.extend(self.scratch.drain(..));
                    }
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
        if self.wp_active {
            return self.peek_wrong_path();
        }
        self.refill();
        self.pending.front()
    }

    #[inline]
    pub fn pop(&mut self) -> Option<MicroOp> {
        if self.wp_active {
            return self.pop_wrong_path();
        }
        self.refill();
        self.pending.pop_front()
    }

    #[cold]
    #[inline(never)]
    fn peek_wrong_path(&mut self) -> Option<&MicroOp> {
        self.refill_wrong_path();
        self.wp_pending.front()
    }

    #[cold]
    #[inline(never)]
    fn pop_wrong_path(&mut self) -> Option<MicroOp> {
        self.refill_wrong_path();
        self.wp_pending.pop_front()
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

    /// The hardware context waits for a thread to run (a multithreaded
    /// process): nothing will arrive until the scheduler gives it one, and
    /// the simulation then ticks its core (see [`crate::threads`]).
    pub fn waiting(&self) -> bool {
        self.pending.is_empty() && !self.fe_done && self.fe.waiting()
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

    /// Try to start an operation of class `c` at `now`; returns its latency
    /// and the index of the unit it took in its pool (for [`FuTable::occupy`]).
    #[inline]
    pub fn try_issue(&mut self, c: OpClass, now: Cycle) -> Option<(u32, usize)> {
        let m = self.map[c.idx()]?;
        let pool = &mut self.pools[m.pool];
        for (i, (u, b)) in pool.units.iter_mut().zip(pool.unit_busy.iter_mut()).enumerate() {
            if *u <= now {
                let occ = m.occupancy as u64;
                *u = now + occ;
                pool.busy += occ;
                *b += occ;
                return Some((m.latency, i));
            }
        }
        None
    }

    /// A bit identifying the pool that serves `c` (0 past the 64th pool):
    /// callers that issue several operations in one cycle mark the pools
    /// [`FuTable::try_issue`] found exhausted, and skip their other
    /// operations that cycle. (A failed `try_issue` stays failed for the
    /// rest of the cycle: issuing only makes units busier, and a unit
    /// shortened by [`FuTable::occupy`] belongs to an operation this pool
    /// had just accepted.)
    #[inline]
    pub fn pool_bit(&self, c: OpClass) -> u64 {
        match self.map[c.idx()] {
            Some(m) if m.pool < 64 => 1 << m.pool,
            _ => 0,
        }
    }

    /// Extend (or shorten) the occupancy of unit `unit` (as returned by
    /// [`FuTable::try_issue`]), which an operation of class `c` took at
    /// `now` with the static occupancy, to end at `until`: the dynamic
    /// timing of a custom unit.
    pub fn occupy(&mut self, c: OpClass, unit: usize, now: Cycle, until: Cycle) {
        let Some(m) = self.map[c.idx()] else { return };
        let pool = &mut self.pools[m.pool];
        let taken = now + m.occupancy as u64;
        if pool.units.get(unit) == Some(&taken) {
            pool.units[unit] = until;
            let delta = until as i64 - taken as i64;
            pool.busy = pool.busy.saturating_add_signed(delta);
            pool.unit_busy[unit] = pool.unit_busy[unit].saturating_add_signed(delta);
        }
    }

    /// Busy cycles of every unit of every pool (pool order).
    pub fn unit_busy(&self) -> Vec<Vec<u64>> {
        self.pools.iter().map(|p| p.unit_busy.clone()).collect()
    }

    /// Busy cycles of every unit booked after cycle `at` (the remaining
    /// occupancy of the operation it holds).
    pub fn unit_ahead(&self, at: Cycle) -> Vec<Vec<u64>> {
        self.pools
            .iter()
            .map(|p| p.units.iter().zip(&p.unit_busy).map(|(&u, &b)| u.saturating_sub(at).min(b)).collect())
            .collect()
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

/// Completion of a custom-unit operation issued at `now` with dynamic
/// timing `t`: it starts once its input lines have arrived through the L1D
/// (and no earlier than its memory-port floor), computes for `t.latency`
/// cycles, then writes its output lines (posted, as committed stores). The
/// unit stays occupied for `t.busy` cycles from issue, or, if it is not
/// pipelined, until `t.busy` cycles after the start (it cannot take
/// another operation while this one waits for its inputs); `unit` is the
/// unit it took ([`FuTable::try_issue`]). `lines` hold
/// line addresses, writes with bit 0 set; `space` is the thread's
/// address-space tag.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn custom_complete(
    ports: &CoreMemPorts,
    fus: &mut FuTable,
    mem: &mut MemSystem,
    class: OpClass,
    unit: usize,
    lines: &[u64],
    t: crate::ext::CxTiming,
    pc: Addr,
    space: u64,
    now: Cycle,
) -> Cycle {
    let mut start = now + t.mem_floor as u64;
    for &l in lines.iter().filter(|&&l| l & 1 == 0) {
        start = start.max(ports.load(mem, l.wrapping_add(space), pc, now));
    }
    let complete = start + t.latency.max(1) as u64;
    for &l in lines.iter().filter(|&&l| l & 1 == 1) {
        ports.store(mem, (l & !1).wrapping_add(space), 0, pc, complete);
    }
    let from = if t.blocking { start } else { now };
    fus.occupy(class, unit, now, from + t.busy.max(1) as u64);
    complete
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
    /// A store of `bytes` bytes (0: a whole line).
    #[inline]
    pub fn store(&self, mem: &mut MemSystem, addr: Addr, bytes: u32, pc: Addr, now: Cycle) -> Cycle {
        if self.perfect {
            now + 1
        } else {
            mem.store(self.l1d, addr.wrapping_add(self.addr_offset), bytes, pc, now)
        }
    }
    /// [`CoreMemPorts::load`] that also returns how many cache levels the
    /// access missed (0 = L1 hit) and how many levels there are.
    #[inline]
    pub(crate) fn load_depth(&self, mem: &mut MemSystem, addr: Addr, pc: Addr, now: Cycle) -> (Cycle, u8, u8) {
        if self.perfect {
            return (now + self.l1d_latency as u64, 0, 1);
        }
        let probe = MissProbe::new(mem, self.l1d);
        let t = self.load(mem, addr, pc, now);
        (t, probe.depth(mem), probe.levels())
    }

    /// [`CoreMemPorts::load_exclusive`] that also returns how many cache
    /// levels the access missed and how many levels there are.
    #[inline]
    pub(crate) fn load_exclusive_depth(
        &self,
        mem: &mut MemSystem,
        addr: Addr,
        pc: Addr,
        now: Cycle,
    ) -> (Cycle, u8, u8) {
        if self.perfect {
            return (now + self.l1d_latency as u64, 0, 1);
        }
        let probe = MissProbe::new(mem, self.l1d);
        let t = self.load_exclusive(mem, addr, pc, now);
        (t, probe.depth(mem), probe.levels())
    }

    /// [`CoreMemPorts::store`] that also returns how many cache levels the
    /// write missed.
    #[inline]
    pub(crate) fn store_depth(&self, mem: &mut MemSystem, addr: Addr, bytes: u32, pc: Addr, now: Cycle) -> (Cycle, u8) {
        if self.perfect {
            return (now + 1, 0);
        }
        let probe = MissProbe::new(mem, self.l1d);
        let t = self.store(mem, addr, bytes, pc, now);
        (t, probe.depth(mem))
    }

    /// [`CoreMemPorts::fetch`] that also returns how many levels missed.
    #[inline]
    pub(crate) fn fetch_depth(&self, mem: &mut MemSystem, pc: Addr, now: Cycle) -> (Cycle, u8) {
        if self.perfect {
            return (now + self.l1i_latency as u64, 0);
        }
        let probe = MissProbe::new(mem, self.l1i);
        let t = self.fetch(mem, pc, now);
        (t, probe.depth(mem))
    }

    /// The read of an atomic read-modify-write: it also takes ownership of
    /// the line when caches are coherent (the write follows at once).
    #[inline]
    pub fn load_exclusive(&self, mem: &mut MemSystem, addr: Addr, pc: Addr, now: Cycle) -> Cycle {
        if self.perfect {
            now + self.l1d_latency as u64
        } else {
            mem.access_exclusive(self.l1d, addr.wrapping_add(self.addr_offset), pc, now)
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

/// Per-PC profile counters of a core (see [`crate::stats::PcProfile`]).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PcAcc {
    pub count: u64,
    pub stall: u64,
    pub l1d: u64,
    pub l2: u64,
    pub l3: u64,
    pub mispredicts: u64,
    pub loads: u64,
    pub load_lat: u64,
    /// Head-of-window stall cycles: L1, L2, L3, memory, store buffer, core.
    pub stall_by: [u64; 6],
    pub bad_spec: u64,
}

impl PcAcc {
    /// Count a memory access of this PC that missed `depth` cache levels.
    #[inline]
    pub fn miss(&mut self, depth: u8) {
        self.l1d += (depth >= 1) as u64;
        self.l2 += (depth >= 2) as u64;
        self.l3 += (depth >= 3) as u64;
    }

    pub fn to_profile(self, pc: Addr) -> crate::stats::PcProfile {
        let b = &self.stall_by;
        crate::stats::PcProfile {
            pc,
            count: self.count,
            stall_cycles: self.stall,
            l1d_misses: self.l1d,
            l2_misses: self.l2,
            l3_misses: self.l3,
            mispredicts: self.mispredicts,
            loads: self.loads,
            avg_load_latency: if self.loads > 0 { self.load_lat as f64 / self.loads as f64 } else { 0.0 },
            stall_l1: b[0],
            stall_l2: b[1],
            stall_l3: b[2],
            stall_dram: b[3],
            stall_store: b[4],
            stall_core: b[5],
            bad_spec_cycles: self.bad_spec,
        }
    }
}

/// Top-down memory level of an access that missed `depth` of `levels`
/// cache levels: 0 = L1, 1 = L2, 2 = L3 (or deeper cache), 3 = memory.
#[inline]
pub(crate) fn mem_level(depth: u8, levels: u8) -> usize {
    if depth >= levels.max(1) {
        3
    } else {
        (depth as usize).min(2)
    }
}

/// How many cache levels a core's demand access missed: the memory
/// system's demand-miss total ([`MemSystem::demand_misses`]) sampled before
/// the access, compared afterwards. Every level misses an access at most
/// once, and prefetches and write-backs are not demand misses, so the
/// difference is the depth (0 = L1 hit, `levels` = served by memory),
/// whichever L3 slice or crossbar path served the access.
#[derive(Clone, Copy)]
pub(crate) struct MissProbe {
    levels: u8,
    before: u64,
}

impl MissProbe {
    #[inline]
    pub(crate) fn new(mem: &MemSystem, first: usize) -> Self {
        let mut levels = 0u8;
        let mut n = Some(first);
        while let Some(i) = n {
            if levels == 8 || i >= mem.caches.len() {
                break;
            }
            levels += 1;
            n = mem.caches[i].next;
        }
        MissProbe { levels, before: mem.demand_misses }
    }

    /// Levels that missed since `new`, counted from the first.
    #[inline]
    pub(crate) fn depth(&self, mem: &MemSystem) -> u8 {
        self.depth_since(mem, self.before)
    }

    /// The memory system's demand-miss total now (for
    /// [`MissProbe::depth_since`]), so that one probe serves every access.
    #[inline]
    pub(crate) fn snapshot(&self, mem: &MemSystem) -> u64 {
        mem.demand_misses
    }

    /// Levels that missed since `before` was taken.
    #[inline]
    pub(crate) fn depth_since(&self, mem: &MemSystem, before: u64) -> u8 {
        (mem.demand_misses - before).min(self.levels as u64) as u8
    }

    /// Cache levels on the path (a depth equal to this means memory).
    #[inline]
    pub(crate) fn levels(&self) -> u8 {
        self.levels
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::FuOp;

    /// A custom unit's dynamic occupancy extends the unit the operation
    /// took, even when another unit of the pool happens to be busy until the
    /// same cycle, so per-unit busy cycles go to the right unit.
    #[test]
    fn occupy_extends_the_unit_the_operation_took() {
        let pool = FuPool {
            name: "cx".into(),
            count: 2,
            ops: vec![FuOp { class: OpClass::Custom0, latency: 1, pipelined: true, interval: 0 }],
        };
        let mut fus = FuTable::new(&[pool]);
        let (_, a) = fus.try_issue(OpClass::Custom0, 0).unwrap();
        assert_eq!(a, 0);
        fus.occupy(OpClass::Custom0, a, 0, 5);
        // At cycle 4 unit 0 is still busy; unit 1 takes the operation and,
        // with its static occupancy of 1, frees at 5, as unit 0 does.
        let (_, b) = fus.try_issue(OpClass::Custom0, 4).unwrap();
        assert_eq!(b, 1);
        fus.occupy(OpClass::Custom0, b, 4, 10);
        assert_eq!(fus.unit_busy(), vec![vec![5, 6]]);
        assert_eq!(fus.pools[0].busy, 11);
        assert_eq!(fus.next_free(OpClass::Custom0), 5);
    }
}
