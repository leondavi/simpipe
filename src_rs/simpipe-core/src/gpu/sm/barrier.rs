//! Timing of work-group (WG) barriers.
//!
//! A WG has [`NUM_BARRIERS`] barriers. An instance of barrier `id` collects
//! arrivals: an SG arrives when it issues `barrier.wait id` (and then waits) or
//! `barrier.arrive id` (and runs on). The instance completes at cycle `t` when
//! the last SG it waits for arrives (or when an exiting SG leaves only
//! arrived SGs behind). The SGs waiting at it resume at
//!
//! ```text
//! resume = max(t, drain) + 1 + barrier.release_latency
//! ```
//!
//! where `drain` is the cycle at which every global memory operation that
//! the arriving SGs had issued before they arrived has completed (stores
//! acknowledged by the L2, loads returned), counted only when the barrier
//! carries a memory fence (a scope: `barrier.wait.wg`, `.dev`, `.sys`). Without
//! a fence and with no release latency an SG resumes the cycle after the
//! last arrival.
//!
//! An SG at a barrier leaves the ready pool: it is not a candidate for
//! issue, and a scheduler's unused slots are charged to `barrier` only when
//! every SG it could have issued from waits at a barrier. Those slots go to
//! the first barrier-waiting SG in the scheduler's priority order (and the
//! profile to the PC of its barrier), so the per-SG and per-PC barrier slots
//! sum exactly to `StallBreakdown::barrier`.
//!
//! Under SIMT an SG arrives when its active lanes issue the barrier; under
//! ITS when the last of its live lanes reaches it (`its.rs`); under MIMD
//! every thread is a one-lane SG and arrives on its own.
//!
//! The WG collectives and the grid barrier (`sync.rs`, ids `NUM_BARRIERS`
//! and up in `Warp::bar_id`) use the same SG bookkeeping: their SGs wait
//! with `Warp::at_barrier`, leave the ready pool, and resume through
//! [`release_waiter`] at completion + 1 + `barrier.release_latency`
//! ([`BarrierAcc::sync_release`]), so they count in the SG wait, the release
//! latency, the timeline and the slot attribution.

use super::*;
use crate::gpu::stats::{BarrierIdStats, BarrierStats, BarrierWait};

/// Barrier ids per WG (`barrier.wait 0` .. `barrier.wait 15`).
pub(super) const NUM_BARRIERS: usize = 16;

/// The arrivals of the current instance of one WG barrier.
#[derive(Clone, Copy, Default)]
pub(super) struct BarState {
    /// SGs that arrived (waiting at `barrier.wait` or passed by `barrier.arrive`).
    pub(super) arrived: u32,
    /// SGs the barrier waits for (0: every live SG of the WG).
    pub(super) need: u32,
    /// Cycle of the first arrival.
    first: u64,
    /// Completion of the global memory operations the arriving SGs issued
    /// before they arrived.
    drain: u64,
    /// An arrival carried a global memory fence.
    fenced: bool,
}

/// Barrier timing state of one SG.
#[derive(Clone, Copy, Default)]
pub(super) struct SgBar {
    /// Cycle the SG arrived at the barrier it waits at.
    t: u64,
    /// While it waits (`Warp::at_barrier`): `u64::MAX` until its barrier
    /// completes, then the cycle it resumes.
    pub(super) until: u64,
    /// Its last barrier instruction carries a global memory fence.
    pub(super) fence: bool,
}

/// The barrier carries a global memory fence: it completes only once the
/// global memory operations of its arriving SGs have.
#[inline]
pub(super) fn carries_fence(ins: &Instr) -> bool {
    ins.flags & MEM_FENCE != 0
}

#[derive(Clone, Copy, Default)]
struct IdAcc {
    executed: u64,
    wait_total: u64,
    wait_max: u64,
}

/// Barrier statistics and resume bookkeeping of one CU.
#[derive(Clone)]
pub(super) struct BarrierAcc {
    /// `barrier.release_latency`.
    latency: u64,
    /// SGs that wait at a barrier now (for arrivals, a fence or the release
    /// latency).
    pub(super) blocked: u32,
    /// Earliest resume cycle of an SG whose barrier completed but that still
    /// waits for the fence or the release latency (`u64::MAX`: none).
    pub(super) wake: u64,
    /// The SG slots in that state.
    pending: Vec<usize>,
    sync_arrivals: u64,
    arrive_arrivals: u64,
    executed: u64,
    wait_total: u64,
    wait_max: u64,
    release_cycles: u64,
    fenced: u64,
    fence_drain: u64,
    sg_wait: u64,
    sync_releases: u64,
    wait_by_sg: Vec<u64>,
    by_id: [IdAcc; NUM_BARRIERS],
}

impl BarrierAcc {
    pub(super) fn new(cfg: &GpuConfig, sgs_per_wg: u32) -> Self {
        BarrierAcc {
            latency: cfg.barrier.release_latency as u64,
            blocked: 0,
            wake: u64::MAX,
            pending: Vec::new(),
            sync_arrivals: 0,
            arrive_arrivals: 0,
            executed: 0,
            wait_total: 0,
            wait_max: 0,
            release_cycles: 0,
            fenced: 0,
            fence_drain: 0,
            sg_wait: 0,
            sync_releases: 0,
            wait_by_sg: vec![0; sgs_per_wg as usize],
            by_id: [IdAcc::default(); NUM_BARRIERS],
        }
    }
}

impl BarrierAcc {
    /// A WG collective, or a WG at the grid barrier, completed at cycle `t`
    /// (see `sync`): returns `(resume, t + 1)`, the cycle its SGs resume
    /// (after the release latency) and the cycle after the completion.
    pub(super) fn sync_release(&mut self, t: u64) -> (u64, u64) {
        self.sync_releases += 1;
        self.release_cycles += self.latency;
        (t + 1 + self.latency, t + 1)
    }
}

/// Release SG slot `w`, waiting at a barrier, a WG collective or the grid
/// barrier, so that it can issue again at `resume` (`after` is the cycle
/// after the completion): count the cycles it waited (from the cycle after
/// its arrival to the cycle before it resumes) and leave it waiting until
/// `resume - 1` when that is later than `after`.
pub(super) fn release_waiter(
    wp: &mut Warp,
    w: usize,
    acc: &mut BarrierAcc,
    prof: &mut prof::SmProfile,
    resume: u64,
    after: u64,
) {
    let lost = resume - 1 - wp.bt.t;
    acc.sg_wait += lost;
    if let Some(x) = acc.wait_by_sg.get_mut(wp.wib as usize) {
        *x += lost;
    }
    prof.pcs[wp.bar_pc as usize].barrier_wait += lost;
    wp.next_issue = wp.next_issue.max(resume);
    wp.wake = 0;
    if resume <= after {
        wp.at_barrier = false;
        wp.x.release_barrier();
        acc.blocked -= 1;
    } else {
        wp.bt.until = resume;
        acc.wake = acc.wake.min(resume);
        acc.pending.push(w);
    }
}

/// Fill `st.barrier` from the CUs.
pub(super) fn finish(sms: &[Sm], st: &mut LaunchStats) {
    let mut b = BarrierStats::default();
    let mut ids = [IdAcc::default(); NUM_BARRIERS];
    for sm in sms {
        let a = &sm.bar;
        b.executed += a.executed;
        b.sync_arrivals += a.sync_arrivals;
        b.arrive_arrivals += a.arrive_arrivals;
        b.wait_total += a.wait_total;
        b.wait_max = b.wait_max.max(a.wait_max);
        b.release_latency_cycles += a.release_cycles;
        b.fenced += a.fenced;
        b.fence_drain_cycles += a.fence_drain;
        b.sg_wait_cycles += a.sg_wait;
        b.sync_releases += a.sync_releases;
        if b.wait_by_sg.len() < a.wait_by_sg.len() {
            b.wait_by_sg.resize(a.wait_by_sg.len(), 0);
        }
        for (x, y) in b.wait_by_sg.iter_mut().zip(&a.wait_by_sg) {
            *x += y;
        }
        let slots = &sm.prof.sg_barrier;
        if b.slots_by_sg.len() < slots.len() {
            b.slots_by_sg.resize(slots.len(), 0);
        }
        for (x, y) in b.slots_by_sg.iter_mut().zip(slots) {
            *x += y;
        }
        for (x, y) in ids.iter_mut().zip(&a.by_id) {
            x.executed += y.executed;
            x.wait_total += y.wait_total;
            x.wait_max = x.wait_max.max(y.wait_max);
        }
    }
    b.wait_mean = b.wait_total as f64 / b.executed.max(1) as f64;
    b.by_id = ids
        .iter()
        .enumerate()
        .filter(|(_, x)| x.executed > 0)
        .map(|(id, x)| BarrierIdStats {
            id: id as u8,
            executed: x.executed,
            wait_total: x.wait_total,
            wait_max: x.wait_max,
        })
        .collect();
    st.barrier = b;
}

impl Sm {
    /// SG `wi` arrived at barrier `id` of its WG at cycle `t` (waiting there
    /// unless `arrive`); complete the barrier once all its SGs have arrived.
    ///
    /// Ids from `NUM_BARRIERS` on are a WG collective or the grid barrier
    /// (see `sync`): the SG waits there with the same bookkeeping.
    pub(super) fn arrive_at_barrier(&mut self, wi: usize, id: u8, need: u32, arrive: bool, t: u64) {
        let w = &mut self.warps[wi];
        let (bslot, drain, fence) = (w.block, w.drain_ready, w.bt.fence);
        if !arrive {
            w.at_barrier = true;
            w.bt.t = t;
            w.bt.until = u64::MAX;
            self.bar.blocked += 1;
        }
        if id as usize >= NUM_BARRIERS {
            return self.arrive_at_sync_point(wi, id, t);
        }
        if arrive {
            self.bar.arrive_arrivals += 1;
            self.note_arrive_only(wi, id);
        } else {
            self.bar.sync_arrivals += 1;
        }
        let blk = &mut self.blocks[bslot];
        let b = &mut blk.bars[id as usize];
        if b.arrived == 0 {
            b.first = t;
        }
        b.arrived += 1;
        b.drain = b.drain.max(drain);
        b.fenced |= fence;
        if need > 0 {
            b.need = need;
        }
        let need = if b.need > 0 { b.need } else { blk.live_warps };
        if b.arrived >= need {
            self.release_barrier(bslot, id, t);
        }
    }

    /// An SG of WG `bslot` exited at cycle `t`: barriers that wait for every
    /// live SG may now be complete.
    pub(super) fn recheck_barriers(&mut self, bslot: usize, t: u64) {
        for id in 0..NUM_BARRIERS {
            let blk = &self.blocks[bslot];
            let b = blk.bars[id];
            if b.arrived > 0 && b.need == 0 && b.arrived >= blk.live_warps {
                self.release_barrier(bslot, id as u8, t);
            }
        }
        self.recheck_sync_points(bslot, t);
    }

    /// Barrier `id` of WG `bslot` completed at cycle `t`: its waiting SGs
    /// resume at `max(t, drain) + 1 + release_latency` (see the module
    /// documentation), and a new instance starts.
    pub(super) fn release_barrier(&mut self, bslot: usize, id: u8, t: u64) {
        let b = self.blocks[bslot].bars[id as usize];
        let after = t + 1;
        // A fenced barrier completes once its SGs' memory operations have
        // (at `drain`, when a `fence` after them could issue).
        let ready = if b.fenced { after.max(b.drain + 1) } else { after };
        let resume = ready + self.bar.latency;
        let wait = t - b.first;
        let acc = &mut self.bar;
        acc.executed += 1;
        acc.wait_total += wait;
        acc.wait_max = acc.wait_max.max(wait);
        acc.release_cycles += acc.latency;
        if b.fenced {
            acc.fenced += 1;
            acc.fence_drain += ready - after;
        }
        let ia = &mut acc.by_id[id as usize];
        ia.executed += 1;
        ia.wait_total += wait;
        ia.wait_max = ia.wait_max.max(wait);
        // The WG's SG slots: a slot whose SG exited may already hold an SG
        // of a WG dispatched since, which this barrier must not release.
        let warps = std::mem::take(&mut self.blocks[bslot].warps);
        for &w in &warps {
            let wp = &mut self.warps[w];
            if wp.live && wp.block == bslot && wp.at_barrier && wp.bar_id == id && wp.bt.until == u64::MAX {
                release_waiter(wp, w, &mut self.bar, &mut self.prof, resume, after);
            }
        }
        self.blocks[bslot].warps = warps;
        self.blocks[bslot].bars[id as usize] = BarState::default();
        self.end_barrier_phase(bslot, id);
        self.cnt.barriers += 1;
    }

    /// SGs whose barrier completed with a delay and that resume at cycle
    /// `r` or earlier leave the barrier (called at the end of cycle `r - 1`,
    /// so that they count as waiting exactly until they can issue).
    pub(super) fn resume_barriers(&mut self, r: u64) {
        let (mut next, mut resumed) = (u64::MAX, 0);
        let mut pending = std::mem::take(&mut self.bar.pending);
        pending.retain(|&w| {
            let wp = &mut self.warps[w];
            if wp.bt.until <= r {
                wp.at_barrier = false;
                wp.wake = 0;
                wp.x.release_barrier();
                resumed += 1;
                false
            } else {
                next = next.min(wp.bt.until);
                true
            }
        });
        self.bar.pending = pending;
        self.bar.blocked -= resumed;
        self.bar.wake = next;
        if resumed > 0 {
            self.sched_epoch += 1;
        }
    }

    /// The barrier state of SG slot `wi`, if it waits at a barrier (the
    /// per-SG query behind `Stepper::barrier_waits`).
    pub(super) fn barrier_wait(&self, wi: usize) -> Option<BarrierWait> {
        let w = &self.warps[wi];
        if !(w.live && w.at_barrier) {
            return None;
        }
        let waiting = w.bt.until == u64::MAX;
        // Arrivals and expected SGs of a barrier, a WG collective or the
        // grid barrier (see `sync`).
        let (arrived, need) = match self.sync_wait(wi) {
            Some(sw) if waiting => (sw.arrived, sw.expected),
            _ => (0, 0),
        };
        Some(BarrierWait {
            cu: self.id,
            sg_slot: wi as u32,
            wg_slot: w.block as u32,
            sg_in_wg: w.wib,
            id: w.bar_id,
            pc: w.bar_pc,
            since: w.bt.t,
            release_at: (!waiting).then_some(w.bt.until),
            arrived,
            need,
        })
    }
}

impl Stepper<'_> {
    /// Every SG that waits at a WG barrier now, CU by CU in SG-slot order.
    pub(crate) fn barrier_waits(&self) -> Vec<BarrierWait> {
        let mut out = Vec::new();
        for cell in &self.cells {
            let sm = cell.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if sm.bar.blocked == 0 {
                continue;
            }
            out.extend((0..sm.warps.len()).filter_map(|wi| sm.barrier_wait(wi)));
        }
        out
    }
}
