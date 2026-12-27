//! Execution-model front ends.
//!
//! The functional and timing semantics of an instruction live in one place,
//! `Sm::exec`, which executes the top entry of a warp's SIMT stack: a PC and
//! a lane mask. The three execution models only differ in *which* (PC, mask)
//! they present to it and in what they do with the outcome:
//!
//! * **simt**: the stack is the real reconvergence stack (nothing to do here).
//! * **its**: the warp keeps one PC per lane ([`its::Lanes`]). Before each
//!   issue, the front end picks a group of lanes that share a PC and writes it
//!   as a single stack entry; after the instruction, it reads the lanes' new
//!   PCs back from the stack.
//! * **mimd**: every thread is simulated as a one-lane warp on its own core
//!   slot (see `GpuConfig::effective`), so the stack is just its PC. The front
//!   end only adds what one-lane warps cannot do on their own: warp
//!   collectives across the threads of a (logical) warp, and the optional
//!   coalescing window.

use super::*;

/// Per-warp execution-model state.
#[derive(Clone, Default)]
pub(super) struct WarpExt {
    /// ITS: the per-thread state of the warp's lanes.
    pub(super) its: Option<Box<its::Lanes>>,
    /// MIMD: a warp collective this thread takes part in has been evaluated;
    /// its result (None when the thread's guard is false) is written when
    /// the thread issues it.
    pub(super) coll: Option<Option<u32>>,
    /// MIMD: the warp slot of the thread that kept the last evaluation
    /// attempt of this thread's pending collective from firing (`u32::MAX`:
    /// none).
    pub(super) coll_wait: u32,
}

impl WarpExt {
    pub(super) fn reset(&mut self, model: ExecModel, mask: u64) {
        self.coll = None;
        self.coll_wait = u32::MAX;
        if model == ExecModel::Its {
            match &mut self.its {
                Some(l) => l.reset(mask),
                None => self.its = Some(Box::new(its::Lanes::new(mask))),
            }
        } else {
            self.its = None;
        }
    }

    /// The block barrier this warp waited at was released.
    pub(super) fn release_barrier(&mut self) {
        if let Some(l) = &mut self.its {
            l.at_bar = 0;
        }
    }
}

/// One entry of the MIMD coalescing window: a sector requested recently.
#[derive(Clone, Copy)]
pub(super) struct WindowEntry {
    pub(super) sector: u64,
    pub(super) store: bool,
    pub(super) t: u64,
    pub(super) done: u64,
}

/// Per-SM execution-model statistics and state.
#[derive(Clone, Default)]
pub(super) struct ModelState {
    /// Issued warp instructions by number of active lanes.
    pub(super) lane_hist: Vec<u64>,
    /// Issue-slot reasons of each scheduler (core) in the last evaluated
    /// cycle, and their totals.
    sched_now: Vec<StallBreakdown>,
    pub(super) sched_acc: Vec<StallBreakdown>,
    /// ITS: convergence barriers that released with all their threads.
    pub(super) reconvergences: u64,
    /// ITS: convergence barriers given up to guarantee forward progress.
    pub(super) yields: u64,
    /// MIMD: warp collectives evaluated across threads.
    pub(super) collectives: u64,
    /// MIMD: requests merged by the coalescing window.
    pub(super) merges: u64,
    pub(super) window: Vec<WindowEntry>,
}

impl ModelState {
    pub(super) fn new(nsched: usize, ws: usize) -> Self {
        ModelState {
            lane_hist: vec![0; ws + 1],
            sched_now: vec![StallBreakdown::default(); nsched],
            sched_acc: vec![StallBreakdown::default(); nsched],
            ..Default::default()
        }
    }

    /// The SM has no warps: every scheduler gets its share of `r`.
    pub(super) fn set_idle(&mut self, r: &StallBreakdown, nsched: u64) {
        let mut each = StallBreakdown::default();
        each.add_scaled(r, 1);
        each.idle /= nsched.max(1);
        each.drained /= nsched.max(1);
        self.sched_now.fill(each);
    }

    /// Scheduler `s` accounted the slots `after - before` this cycle.
    pub(super) fn set_sched(&mut self, s: usize, after: &StallBreakdown, before: &StallBreakdown) {
        self.sched_now[s] = StallBreakdown {
            issued: after.issued - before.issued,
            scoreboard: after.scoreboard - before.scoreboard,
            memory: after.memory - before.memory,
            pipeline: after.pipeline - before.pipeline,
            mem_throttle: after.mem_throttle - before.mem_throttle,
            barrier: after.barrier - before.barrier,
            idle: after.idle - before.idle,
            drained: after.drained - before.drained,
        };
    }

    /// Issue-slot reasons of each scheduler in the last evaluated cycle.
    pub(super) fn sched_now(&self) -> &[StallBreakdown] {
        &self.sched_now
    }

    /// Account `n` cycles that look like the last evaluated one.
    pub(super) fn account(&mut self, n: u64) {
        for (acc, now) in self.sched_acc.iter_mut().zip(&self.sched_now) {
            acc.add_scaled(now, n);
        }
    }
}

/// Issue check of warp `wi` under ITS or MIMD.
pub(super) fn check(sm: &mut Sm, c: &Ctx, wi: usize, s: usize, t: u64) -> Check {
    match c.cfg.exec_model {
        ExecModel::Its => its::select(sm, c, wi, s, t),
        ExecModel::Mimd => mimd::check(sm, c, wi, s, t),
        ExecModel::Simt => Engine::check(c.cfg, c.deps, &sm.warps[wi], &sm.units, &sm.ldst_held, s, t),
    }
}

/// The (PC, lane mask) about to issue.
#[inline]
pub(super) fn issuing_group(w: &Warp) -> (u32, u64) {
    w.stack.last().map_or((0, 0), |e| (e.pc, e.mask))
}

/// Bookkeeping after `Sm::exec` ran the group `(pc, mask)` of warp `wi`.
#[inline]
pub(super) fn after_exec(sm: &mut Sm, c: &Ctx, wi: usize, group: (u32, u64), ex: &mut Exec, t: u64) {
    sm.mx.lane_hist[group.1.count_ones() as usize] += 1;
    match c.cfg.exec_model {
        ExecModel::Simt => {}
        ExecModel::Its => its::after_exec(sm, c, wi, group, ex, t),
        ExecModel::Mimd => mimd::after_exec(sm, c, wi, group),
    }
}

/// Fill the execution-model statistics of a finished launch. `cfg` is the
/// simulated configuration and `lws` the configured warp size.
pub(super) fn finish(cfg: &GpuConfig, lws: u32, sms: &[Sm], st: &mut LaunchStats) {
    let model = cfg.exec_model;
    st.exec_model = model.name().to_string();
    st.issue_units_per_sm = cfg.schedulers_per_sm;
    st.threads_per_issue_unit = match model {
        ExecModel::Mimd => cfg.max_warps_per_sm / cfg.schedulers_per_sm.max(1),
        _ => (cfg.max_warps_per_sm / cfg.schedulers_per_sm.max(1)) * cfg.warp_size,
    };
    st.logical_warp_size = lws;
    let ws = cfg.warp_size as usize;
    st.lane_activity = vec![0; ws + 1];
    for sm in sms {
        for (a, b) in st.lane_activity.iter_mut().zip(&sm.mx.lane_hist) {
            *a += b;
        }
        st.scheduler_stalls.extend_from_slice(&sm.mx.sched_acc);
        st.reconvergences += sm.mx.reconvergences;
        st.its_yields += sm.mx.yields;
        st.collectives += sm.mx.collectives;
        st.coalesce_merges += sm.mx.merges;
    }
    let cyc = st.cycles.max(1) as f64;
    st.thread_ipc = st.thread_insts as f64 / cyc;
    st.issue_utilization = st.stalls.issued as f64 / st.stalls.total().max(1) as f64;
}
