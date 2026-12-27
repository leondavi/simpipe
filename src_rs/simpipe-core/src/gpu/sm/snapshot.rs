//! Reading a stepped launch into a [`GpuCoresSnapshot`] (the types and the
//! public entry points are in `gpu::snapshot`).
//!
//! Everything here reads the engine between two steps and changes nothing.
//! The only state kept for it while the launch runs is [`Track`]: a few
//! stores per issued SG instruction.

use super::*;
use crate::gpu::snapshot::{
    BarrierSnapshot, ConvergenceBarrier, CuL1, CuSnapshot, GpuCoresSnapshot, InstrText, PipeSnapshot, SchedSnapshot,
    SgPath, SgSnapshot, SgStall, SgState, SgWait, StateCounts, SyncKind, WgSnapshot, PC_TRAIL,
};

/// What an SG issued: its instruction count, the cycle of its last issue
/// and a ring of its last PCs (reset when the SG slot is reused).
#[derive(Clone, Copy, Default)]
pub(super) struct Track {
    issued: u64,
    last: u64,
    pcs: [u32; PC_TRAIL],
}

impl Track {
    /// The SG issued the instruction at `pc` in cycle `t`.
    #[inline]
    pub(super) fn record(&mut self, pc: u32, t: u64) {
        self.pcs[self.issued as usize % PC_TRAIL] = pc;
        self.issued += 1;
        self.last = t;
    }

    /// The trail, oldest first.
    fn trail(&self) -> Vec<u32> {
        let n = (self.issued as usize).min(PC_TRAIL);
        let first = self.issued as usize - n;
        (first..first + n).map(|i| self.pcs[i % PC_TRAIL]).collect()
    }
}

// ------------------------------------------------------------- barriers
// The WG barrier state the snapshot reports. Kept together so that a change
// of the barrier model only needs this part adapted.

/// What SG `wi` waits at (`Sm::sync_wait`).
fn sg_wait(sm: &Sm, wi: usize) -> Option<SgWait> {
    sm.sync_wait(wi).map(|q| {
        let (kind, id) = match q.point {
            sync::SyncPoint::Barrier(id) => (SyncKind::Barrier, Some(id)),
            sync::SyncPoint::Collective => (SyncKind::Collective, None),
            sync::SyncPoint::Grid => (SyncKind::Grid, None),
        };
        SgWait { kind, id, arrived: q.arrived, expected: q.expected }
    })
}

/// The stall reason of an SG waiting at `w`.
fn wait_stall(w: Option<&SgWait>) -> SgStall {
    match w.map(|w| w.kind) {
        Some(SyncKind::Collective) => SgStall::WgCollective,
        Some(SyncKind::Grid) => SgStall::Grid,
        _ => SgStall::Barrier,
    }
}

/// The synchronization points of WG `bslot` with arrived SGs: named
/// barriers by id, then the WG collective and the grid barrier when SGs
/// wait there.
fn wg_barriers(sm: &Sm, bslot: usize) -> Vec<BarrierSnapshot> {
    let blk = &sm.blocks[bslot];
    let waits: Vec<SgWait> =
        blk.warps.iter().filter(|&&w| sm.warps[w].block == bslot).filter_map(|&w| sg_wait(sm, w)).collect();
    let waiting = |kind: SyncKind, id: Option<u8>| waits.iter().filter(|q| q.kind == kind && q.id == id).count() as u32;
    let mut out = Vec::new();
    for (id, b) in blk.bars.iter().enumerate() {
        if b.arrived == 0 {
            continue;
        }
        out.push(BarrierSnapshot {
            kind: SyncKind::Barrier,
            id: id as u8,
            arrived: b.arrived,
            expected: if b.need > 0 { b.need } else { blk.live_warps },
            waiting: waiting(SyncKind::Barrier, Some(id as u8)),
        });
    }
    for kind in [SyncKind::Collective, SyncKind::Grid] {
        if let Some(q) = waits.iter().find(|q| q.kind == kind) {
            out.push(BarrierSnapshot {
                kind,
                id: 0,
                arrived: q.arrived,
                expected: q.expected,
                waiting: waiting(kind, None),
            });
        }
    }
    out
}

// ---------------------------------------------------------------- states

fn stall_of(r: Reason) -> SgStall {
    match r {
        Reason::Scoreboard => SgStall::Scoreboard,
        Reason::Memory => SgStall::Memory,
        Reason::Pipeline => SgStall::Pipeline,
        Reason::MemThrottle => SgStall::Throttle,
        Reason::Barrier => SgStall::Barrier,
    }
}

fn is_collective(ins: &Instr) -> bool {
    matches!(ins.op, Opcode::Shfl(_) | Opcode::Vote(_) | Opcode::SgReduce(_) | Opcode::SgScan(..))
}

/// What a snapshot says about one live SG.
struct Look {
    state: SgState,
    stall: Option<SgStall>,
    ready_in: Option<u64>,
    pc: Option<u32>,
    mask: u64,
    live: u64,
    paths: Vec<SgPath>,
    convergence: Vec<ConvergenceBarrier>,
    wait: Option<SgWait>,
}

/// Read-only context of a snapshot.
struct Rd<'r> {
    cfg: &'r GpuConfig,
    k: &'r Kernel,
    deps: &'r [Deps],
    /// The next cycle to simulate.
    t: u64,
    nsched: usize,
    /// Scratch SG for the issue checks of ITS lane groups.
    scratch: Warp,
    /// Collect paths and texts (detail).
    detail: bool,
}

impl Rd<'_> {
    /// The state of live SG `wi` of `sm` entering cycle `t`: the issue check
    /// the scheduler would make (ITS lane groups are checked one by one on
    /// a scratch copy of the scoreboard). A check that finds a free unit
    /// caches its scan for the cycle as if the SG issued (`Pipes::scan`), so
    /// every check here starts from no cached scan: each SG is judged on
    /// the units as the cycle starts, not on those an earlier SG of the
    /// snapshot would have taken.
    fn look(&mut self, sm: &Sm, wi: usize) -> Look {
        let w = &sm.warps[wi];
        let s = wi % self.nsched;
        let t = self.t;
        let issued_last = w.track.issued > 0 && t > 0 && w.track.last == t - 1;
        let mut look = Look {
            state: SgState::Ready,
            stall: None,
            ready_in: None,
            pc: None,
            mask: 0,
            live: 0,
            paths: Vec::new(),
            convergence: Vec::new(),
            wait: None,
        };
        let check = match self.cfg.exec_model {
            ExecModel::Its => self.look_its(sm, wi, s, &mut look),
            _ => {
                let Some(top) = w.stack.last() else {
                    // Between issues a live SG always has a stack entry.
                    look.state = SgState::Done;
                    return look;
                };
                look.pc = Some(top.pc);
                look.mask = top.mask;
                look.live = w.stack.iter().fold(0, |m, e| m | e.mask);
                if self.detail && w.stack.len() > 1 {
                    look.paths = w
                        .stack
                        .iter()
                        .rev()
                        .map(|e| SgPath { pc: e.pc, mask: e.mask, reconverge_pc: (e.rpc != NO_PC).then_some(e.rpc) })
                        .collect();
                }
                let mimd_wait = self.cfg.exec_model == ExecModel::Mimd
                    && !w.at_barrier
                    && w.x.coll.is_none()
                    && w.next_issue <= t
                    && is_collective(&self.k.instrs[top.pc as usize]);
                if mimd_wait {
                    Check::Stall(Reason::Barrier, u64::MAX)
                } else {
                    sm.units.forget_scans();
                    Engine::check(self.cfg, self.deps, w, &sm.units, &sm.ldst_held, s, t)
                }
            }
        };
        if w.at_barrier {
            look.state = SgState::Barrier;
            look.wait = sg_wait(sm, wi);
            look.stall = Some(wait_stall(look.wait.as_ref()));
            // The barrier instruction it waits at (its stack already points
            // past it).
            look.pc = Some(w.bar_pc);
            return look;
        }
        match check {
            Check::Ready(_) => look.state = if issued_last { SgState::Issued } else { SgState::Ready },
            Check::Stall(r, e) => {
                look.state = if issued_last { SgState::Issued } else { SgState::Stalled };
                let mimd_coll = self.cfg.exec_model == ExecModel::Mimd && r == Reason::Barrier;
                look.stall = Some(if mimd_coll { SgStall::Collective } else { stall_of(r) });
                look.ready_in = (e != u64::MAX && e > t).then(|| e - t);
            }
        }
        look
    }

    /// ITS: the lane groups of SG `wi`, the one the scheduler would pick and
    /// its issue check.
    fn look_its(&mut self, sm: &Sm, wi: usize, s: usize, look: &mut Look) -> Check {
        let w = &sm.warps[wi];
        let Some(lanes) = w.x.its.as_deref() else {
            return Check::Stall(Reason::Barrier, u64::MAX);
        };
        let v = lanes.view();
        look.live = v.live;
        // Every live lane by PC, in the scheduler's order (oldest first).
        let mut all: Vec<(u32, u64, u64)> = Vec::with_capacity(4);
        let mut m = v.live;
        while m != 0 {
            let l = m.trailing_zeros() as usize;
            m &= m - 1;
            match all.iter_mut().find(|g| g.0 == v.pc[l]) {
                Some(g) => {
                    g.1 |= 1 << l;
                    g.2 = g.2.min(v.last[l]);
                }
                None => all.push((v.pc[l], 1 << l, v.last[l])),
            }
        }
        all.sort_unstable_by_key(|g| (g.2, g.0));
        if self.detail {
            if all.len() > 1 {
                look.paths = all.iter().map(|g| SgPath { pc: g.0, mask: g.1, reconverge_pc: None }).collect();
            }
            look.convergence = v
                .cbar
                .iter()
                .filter(|b| b.1 & v.live != 0)
                .map(|&(pc, l)| {
                    let lanes = l & v.live;
                    let mut arrived = 0u64;
                    let mut m = lanes;
                    while m != 0 {
                        let i = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if v.pc[i] == pc {
                            arrived |= 1 << i;
                        }
                    }
                    ConvergenceBarrier { pc, lanes, arrived }
                })
                .collect();
        }
        if w.at_barrier {
            if let Some(g) = all.first() {
                look.pc = Some(g.0);
                look.mask = g.1;
            }
            return Check::Stall(Reason::Barrier, u64::MAX);
        }
        // Runnable groups: not waiting at `barrier.wait` or at a convergence
        // barrier (when every runnable lane waits, the scheduler gives the
        // convergence barriers up, so they count as runnable then).
        let mut run = v.live & !v.at_bar & !v.waiting;
        if run == 0 {
            run = v.live & !v.at_bar;
        }
        let groups: Vec<(u32, u64)> = all.iter().map(|g| (g.0, g.1 & run)).filter(|g| g.1 != 0).collect();
        let Some(&first) = groups.first() else {
            if let Some(g) = all.first() {
                look.pc = Some(g.0);
                look.mask = g.1;
            }
            return Check::Stall(Reason::Barrier, u64::MAX);
        };
        let sw = &mut self.scratch;
        sw.reg_ready.clone_from(&w.reg_ready);
        sw.reg_mem.clone_from(&w.reg_mem);
        sw.pred_ready = w.pred_ready;
        sw.drain_ready = w.drain_ready;
        sw.next_issue = w.next_issue;
        sw.at_barrier = false;
        let mut best: Option<(Reason, u64, (u32, u64))> = None;
        for &g in &groups {
            sw.stack.clear();
            sw.stack.push(Entry { pc: g.0, rpc: NO_PC, mask: g.1 });
            sm.units.forget_scans();
            match Engine::check(self.cfg, self.deps, sw, &sm.units, &sm.ldst_held, s, self.t) {
                Check::Ready(u) => {
                    look.pc = Some(g.0);
                    look.mask = g.1;
                    return Check::Ready(u);
                }
                Check::Stall(r, e) => {
                    if best.is_none_or(|b| e < b.1) {
                        best = Some((r, e, g));
                    }
                }
            }
        }
        let (r, e, g) = best.unwrap_or((Reason::Barrier, u64::MAX, first));
        look.pc = Some(g.0);
        look.mask = g.1;
        Check::Stall(r, e)
    }
}

// --------------------------------------------------------------- snapshot

const PIPES: [&str; 4] = ["alu", "sfu", "ldst", "matrix"];

impl Stepper<'_> {
    /// See `LaunchRun::cores_snapshot`: every CU, with the WGs and SGs of
    /// those in `detail` (all when `None`). `l1_base`: the statistics of
    /// every cache when the launch started, for a launch whose memory
    /// system is shared with the launches before it (a stream): the L1
    /// counters are this launch's own.
    pub(crate) fn cores_snapshot(
        &self,
        detail: Option<&[u32]>,
        l1_base: Option<&[crate::mem::CacheStats]>,
    ) -> GpuCoresSnapshot {
        let (eng, p) = (&self.eng, &self.prog);
        let cfg = &*eng.cfg;
        let t = p.t;
        let nsched = cfg.schedulers_per_sm as usize;
        let slots = cfg.schedulers_per_sm as u64 * cfg.issue_width as u64;
        let more_blocks = eng.next_block < eng.total_blocks;
        let regs_per_thread = eng.stats.regs_per_thread;
        let mut rd = Rd { cfg, k: &eng.k, deps: &self.deps, t, nsched, scratch: Warp::default(), detail: false };
        let mut pcs: Vec<u32> = Vec::new();
        let mut cus = Vec::with_capacity(self.cells.len());
        let mut wgs_done = 0u64;
        for (i, cell) in self.cells.iter().enumerate() {
            let sm = cell.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let want = detail.is_none_or(|d| d.contains(&sm.id));
            rd.detail = want;
            // Per scheduler: the slots of the last simulated cycle, and the
            // totals with the empty cycles not yet accounted (see
            // `Stepper::stats`).
            let now: Vec<StallBreakdown> = sm.mx.sched_now().to_vec();
            let mut mx = sm.mx.clone();
            if !p.done {
                settle_empty(&mut mx, p.empty_cycles[i], slots, nsched as u64);
            }
            let empty_now = {
                let mut r = StallBreakdown::default();
                let each = cfg.issue_width as u64;
                if more_blocks {
                    r.idle = each;
                } else {
                    r.drained = each;
                }
                r
            };
            let mut scheds: Vec<SchedSnapshot> = (0..nsched)
                .map(|s| SchedSnapshot {
                    index: s as u32,
                    resident: 0,
                    now: if sm.nwarps == 0 { empty_now } else { now[s] },
                    total: mx.sched_acc[s],
                    last_issued: sm.sched[s].last.filter(|&l| sm.warps[l].live).map(|l| l as u32),
                    sgs: Vec::new(),
                })
                .collect();
            let mut states = StateCounts::default();
            let mut wgs = Vec::new();
            let mut live_sgs = 0u32;
            for (b, blk) in sm.blocks.iter().enumerate() {
                if !blk.live {
                    continue;
                }
                let mut wg_issued = 0u64;
                for (wib, &wi) in blk.warps.iter().enumerate() {
                    let w = &sm.warps[wi];
                    let mine = w.block == b;
                    let s = wi % nsched;
                    let alive = mine && w.live;
                    let look = if alive {
                        live_sgs += 1;
                        scheds[s].resident += 1;
                        rd.look(&sm, wi)
                    } else {
                        Look {
                            state: SgState::Done,
                            stall: None,
                            ready_in: None,
                            pc: None,
                            mask: 0,
                            live: 0,
                            paths: Vec::new(),
                            convergence: Vec::new(),
                            wait: None,
                        }
                    };
                    states.add(look.state, look.stall);
                    if !want {
                        continue;
                    }
                    // A done SG's slot may already hold an SG of another WG:
                    // its trail is gone then.
                    let tr = if mine { w.track } else { Track::default() };
                    wg_issued += tr.issued;
                    let recent = tr.trail();
                    pcs.extend(look.pc);
                    pcs.extend(&recent);
                    pcs.extend(look.paths.iter().map(|q| q.pc));
                    pcs.extend(look.paths.iter().filter_map(|q| q.reconverge_pc));
                    pcs.extend(look.convergence.iter().map(|q| q.pc));
                    scheds[s].sgs.push(SgSnapshot {
                        slot: wi as u32,
                        scheduler: s as u32,
                        wg: linear(blk.ctaid, eng.grid),
                        wg_slot: b as u32,
                        index_in_wg: wib as u32,
                        state: look.state,
                        stall: look.stall,
                        ready_in: look.ready_in,
                        pc: look.pc,
                        active_mask: look.mask,
                        active_lanes: look.mask.count_ones(),
                        live_mask: look.live,
                        barrier: look.wait.and_then(|q| q.id),
                        wait: look.wait,
                        issued: tr.issued,
                        last_issue: (tr.issued > 0).then(|| tr.last.saturating_sub(eng.t0)),
                        recent_pcs: recent,
                        paths: look.paths,
                        convergence: look.convergence,
                    });
                }
                if want {
                    wgs.push(WgSnapshot {
                        slot: b as u32,
                        id: linear(blk.ctaid, eng.grid),
                        pos: blk.ctaid,
                        sgs: blk.warps.len() as u32,
                        live_sgs: blk.live_warps,
                        resident_cycles: t.saturating_sub(blk.born),
                        issued: wg_issued,
                        barriers: wg_barriers(&sm, b),
                    });
                }
            }
            if want {
                // SGs oldest first, as the schedulers order them.
                for sc in &mut scheds {
                    sc.sgs.sort_by_key(|g| (sm.warps[g.slot as usize].age, g.slot));
                }
            }
            let mut pipes: Vec<PipeSnapshot> = (0..4)
                .map(|kind| PipeSnapshot {
                    name: PIPES[kind].to_string(),
                    units: sm.units[kind].len() as u32,
                    busy_now: sm.units[kind].iter().filter(|&&b| t > 0 && b >= t).count() as u32,
                    busy_cycles: sm.pipe_total[kind],
                })
                .collect();
            // Custom units (`xop`), by their configured names.
            pipes.extend(cfg.custom_units.iter().zip(&sm.cx.pipes).zip(&sm.units.custom).map(|((u, p), busy)| {
                PipeSnapshot {
                    name: u.name.clone(),
                    units: busy.len() as u32,
                    busy_now: busy.iter().filter(|&&b| t > 0 && b >= t).count() as u32,
                    busy_cycles: p.total,
                }
            }));
            let c = &eng.ms.caches[sm.l1].stats;
            let (a0, h0, m0) = l1_base.and_then(|b| b.get(sm.l1)).map_or((0, 0, 0), |b| (b.accesses, b.hits, b.misses));
            let l1 = CuL1 {
                accesses: c.accesses.saturating_sub(a0),
                hits: c.hits.saturating_sub(h0),
                misses: c.misses.saturating_sub(m0),
                mshrs_busy: sm.miss_q.iter().filter(|r| r.0 > t).count() as u32,
                mshrs: cfg.l1.mshrs,
            };
            let done = sm.cnt.wgs - sm.nblocks as u64;
            wgs_done += done;
            let issued_now = if sm.nwarps == 0 { 0 } else { scheds.iter().map(|s| s.now.issued as u32).sum() };
            cus.push(CuSnapshot {
                id: sm.id,
                detailed: want,
                resident_wgs: sm.nblocks,
                live_sgs,
                occupancy: live_sgs as f64 / cfg.max_warps_per_sm.max(1) as f64,
                regs_used: sm.nblocks * eng.warps_per_block * eng.ws as u32 * regs_per_thread,
                local_mem_used: sm.nblocks * eng.k.shared_bytes,
                states,
                issued_now,
                pipes,
                l1,
                insts: sm.warp_insts,
                active_cycles: sm.active_cycles,
                wgs_done: done,
                sg_cycles: sm.warp_cycles,
                schedulers: scheds,
                wgs,
            });
            // The issue checks above did not issue: the scans they cached
            // for this cycle must not steer the cycle itself.
            sm.units.forget_scans();
        }
        pcs.sort_unstable();
        pcs.dedup();
        let k = &*eng.k;
        let label = |pc: u32| k.label_at(pc).map(str::to_string).unwrap_or_else(|| format!("@{pc}"));
        let instrs = pcs
            .into_iter()
            .filter_map(|pc| k.instrs.get(pc as usize).map(|ins| InstrText { pc, text: ins.format(&label) }))
            .collect();
        GpuCoresSnapshot {
            cycle: t - eng.t0,
            done: p.done,
            kernel: k.name.clone(),
            exec_model: cfg.exec_model.name().to_string(),
            sg_lanes: eng.ws as u32,
            logical_sg_size: eng.lws,
            schedulers_per_cu: cfg.schedulers_per_sm,
            issue_width: cfg.issue_width,
            max_sgs_per_cu: cfg.max_warps_per_sm,
            max_wgs_per_cu: eng.blocks_per_sm,
            sgs_per_wg: eng.warps_per_block,
            threads_per_wg: eng.threads_per_block,
            regs_per_thread,
            regs_per_cu: cfg.regs_per_sm,
            local_mem_per_wg: k.shared_bytes,
            local_mem_per_cu: cfg.shared_mem_per_sm,
            wgs_total: eng.total_blocks,
            wgs_dispatched: eng.next_block,
            wgs_done,
            cus,
            instrs,
        }
    }
}

/// `Sm::settle_empty` on a copy of the execution-model statistics.
fn settle_empty(mx: &mut models::ModelState, (idle_n, drained_n): (u64, u64), slots: u64, nsched: u64) {
    for (n, r) in [
        (idle_n, StallBreakdown { idle: slots, ..Default::default() }),
        (drained_n, StallBreakdown { drained: slots, ..Default::default() }),
    ] {
        if n > 0 {
            mx.set_idle(&r, nsched);
            mx.account(n);
        }
    }
}

/// Linear WG id of `ctaid` in `grid` (the dispatch order).
fn linear(ctaid: [u32; 3], grid: [u32; 3]) -> u32 {
    ctaid[0] + grid[0] * (ctaid[1] + grid[1] * ctaid[2])
}
