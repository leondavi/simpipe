//! Work-group and grid synchronization semantics: barrier validation, the
//! WG collectives (`wgreduce`, `wgscan`, `wgbcast`), the grid barrier of
//! cooperative launches (`grid.sync`), the memory-scope effects of fences
//! and orderings, and the diagnostics of a synchronization deadlock.
//!
//! The named barriers' counting state lives in `Block::bars` (see
//! `barrier`, which also times every synchronization point);
//! the WG collectives and the grid barrier reuse the SG side of it: an SG
//! that reaches one waits with `Warp::at_barrier` set and `Warp::bar_id`
//! equal to [`COLL_ID`] or [`GRID_ID`], so the execution-model front ends
//! (ITS lane groups, MIMD threads) treat them exactly like `barrier.wait`.
//!
//! **WG collectives.** Every lane that executes the collective records its
//! value under its linear local id; the SG then waits. When every live SG of
//! the WG has arrived, the results are computed in two levels, as the
//! composition of SG collectives, local memory and a barrier would: each
//! logical SG combines its lanes in lane order, then the SG partials are
//! combined in SG order (floating-point results are reproducible and equal
//! those of that composition). The results are written to the waiting SGs'
//! destination registers, ready
//! `2 * shared_latency + shfl_latency * (log2 SG size + log2 SGs per WG)`
//! cycles after the last SG arrived (logarithms rounded up, at least 1):
//! an SG-level step, a partial through local memory, a step over the
//! partials, and the result read back.
//!
//! **Grid barrier.** An SG that reaches `grid.sync` first waits for its own
//! outstanding memory operations (a device-scope release). When every live
//! SG of its WG has arrived, the WG arrives at the grid barrier: an atomic
//! increment of a counter at the L2, which serves one arrival every
//! `atomic_serialize_cycles` (in arrival order, CU order within a cycle):
//! `served = max(arrive + L, previous served) + atomic_serialize_cycles`
//! with `L = l1.hit_latency + 2 * xbar.latency + l2.hit_latency`. When the
//! last live WG of the grid has been served, every WG observes the count
//! (an L2 read) and continues at `last served + L`; under the relaxed
//! memory model its CU's L1 is invalidated then (a device-scope acquire).

use super::*;

/// `Warp::bar_id` of an SG waiting at a WG collective.
pub(super) const COLL_ID: u8 = barrier::NUM_BARRIERS as u8;
/// `Warp::bar_id` of an SG waiting at the grid barrier.
pub(super) const GRID_ID: u8 = barrier::NUM_BARRIERS as u8 + 1;

/// Per-WG synchronization state besides the named barriers' counts.
#[derive(Clone, Default)]
pub(super) struct WgSync {
    /// SGs that passed a named barrier with `barrier.arrive` in its current
    /// phase: (barrier id, SG index within the WG).
    arrived_only: Vec<(u8, u32)>,
    /// Named barriers whose current phase includes a device- or
    /// system-scope fence (bit per id).
    dev_fence: u16,
    /// The pending WG collective.
    coll: Coll,
    /// SGs of the WG waiting at `grid.sync`, and whether the WG has arrived
    /// at the grid barrier.
    grid_sgs: u32,
    grid_arrived: bool,
    /// SIMT: SGs whose last WG collective ran with only some of their live
    /// lanes: (SG index in the WG, PC, line, those lanes).
    div_coll: Vec<(u32, u32, u32, u64)>,
}

impl WgSync {
    /// The current phase of named barrier `id` includes a device- or
    /// system-scope fence.
    pub(super) fn mark_dev_fence(&mut self, id: u8) {
        self.dev_fence |= 1 << id;
    }

    /// A new WG.
    pub(super) fn reset(&mut self) {
        self.arrived_only.clear();
        self.dev_fence = 0;
        self.coll.open = false;
        self.coll.sgs = 0;
        self.grid_sgs = 0;
        self.grid_arrived = false;
        self.div_coll.clear();
    }
}

/// A WG collective in progress.
#[derive(Clone, Default)]
struct Coll {
    /// Some lane has executed it (the fields below are valid).
    open: bool,
    /// SGs that have arrived.
    sgs: u32,
    pc: u32,
    line: u32,
    op: Option<Opcode>,
    ty: Option<Ty>,
    dst: u8,
    /// Latency from the release to the results.
    lat: u64,
    /// Simulated SG size (register layout) and logical SG size (grouping).
    ws: usize,
    lws: usize,
    /// Per work-item (linear local id): value, broadcast source, and
    /// whether it contributed (one bit each).
    vals: Vec<u32>,
    src: Vec<u32>,
    contrib: Vec<u64>,
}

impl Coll {
    fn contributed(&self, lin: usize) -> bool {
        (self.contrib[lin / 64] >> (lin % 64)) & 1 == 1
    }
}

/// Per-CU state of the grid barrier.
#[derive(Clone)]
pub(super) struct SmSync {
    /// Cycles at which a WG of this CU arrived at the grid barrier, not yet
    /// collected by the engine.
    pub(super) grid_arrivals: Vec<u64>,
    /// Cycle at which the WGs waiting at the grid barrier continue
    /// (`u64::MAX`: none scheduled).
    pub(super) grid_release: u64,
    /// An error found while completing a synchronization point outside
    /// `Sm::exec` (reported by `Sm::issue`).
    pub(super) err: Option<String>,
}

impl Default for SmSync {
    fn default() -> Self {
        SmSync { grid_arrivals: Vec::new(), grid_release: u64::MAX, err: None }
    }
}

/// Grid-barrier state of a cooperative launch (see the module docs).
#[derive(Clone, Default)]
pub(super) struct GridSync {
    /// WGs that have arrived in the current phase.
    arrived: u32,
    /// The counter has served the arrivals so far until this cycle.
    served: u64,
    /// Completed grid barriers.
    pub(super) completed: u64,
}

/// Memory accesses beyond the CU become visible through an acquire at
/// this instruction: under the relaxed model it invalidates the CU's L1.
#[inline]
pub(super) fn acquire_invalidates(cfg: &GpuConfig, ins: &Instr) -> bool {
    cfg.memory_model == MemoryModel::Relaxed && ins.acquires() && ins.scope().beyond_cu()
}

/// The `Deps::drain` of the synchronization instructions: 1 if the SG must
/// wait for its outstanding memory operations before the instruction
/// issues, `None` for other instructions.
pub(super) fn drain(cfg: &GpuConfig, ins: &Instr) -> Option<u8> {
    let relaxed = cfg.memory_model == MemoryModel::Relaxed;
    let release_beyond_cu = relaxed && ins.releases() && ins.scope().beyond_cu();
    Some(match ins.op {
        // A fence waits for the SG's earlier accesses, except at SG scope
        // (the lanes of an SG see each other's accesses in order).
        Opcode::Membar => (ins.scope() != MemScope::Sg) as u8,
        // A barrier with a fence arrives at once and completes only when the
        // arriving SGs' earlier accesses have (the fence drain, see
        // `barrier`). The grid barrier (a device-scope release) waits for
        // the SG's earlier accesses before arriving.
        Opcode::Bar | Opcode::BarArrive => 0,
        Opcode::GridSync => 1,
        // Under the relaxed model a release beyond the CU waits for the
        // SG's earlier accesses; within the CU they are visible already.
        Opcode::St(_) | Opcode::Atom(..) | Opcode::Red(..) => release_beyond_cu as u8,
        _ => return None,
    })
}

/// Lowest number of bits that index `n` values (at least 1).
fn log2_up(n: usize) -> u64 {
    (n.max(2) as u64).next_power_of_two().trailing_zeros() as u64
}

/// Latency of a WG collective from the release to its results (see the
/// module docs).
fn coll_latency(cfg: &GpuConfig, lws: usize, tpb: usize) -> u64 {
    let nsg = tpb.div_ceil(lws.max(1));
    2 * cfg.shared_latency as u64 + cfg.shfl_latency as u64 * (log2_up(lws) + log2_up(nsg))
}

/// The SG and WG named in error messages.
fn sg_desc(blk: &Block, w: &Warp, mimd: bool) -> String {
    let c = blk.ctaid;
    if mimd {
        format!("WG ({},{},{}) thread {}", c[0], c[1], c[2], w.wib)
    } else {
        format!("WG ({},{},{}) SG {}", c[0], c[1], c[2], w.wib)
    }
}

/// What a waiting SG waits at, in words.
fn point_name(k: &Kernel, id: u8, pc: u32) -> String {
    let line = k.instrs.get(pc as usize).map_or(0, |i| i.line);
    match id {
        COLL_ID => format!("the WG collective at line {line}"),
        GRID_ID => format!("grid.sync at line {line}"),
        _ => format!("barrier {id} (line {line})"),
    }
}

/// ITS: lanes of the SG that wait at a synchronization point (`barrier.wait`,
/// a WG collective, `grid.sync`) and lanes that arrived at a named barrier
/// with `barrier.arrive` in its current phase.
fn its_waiting(w: &Warp) -> (u64, u64) {
    w.x.its.as_ref().map_or((0, 0), |l| (l.at_bar, l.arr))
}

/// Checks before SG `w` of WG `blk` takes part in synchronization point
/// `id` (a named barrier with `need` SGs, 0 = every live SG; or
/// [`COLL_ID`] / [`GRID_ID`]). Returns the error message.
pub(super) fn check_sync(
    c: &Ctx,
    blk: &Block,
    w: &Warp,
    pc: usize,
    id: u8,
    need: u32,
    arrive: bool,
) -> Result<(), String> {
    let (k, ws, mimd) = (c.k, c.ws, c.cfg.exec_model == ExecModel::Mimd);
    let who = || sg_desc(blk, w, mimd);
    let unit = if mimd { "thread" } else { "SG" };
    // ITS: the lanes of an SG take part in one synchronization point at a
    // time (an SG arrives once all of its live lanes have reached it).
    let (at_bar, arr) = its_waiting(w);
    if at_bar != 0 && w.bar_id != id {
        return Err(format!(
            "some lanes of the SG wait at {} while others reach {}: under exec_model = \"its\" the lanes of an SG \
             must reach the same barrier, collective or grid.sync [{}]",
            point_name(k, w.bar_id, w.bar_pc),
            point_name(k, id, pc as u32),
            who()
        ));
    }
    if (arr != 0 && (w.bar_id != id || !arrive)) || (at_bar != 0 && arrive) {
        return Err(format!(
            "lanes of the SG mix barrier.arrive and barrier.wait (or two barrier ids) in one phase: under exec_model = \"its\" \
             an SG arrives once all of its live lanes have executed the same kind of barrier instruction [{}]",
            who()
        ));
    }
    if id as usize >= barrier::NUM_BARRIERS {
        return Ok(());
    }
    let b = &blk.bars[id as usize];
    if b.arrived > 0 && b.need != need {
        let threads = |n: u32| {
            if n == 0 {
                "every live SG of the WG (no thread count)".to_string()
            } else {
                format!("{} threads", n as usize * ws)
            }
        };
        return Err(format!(
            "barrier {id} is waiting for {} (set by the {unit}s that arrived first), but this instruction gives {}: \
             every arrival at a barrier phase must give the same thread count [{}]",
            threads(b.need),
            threads(need),
            who()
        ));
    }
    if blk.sync.arrived_only.contains(&(id, w.wib)) {
        return Err(format!(
            "the {unit} arrives a second time at barrier {id} before the barrier completed (barrier.arrive counts \
             each {unit} once per phase; under exec_model = \"simt\" a barrier.arrive on each side of a divergent \
             branch arrives twice) [{}]",
            who()
        ));
    }
    Ok(())
}

/// SIMT: check a WG collective against the last one the SG took part in
/// with only some of its live lanes (in divergent code). Under ITS and MIMD
/// those lanes wait at that collective until the SG's other lanes reach a
/// synchronization point or exit, so other lanes reaching a different
/// collective are an error (every lane of the WG must reach the same
/// collective). SIMT runs the paths one after the other and would complete
/// a collective per path instead: reject the same programs.
fn simt_divergent(blk: &mut Block, w: &Warp, ins: &Instr, pc: usize) -> Result<(), String> {
    let (Some(top), Some(base)) = (w.stack.last(), w.stack.first()) else { return Ok(()) };
    let rec = &mut blk.sync.div_coll;
    let mine = rec.iter().position(|r| r.0 == w.wib);
    if let Some(i) = mine {
        let (_, opc, oline, omask) = rec[i];
        if opc != pc as u32 && top.mask & !omask != 0 {
            let c = blk.ctaid;
            return Err(format!(
                "lanes of the SG reach the WG collective at line {} while other lanes of the SG took part in the \
                 one at line {oline} without them (divergent code): every SG of the WG must reach the same \
                 collective [WG ({},{},{}) SG {}]",
                ins.line, c[0], c[1], c[2], w.wib
            ));
        }
    }
    match (top.mask == base.mask, mine) {
        // Converged: every live lane takes part.
        (true, Some(i)) => {
            rec.swap_remove(i);
        }
        (true, None) => {}
        (false, Some(i)) => rec[i] = (w.wib, pc as u32, ins.line, top.mask),
        (false, None) => rec.push((w.wib, pc as u32, ins.line, top.mask)),
    }
    Ok(())
}

/// Execute a WG collective for the lanes `gmask` of SG `w`: record their
/// values (and broadcast sources). The SG then waits (`Exec::barrier`).
pub(super) fn exec_collective(
    c: &Ctx,
    blk: &mut Block,
    w: &Warp,
    ins: &Instr,
    pc: usize,
    gmask: u64,
    sp: &Specials,
) -> Result<(), String> {
    let mimd = c.cfg.exec_model == ExecModel::Mimd;
    let tpb = (c.block[0] * c.block[1] * c.block[2]) as usize;
    let ws = c.ws;
    if c.cfg.exec_model == ExecModel::Simt {
        simt_divergent(blk, w, ins, pc)?;
    }
    let co = &mut blk.sync.coll;
    if co.open && co.pc != pc as u32 {
        let first = co.line;
        return Err(format!(
            "the {} reaches the WG collective at line {} while others wait at the one at line {first}: every SG \
             of the WG must reach the same collective [{}]",
            if mimd { "thread" } else { "SG" },
            ins.line,
            sg_desc(blk, w, mimd)
        ));
    }
    if !co.open {
        co.open = true;
        co.pc = pc as u32;
        co.line = ins.line;
        co.op = Some(ins.op);
        co.ty = Some(ins.ty);
        co.dst = ins.dst_reg().expect("WG collectives write a register");
        co.ws = ws;
        co.lws = c.lws as usize;
        co.lat = coll_latency(c.cfg, co.lws, tpb);
        co.vals.resize(tpb, 0);
        co.src.resize(tpb, 0);
        co.contrib.clear();
        co.contrib.resize(tpb.div_ceil(64), 0);
    }
    let mut m = gmask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let lin = w.wib as usize * ws + lane;
        co.vals[lin] = opv(w, &ins.srcs[0], lane, ws, sp);
        if ins.op == Opcode::WgBcast {
            let s = opv(w, &ins.srcs[1], lane, ws, sp);
            if s as usize >= tpb {
                return Err(format!(
                    "wgbcast source work-item {s} is outside the WG ({tpb} work-items) [{} lane {lane}]",
                    sg_desc(blk, w, mimd)
                ));
            }
            co.src[lin] = s;
        }
        co.contrib[lin / 64] |= 1 << (lin % 64);
    }
    Ok(())
}

/// The results of the collective `co`, per work-item (two-level order, see
/// the module docs). Returns an error message for a broadcast from a
/// work-item that did not take part.
fn coll_results(co: &Coll) -> Result<Vec<u32>, String> {
    let n = co.vals.len();
    let ty = co.ty.unwrap_or(Ty::U32);
    let mut out = vec![0u32; n];
    let op = co.op.expect("open collective");
    if op == Opcode::WgBcast {
        for lin in (0..n).filter(|&l| co.contributed(l)) {
            let s = co.src[lin] as usize;
            if !co.contributed(s) {
                return Err(format!(
                    "line {}: wgbcast reads work-item {s}, which did not execute it (exited, diverged or \
                     guarded off)",
                    co.line
                ));
            }
            out[lin] = co.vals[s];
        }
        return Ok(out);
    }
    let (aop, scan, excl) = match op {
        Opcode::WgReduce(a) => (a, false, false),
        Opcode::WgScan(a, e) => (a, true, e),
        _ => unreachable!("not a WG collective"),
    };
    let comb = |a: Option<u32>, b: u32| a.map_or(b, |a| ext::combine(aop, ty, a, b));
    // Level 1: within each logical SG, in lane order.
    let lws = co.lws.max(1);
    let mut total: Option<u32> = None;
    for g in (0..n).step_by(lws) {
        let mut acc: Option<u32> = None;
        for lin in (g..(g + lws).min(n)).filter(|&l| co.contributed(l)) {
            let prev = acc;
            acc = Some(comb(acc, co.vals[lin]));
            if scan {
                // Level 2 for scans: the SG prefix plus the in-SG scan.
                out[lin] = if excl {
                    match (total, prev) {
                        (None, None) => ext::identity(aop, ty),
                        (Some(t), None) => t,
                        (t, Some(p)) => comb(t, p),
                    }
                } else {
                    comb(total, acc.unwrap())
                };
            }
        }
        if let Some(a) = acc {
            total = Some(comb(total, a));
        }
    }
    if !scan {
        let r = total.unwrap_or(0);
        for (lin, o) in out.iter_mut().enumerate() {
            if co.contributed(lin) {
                *o = r;
            }
        }
    }
    Ok(out)
}

impl Sm {
    /// SG `wi` arrived at a WG collective or the grid barrier (`id`).
    pub(super) fn arrive_at_sync_point(&mut self, wi: usize, id: u8, t: u64) {
        let bslot = self.warps[wi].block;
        self.warps[wi].at_barrier = true;
        let blk = &mut self.blocks[bslot];
        if id == COLL_ID {
            blk.sync.coll.sgs += 1;
        } else {
            blk.sync.grid_sgs += 1;
        }
        self.recheck_sync_points(bslot, t);
    }

    /// Complete the WG collective of WG `bslot` or its arrival at the grid
    /// barrier once every live SG has arrived (also after an SG exited).
    pub(super) fn recheck_sync_points(&mut self, bslot: usize, t: u64) {
        let blk = &mut self.blocks[bslot];
        let live = blk.live_warps;
        if blk.sync.coll.sgs > 0 && blk.sync.coll.sgs >= live {
            self.complete_collective(bslot, t);
        }
        let blk = &mut self.blocks[bslot];
        if blk.sync.grid_sgs > 0 && blk.sync.grid_sgs >= live && !blk.sync.grid_arrived {
            blk.sync.grid_arrived = true;
            self.gs.grid_arrivals.push(t);
        }
    }

    /// Every live SG of WG `bslot` reached its collective at cycle `t`:
    /// write the results and release the SGs.
    fn complete_collective(&mut self, bslot: usize, t: u64) {
        let blk = &mut self.blocks[bslot];
        let co = std::mem::take(&mut blk.sync.coll);
        let res = coll_results(&co);
        let warps = std::mem::take(&mut blk.warps);
        let (d, ws) = (co.dst as usize, co.ws);
        // The SGs resume after the barrier unit's release latency.
        let (resume, after) = self.bar.sync_release(t);
        let out = match res {
            Ok(v) => v,
            Err(e) => {
                self.gs.err.get_or_insert(e);
                Vec::new()
            }
        };
        for &wslot in &warps {
            let wp = &mut self.warps[wslot];
            // (A slot whose SG exited may hold an SG of another WG now.)
            if !(wp.live && wp.block == bslot && wp.at_barrier && wp.bar_id == COLL_ID) {
                continue;
            }
            if !out.is_empty() {
                let base = wp.wib as usize * ws;
                for lane in 0..ws {
                    let lin = base + lane;
                    if lin < out.len() && co.contributed(lin) {
                        wp.regs[d * ws + lane] = out[lin];
                    }
                }
                wp.reg_ready[d] = t + co.lat;
                wp.reg_mem[d] = false;
            }
            barrier::release_waiter(wp, wslot, &mut self.bar, &mut self.prof, resume, after);
        }
        let blk = &mut self.blocks[bslot];
        blk.warps = warps;
        // Keep the buffers for the next collective.
        let mut next = co;
        next.open = false;
        next.sgs = 0;
        blk.sync.coll = next;
        self.cnt.wg_collectives += 1;
    }

    /// The engine scheduled the release of the grid barrier: at cycle `t`
    /// (>= the scheduled cycle) the waiting SGs continue.
    pub(super) fn release_grid(&mut self, t: u64) {
        self.gs.grid_release = u64::MAX;
        let mut any = false;
        for bslot in 0..self.blocks.len() {
            let blk = &mut self.blocks[bslot];
            if !blk.live || !blk.sync.grid_arrived {
                continue;
            }
            blk.sync.grid_arrived = false;
            blk.sync.grid_sgs = 0;
            let warps = std::mem::take(&mut blk.warps);
            // The WG's SGs resume after its barrier unit's release latency.
            let (resume, after) = self.bar.sync_release(t);
            for &wslot in &warps {
                let wp = &mut self.warps[wslot];
                if wp.live && wp.block == bslot && wp.at_barrier && wp.bar_id == GRID_ID {
                    barrier::release_waiter(wp, wslot, &mut self.bar, &mut self.prof, resume, after);
                }
            }
            self.blocks[bslot].warps = warps;
            any = true;
        }
        // A device-scope acquire (applied only under the relaxed model).
        self.fence |= any;
        self.sched_epoch += any as u64;
    }

    /// Bookkeeping of a named barrier's phase ending (see `release_barrier`).
    pub(super) fn end_barrier_phase(&mut self, bslot: usize, id: u8) {
        let s = &mut self.blocks[bslot].sync;
        if !s.arrived_only.is_empty() {
            s.arrived_only.retain(|a| a.0 != id);
        }
        if s.dev_fence & (1 << id) != 0 {
            s.dev_fence &= !(1 << id);
            // The barrier included a device-scope fence: an acquire at its
            // release (applied only under the relaxed model).
            self.fence = true;
        }
    }

    /// SG `wi` passes named barrier `id` with `barrier.arrive`.
    pub(super) fn note_arrive_only(&mut self, wi: usize, id: u8) {
        let w = &self.warps[wi];
        self.blocks[w.block].sync.arrived_only.push((id, w.wib));
    }

    /// What SG `wi` waits at, if it waits at a synchronization point, with
    /// the SGs that have arrived there and the SGs it waits for (for the
    /// grid barrier: the SGs of its WG).
    #[allow(dead_code)]
    pub(super) fn sync_wait(&self, wi: usize) -> Option<SyncWait> {
        let w = &self.warps[wi];
        if !w.live || !w.at_barrier {
            return None;
        }
        let blk = &self.blocks[w.block];
        Some(match w.bar_id {
            COLL_ID => SyncWait { point: SyncPoint::Collective, arrived: blk.sync.coll.sgs, expected: blk.live_warps },
            GRID_ID => SyncWait { point: SyncPoint::Grid, arrived: blk.sync.grid_sgs, expected: blk.live_warps },
            id => {
                let b = &blk.bars[id as usize];
                SyncWait {
                    point: SyncPoint::Barrier(id),
                    arrived: b.arrived,
                    expected: if b.need > 0 { b.need } else { blk.live_warps },
                }
            }
        })
    }
}

/// A synchronization point an SG can wait at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum SyncPoint {
    /// Named barrier 0..15.
    Barrier(u8),
    /// A WG collective.
    Collective,
    /// The grid barrier.
    Grid,
}

/// See [`Sm::sync_wait`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct SyncWait {
    pub(crate) point: SyncPoint,
    pub(crate) arrived: u32,
    pub(crate) expected: u32,
}

/// Runs listed by `ranges` at most.
const REPORT_RUNS: usize = 8;

/// Contiguous runs of `v` (sorted) as text: `0-3, 7`.
fn ranges(v: &[u32]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < v.len() {
        let mut j = i;
        while j + 1 < v.len() && v[j + 1] == v[j] + 1 {
            j += 1;
        }
        out.push(if i == j { v[i].to_string() } else { format!("{}-{}", v[i], v[j]) });
        i = j + 1;
    }
    if out.len() > REPORT_RUNS {
        out.truncate(REPORT_RUNS);
        return format!("{}, ... ({} in all)", out.join(", "), v.len());
    }
    out.join(", ")
}

/// WGs described in a deadlock report at most.
const REPORT_WGS: usize = 4;

impl Engine<'_> {
    /// The grid barrier's round trip to the L2 counter (see the module docs).
    fn grid_latency(&self) -> u64 {
        let c = &*self.cfg;
        (c.l1.hit_latency + 2 * c.xbar.latency + c.l2.hit_latency) as u64
    }

    /// Collect the grid-barrier arrivals of CU `sm` made this cycle.
    pub(super) fn collect_grid_arrivals(&mut self, sm: &mut Sm) {
        if sm.gs.grid_arrivals.is_empty() {
            return;
        }
        let lat = self.grid_latency();
        let ser = self.cfg.atomic_serialize_cycles as u64;
        for t in sm.gs.grid_arrivals.drain(..) {
            self.gsync.served = (t + lat).max(self.gsync.served) + ser;
            self.gsync.arrived += 1;
        }
    }

    /// After every CU simulated cycle `t`: if every live WG has arrived at
    /// the grid barrier, schedule its release; returns the release cycle.
    pub(super) fn complete_grid(&mut self, cells: &[Mutex<Sm>]) -> Option<u64> {
        if self.gsync.arrived == 0 {
            return None;
        }
        let live: u32 = cells.iter().map(|c| c.lock().unwrap().nblocks).sum();
        let finished = self.next_block - live;
        if self.gsync.arrived < self.total_blocks - finished {
            return None;
        }
        let rel = self.gsync.served + self.grid_latency();
        self.gsync.arrived = 0;
        self.gsync.completed += 1;
        for cell in cells {
            let mut sm = cell.lock().unwrap();
            if sm.blocks.iter().any(|b| b.live && b.sync.grid_arrived) {
                sm.gs.grid_release = rel;
                sm.wake = sm.wake.min(rel);
            }
        }
        Some(rel)
    }

    /// Check a cooperative launch: every WG of the grid must be resident at
    /// once.
    pub(crate) fn set_cooperative(&mut self) -> SimResult<()> {
        let cap = self.blocks_per_sm as u64 * self.cfg.num_sms as u64;
        if self.total_blocks as u64 > cap {
            return Err(SimError::Config(format!(
                "a cooperative launch needs every WG resident at once, but the grid has {} WGs and at most {cap} fit \
                 ({} per CU on {} CUs, limited by {}); use fewer WGs (or smaller ones) and loop over the work",
                self.total_blocks, self.blocks_per_sm, self.cfg.num_sms, self.stats.occupancy_limiter
            )));
        }
        self.coop = true;
        Ok(())
    }

    /// What every waiting SG waits at, for the deadlock and `max_cycles`
    /// errors: one line per WG with waiting SGs (the first few WGs).
    pub(super) fn sync_report(&self, cells: &[Mutex<Sm>]) -> String {
        let k = &*self.k;
        let mimd = self.cfg.exec_model == ExecModel::Mimd;
        let unit = if mimd { "threads" } else { "SGs" };
        let mut lines: Vec<String> = Vec::new();
        let mut more = 0usize;
        let mut grid_wgs = 0u32;
        for cell in cells {
            let sm = cell.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            for (bslot, blk) in sm.blocks.iter().enumerate().filter(|(_, b)| b.live) {
                // Group the WG's SGs by what they wait at.
                let mut points: Vec<(u8, u32, Vec<u32>)> = Vec::new();
                let mut running: Vec<(u32, u32)> = Vec::new();
                for &wslot in &blk.warps {
                    let w = &sm.warps[wslot];
                    if !w.live || w.block != bslot {
                        continue;
                    }
                    if w.at_barrier {
                        match points.iter_mut().find(|p| p.0 == w.bar_id) {
                            Some(p) => p.2.push(w.wib),
                            None => points.push((w.bar_id, w.bar_pc, vec![w.wib])),
                        }
                    } else {
                        running.push((w.wib, w.stack.last().map_or(0, |e| e.pc)));
                    }
                }
                if points.is_empty() {
                    continue;
                }
                if points.iter().any(|p| p.0 == GRID_ID) {
                    grid_wgs += 1;
                }
                if lines.len() >= REPORT_WGS {
                    more += 1;
                    continue;
                }
                let c = blk.ctaid;
                let mut parts: Vec<String> = Vec::new();
                for (id, pc, sgs) in &points {
                    let need = match *id {
                        COLL_ID | GRID_ID => blk.live_warps,
                        id => match blk.bars[id as usize].need {
                            0 => blk.live_warps,
                            n => n,
                        },
                    };
                    let arrived = match *id {
                        COLL_ID => blk.sync.coll.sgs,
                        GRID_ID => blk.sync.grid_sgs,
                        id => blk.bars[id as usize].arrived,
                    };
                    let mut s = format!(
                        "{} waits for {need} {unit}, {arrived} arrived (waiting: {} {})",
                        point_name(k, *id, *pc),
                        unit,
                        ranges(sgs)
                    );
                    if (*id as usize) < barrier::NUM_BARRIERS {
                        let mut passed: Vec<u32> =
                            blk.sync.arrived_only.iter().filter(|a| a.0 == *id).map(|a| a.1).collect();
                        passed.sort_unstable();
                        if !passed.is_empty() {
                            s.push_str(&format!("; passed with barrier.arrive: {unit} {}", ranges(&passed)));
                        }
                    }
                    if *id == GRID_ID && blk.sync.grid_arrived {
                        s.push_str("; the WG has arrived at the grid barrier");
                    }
                    parts.push(s);
                }
                if !running.is_empty() {
                    running.sort_unstable();
                    let ids: Vec<u32> = running.iter().map(|r| r.0).collect();
                    let line = k.instrs.get(running[0].1 as usize).map_or(0, |i| i.line);
                    parts.push(format!("not at a barrier: {unit} {} (first at line {line})", ranges(&ids)));
                }
                lines.push(format!("  WG ({},{},{}) on CU {}: {}", c[0], c[1], c[2], sm.id, parts.join("; ")));
            }
        }
        if lines.is_empty() {
            return String::new();
        }
        if more > 0 {
            lines.push(format!("  ... and {more} more WG(s) with waiting {unit}"));
        }
        if self.coop && grid_wgs > 0 {
            lines.push(format!("  grid barrier: {} of {} WGs arrived", self.gsync.arrived, self.total_blocks));
        }
        lines.join("\n")
    }

    /// The error of a launch in which no SG can make progress at cycle `t`.
    pub(super) fn deadlock_error(&self, cells: &[Mutex<Sm>], t: u64) -> SimError {
        let report = self.sync_report(cells);
        SimError::Other(if report.is_empty() {
            format!("kernel `{}` deadlocked at cycle {t}: no SG can make progress", self.k.name)
        } else {
            format!(
                "kernel `{}` deadlocked at cycle {t}: SGs wait at synchronization points that can never complete\n{report}",
                self.k.name
            )
        })
    }
}
