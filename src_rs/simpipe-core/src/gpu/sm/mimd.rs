//! MIMD execution (`exec_model = "mimd"`).
//!
//! `GpuConfig::effective` turns every thread into a one-lane warp, every
//! warp scheduler into a scalar core and every SIMD lane into a scalar
//! pipeline, so threads issue, stall and access memory on their own. This
//! module adds the two things one-lane warps cannot do by themselves:
//!
//! * **Warp collectives** (`shfl`, `vote`) still act on the threads of a
//!   *logical* warp of the configured `warp_size`. A thread that reaches a
//!   collective waits until no other live thread of its logical warp can
//!   still run (each one waits at a collective, at `bar.sync`, or has
//!   exited). The collective at the lowest PC is then evaluated for the
//!   threads waiting at it, exactly as a SIMT warp would evaluate it with
//!   those lanes active, and each thread picks up its result when it issues.
//! * The optional **coalescing window** (`mimd.coalesce_window`): a global
//!   load or store to a sector that a core of the same SM requested (same
//!   kind) within the last N cycles is merged into that request.

use super::models::{ModelState, WindowEntry};
use super::*;

/// SG collectives: they combine the values of the lanes of an SG.
pub(super) fn is_collective(ins: &Instr) -> bool {
    matches!(ins.op, Opcode::Shfl(_) | Opcode::Vote(_) | Opcode::SgReduce(_) | Opcode::SgScan(..))
}

/// Issue check of thread `wi`.
pub(super) fn check(sm: &mut Sm, c: &Ctx, wi: usize, s: usize, t: u64) -> Check {
    let w = &sm.warps[wi];
    if !w.at_barrier && w.x.coll.is_none() && w.next_issue <= t {
        let pc = w.stack.last().expect("live thread has a PC").pc;
        if is_collective(&c.k.instrs[pc as usize]) {
            fire(sm, c, wi, t);
            if sm.warps[wi].x.coll.is_none() {
                // Poll: the other threads of the logical warp are still running.
                return Check::Stall(Reason::Barrier, t + 1);
            }
        }
    }
    Engine::check(c.cfg, c.deps, &sm.warps[wi], &sm.units, &sm.ldst_held, s, t)
}

/// Evaluate the pending collective of the logical warp of thread `wi` if no
/// thread of that warp can still run.
fn fire(sm: &mut Sm, c: &Ctx, wi: usize, t: u64) {
    let lws = c.lws as usize;
    let (b, wib) = (sm.warps[wi].block, sm.warps[wi].wib as usize);
    let member = |warps: &[Warp], m: usize| {
        let mw = &warps[m];
        mw.live && mw.block == b
    };
    // A thread of the logical warp that can still run: the collective
    // cannot be evaluated yet.
    let running = |warps: &[Warp], m: usize| {
        let mw = &warps[m];
        // Issued this cycle (its results may still be in flight to the
        // register file) or about to issue.
        member(warps, m)
            && (mw.next_issue > t
                || mw.x.coll.is_some()
                || (!mw.at_barrier
                    && !is_collective(&c.k.instrs[mw.stack.last().expect("live thread has a PC").pc as usize])))
    };
    // The thread that held up the last attempt usually still does: then
    // there is no need to look at the others.
    let blocker = sm.warps[wi].x.coll_wait as usize;
    if blocker < sm.warps.len() && sm.warps[blocker].wib as usize / lws == wib / lws && running(&sm.warps, blocker) {
        return;
    }
    let bw = &sm.blocks[b].warps;
    let first = wib / lws * lws;
    let mut members = [0usize; 64];
    let n = (first + lws).min(bw.len()) - first;
    members[..n].copy_from_slice(&bw[first..first + n]);
    let members = &members[..n];
    let mut pc = u32::MAX;
    for &m in members {
        if running(&sm.warps, m) {
            sm.warps[wi].x.coll_wait = m as u32;
            return;
        }
        let mw = &sm.warps[m];
        if !member(&sm.warps, m) || mw.at_barrier {
            continue;
        }
        pc = pc.min(mw.stack.last().expect("live thread has a PC").pc);
    }
    sm.warps[wi].x.coll_wait = u32::MAX;
    if pc == u32::MAX {
        return;
    }
    let ins = &c.k.instrs[pc as usize];
    let ctaid = sm.blocks[b].ctaid;
    // Lanes of the logical warp at this collective, and those whose guard is
    // true (the active lanes of the equivalent SIMT warp instruction).
    let mut at = 0u64;
    let mut gmask = 0u64;
    let mut col = [0u32; 64];
    let mut bval = [0i64; 64];
    let mut segw = [lws as i64; 64];
    let mut pred = 0u64;
    for (l, &m) in members.iter().enumerate() {
        let mw = &sm.warps[m];
        if !member(&sm.warps, m) || mw.at_barrier || mw.stack.last().unwrap().pc != pc {
            continue;
        }
        at |= 1 << l;
        let guard = match ins.guard {
            Some((p, neg)) => ((mw.preds[p as usize] & 1) == 1) != neg,
            None => true,
        };
        if !guard {
            continue;
        }
        gmask |= 1 << l;
        let sp = Specials {
            wib: mw.wib,
            ws: 1,
            lws: c.lws,
            block: c.block,
            grid: c.grid,
            ctaid,
            warp_slot: m as u32,
            sm: sm.id,
            clock: t as u32,
        };
        match ins.op {
            Opcode::SgReduce(_) | Opcode::SgScan(..) => col[l] = opv(mw, &ins.srcs[0], 0, 1, &sp),
            Opcode::Shfl(_) => {
                col[l] = mw.regs[ins.srcs[0].reg().unwrap() as usize];
                bval[l] = opv(mw, &ins.srcs[1], 0, 1, &sp) as i64;
                segw[l] = segment(&ins.srcs[2], mw, 0, 1, &sp, lws as i64);
            }
            _ => {
                if opv(mw, &ins.srcs[0], 0, 1, &sp) != 0 {
                    pred |= 1 << l;
                }
            }
        }
    }
    let mut red = [0u32; 64];
    if matches!(ins.op, Opcode::SgReduce(_) | Opcode::SgScan(..)) {
        super::ext::sg_collective(ins.op, ins.ty, &col, gmask, &mut red);
    }
    let result = |l: usize| -> u32 {
        match ins.op {
            Opcode::SgReduce(_) | Opcode::SgScan(..) => red[l],
            Opcode::Shfl(mode) => {
                let sl = shfl_source(mode, l as i64, bval[l], lws as i64, segw[l]);
                if sl >= 0 && (sl as usize) < lws && (gmask >> sl) & 1 == 1 {
                    col[sl as usize]
                } else {
                    col[l]
                }
            }
            Opcode::Vote(VoteMode::Ballot) => pred as u32,
            Opcode::Vote(mode) => vote_any_all(mode, pred, gmask) as u32,
            _ => unreachable!(),
        }
    };
    for (l, &m) in members.iter().enumerate() {
        if (at >> l) & 1 == 1 {
            sm.warps[m].x.coll = Some(((gmask >> l) & 1 == 1).then(|| result(l)));
        }
    }
    sm.mx.collectives += 1;
}

/// A thread issued a collective: deliver its result.
pub(super) fn after_exec(sm: &mut Sm, c: &Ctx, wi: usize, (pc, _): (u32, u64)) {
    let w = &mut sm.warps[wi];
    if let Some(r) = w.x.coll.take() {
        let ins = &c.k.instrs[pc as usize];
        if let Some(v) = r {
            match ins.op {
                Opcode::Shfl(_) | Opcode::Vote(VoteMode::Ballot) | Opcode::SgReduce(_) | Opcode::SgScan(..) => {
                    w.regs[ins.dst_reg().unwrap() as usize] = v
                }
                _ => {
                    let d = ins.dst_pred().unwrap() as usize;
                    w.preds[d] = (w.preds[d] & !1) | v as u64;
                }
            }
        }
    }
}

/// The sector address of a request the coalescing window may merge: a MIMD
/// global load or store that touches a single sector.
pub(super) fn window_key(
    cfg: &GpuConfig,
    is_atom: bool,
    lines: &[(u64, u64)],
    line_bytes: u64,
    sector: u64,
) -> Option<u64> {
    if cfg.exec_model != ExecModel::Mimd || cfg.mimd.coalesce_window == 0 || is_atom {
        return None;
    }
    match lines {
        [(line, bits)] if bits.count_ones() == 1 => Some(line * line_bytes + bits.trailing_zeros() as u64 * sector),
        _ => None,
    }
}

/// If a request of the same kind to `sector` was made in the window, merge
/// into it: returns its completion and removes the transaction this request
/// was counted as.
pub(super) fn window_hit(
    cfg: &GpuConfig,
    mx: &mut ModelState,
    cnt: &mut Counters,
    sector: u64,
    store: bool,
    t: u64,
    sector_bytes: u64,
) -> Option<u64> {
    let win = cfg.mimd.coalesce_window as u64;
    mx.window.retain(|e| e.t + win > t);
    let e = mx.window.iter().find(|e| e.sector == sector && e.store == store)?;
    mx.merges += 1;
    if store {
        cnt.global_store_transactions -= 1;
    } else {
        cnt.global_load_transactions -= 1;
    }
    cnt.global_transferred_bytes -= sector_bytes;
    Some(e.done.max(t + 1))
}

pub(super) fn window_insert(mx: &mut ModelState, sector: u64, store: bool, t: u64, done: u64) {
    mx.window.push(WindowEntry { sector, store, t, done });
}
