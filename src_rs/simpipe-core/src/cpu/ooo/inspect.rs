//! Read-only inspection of an out-of-order core for
//! [`crate::sim::Simulation::cores_snapshot`]. Nothing here runs while the
//! core simulates; it reads the state the model keeps anyway. With several
//! simultaneous threads every hardware thread is a context of its own, with
//! the entries it holds against its share (or the pool) of each structure.

use super::*;
use crate::cores::{
    CoreModelKind, CoreSnapshot, CoresQuery, HwContextSnapshot, InstState, MemLevel, Occupancy, Stall, StallKind,
    ThreadState, WindowInst,
};

/// Words for a dispatch-stall structure (`last_stall` codes 2..8).
fn structure(code: u8) -> Option<(&'static str, &'static str)> {
    Some(match code {
        2 => ("rob", "ROB full"),
        3 => ("iq", "Issue queue full"),
        4 => ("lq", "Load queue full"),
        5 => ("sq", "Store queue full"),
        6 => ("int_regs", "Integer registers exhausted"),
        7 => ("fp_regs", "FP registers exhausted"),
        8 => ("vec_regs", "Vector registers exhausted"),
        _ => return None,
    })
}

impl OooCore {
    /// Occupancy fractions now (window, issue queue, load/store queues), for
    /// the per-core history.
    /// What one thread's fetched, not yet renamed micro-ops can occupy:
    /// the fetch buffer, plus the `frontend_latency` stages of up to
    /// `fetch_width` instructions each in flight towards it (fetch stops when
    /// the buffer is full, and what is in the stages still arrives).
    pub(crate) fn fetch_capacity(&self) -> usize {
        self.cfg.fetch_buffer as usize + self.cfg.fetch_width as usize * self.cfg.frontend_latency as usize
    }

    pub(crate) fn occupancy_fracs(&self) -> (f32, f32, f32) {
        const S: bool = true;
        let f = |u: usize, c: u32| if c == 0 { 0.0 } else { (u as f32 / c as f32).min(1.0) };
        let lsq = self.total::<S, _>(|h| h.lq.len() + h.sq.len());
        (
            f(self.rob_len(), self.cfg.rob_size),
            f(self.total::<S, _>(|h| h.iq_len), self.cfg.iq_size),
            f(lsq, self.cfg.lq_size + self.cfg.sq_size),
        )
    }

    /// Entries thread `t` holds of a dispatch-stall structure and what it
    /// may fill: its share of a partitioned structure, or the whole pool
    /// (all threads' entries counted) of a shared one.
    fn structure_fill(&self, t: usize, code: u8) -> Option<(usize, usize)> {
        const S: bool = true;
        let (c, sh, h) = (&self.cfg, &self.shares, self.hart(t));
        let pick = |share: usize, own: usize, all: usize, size: usize| {
            if share == usize::MAX {
                (all, size)
            } else {
                (own, share)
            }
        };
        Some(match code {
            2 => pick(sh.rob, h.rob_len(), self.rob_len(), c.rob_size as usize),
            3 => pick(sh.iq, h.iq_len, self.total::<S, _>(|h| h.iq_len), c.iq_size as usize),
            4 => pick(sh.lq, h.lq.len(), self.total::<S, _>(|h| h.lq.len()), c.lq_size as usize),
            5 => pick(
                sh.sq,
                h.sq.len() + h.store_buf.len(),
                self.total::<S, _>(|h| h.sq.len() + h.store_buf.len()),
                c.sq_size as usize,
            ),
            6..=8 => {
                let (own, all, free, share) = match code {
                    6 => (h.int_inflight, self.total::<S, _>(|h| h.int_inflight as usize), self.int_free, sh.int_regs),
                    7 => (h.fp_inflight, self.total::<S, _>(|h| h.fp_inflight as usize), self.fp_free, sh.fp_regs),
                    _ => (h.vec_inflight, self.total::<S, _>(|h| h.vec_inflight as usize), self.vec_free, sh.vec_regs),
                };
                if share == u32::MAX {
                    (all, free as usize)
                } else {
                    (own as usize, share as usize)
                }
            }
            _ => return None,
        })
    }

    /// The state of window entry `id` at cycle `now`.
    fn inst_state(&self, id: u64, now: Cycle) -> (InstState, Option<MemLevel>, Option<Cycle>, String) {
        const S: bool = true;
        let e = self.entry::<S>(id);
        let t = tid_of(id);
        let h = self.hart(t);
        let class = e.uop.class;
        let head = id == h.head_id;
        if e.issued {
            if e.complete > now {
                let mem = (e.uop.is_load() || class == OpClass::Atomic) && e.fwd_from == NONE;
                if mem && e.mem_depth > 0 {
                    let lvl = MemLevel::from_topdown(mem_level(e.mem_depth, self.mem_levels));
                    let why = format!("missed in the cache, data comes from {}", lvl.name());
                    return (InstState::WaitingMemory, Some(lvl), Some(e.complete), why);
                }
                let why = if mem {
                    "L1 hit, data on its way".to_string()
                } else if e.fwd_from != NONE {
                    "data forwarded from an older store".to_string()
                } else {
                    format!("in a functional unit, {} cycles to go", e.complete - now)
                };
                return (InstState::Executing, None, Some(e.complete), why);
            }
            let why = if !head {
                "done; waits for older instructions to commit".to_string()
            } else if class == OpClass::Store && self.store_buffer_full::<S>(t) {
                "done; the store buffer is full".to_string()
            } else {
                "done; commits next".to_string()
            };
            return (InstState::ReadyToCommit, None, None, why);
        }
        if (e.uop.serialize || class == OpClass::Atomic) && !head {
            return (InstState::Serializing, None, None, "must reach the head of the window to execute".into());
        }
        if class == OpClass::Atomic && h.store_buf.iter().any(|&(t, _)| t > now) {
            return (InstState::Serializing, None, None, "waits for the store buffer to drain".into());
        }
        if e.pending > 0 {
            let n = e.pending;
            let why = format!("waits for {n} older instruction{} to issue", if n == 1 { "" } else { "s" });
            return (InstState::WaitingOperands, None, None, why);
        }
        if e.ready_at > now {
            let why = format!("operands arrive at cycle {}", e.ready_at);
            return (InstState::WaitingOperands, None, Some(e.ready_at), why);
        }
        let why = if e.uop.is_load() {
            "operands ready; waits for an older store or an issue slot"
        } else {
            "operands ready; waits for a functional unit or an issue slot"
        };
        (InstState::ReadyToIssue, None, None, why.into())
    }

    /// What holds thread `t` back, classified like the top-down accounting
    /// of the last simulated cycle (which skipped idle cycles repeat).
    fn thread_stall(&self, t: usize, now: Cycle) -> Stall {
        const S: bool = true;
        let mut s = Stall::default();
        let h = self.hart(t);
        if h.done {
            s.kind = StallKind::Done;
            s.detail = "the thread has finished".into();
            return s;
        }
        let rob_len = h.rob_len();
        if rob_len == 0 && h.fetch_q.is_empty() && h.ctx.waiting() {
            s.kind = StallKind::Idle;
            s.detail = "no thread to run on this hardware context".into();
            return s;
        }
        let st = structure(h.last_stall);
        s.structure = st.map(|(k, _)| k.to_string());
        let head = (rob_len > 0).then(|| self.entry::<S>(h.head_id));
        let head_mem = head.is_some_and(|e| e.uop.class.is_mem() && e.complete > now);
        let wrong_path = h.wp_active && h.fetch_q.front().is_none_or(|f| f.wp);
        if wrong_path {
            s.kind = StallKind::BadSpeculation;
            s.detail = "fetching down a mispredicted path".into();
        } else if h.backend_block || h.sb_full {
            if head_mem || h.sb_full {
                let e = head.expect("a memory stall has a window head");
                let lvl = if !head_mem || e.uop.is_store() {
                    MemLevel::StoreBuffer
                } else if e.uop.is_load() && e.issued && e.fwd_from == NONE {
                    MemLevel::from_topdown(mem_level(e.mem_depth, self.mem_levels))
                } else {
                    MemLevel::L1
                };
                s.kind = StallKind::Memory;
                s.level = Some(lvl);
                let what = if e.uop.is_store() { "store" } else { "load" };
                let first = st.map(|(_, w)| w).unwrap_or(if h.sb_full { "Store buffer full" } else { "Stalled" });
                s.detail = if lvl == MemLevel::StoreBuffer {
                    format!("{first}: stores wait to drain to the L1D")
                } else {
                    format!("{first}: oldest {what} waits on {}", lvl.name())
                };
            } else if h.last_stall == 1 {
                s.kind = StallKind::Serialize;
                s.detail = if rob_len == 0 && !h.store_buf.is_empty() {
                    "a fence waits for the store buffer to drain".into()
                } else {
                    "a serializing instruction waits for the window to drain".into()
                };
            } else {
                s.kind = StallKind::Core;
                s.detail = match (st, self.structure_fill(t, h.last_stall)) {
                    (Some((_, w)), Some((used, cap))) => {
                        format!("{w} ({used} of {cap}): rename waits for a free entry")
                    }
                    _ => "the back end accepts no more instructions".into(),
                };
                // Say what holds the oldest instruction, unless it is done
                // or executing (then the window is just full of work).
                if let Some(e) = head {
                    let (state, _, _, why) = self.inst_state(h.head_id, now);
                    if !matches!(state, InstState::ReadyToCommit | InstState::Executing) && !e.issued {
                        s.detail.push_str(&format!("; the oldest instruction {why}"));
                    }
                }
            }
        } else if h.fetch_waiting_mispredict || h.fetch_block_on != NONE || h.wp_active || now < h.badspec_until {
            s.kind = StallKind::BadSpeculation;
            s.detail = "recovering from a mispredicted branch".into();
        } else if h.fetch_q.front().is_none_or(|f| f.ready > now) {
            s.kind = StallKind::Frontend;
            s.detail = if h.pending_line.1 > now {
                format!("instruction cache miss, line arrives at cycle {}", h.pending_line.1)
            } else if h.fetch_q.is_empty() {
                "fetch buffer empty".into()
            } else {
                "instructions still in the decode pipe".into()
            };
        } else {
            s.kind = StallKind::Retiring;
            s.detail = "renaming and committing".into();
        }
        s
    }

    /// The core's current stall: its thread's, or with several threads
    /// retiring while any thread renames, else the first thread's that is
    /// still running (named in the detail).
    fn current_stall(&self, now: Cycle) -> Stall {
        if self.done {
            let mut s = Stall { kind: StallKind::Done, ..Default::default() };
            s.detail = if self.smt { "every thread has finished" } else { "the thread has finished" }.into();
            return s;
        }
        if !self.smt {
            return self.thread_stall(0, now);
        }
        let stalls: Vec<Stall> = (0..self.n).map(|t| self.thread_stall(t, now)).collect();
        let running = stalls.iter().filter(|s| s.kind == StallKind::Retiring).count();
        if running > 0 {
            let mut s = Stall { kind: StallKind::Retiring, ..Default::default() };
            s.detail = format!("renaming and committing ({running} of {} threads)", self.n);
            return s;
        }
        let live = |s: &Stall| !matches!(s.kind, StallKind::Done | StallKind::Idle);
        let k = stalls.iter().position(live).unwrap_or(0);
        let mut s = stalls[k].clone();
        s.detail = format!("T{k}: {}", s.detail);
        s
    }

    /// Fill `c` with this core's live state at cycle `now`.
    pub(crate) fn inspect(&mut self, now: Cycle, q: &CoresQuery, c: &mut CoreSnapshot) {
        const S: bool = true;
        c.model = CoreModelKind::Ooo;
        c.width = self.cfg.commit_width;
        c.done = self.done;
        c.insts = self.stats.insts;
        c.uops = self.stats.uops;
        c.last_commit = self.last_commit;
        let cfg = &self.cfg;
        let n = self.n;
        let tot = |f: &dyn Fn(&Hart) -> usize| self.total::<S, _>(f);
        c.occupancy = vec![
            Occupancy::new("rob", self.rob_len(), cfg.rob_size as usize),
            Occupancy::new("iq", tot(&|h| h.iq_len), cfg.iq_size as usize),
            Occupancy::new("lq", tot(&|h| h.lq.len()), cfg.lq_size as usize),
            Occupancy::new("sq", tot(&|h| h.sq.len()), cfg.sq_size as usize),
            Occupancy::new("sb", tot(&|h| h.store_buf.len()), cfg.store_buffer as usize),
            // Fetched micro-ops not yet renamed: the fetch buffer and the
            // frontend pipeline's latches (see `fetch_capacity`).
            Occupancy::new("fetch", tot(&|h| h.fetch_q.len()), self.fetch_capacity() * n),
            Occupancy::new("int_regs", tot(&|h| h.int_inflight as usize), self.int_free as usize),
            Occupancy::new("fp_regs", tot(&|h| h.fp_inflight as usize), self.fp_free as usize),
        ];
        // The oldest instructions: each thread's oldest, merged by rename
        // order (with one thread, its window in order).
        let mut ids: Vec<u64> = Vec::new();
        for t in 0..n {
            let h = self.hart(t);
            let k = h.rob_len().min(q.window);
            ids.extend(h.head_id..h.head_id + k as u64);
        }
        if self.smt {
            ids.sort_by_key(|&id| self.ages[self.slot::<S>(id)]);
            ids.truncate(q.window);
        }
        let mut window = Vec::with_capacity(ids.len());
        for &id in &ids {
            let (state, level, until, why) = self.inst_state(id, now);
            let e = self.entry::<S>(id);
            let (pc, class, since, waiting_on, wp) = (e.uop.pc, e.uop.class, e.stages[2], e.pending, e.wp);
            window.push(WindowInst {
                pc,
                disasm: String::new(),
                class: class.name().to_string(),
                context: tid_of(id) as u32,
                state,
                level,
                until,
                since,
                waiting_on,
                wrong_path: wp,
                why,
            });
        }
        // Disassemble each distinct PC of each thread once.
        for i in 0..window.len() {
            let (pc, t) = (window[i].pc, window[i].context);
            window[i].disasm = match window[..i].iter().find(|w| w.pc == pc && w.context == t) {
                Some(w) => w.disasm.clone(),
                None => self.hart_mut(t as usize).ctx.fe.disasm(pc).0,
            };
        }
        c.stall = self.current_stall(now);
        // One context per hardware thread, from the same per-thread state
        // `hw_threads` reports.
        let threads = self.hw_threads();
        let sh = self.shares;
        let mut contexts = Vec::with_capacity(n);
        for (t, ht) in threads.iter().enumerate() {
            let h = self.hart(t);
            let state = match ht.state {
                HwThreadRun::Done => ThreadState::Exited,
                _ if h.ctx.program_ended() && h.rob_len() == 0 => ThreadState::Exited,
                HwThreadRun::Waiting => ThreadState::Idle,
                _ => ThreadState::Running,
            };
            let commit_pc = window.iter().find(|w| w.context == t as u32 && !w.wrong_path).map(|w| w.pc);
            let recent_pcs = recent_commits(&self.pipeview, ht.tid, q.trail, now);
            let disasm = match commit_pc {
                Some(p) => window
                    .iter()
                    .find(|w| w.pc == p && w.context == t as u32)
                    .map(|w| w.disasm.clone())
                    .unwrap_or_default(),
                None if state == ThreadState::Running => self.hart_mut(t).ctx.fe.disasm(ht.pc).0,
                None => String::new(),
            };
            let cfg = &self.cfg;
            // What the thread holds, against what it may fill.
            let occupancy = if self.smt {
                vec![
                    Occupancy::new("rob", ht.rob as usize, Self::cap_of(sh.rob, cfg.rob_size as usize)),
                    Occupancy::new("iq", ht.iq as usize, Self::cap_of(sh.iq, cfg.iq_size as usize)),
                    Occupancy::new("lq", ht.lq as usize, Self::cap_of(sh.lq, cfg.lq_size as usize)),
                    Occupancy::new("sq", ht.sq as usize, Self::cap_of(sh.sq, cfg.sq_size as usize)),
                    Occupancy::new(
                        "sb",
                        ht.store_buffer as usize,
                        Self::cap_of(sh.store_buffer, cfg.store_buffer as usize),
                    ),
                    Occupancy::new("fetch", ht.fetch_queue as usize, self.fetch_capacity()),
                ]
            } else {
                Vec::new()
            };
            contexts.push(HwContextSnapshot {
                hw_thread: t as u32,
                tid: ht.tid,
                state,
                pc: ht.pc,
                commit_pc,
                disasm,
                insts: ht.insts,
                recent_pcs,
                occupancy,
                partitioned: if self.smt { partitioned_names(&cfg.smt) } else { Vec::new() },
                ..Default::default()
            });
        }
        c.window = window;
        c.contexts = contexts;
    }
}

/// Names of the structures an SMT core splits into per-thread shares.
fn partitioned_names(s: &crate::config::SmtConfig) -> Vec<String> {
    [("rob", s.rob), ("iq", s.iq), ("lq", s.lq), ("sq", s.sq), ("sb", s.store_buffer), ("regs", s.regs)]
        .iter()
        .filter(|(_, v)| *v == SmtSharing::Partitioned)
        .map(|(k, _)| k.to_string())
        .collect()
}

/// The PCs of the last `n` instructions of hardware thread `tid` that the
/// pipeline recorder saw retire before `now`, oldest first (one per
/// macro-instruction). In-order cores record an instruction when it issues,
/// with its retire cycle ahead, so retirements still to come are skipped.
pub(crate) fn recent_commits(pv: &PipeView, tid: u32, n: usize, now: Cycle) -> Vec<Addr> {
    let mut out: Vec<Addr> = Vec::with_capacity(n.min(pv.records.len()));
    for r in pv.records.iter().rev() {
        if out.len() >= n {
            break;
        }
        if r.tid != tid || r.squashed || r.uop_idx != 0 || r.stages[5] == 0 || r.stages[5] > now {
            continue;
        }
        out.push(r.pc);
    }
    out.reverse();
    out
}
