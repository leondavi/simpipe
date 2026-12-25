//! Read-only inspection of an in-order core for
//! [`crate::sim::Simulation::cores_snapshot`].

use super::*;
use crate::cores::{
    CoreModelKind, CoreSnapshot, CoresQuery, HwContextSnapshot, InstState, MemLevel, Occupancy, Stall, StallKind,
    ThreadState, WindowInst,
};
use crate::cpu::ooo::inspect::recent_commits;

impl InOrderCore {
    /// Occupancy fractions now (in-flight operations against issue width x
    /// execute stages, fetch queues, store buffer), for the per-core history.
    pub(crate) fn occupancy_fracs(&self) -> (f32, f32, f32) {
        let f = |u: usize, c: usize| if c == 0 { 0.0 } else { (u as f32 / c as f32).min(1.0) };
        let inflight: usize = self.threads.iter().map(|t| t.commits.len()).sum();
        let fq: usize = self.threads.iter().map(|t| t.fq.len()).sum();
        (
            f(inflight, self.inflight_capacity()),
            f(fq, self.cfg.fetch_queue as usize * self.threads.len()),
            f(self.store_buf.len(), self.cfg.store_buffer as usize),
        )
    }

    /// Operations that can be in flight at full throughput.
    fn inflight_capacity(&self) -> usize {
        (self.cfg.issue_width.max(1) * self.cfg.execute_stages.max(1)) as usize
    }

    /// State of the head of hardware thread `t`'s queue, mirroring
    /// `head_ready` (and the attribution of `account`).
    fn head_state(&self, t: usize, now: Cycle) -> (InstState, Option<MemLevel>, Option<Cycle>, String) {
        let th = &self.threads[t];
        let Some(f) = th.fq.front() else { return (InstState::Other, None, None, String::new()) };
        if f.ready > now {
            return (InstState::Queued, None, Some(f.ready), format!("in the fetch pipe until cycle {}", f.ready));
        }
        let mut wait: Option<(Cycle, bool, u8)> = None;
        for r in f.uop.src_iter() {
            let r = r as usize;
            if th.sb[r] > now && wait.is_none_or(|w| th.sb[r] > w.0) {
                wait = Some((th.sb[r], th.sb_load[r], th.sb_lvl[r]));
            }
        }
        if let Some((at, load, lvl)) = wait {
            if load {
                let l = MemLevel::from_topdown(lvl as usize);
                return (
                    InstState::WaitingMemory,
                    Some(l),
                    Some(at),
                    format!("its operand is a load served by {}", l.name()),
                );
            }
            return (InstState::WaitingOperands, None, Some(at), format!("operands ready at cycle {at}"));
        }
        if f.uop.serialize && !th.commits.is_empty() {
            return (InstState::Serializing, None, None, "waits for older operations to complete".into());
        }
        if self.mem_blocked(&f.uop, th.ctx.addr_space, now) {
            return (InstState::WaitingMemory, Some(MemLevel::StoreBuffer), None, "waits for the store buffer".into());
        }
        if self.fus.next_free(f.uop.class) > now {
            return (InstState::ReadyToIssue, None, None, "its functional unit is busy".into());
        }
        if now < self.switch_until {
            return (InstState::ReadyToIssue, None, Some(self.switch_until), "thread switch in progress".into());
        }
        (InstState::ReadyToIssue, None, None, "issues when the thread policy selects it".into())
    }

    /// The current stall, attributed like `account`: the most advanced
    /// reason among the hardware threads.
    fn current_stall(&self, now: Cycle) -> Stall {
        let mut s = Stall::default();
        if self.done {
            s.kind = StallKind::Done;
            s.detail = "every thread has finished".into();
            return s;
        }
        if self.threads.iter().all(|t| t.done || (t.ctx.waiting() && t.fq.is_empty() && t.commits.is_empty())) {
            s.kind = StallKind::Idle;
            s.detail = "no thread to run".into();
            return s;
        }
        let ready: Vec<usize> = (0..self.threads.len()).filter(|&t| self.head_ready(t, now)).collect();
        if !ready.is_empty() {
            s.kind = StallKind::Retiring;
            s.detail = "issuing".into();
            return s;
        }
        // The deepest memory wait, else any core-side wait, else the front end.
        let mut best: Option<(u8, MemLevel, String)> = None;
        let mut core_wait: Option<String> = None;
        let mut serialize = false;
        let mut badspec = false;
        for t in 0..self.threads.len() {
            let th = &self.threads[t];
            if th.waiting_branch || (now < th.fetch_stall_until && th.fq.is_empty()) {
                badspec = true;
            }
            if th.fq.front().is_none_or(|f| f.ready > now) {
                continue;
            }
            let (st, lvl, _, why) = self.head_state(t, now);
            match (st, lvl) {
                (InstState::WaitingMemory, Some(l)) => {
                    let rank = match l {
                        MemLevel::StoreBuffer => 0,
                        MemLevel::L1 => 1,
                        MemLevel::L2 => 2,
                        MemLevel::L3 => 3,
                        _ => 4,
                    };
                    if best.as_ref().is_none_or(|b| rank > b.0) {
                        best = Some((rank, l, why));
                    }
                }
                (InstState::Serializing, _) => serialize = true,
                _ => {
                    core_wait.get_or_insert(why);
                }
            }
        }
        if let Some((_, l, why)) = best {
            s.kind = StallKind::Memory;
            s.level = Some(l);
            s.detail = format!("Oldest instruction: {why}");
        } else if serialize {
            s.kind = StallKind::Serialize;
            s.detail = "a serializing instruction waits for older operations".into();
        } else if let Some(why) = core_wait {
            s.kind = StallKind::Core;
            s.detail = format!("Oldest instruction: {why}");
        } else if badspec {
            s.kind = StallKind::BadSpeculation;
            s.detail = "refetching after a branch".into();
        } else {
            s.kind = StallKind::Frontend;
            s.detail = "fetch queues empty".into();
        }
        s
    }

    /// Fill `c` with this core's live state at cycle `now`.
    pub(crate) fn inspect(&mut self, now: Cycle, q: &CoresQuery, c: &mut CoreSnapshot) {
        c.model = CoreModelKind::InOrder;
        c.width = self.cfg.issue_width;
        c.done = self.done;
        c.insts = self.threads.iter().map(|t| t.insts).sum();
        c.uops = self.threads.iter().map(|t| t.uops).sum();
        c.last_commit = self.last_commit;
        let inflight: usize = self.threads.iter().map(|t| t.commits.len()).sum();
        let fq: usize = self.threads.iter().map(|t| t.fq.len()).sum();
        c.occupancy = vec![
            Occupancy::new("inflight", inflight, self.inflight_capacity()),
            Occupancy::new("fetch", fq, self.cfg.fetch_queue as usize * self.threads.len()),
            Occupancy::new("sb", self.store_buf.len(), self.cfg.store_buffer as usize),
        ];
        c.stall = self.current_stall(now);
        // Per thread: its issued operations still in flight (from the
        // pipeline recorder), then the head of its fetch queue.
        let mut lists: Vec<Vec<WindowInst>> = Vec::with_capacity(self.threads.len());
        for t in 0..self.threads.len() {
            let tid = self.threads[t].ctx.tid;
            let mut l: Vec<WindowInst> = self
                .pipeview
                .records
                .iter()
                .rev()
                .filter(|r| r.tid == tid && !r.squashed && r.stages[5] > now)
                .take(q.window)
                .map(|r| {
                    let (state, why) = if r.stages[4] > now {
                        (InstState::Executing, format!("in the execute stages until cycle {}", r.stages[4]))
                    } else {
                        (InstState::ReadyToCommit, format!("completes at cycle {}", r.stages[5]))
                    };
                    WindowInst {
                        pc: r.pc,
                        class: r.class.clone(),
                        context: t as u32,
                        state,
                        until: Some(if state == InstState::Executing { r.stages[4] } else { r.stages[5] }),
                        since: r.stages[0],
                        why,
                        ..Default::default()
                    }
                })
                .collect();
            l.reverse();
            let th = &self.threads[t];
            let room = q.window.saturating_sub(l.len()).min(th.fq.len());
            for (k, f) in th.fq.iter().take(room).enumerate() {
                let (state, level, until, why) = if k == 0 {
                    self.head_state(t, now)
                } else {
                    (InstState::Queued, None, None, "behind the head of the queue".into())
                };
                l.push(WindowInst {
                    pc: f.uop.pc,
                    class: f.uop.class.name().to_string(),
                    context: t as u32,
                    state,
                    level,
                    until,
                    since: f.fetch_cycle,
                    why,
                    ..Default::default()
                });
            }
            lists.push(l);
        }
        // Interleave the threads' lists, oldest of each first.
        let mut window = Vec::with_capacity(q.window.min(lists.iter().map(Vec::len).sum()));
        let mut k = 0;
        while window.len() < q.window && lists.iter().any(|l| k < l.len()) {
            for l in &lists {
                if window.len() < q.window {
                    if let Some(w) = l.get(k) {
                        window.push(w.clone());
                    }
                }
            }
            k += 1;
        }
        for i in 0..window.len() {
            let (pc, t) = (window[i].pc, window[i].context as usize);
            window[i].disasm = match window[..i].iter().find(|w| w.pc == pc) {
                Some(w) => w.disasm.clone(),
                None => self.threads[t].ctx.fe.disasm(pc).0,
            };
        }
        let cycles = now.max(1) as f64;
        let mut contexts = Vec::with_capacity(self.threads.len());
        for t in 0..self.threads.len() {
            let th = &mut self.threads[t];
            let state = if th.done || th.ctx.program_ended() {
                ThreadState::Exited
            } else if th.ctx.waiting() && th.fq.is_empty() && th.commits.is_empty() {
                ThreadState::Idle
            } else {
                ThreadState::Running
            };
            let commit_pc = window.iter().find(|w| w.context == t as u32).map(|w| w.pc);
            let pc = th.ctx.fe.pc();
            let disasm = match commit_pc {
                Some(p) => window.iter().find(|w| w.pc == p).map(|w| w.disasm.clone()).unwrap_or_default(),
                None if state == ThreadState::Running => th.ctx.fe.disasm(pc).0,
                None => String::new(),
            };
            contexts.push(HwContextSnapshot {
                hw_thread: t as u32,
                tid: th.ctx.tid,
                state,
                pc,
                commit_pc,
                disasm,
                insts: th.insts,
                ipc: th.insts as f64 / cycles,
                recent_pcs: recent_commits(&self.pipeview, th.ctx.tid, q.trail, now),
                ..Default::default()
            });
        }
        c.window = window;
        c.contexts = contexts;
    }
}
