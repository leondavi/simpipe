//! Read-only inspection of a multithreaded process for
//! [`crate::sim::Simulation::cores_snapshot`].

use super::*;
use crate::cores::{GuestThreadSnapshot, ProcessSnapshot, ThreadState};

/// Stack and thread pointers among a frontend's registers (`sp`/`tp` on
/// RISC-V, `rsp`/`fs_base` on x86-64).
pub(crate) fn stack_and_tls(regs: &[RegValue]) -> (Option<u64>, Option<u64>) {
    let find = |names: &[&str]| regs.iter().find(|r| names.contains(&r.name.as_str())).map(|r| r.value);
    (find(&["sp", "rsp"]), find(&["tp", "fs_base"]))
}

impl Process {
    /// The process's threads and scheduler state. Hardware context `k` is on
    /// core `k % cores`. With `registers`, each live thread's stack and
    /// thread pointers are read too.
    pub(crate) fn inspect(&self, cores: usize, registers: bool) -> ProcessSnapshot {
        let Some(tt) = self.env.threads.as_ref() else { return ProcessSnapshot::default() };
        let cores = cores.max(1);
        let core_of = |c: usize| (c % cores) as u32;
        let threads = tt
            .threads
            .iter()
            .enumerate()
            .map(|(t, th)| {
                let fe = self.fes.get(t).and_then(|f| f.as_ref());
                let mut g = GuestThreadSnapshot {
                    tid: th.tid,
                    last_context: th.last_ctx.map(|c| c as u32),
                    last_core: th.last_ctx.map(core_of),
                    pc: fe.map(|f| f.pc()).unwrap_or(0),
                    insts: th.insts,
                    dispatches: th.dispatches,
                    migrations: th.migrations,
                    preemptions: th.preemptions,
                    futex_waits: th.futex_waits,
                    exit_code: th.exit_code,
                    ..Default::default()
                };
                match th.state {
                    State::Running(c) => {
                        g.state = ThreadState::Running;
                        g.context = Some(c as u32);
                        g.core = Some(core_of(c));
                    }
                    State::Ready => g.state = ThreadState::Ready,
                    State::Blocked(b) => {
                        g.state =
                            if b.reason == BlockReason::Sleep { ThreadState::Sleeping } else { ThreadState::Blocked };
                        g.futex = (b.reason != BlockReason::Sleep).then_some(b.uaddr);
                        g.timed_wait = b.deadline.is_some();
                        g.reason = Some(b.reason);
                        g.wake_at = b.deadline;
                    }
                    State::Exited => g.state = ThreadState::Exited,
                }
                if self.exit.is_some() {
                    // The process has ended: every thread with it.
                    g.state = ThreadState::Exited;
                    g.context = None;
                    g.core = None;
                }
                if registers && g.state != ThreadState::Exited {
                    if let Some(f) = fe {
                        (g.sp, g.tls) = stack_and_tls(&f.regs());
                    }
                }
                g
            })
            .collect();
        let mut st = tt.stats();
        st.reservation_breaks = self.reservation_breaks;
        ProcessSnapshot {
            threads,
            contexts: tt.contexts.len() as u32,
            ready_queue: tt.ready.iter().map(|&t| tt.threads[t].tid).collect(),
            context_switches: st.context_switches,
            preemptions: st.preemptions,
            migrations: st.migrations,
            futex_waits: st.futex_waits,
            futex_wakeups: st.futex_wakeups,
            reservation_breaks: st.reservation_breaks,
            exit_code: self.exit,
            coherence: None,
        }
    }

    /// The Linux tid of the thread on each hardware context (`None` = idle).
    pub(crate) fn context_tids(&self) -> Vec<Option<u32>> {
        match self.env.threads.as_ref() {
            Some(tt) if self.exit.is_none() => {
                tt.contexts.iter().map(|c| c.thread.map(|t| tt.threads[t].tid)).collect()
            }
            Some(tt) => vec![None; tt.contexts.len()],
            None => Vec::new(),
        }
    }
}
