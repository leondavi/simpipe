//! Multithreaded processes: Linux threads on simulated hardware contexts.
//!
//! With `sim.multithreaded`, one program runs as a single Linux process
//! whose threads, created with `clone` (as `pthread_create` does in glibc
//! and musl), share one guest address space and one Linux environment (file
//! descriptors, heap, mappings, output). Every hardware context of the
//! machine (each core, and each hardware thread of a multithreaded in-order
//! core) runs threads of that process.
//!
//! # Functional model
//!
//! A software thread is a copy of the frontend's architectural state made
//! by `clone`; the process owns the shared [`GuestMemory`] and [`LinuxEnv`]
//! and swaps them into whichever thread executes an instruction. Execution
//! stays one instruction at a time, in the order in which the timing models
//! pull instructions (fetch order, cycle by cycle, core by core), so every
//! run is one sequentially consistent interleaving that depends only on the
//! simulated timing. Atomic memory operations, LR/SC and futex operations
//! are atomic by construction; a store by one thread breaks the LR
//! reservations of the others on the same 8 bytes, and a thread loses its
//! reservation when it is switched out.
//!
//! # Scheduling policy
//!
//! Hardware contexts are numbered by hardware thread, then core: context
//! `k` is hardware thread `k / cores` of core `k % cores`, so threads spread
//! over the cores before they share one. The main thread starts on context
//! 0. A thread that becomes runnable (created or woken) goes to the context
//! it last ran on if that context is idle, else to the lowest-numbered idle
//! context, else to the tail of a FIFO ready queue. A context whose thread
//! blocks, exits or yields takes the head of the ready queue. With more
//! runnable threads than contexts, a thread that has executed
//! `sim.thread_quantum` instructions since it was dispatched is preempted
//! (round robin) when another thread is ready. Context switches cost no
//! cycles beyond the pipeline effects of switching instruction streams.
//!
//! An idle hardware context commits nothing; its core sleeps until the
//! scheduler gives the context a thread and is then ticked at once, exactly
//! as if the context had polled every cycle. The scheduler never looks at
//! host state, so the interleaving is deterministic.
//!
//! # Blocking
//!
//! A futex wait blocks its thread after the syscall instruction (its return
//! value is 0, or `-ETIMEDOUT` if it times out). Timeouts are not timed: a
//! timed wait expires only when every live thread is blocked, which keeps
//! programs that poll with timeouts from deadlocking. When every live thread
//! is blocked without a timeout, the simulation stops with a deadlock error
//! that lists the futex addresses.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use serde::{Deserialize, Serialize};

use crate::isa::{Frontend, RegValue};
use crate::mem::guest::SpecStores;
use crate::mem::GuestMemory;
use crate::syscall::{nr, Abi, LinuxEnv, SysOutcome, PID};
use crate::types::*;

const CLONE_VM: u64 = 0x100;
const CLONE_SIGHAND: u64 = 0x800;
const CLONE_VFORK: u64 = 0x4000;
const CLONE_THREAD: u64 = 0x1_0000;
const CLONE_SETTLS: u64 = 0x8_0000;
const CLONE_PARENT_SETTID: u64 = 0x10_0000;
const CLONE_CHILD_CLEARTID: u64 = 0x20_0000;
const CLONE_CHILD_SETTID: u64 = 0x100_0000;

const FUTEX_WAIT: u64 = 0;
const FUTEX_WAKE: u64 = 1;
const FUTEX_REQUEUE: u64 = 3;
const FUTEX_CMP_REQUEUE: u64 = 4;
const FUTEX_WAKE_OP: u64 = 5;
const FUTEX_WAIT_BITSET: u64 = 9;
const FUTEX_WAKE_BITSET: u64 = 10;
/// Command bits of the futex operation (without PRIVATE and CLOCK_REALTIME).
const FUTEX_CMD_MASK: u64 = 0x7f;
const MATCH_ANY: u32 = u32::MAX;

const EAGAIN: i64 = 11;
const EINVAL: i64 = 22;
const ENOSYS: i64 = 38;
const ESRCH: i64 = 3;
const ETIMEDOUT: i64 = 110;

/// Most threads a process may create (`clone` fails with EAGAIN beyond).
pub const MAX_THREADS: usize = 4096;

/// Default `sim.thread_quantum`: instructions a thread runs before it can
/// be preempted in favour of a ready thread.
pub const DEFAULT_QUANTUM: u64 = 100_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Running on a hardware context.
    Running(usize),
    /// Runnable, in the ready queue.
    Ready,
    /// Waiting on the futex at `uaddr`.
    Blocked {
        uaddr: u64,
        bitset: u32,
        timed: bool,
    },
    Exited,
}

#[derive(Clone, Debug)]
struct Thread {
    tid: u32,
    state: State,
    /// CLONE_CHILD_CLEARTID / set_tid_address: cleared and woken at exit.
    clear_tid: u64,
    last_ctx: Option<usize>,
    /// Return value of the syscall to set when the thread runs again.
    ret: Option<i64>,
    exit_code: Option<i64>,
    insts: u64,
    dispatches: u64,
    migrations: u64,
    preemptions: u64,
    futex_waits: u64,
}

impl Thread {
    fn new(tid: u32, state: State) -> Self {
        Thread {
            tid,
            state,
            clear_tid: 0,
            last_ctx: None,
            ret: None,
            exit_code: None,
            insts: 0,
            dispatches: 0,
            migrations: 0,
            preemptions: 0,
            futex_waits: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Context {
    thread: Option<usize>,
    /// Instructions of the current thread since it was dispatched.
    slice: u64,
    insts: u64,
}

#[derive(Clone, Copy, Debug)]
struct Spawn {
    thread: usize,
    stack: u64,
    tls: Option<u64>,
}

/// Kernel-side state of a multithreaded process: threads, futex wait
/// queues and the scheduler. It lives in the process's [`LinuxEnv`] so that
/// the syscalls can reach it.
#[derive(Clone, Debug)]
pub struct ThreadTable {
    threads: Vec<Thread>,
    /// Futex wait queues (thread indices in arrival order) by address.
    waiters: BTreeMap<u64, VecDeque<usize>>,
    ready: VecDeque<usize>,
    contexts: Vec<Context>,
    quantum: u64,
    /// Index of the thread executing the current instruction.
    current: usize,
    spawn: Option<Spawn>,
    yield_req: bool,
    /// Set when the last thread has exited.
    exit_code: Option<i64>,
    futex_wakeups: u64,
    /// Contexts given a thread since the last [`Process::step_context`].
    dispatched: Vec<usize>,
}

impl ThreadTable {
    /// A process with only its main thread, running on context 0 of
    /// `contexts`.
    pub fn new(contexts: usize, quantum: u64) -> Self {
        let mut contexts = vec![Context::default(); contexts.max(1)];
        contexts[0].thread = Some(0);
        let mut main = Thread::new(PID as u32, State::Running(0));
        main.last_ctx = Some(0);
        main.dispatches = 1;
        ThreadTable {
            threads: vec![main],
            waiters: BTreeMap::new(),
            ready: VecDeque::new(),
            contexts,
            quantum,
            current: 0,
            spawn: None,
            yield_req: false,
            exit_code: None,
            futex_wakeups: 0,
            dispatched: Vec::new(),
        }
    }

    fn tid(&self, t: usize) -> i64 {
        self.threads[t].tid as i64
    }

    /// Handle a thread-related syscall (asm-generic numbering). `None`
    /// leaves the syscall to [`LinuxEnv::syscall`].
    pub fn syscall(&mut self, num: u64, a: [u64; 6], mem: &mut GuestMemory, abi: Abi) -> Option<SysOutcome> {
        let ret = match num {
            nr::CLONE => {
                // asm-generic: (flags, stack, ptid, tls, ctid); x86-64: (flags, stack, ptid, ctid, tls).
                let (ptid, tls, ctid) = match abi {
                    Abi::X86_64 => (a[2], a[4], a[3]),
                    Abi::Generic => (a[2], a[3], a[4]),
                };
                self.clone_thread(a[0], a[1], ptid, tls, ctid, mem)?
            }
            nr::CLONE3 => {
                // struct clone_args: flags, pidfd, child_tid, parent_tid,
                // exit_signal, stack, stack_size, tls, ...
                if a[1] < 64 {
                    -EINVAL
                } else {
                    let mut f = |k: u64| mem.read_u64(a[0].wrapping_add(8 * k));
                    let (flags, ctid, ptid, stack, size, tls) = (f(0), f(2), f(3), f(5), f(6), f(7));
                    let sp = if stack == 0 { 0 } else { stack.wrapping_add(size) };
                    self.clone_thread(flags, sp, ptid, tls, ctid, mem)?
                }
            }
            nr::EXIT => self.exit_thread(a[0] as i32 as i64, mem),
            nr::SET_TID_ADDRESS => {
                self.threads[self.current].clear_tid = a[0];
                self.tid(self.current)
            }
            nr::GETTID => self.tid(self.current),
            nr::FUTEX => self.futex(a, mem),
            nr::SCHED_YIELD => {
                self.yield_req = true;
                0
            }
            nr::SCHED_GETAFFINITY => self.affinity(a, mem),
            _ => return None,
        };
        Some(SysOutcome::Ret(ret))
    }

    /// `clone` of a thread. Process-creating clones (no CLONE_VM, or vfork)
    /// return `None`: they are unsupported (ENOSYS, counted as unknown).
    fn clone_thread(
        &mut self,
        flags: u64,
        stack: u64,
        ptid: u64,
        tls: u64,
        ctid: u64,
        mem: &mut GuestMemory,
    ) -> Option<i64> {
        let need = CLONE_VM | CLONE_THREAD | CLONE_SIGHAND;
        if flags & need != need || flags & CLONE_VFORK != 0 {
            return None;
        }
        if self.threads.len() >= MAX_THREADS {
            return Some(-EAGAIN);
        }
        let t = self.threads.len();
        let tid = PID as u32 + t as u32;
        if flags & CLONE_PARENT_SETTID != 0 {
            mem.write_u32(ptid, tid);
        }
        if flags & CLONE_CHILD_SETTID != 0 {
            mem.write_u32(ctid, tid);
        }
        let mut th = Thread::new(tid, State::Ready);
        if flags & CLONE_CHILD_CLEARTID != 0 {
            th.clear_tid = ctid;
        }
        self.threads.push(th);
        self.spawn = Some(Spawn { thread: t, stack, tls: (flags & CLONE_SETTLS != 0).then_some(tls) });
        self.make_ready(t);
        Some(tid as i64)
    }

    /// `exit` of the calling thread (not the process: that is `exit_group`).
    fn exit_thread(&mut self, code: i64, mem: &mut GuestMemory) -> i64 {
        let t = self.current;
        let ct = self.threads[t].clear_tid;
        if ct != 0 {
            mem.write_u32(ct, 0);
            self.wake(ct, 1, MATCH_ANY);
        }
        self.threads[t].state = State::Exited;
        self.threads[t].exit_code = Some(code);
        if self.threads.iter().all(|th| th.state == State::Exited) {
            self.exit_code = Some(code);
        }
        0
    }

    fn affinity(&mut self, a: [u64; 6], mem: &mut GuestMemory) -> i64 {
        let live = |tid: u64| self.threads.iter().any(|t| t.tid as u64 == tid && t.state != State::Exited);
        if a[0] != 0 && a[0] != PID && !live(a[0]) {
            return -ESRCH;
        }
        let n = self.contexts.len();
        let bytes = n.div_ceil(64) as u64 * 8;
        if a[1] < bytes || a[1] & 7 != 0 {
            return -EINVAL;
        }
        for w in 0..n.div_ceil(64) {
            let bits = (n - 64 * w).min(64);
            let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
            mem.write_u64(a[2].wrapping_add(8 * w as u64), mask);
        }
        bytes as i64
    }

    fn futex(&mut self, a: [u64; 6], mem: &mut GuestMemory) -> i64 {
        let (uaddr, val) = (a[0], a[2] as u32);
        if uaddr & 3 != 0 {
            return -EINVAL;
        }
        match a[1] & FUTEX_CMD_MASK {
            FUTEX_WAIT => self.wait(uaddr, val, a[3], MATCH_ANY, true, mem),
            FUTEX_WAIT_BITSET => self.wait(uaddr, val, a[3], a[5] as u32, false, mem),
            FUTEX_WAKE => self.wake(uaddr, val, MATCH_ANY) as i64,
            FUTEX_WAKE_BITSET => match a[5] as u32 {
                0 => -EINVAL,
                mask => self.wake(uaddr, val, mask) as i64,
            },
            // Both return the threads woken plus those requeued (as the
            // kernel does; the manual page says woken only for REQUEUE).
            FUTEX_REQUEUE => {
                let (w, r) = self.requeue(uaddr, val, a[3] as u32, a[4]);
                (w + r) as i64
            }
            FUTEX_CMP_REQUEUE => {
                if mem.read_u32(uaddr) != a[5] as u32 {
                    -EAGAIN
                } else {
                    let (w, r) = self.requeue(uaddr, val, a[3] as u32, a[4]);
                    (w + r) as i64
                }
            }
            FUTEX_WAKE_OP => self.wake_op(uaddr, val, a[3] as u32, a[4], a[5] as u32, mem),
            // Priority-inheritance futexes and FUTEX_FD.
            _ => -ENOSYS,
        }
    }

    fn wait(&mut self, uaddr: u64, val: u32, timeout: u64, bitset: u32, relative: bool, mem: &mut GuestMemory) -> i64 {
        if bitset == 0 {
            return -EINVAL;
        }
        if mem.read_u32(uaddr) != val {
            return -EAGAIN;
        }
        if timeout != 0 && relative && mem.read_u64(timeout) == 0 && mem.read_u64(timeout.wrapping_add(8)) == 0 {
            return -ETIMEDOUT;
        }
        let t = self.current;
        self.threads[t].state = State::Blocked { uaddr, bitset, timed: timeout != 0 };
        self.threads[t].futex_waits += 1;
        self.waiters.entry(uaddr).or_default().push_back(t);
        0
    }

    /// Wake up to `n` waiters on `uaddr` whose bitset intersects `mask`, in
    /// arrival order. Returns how many were woken.
    fn wake(&mut self, uaddr: u64, n: u32, mask: u32) -> u32 {
        let Some(q) = self.waiters.get_mut(&uaddr) else { return 0 };
        let mut woken = Vec::new();
        q.retain(|&t| {
            let hit = woken.len() < n as usize
                && matches!(self.threads[t].state, State::Blocked { bitset, .. } if bitset & mask != 0);
            if hit {
                woken.push(t);
            }
            !hit
        });
        if q.is_empty() {
            self.waiters.remove(&uaddr);
        }
        for &t in &woken {
            self.make_ready(t);
        }
        self.futex_wakeups += woken.len() as u64;
        woken.len() as u32
    }

    /// Wake `n` waiters of `uaddr` and move up to `m` more to `uaddr2`.
    fn requeue(&mut self, uaddr: u64, n: u32, m: u32, uaddr2: u64) -> (u32, u32) {
        let woken = self.wake(uaddr, n, MATCH_ANY);
        let mut moved = 0;
        if uaddr2 != uaddr {
            while moved < m {
                let Some(t) = self.waiters.get_mut(&uaddr).and_then(|q| q.pop_front()) else { break };
                if let State::Blocked { uaddr: a, .. } = &mut self.threads[t].state {
                    *a = uaddr2;
                }
                self.waiters.entry(uaddr2).or_default().push_back(t);
                moved += 1;
            }
            if self.waiters.get(&uaddr).is_some_and(|q| q.is_empty()) {
                self.waiters.remove(&uaddr);
            }
        }
        (woken, moved)
    }

    fn wake_op(&mut self, uaddr: u64, n: u32, n2: u32, uaddr2: u64, enc: u32, mem: &mut GuestMemory) -> i64 {
        let sext12 = |v: u32| ((v << 20) as i32) >> 20;
        let mut op = (enc >> 28) & 0xf;
        let cmp = (enc >> 24) & 0xf;
        let mut oparg = sext12((enc >> 12) & 0xfff);
        let cmparg = sext12(enc & 0xfff);
        if op & 8 != 0 {
            oparg = 1i32.wrapping_shl(oparg as u32 & 31);
            op &= 7;
        }
        if uaddr2 & 3 != 0 {
            return -EINVAL;
        }
        let old = mem.read_u32(uaddr2) as i32;
        let new = match op {
            0 => oparg,
            1 => old.wrapping_add(oparg),
            2 => old | oparg,
            3 => old & !oparg,
            4 => old ^ oparg,
            _ => return -ENOSYS,
        };
        let cond = match cmp {
            0 => old == cmparg,
            1 => old != cmparg,
            2 => old < cmparg,
            3 => old <= cmparg,
            4 => old > cmparg,
            5 => old >= cmparg,
            _ => return -ENOSYS,
        };
        mem.write_u32(uaddr2, new as u32);
        let mut woken = self.wake(uaddr, n, MATCH_ANY);
        if cond {
            woken += self.wake(uaddr2, n2, MATCH_ANY);
        }
        woken as i64
    }

    /// Thread `t` becomes runnable: on the context it last ran on if that
    /// is idle, else on the lowest-numbered idle context, else queued.
    fn make_ready(&mut self, t: usize) {
        let idle = |c: &usize| self.contexts[*c].thread.is_none();
        let target = self.threads[t].last_ctx.filter(idle).or_else(|| (0..self.contexts.len()).find(idle));
        match target {
            Some(c) => self.dispatch(c, t),
            None => {
                self.threads[t].state = State::Ready;
                self.ready.push_back(t);
            }
        }
    }

    fn dispatch(&mut self, c: usize, t: usize) {
        let th = &mut self.threads[t];
        th.state = State::Running(c);
        th.dispatches += 1;
        if th.last_ctx.is_some_and(|l| l != c) {
            th.migrations += 1;
        }
        th.last_ctx = Some(c);
        self.contexts[c].thread = Some(t);
        self.contexts[c].slice = 0;
        self.dispatched.push(c);
    }

    /// Context `c` gives up its thread and takes the head of the ready queue.
    fn release(&mut self, c: usize) {
        self.contexts[c].thread = None;
        if let Some(t) = self.ready.pop_front() {
            self.dispatch(c, t);
        }
    }

    /// Round robin: once the thread on `c` has used its quantum and another
    /// thread is ready, switch. Returns the preempted thread.
    fn preempt(&mut self, c: usize) -> Option<usize> {
        let t = self.contexts[c].thread?;
        if self.quantum == 0 || self.contexts[c].slice < self.quantum || self.ready.is_empty() {
            return None;
        }
        self.threads[t].state = State::Ready;
        self.threads[t].preemptions += 1;
        self.ready.push_back(t);
        self.release(c);
        Some(t)
    }

    /// Count an instruction of thread `t` on context `c`.
    fn count(&mut self, c: usize, t: usize) {
        self.contexts[c].slice += 1;
        self.contexts[c].insts += 1;
        self.threads[t].insts += 1;
    }

    /// After thread `t` executed an instruction on context `c`: count it,
    /// and free the context if the thread blocked, exited or yielded.
    /// Returns true if `t` left the context.
    fn after_step(&mut self, c: usize, t: usize) -> bool {
        self.count(c, t);
        let yielded = std::mem::take(&mut self.yield_req);
        match self.threads[t].state {
            State::Running(_) if yielded && !self.ready.is_empty() => {
                self.threads[t].state = State::Ready;
                self.ready.push_back(t);
                self.release(c);
                true
            }
            State::Running(_) => false,
            _ => {
                self.release(c);
                true
            }
        }
    }

    /// When no thread can run, expire the earliest timed wait (in thread
    /// order); with none, report the deadlock.
    fn check_progress(&mut self) -> Result<(), String> {
        let any = |f: &dyn Fn(&State) -> bool| self.threads.iter().any(|t| f(&t.state));
        if any(&|s| matches!(s, State::Running(_) | State::Ready)) || !any(&|s| matches!(s, State::Blocked { .. })) {
            return Ok(());
        }
        let timed =
            (0..self.threads.len()).find(|&t| matches!(self.threads[t].state, State::Blocked { timed: true, .. }));
        if let Some(t) = timed {
            if let State::Blocked { uaddr, .. } = self.threads[t].state {
                if let Some(q) = self.waiters.get_mut(&uaddr) {
                    q.retain(|&w| w != t);
                    if q.is_empty() {
                        self.waiters.remove(&uaddr);
                    }
                }
            }
            self.threads[t].ret = Some(-ETIMEDOUT);
            self.make_ready(t);
            return Ok(());
        }
        let list: Vec<String> = self
            .threads
            .iter()
            .filter_map(|t| match t.state {
                State::Blocked { uaddr, .. } => Some(format!("thread {} on futex 0x{uaddr:x}", t.tid)),
                _ => None,
            })
            .collect();
        Err(format!("deadlock: every live thread is blocked ({})", list.join(", ")))
    }

    /// Whether `tid` is a live thread of the process.
    pub fn is_live_thread(&self, tid: u64) -> bool {
        self.threads.iter().any(|t| t.tid as u64 == tid && t.state != State::Exited)
    }

    /// Per-thread and scheduler statistics.
    pub fn stats(&self) -> ThreadingStats {
        let threads: Vec<SwThreadStats> = self
            .threads
            .iter()
            .map(|t| SwThreadStats {
                tid: t.tid,
                insts: t.insts,
                dispatches: t.dispatches,
                migrations: t.migrations,
                preemptions: t.preemptions,
                futex_waits: t.futex_waits,
                exit_code: t.exit_code,
            })
            .collect();
        ThreadingStats {
            contexts: self.contexts.len() as u32,
            quantum: self.quantum,
            threads_created: self.threads.len() as u64 - 1,
            context_switches: threads.iter().map(|t| t.dispatches).sum::<u64>() - 1,
            preemptions: threads.iter().map(|t| t.preemptions).sum(),
            migrations: threads.iter().map(|t| t.migrations).sum(),
            futex_waits: threads.iter().map(|t| t.futex_waits).sum(),
            futex_wakeups: self.futex_wakeups,
            reservation_breaks: 0,
            context_insts: self.contexts.iter().map(|c| c.insts).collect(),
            threads,
        }
    }
}

/// Statistics of a multithreaded process (`sim.multithreaded`).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ThreadingStats {
    /// Hardware contexts the threads were scheduled on.
    pub contexts: u32,
    /// `sim.thread_quantum` (instructions; 0 = no preemption).
    pub quantum: u64,
    /// Threads created with `clone` (the main thread excluded).
    pub threads_created: u64,
    /// Threads put on a context after the main thread's first dispatch.
    pub context_switches: u64,
    /// Threads switched out because their quantum expired.
    pub preemptions: u64,
    /// Dispatches onto a different context than the thread last ran on.
    pub migrations: u64,
    /// Futex waits that blocked.
    pub futex_waits: u64,
    /// Threads woken by futex wakes (including thread-exit wakes).
    pub futex_wakeups: u64,
    /// LR reservations broken by another thread's store.
    pub reservation_breaks: u64,
    /// Instructions executed on each hardware context.
    pub context_insts: Vec<u64>,
    pub threads: Vec<SwThreadStats>,
}

/// One software thread.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SwThreadStats {
    pub tid: u32,
    pub insts: u64,
    /// Times the thread was put on a hardware context.
    pub dispatches: u64,
    pub migrations: u64,
    pub preemptions: u64,
    pub futex_waits: u64,
    /// Code passed to `exit` (None if the process ended first).
    pub exit_code: Option<i64>,
}

/// A process: the shared state and the threads' architectural states.
pub struct Process {
    /// Shared state, parked here while no thread executes.
    mem: Box<GuestMemory>,
    env: Box<LinuxEnv>,
    /// Each thread's frontend (taken out while the thread executes).
    fes: Vec<Option<Box<dyn Frontend>>>,
    /// LR reservations of the threads, mirrored after every instruction.
    resv: Vec<Option<Addr>>,
    exit: Option<i64>,
    isa: Isa,
    reservation_breaks: u64,
    /// Contexts that got a thread (or saw the process end) while another
    /// context executed: their cores must be ticked to notice.
    wakeups: Vec<usize>,
    /// Bumped whenever `wakeups` gains entries (read without the lock).
    events: Arc<AtomicU64>,
    /// Instructions executed by all threads (from the main thread's count
    /// at the start): what the process's clock counts in untimed phases.
    clock_insts: u64,
}

/// A process shared by the hardware contexts that run its threads.
pub type SharedProcess = Arc<Mutex<Process>>;

fn lock(p: &SharedProcess) -> MutexGuard<'_, Process> {
    p.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Process {
    /// Turn a frontend that has not started threads into a process with
    /// `contexts` hardware contexts and a scheduling quantum (instructions,
    /// 0 = no preemption).
    pub fn new(mut fe: Box<dyn Frontend>, contexts: usize, quantum: u64) -> SimResult<SharedProcess> {
        let isa = fe.isa();
        let clock_insts = fe.instret();
        let Some(parts) = fe.thread_parts() else {
            return Err(SimError::Config(format!("{} programs cannot run multithreaded", isa.name())));
        };
        let mem = std::mem::take(parts.mem);
        let mut env = std::mem::replace(parts.env, Box::new(LinuxEnv::new(0)));
        env.threads = Some(Box::new(ThreadTable::new(contexts, quantum)));
        Ok(Arc::new(Mutex::new(Process {
            mem,
            env,
            fes: vec![Some(fe)],
            resv: vec![None],
            exit: None,
            isa,
            reservation_breaks: 0,
            wakeups: Vec::new(),
            events: Arc::new(AtomicU64::new(0)),
            clock_insts,
        })))
    }

    /// The frontend of hardware context `ctx` (see the module docs for the
    /// numbering).
    pub fn context(p: &SharedProcess, ctx: usize) -> Box<dyn Frontend> {
        Box::new(HwContext {
            proc: p.clone(),
            ctx,
            seq: 0,
            insts: 0,
            waiting: false,
            no_mem: GuestMemory::new(),
            spec_thread: None,
            spec_stores: None,
        })
    }

    fn table(&mut self) -> &mut ThreadTable {
        self.env.threads.as_mut().expect("process thread table")
    }

    /// Exchange the shared state with the (empty) one of `fe`.
    fn swap(&mut self, fe: &mut Box<dyn Frontend>) {
        let parts = fe.thread_parts().expect("thread frontend");
        std::mem::swap(parts.mem, &mut self.mem);
        std::mem::swap(parts.env, &mut self.env);
    }

    /// Run `f` on a thread's frontend with the shared state swapped in.
    fn with_thread<R>(&mut self, t: usize, f: impl FnOnce(&mut dyn Frontend) -> R) -> Option<R> {
        let mut fe = self.fes.get_mut(t)?.take()?;
        self.swap(&mut fe);
        let r = f(fe.as_mut());
        self.swap(&mut fe);
        self.fes[t] = Some(fe);
        Some(r)
    }

    /// Program output (all threads, stdout and stderr interleaved).
    pub fn output(&self) -> &[u8] {
        &self.env.stdout
    }

    /// Exit code once the process has ended.
    pub fn exit_code(&self) -> Option<i64> {
        self.exit
    }

    /// Regular files the process created or changed: its threads share one
    /// guest file system.
    pub fn written_files(&self) -> Vec<(String, Vec<u8>)> {
        self.env.written_files()
    }

    /// Unimplemented syscalls the threads made.
    pub fn unknown_syscalls(&self) -> BTreeMap<u64, u64> {
        self.env.unknown_syscalls().clone()
    }

    pub fn stats(&self) -> ThreadingStats {
        let mut s = self.env.threads.as_ref().map(|t| t.stats()).unwrap_or_default();
        s.reservation_breaks = self.reservation_breaks;
        s
    }

    /// A store by thread `t` to `[addr, addr+size)` breaks the other
    /// threads' reservations on those bytes (8-byte reservation granules).
    fn break_reservations(&mut self, t: usize, addr: Addr, size: u8) {
        for (o, r) in self.resv.iter_mut().enumerate() {
            let Some(ra) = *r else { continue };
            let g = ra & !7;
            if o != t && addr < g.wrapping_add(8) && g < addr.wrapping_add(size as u64) {
                *r = None;
                if let Some(fe) = self.fes[o].as_mut() {
                    fe.clear_reservation();
                }
                self.reservation_breaks += 1;
            }
        }
    }

    /// Thread `t` left its context: it loses its reservation.
    fn switched_out(&mut self, t: usize) {
        self.resv[t] = None;
        if let Some(fe) = self.fes[t].as_mut() {
            fe.clear_reservation();
        }
    }

    /// Execute one instruction of the thread on context `c`, and note the
    /// other contexts the scheduler gave a thread meanwhile.
    fn step_context(&mut self, c: usize, out: &mut Vec<MicroOp>) -> SimResult<StepResult> {
        let ended = self.exit.is_some();
        let r = self.step_inner(c, out);
        let tt = self.env.threads.as_mut().expect("process thread table");
        let mut woke: Vec<usize> = tt.dispatched.drain(..).filter(|&k| k != c).collect();
        if !ended && self.exit.is_some() {
            woke = (0..tt.contexts.len()).filter(|&k| k != c).collect();
        }
        if !woke.is_empty() {
            self.wakeups.extend(woke);
            self.events.fetch_add(1, Ordering::Relaxed);
        }
        r
    }

    fn step_inner(&mut self, c: usize, out: &mut Vec<MicroOp>) -> SimResult<StepResult> {
        if self.exit.is_some() {
            return Ok(StepResult::Ended);
        }
        if let Some(t) = self.table().preempt(c) {
            self.switched_out(t);
        }
        let Some(t) = self.table().contexts[c].thread else { return Ok(StepResult::Idle) };
        let ret = {
            let tt = self.table();
            tt.current = t;
            tt.threads[t].ret.take()
        };
        let mut fe = self.fes[t].take().expect("thread frontend");
        if let Some(v) = ret {
            fe.set_syscall_return(v);
        }
        // Every thread reads the one process clock (`crate::guest_time`).
        self.env.clock.set_process_insts(Some(self.clock_insts));
        let n0 = fe.instret();
        self.swap(&mut fe);
        let start = out.len();
        let r = fe.step(out);
        self.swap(&mut fe);
        self.clock_insts += fe.instret().saturating_sub(n0);
        let more = match r {
            Ok(more) => more,
            Err(e) => {
                self.fes[t] = Some(fe);
                return Err(e);
            }
        };
        if !more || fe.exit_code().is_some() {
            // exit_group, a fatal signal, ebreak or tohost: the process ends.
            self.exit = Some(fe.exit_code().unwrap_or(0));
            self.fes[t] = Some(fe);
            if out.len() > start {
                self.table().count(c, t);
                return Ok(StepResult::Executed);
            }
            return Ok(StepResult::Ended);
        }
        // Stores break the other threads' reservations (a failed
        // store-conditional writes nothing).
        if !fe.store_suppressed() {
            for u in &out[start..] {
                if let (true, Some(m)) = (u.is_store(), u.mem) {
                    self.break_reservations(t, m.addr, m.size);
                }
            }
        }
        self.resv[t] = fe.reservation();
        if let Some(s) = self.table().spawn.take() {
            let child = fe
                .spawn_thread(s.stack, s.tls)
                .ok_or_else(|| SimError::Other(format!("{} frontends cannot create threads", self.isa.name())))?;
            if self.fes.len() <= s.thread {
                self.fes.resize_with(s.thread + 1, || None);
                self.resv.resize(s.thread + 1, None);
            }
            self.fes[s.thread] = Some(child);
        }
        self.fes[t] = Some(fe);
        if self.table().after_step(c, t) {
            // Only a thread leaving its context can leave none runnable.
            self.switched_out(t);
            self.table().check_progress().map_err(SimError::Other)?;
        }
        if let Some(code) = self.table().exit_code {
            self.exit = Some(code);
        }
        Ok(StepResult::Executed)
    }
}

enum StepResult {
    Executed,
    /// No thread to run on the context right now.
    Idle,
    /// The process has ended.
    Ended,
}

/// The frontend of one hardware context: it executes, one instruction per
/// `step`, whichever thread of its process the scheduler has put on it.
pub struct HwContext {
    proc: SharedProcess,
    ctx: usize,
    /// Macro-instructions issued by this context (renumbers `MicroOp::seq`,
    /// which must increase along a hardware thread's stream).
    seq: u64,
    insts: u64,
    waiting: bool,
    /// Stands in for [`Frontend::memory`]: the shared memory is reachable
    /// only while a thread executes.
    no_mem: GuestMemory,
    /// The thread whose wrong path this context executes (see
    /// [`Frontend::spec_enter`]), and that wrong path's stores. The stores
    /// never enter the shared memory: the overlay is lent to the memory only
    /// while one of the wrong path's instructions executes, so no other
    /// thread observes them, and they break no reservation.
    spec_thread: Option<usize>,
    spec_stores: Option<Box<SpecStores>>,
}

impl HwContext {
    /// The thread currently on this context.
    fn current(&self, p: &mut Process) -> Option<usize> {
        p.table().contexts[self.ctx].thread
    }

    /// Run `f` on the frontend of thread `t` with the shared state and this
    /// context's wrong-path store overlay swapped in.
    fn with_spec<R>(&mut self, t: usize, f: impl FnOnce(&mut dyn Frontend) -> R) -> Option<R> {
        let mut p = lock(&self.proc);
        let mut fe = p.fes.get_mut(t)?.take()?;
        p.swap(&mut fe);
        let r = {
            let parts = fe.thread_parts().expect("thread frontend");
            parts.mem.spec_put(self.spec_stores.take());
            let r = f(fe.as_mut());
            let parts = fe.thread_parts().expect("thread frontend");
            self.spec_stores = parts.mem.spec_take();
            r
        };
        p.swap(&mut fe);
        p.fes[t] = Some(fe);
        Some(r)
    }
}

impl Frontend for HwContext {
    fn isa(&self) -> Isa {
        lock(&self.proc).isa
    }

    fn step(&mut self, out: &mut Vec<MicroOp>) -> SimResult<bool> {
        let start = out.len();
        let r = lock(&self.proc).step_context(self.ctx, out)?;
        self.waiting = matches!(r, StepResult::Idle);
        match r {
            StepResult::Executed => {
                for u in &mut out[start..] {
                    u.seq = self.seq;
                }
                self.seq += 1;
                self.insts += 1;
                Ok(true)
            }
            StepResult::Idle => Ok(true),
            StepResult::Ended => Ok(false),
        }
    }

    fn waiting(&self) -> bool {
        self.waiting
    }

    fn exit_code(&self) -> Option<i64> {
        lock(&self.proc).exit
    }

    fn pc(&self) -> Addr {
        let mut p = lock(&self.proc);
        match self.current(&mut p) {
            Some(t) => p.fes[t].as_ref().map(|f| f.pc()).unwrap_or(0),
            None => 0,
        }
    }

    fn instret(&self) -> u64 {
        self.insts
    }

    fn disasm(&mut self, pc: Addr) -> (String, u8) {
        let mut p = lock(&self.proc);
        let t = self.current(&mut p).unwrap_or(0);
        p.with_thread(t, |fe| fe.disasm(pc)).unwrap_or_default()
    }

    /// Empty: the output belongs to the process ([`Process::output`]).
    fn output(&self) -> &[u8] {
        &[]
    }

    /// The registers of the thread on this context (none while idle).
    fn regs(&self) -> Vec<RegValue> {
        let mut p = lock(&self.proc);
        match self.current(&mut p) {
            Some(t) => p.fes[t].as_ref().map(|f| f.regs()).unwrap_or_default(),
            None => Vec::new(),
        }
    }

    /// An empty memory: the process's memory is only reachable while one of
    /// its threads executes.
    fn memory(&mut self) -> &mut GuestMemory {
        &mut self.no_mem
    }

    fn reg_name(&self, r: u16) -> String {
        lock(&self.proc).fes[0].as_ref().map(|f| f.reg_name(r)).unwrap_or_else(|| format!("r{r}"))
    }

    fn arch_int_regs(&self) -> u32 {
        lock(&self.proc).fes[0].as_ref().map(|f| f.arch_int_regs()).unwrap_or(31)
    }

    fn arch_fp_regs(&self) -> u32 {
        lock(&self.proc).fes[0].as_ref().map(|f| f.arch_fp_regs()).unwrap_or(32)
    }

    fn flags_reg(&self) -> Option<ArchReg> {
        lock(&self.proc).fes[0].as_ref().and_then(|f| f.flags_reg())
    }

    fn arch_vec_regs(&self) -> u32 {
        lock(&self.proc).fes[0].as_ref().map(|f| f.arch_vec_regs()).unwrap_or(0)
    }

    /// The device is reached through the process's shared environment, so
    /// every thread can drive it.
    fn attach_gpu(&mut self, dev: crate::hetero::DeviceHandle) {
        lock(&self.proc).env.gpu = Some(dev);
    }

    /// The process's one clock: every thread reads the global cycle of the
    /// simulation (at the fetch of its instruction) in timed phases, and the
    /// instructions of all threads in untimed ones.
    fn attach_clock(&mut self, sim: &crate::guest_time::SimClock, freq_ghz: f64) {
        let mut p = lock(&self.proc);
        let n = p.clock_insts;
        p.env.clock.set_process_insts(Some(n));
        p.env.clock.set_freq_ghz(freq_ghz, n);
        p.env.clock.attach(sim.clone(), n);
    }

    fn clock_timed(&mut self, timed: bool) {
        let mut p = lock(&self.proc);
        let n = p.clock_insts;
        p.env.clock.set_process_insts(Some(n));
        p.env.clock.set_timed(timed, n);
    }

    /// Checkpoints hold one single-threaded process.
    fn save_checkpoint(&self, _e: &mut crate::checkpoint::Enc) -> Result<(), String> {
        Err("a multithreaded process (sim.multithreaded) cannot be checkpointed: a checkpoint holds one \
             single-threaded process"
            .into())
    }

    fn written_files(&self) -> Vec<(String, Vec<u8>)> {
        lock(&self.proc).written_files()
    }

    /// Configures every thread of the process (before it runs; threads
    /// created later copy their parent's configuration).
    fn set_uarch(&mut self, p: &crate::isa::UarchParams) {
        for fe in lock(&self.proc).fes.iter_mut().flatten() {
            fe.set_uarch(p);
        }
    }

    /// Process-wide, reported once (by context 0).
    fn unknown_syscalls(&self) -> BTreeMap<u64, u64> {
        if self.ctx == 0 {
            lock(&self.proc).unknown_syscalls()
        } else {
            BTreeMap::new()
        }
    }

    fn set_strict_syscalls(&mut self, on: bool) {
        lock(&self.proc).env.set_strict(on);
    }

    // Wrong-path execution of the thread on this context. The scheduler
    // never moves a running thread, and the core steps nothing else on this
    // context until the wrong path ends, so the thread stays put.
    fn spec_enter(&mut self, pc: Addr) -> bool {
        if self.spec_thread.is_some() {
            return false;
        }
        let t = {
            let mut p = lock(&self.proc);
            if p.exit.is_some() {
                return false;
            }
            match self.current(&mut p) {
                Some(t) => t,
                None => return false,
            }
        };
        if self.with_spec(t, |fe| fe.spec_enter(pc)) != Some(true) {
            return false;
        }
        self.spec_thread = Some(t);
        true
    }

    fn spec_step(&mut self, out: &mut Vec<MicroOp>) -> bool {
        let Some(t) = self.spec_thread else { return false };
        if lock(&self.proc).exit.is_some() {
            return false;
        }
        let start = out.len();
        let ok = self.with_spec(t, |fe| fe.spec_step(out)).unwrap_or(false);
        for u in &mut out[start..] {
            u.seq = self.seq;
        }
        ok
    }

    fn spec_redirect(&mut self, pc: Addr) {
        if let Some(t) = self.spec_thread {
            if let Some(fe) = lock(&self.proc).fes[t].as_mut() {
                fe.spec_redirect(pc);
            }
        }
    }

    fn spec_exit(&mut self) {
        let Some(t) = self.spec_thread.take() else { return };
        self.with_spec(t, |fe| fe.spec_exit());
        self.spec_stores = None;
        // Another thread's store may have broken the reservation meanwhile;
        // the restored state must not bring it back.
        let mut p = lock(&self.proc);
        if p.resv[t].is_none() {
            if let Some(fe) = p.fes[t].as_mut() {
                fe.clear_reservation();
            }
        }
    }

    fn set_memory_protection(&mut self, strict: bool, max_mb: u64) {
        let mut p = lock(&self.proc);
        p.mem.set_strict(strict);
        p.mem.set_max_pages(usize::try_from(max_mb.saturating_mul(256)).unwrap_or(usize::MAX));
    }
}

/// Run a program's threads functionally (no timing) on one hardware
/// context, switching threads every `quantum` instructions, for at most
/// `max_insts` instructions. Returns the instructions executed and the
/// process (output, exit code, statistics).
pub fn run_functional(fe: Box<dyn Frontend>, max_insts: u64, quantum: u64) -> SimResult<(u64, SharedProcess)> {
    let p = Process::new(fe, 1, quantum)?;
    let mut ctx = Process::context(&p, 0);
    let mut buf = Vec::with_capacity(8);
    let mut n = 0;
    while n < max_insts {
        buf.clear();
        if !ctx.step(&mut buf)? {
            break;
        }
        if ctx.waiting() {
            // Only possible if every thread is blocked, which is reported
            // as a deadlock first.
            break;
        }
        n += 1;
    }
    Ok((n, p))
}

/// Lock a process (for callers outside this module).
pub fn locked(p: &SharedProcess) -> MutexGuard<'_, Process> {
    lock(p)
}

/// The simulation's handle on its process: the process, and a cheap check
/// for hardware contexts that need their core ticked.
pub struct ProcessHandle {
    pub proc: SharedProcess,
    events: Arc<AtomicU64>,
    seen: u64,
}

impl ProcessHandle {
    pub fn new(proc: SharedProcess) -> Self {
        let events = lock(&proc).events.clone();
        ProcessHandle { proc, events, seen: 0 }
    }

    /// Hardware contexts given a thread, or told that the process ended,
    /// since the last call (`None` if there are none). An idle context
    /// notices only when its core is ticked; the simulation ticks those
    /// cores at once, so that skipping idle cycles gives exactly the
    /// results of ticking every core every cycle.
    pub fn wakeups(&mut self) -> Option<Vec<usize>> {
        let e = self.events.load(Ordering::Relaxed);
        if e == self.seen {
            return None;
        }
        self.seen = e;
        Some(std::mem::take(&mut lock(&self.proc).wakeups))
    }
}

/// The process of a `sim.multithreaded` run of `programs` (exactly one
/// program) with one hardware context per core and in-order hardware
/// thread. Returns it with the program's symbols.
pub fn process_for(
    cfg: &crate::config::SimConfig,
    programs: &[crate::sim::Program],
    args: &[String],
    io: &crate::sim::RunIo,
) -> SimResult<(SharedProcess, BTreeMap<Addr, String>)> {
    if programs.len() != 1 {
        return Err(SimError::Config(format!(
            "sim.multithreaded runs one program as a process (got {})",
            programs.len()
        )));
    }
    if matches!(programs[0], crate::sim::Program::Gem5Csv(_)) {
        return Err(SimError::Config("gem5 traces cannot run with sim.multithreaded".into()));
    }
    let (mut fe, syms) = programs[0].frontend_io(args, io, cfg.sim.echo_stdout)?;
    fe.set_strict_syscalls(cfg.sim.strict_syscalls);
    fe.set_memory_protection(cfg.sim.strict_memory, cfg.sim.max_guest_mem_mb);
    // The vector configuration; every thread inherits it from the main one.
    fe.set_uarch(&crate::isa::UarchParams {
        vlen: cfg.vector.vlen,
        vec_datapath_bits: cfg.vector.datapath_bits,
        line_bytes: cfg.mem.l1d.line_bytes,
    });
    let per_core = match cfg.model {
        crate::config::CoreModel::InOrder => cfg.inorder.threads as usize,
        crate::config::CoreModel::Ooo => 1,
    };
    let p = Process::new(fe, cfg.cores as usize * per_core, cfg.sim.thread_quantum)?;
    Ok((p, syms))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLAGS: u64 = CLONE_VM | CLONE_SIGHAND | CLONE_THREAD | CLONE_SETTLS | CLONE_CHILD_CLEARTID;

    fn call(t: &mut ThreadTable, m: &mut GuestMemory, num: u64, a: &[u64]) -> i64 {
        let mut args = [0u64; 6];
        args[..a.len()].copy_from_slice(a);
        match t.syscall(num, args, m, Abi::Generic) {
            Some(SysOutcome::Ret(v)) => v,
            other => panic!("syscall {num}: {other:?}"),
        }
    }

    /// A table with `n` threads (the main thread and `n - 1` clones) on
    /// `ctx` contexts.
    fn table(n: usize, ctx: usize) -> (ThreadTable, GuestMemory) {
        let mut t = ThreadTable::new(ctx, 0);
        let mut m = GuestMemory::new();
        for k in 1..n {
            let ctid = 0x1000 + 8 * k as u64;
            let tid = call(&mut t, &mut m, nr::CLONE, &[FLAGS, 0x8000, 0, 0x9000, ctid]);
            assert_eq!(tid, PID as i64 + k as i64);
            t.spawn.take();
        }
        (t, m)
    }

    /// Make thread `k` the current one and block it on `uaddr` (it leaves
    /// its context, as after the syscall instruction).
    fn wait(t: &mut ThreadTable, m: &mut GuestMemory, k: usize, uaddr: u64, bitset: u32) -> i64 {
        let c = match t.threads[k].state {
            State::Running(c) => Some(c),
            _ => None,
        };
        t.current = k;
        let val = m.read_u32(uaddr) as u64;
        let r = call(t, m, nr::FUTEX, &[uaddr, FUTEX_WAIT_BITSET, val, 0, 0, bitset as u64]);
        if let Some(c) = c {
            t.after_step(c, k);
        }
        r
    }

    #[test]
    fn threads_spread_over_idle_contexts_then_queue() {
        let (t, _) = table(4, 2);
        assert_eq!(t.threads[0].state, State::Running(0));
        assert_eq!(t.threads[1].state, State::Running(1));
        assert_eq!((t.threads[2].state, t.threads[3].state), (State::Ready, State::Ready));
        assert_eq!(t.ready, [2, 3]);
    }

    #[test]
    fn futex_wait_checks_the_value_and_wakes_in_arrival_order() {
        let (mut t, mut m) = table(4, 4);
        m.write_u32(0x100, 7);
        t.current = 1;
        assert_eq!(call(&mut t, &mut m, nr::FUTEX, &[0x100, FUTEX_WAIT, 6]), -EAGAIN);
        for k in [3, 1, 2] {
            assert_eq!(wait(&mut t, &mut m, k, 0x100, MATCH_ANY), 0);
        }
        t.current = 0;
        assert_eq!(call(&mut t, &mut m, nr::FUTEX, &[0x100, FUTEX_WAKE | 128, 2]), 2);
        assert!(matches!(t.threads[3].state, State::Running(_)));
        assert!(matches!(t.threads[1].state, State::Running(_)));
        assert!(matches!(t.threads[2].state, State::Blocked { .. }));
        assert_eq!(t.waiters[&0x100], [2]);
    }

    #[test]
    fn bitset_wakes_only_matching_waiters() {
        let (mut t, mut m) = table(3, 3);
        wait(&mut t, &mut m, 1, 0x200, 0b01);
        wait(&mut t, &mut m, 2, 0x200, 0b10);
        t.current = 0;
        assert_eq!(call(&mut t, &mut m, nr::FUTEX, &[0x200, FUTEX_WAKE_BITSET, 9, 0, 0, 0b10]), 1);
        assert!(matches!(t.threads[2].state, State::Running(_)));
        assert!(matches!(t.threads[1].state, State::Blocked { .. }));
        assert_eq!(call(&mut t, &mut m, nr::FUTEX, &[0x200, FUTEX_WAKE_BITSET, 9, 0, 0, 0]), -EINVAL);
    }

    #[test]
    fn requeue_moves_waiters_and_cmp_requeue_checks_the_value() {
        let (mut t, mut m) = table(4, 4);
        for k in 1..4 {
            wait(&mut t, &mut m, k, 0x300, MATCH_ANY);
        }
        t.current = 0;
        m.write_u32(0x300, 5);
        assert_eq!(call(&mut t, &mut m, nr::FUTEX, &[0x300, FUTEX_CMP_REQUEUE, 1, 9, 0x400, 4]), -EAGAIN);
        // Wake one, move the other two to 0x400: returns woken + moved.
        assert_eq!(call(&mut t, &mut m, nr::FUTEX, &[0x300, FUTEX_CMP_REQUEUE, 1, 9, 0x400, 5]), 3);
        assert!(!t.waiters.contains_key(&0x300));
        assert_eq!(t.waiters[&0x400], [2, 3]);
        assert_eq!(t.threads[2].state, State::Blocked { uaddr: 0x400, bitset: MATCH_ANY, timed: false });
        assert_eq!(call(&mut t, &mut m, nr::FUTEX, &[0x400, FUTEX_WAKE, 9]), 2);
    }

    #[test]
    fn wake_op_updates_the_second_word_and_wakes_conditionally() {
        let (mut t, mut m) = table(3, 3);
        wait(&mut t, &mut m, 1, 0x500, MATCH_ANY);
        m.write_u32(0x600, 3);
        wait(&mut t, &mut m, 2, 0x600, MATCH_ANY);
        t.current = 0;
        // *0x600 += 1, then wake on 0x600 if the old value was > 2.
        let enc = (1 << 28) | (4 << 24) | (1 << 12) | 2;
        assert_eq!(call(&mut t, &mut m, nr::FUTEX, &[0x500, FUTEX_WAKE_OP, 1, 1, 0x600, enc]), 2);
        assert_eq!(m.read_u32(0x600), 4);
    }

    #[test]
    fn thread_exit_clears_and_wakes_the_child_tid() {
        let (mut t, mut m) = table(2, 2);
        let ctid = 0x1008;
        m.write_u32(ctid, PID as u32 + 1);
        wait(&mut t, &mut m, 0, ctid, MATCH_ANY);
        t.current = 1;
        call(&mut t, &mut m, nr::EXIT, &[3]);
        assert_eq!(m.read_u32(ctid), 0);
        assert_eq!(t.threads[1].state, State::Exited);
        assert!(matches!(t.threads[0].state, State::Running(_)));
        assert_eq!(t.exit_code, None);
        t.current = 0;
        call(&mut t, &mut m, nr::EXIT, &[0]);
        assert_eq!(t.exit_code, Some(0));
    }

    #[test]
    fn quantum_preempts_only_when_another_thread_is_ready() {
        let mut t = ThreadTable::new(1, 10);
        let mut m = GuestMemory::new();
        for _ in 0..9 {
            t.after_step(0, 0);
        }
        assert_eq!(t.preempt(0), None);
        t.after_step(0, 0);
        assert_eq!(t.preempt(0), None, "nobody else is ready");
        call(&mut t, &mut m, nr::CLONE, &[FLAGS, 0, 0, 0, 0]);
        assert_eq!(t.preempt(0), Some(0));
        assert_eq!(t.contexts[0].thread, Some(1));
        assert_eq!(t.ready, [0]);
        assert_eq!(t.threads[0].preemptions, 1);
    }

    #[test]
    fn deadlock_is_reported_and_timed_waits_expire_instead() {
        let (mut t, mut m) = table(2, 2);
        wait(&mut t, &mut m, 0, 0x700, MATCH_ANY);
        t.current = 1;
        // A timed wait: when nothing else can run it times out.
        m.write_u64(0x800, 5);
        let val = m.read_u32(0x710) as u64;
        assert_eq!(call(&mut t, &mut m, nr::FUTEX, &[0x710, FUTEX_WAIT, val, 0x800]), 0);
        t.release(1);
        assert_eq!(t.check_progress(), Ok(()));
        assert_eq!(t.threads[1].ret, Some(-ETIMEDOUT));
        assert!(matches!(t.threads[1].state, State::Running(_)));
        // Now block it for good: every thread waits.
        wait(&mut t, &mut m, 1, 0x720, MATCH_ANY);
        let err = t.check_progress().unwrap_err();
        assert!(err.contains("thread 1000 on futex 0x700") && err.contains("thread 1001 on futex 0x720"), "{err}");
    }

    #[test]
    fn plain_requeue_returns_woken_plus_requeued() {
        let (mut t, mut m) = table(4, 4);
        for k in 1..4 {
            wait(&mut t, &mut m, k, 0x300, MATCH_ANY);
        }
        t.current = 0;
        assert_eq!(call(&mut t, &mut m, nr::FUTEX, &[0x300, FUTEX_REQUEUE, 1, 9, 0x400]), 3);
        assert_eq!(t.waiters[&0x400], [2, 3]);
    }

    #[test]
    fn tkill_and_tgkill_reach_every_thread_of_the_process() {
        let mut env = LinuxEnv::new(0x10000);
        let (t, mut m) = table(2, 2);
        env.threads = Some(Box::new(t));
        let mut sys = |num: u64, a: [u64; 6]| match env.syscall(num, a, &mut m, 0) {
            SysOutcome::Ret(v) => v,
            other => panic!("{other:?}"),
        };
        // Signal 0 checks the target exists.
        assert_eq!(sys(nr::TGKILL, [PID, PID + 1, 0, 0, 0, 0]), 0);
        assert_eq!(sys(nr::TKILL, [PID + 1, 0, 0, 0, 0, 0]), 0);
        assert_eq!(sys(nr::TGKILL, [PID, PID + 7, 0, 0, 0, 0]), -ESRCH);
        assert_eq!(sys(nr::TGKILL, [PID + 1, PID + 1, 0, 0, 0, 0]), -ESRCH);
    }

    #[test]
    fn process_clones_are_unsupported() {
        let (mut t, mut m) = table(1, 1);
        // fork-like clone (SIGCHLD only) is left to the environment (ENOSYS).
        assert_eq!(t.syscall(nr::CLONE, [17, 0, 0, 0, 0, 0], &mut m, Abi::Generic), None);
        assert_eq!(call(&mut t, &mut m, nr::GETTID, &[]), PID as i64);
        // sched_getaffinity reports the hardware contexts.
        let (mut t, mut m) = table(1, 3);
        assert_eq!(call(&mut t, &mut m, nr::SCHED_GETAFFINITY, &[0, 128, 0x900]), 8);
        assert_eq!(m.read_u64(0x900), 0b111);
    }
}
