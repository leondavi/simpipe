//! Multithreaded processes: Linux threads on simulated hardware contexts.
//!
//! With `sim.multithreaded`, one program runs as a single Linux process
//! whose threads, created with `clone` (as `pthread_create` does in glibc
//! and musl), share one guest address space and one Linux environment (file
//! descriptors, heap, mappings, output). Every hardware context of the
//! machine (each core, and each hardware thread of a multithreaded core)
//! runs threads of that process.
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
//! # Hardware contexts
//!
//! Hardware contexts are numbered by hardware thread, then core: context
//! `k` is hardware thread `k / cores` of core `k % cores` (the CPU numbers
//! `sched_getaffinity` and `getcpu` report). The scheduler treats contexts
//! generically: a core model offers one or more hardware contexts, each a
//! [`HwContext`] frontend that pulls the instructions of whichever thread
//! the scheduler put on it; [`contexts_per_core`] says how many a core has.
//!
//! # Scheduling policy
//!
//! The main thread starts on context 0. A thread that becomes runnable
//! (created, woken, or its timeout expired) goes to the context it last ran
//! on if that context is idle and allowed, else to the first idle context
//! its affinity allows in placement order (`sim.thread_placement`: by
//! context number for `spread`, core by core for `compact`), else to the
//! tail of a FIFO ready queue. A context whose thread blocks, exits or
//! yields takes the first queued thread allowed on it. With more runnable
//! threads than contexts, a thread that has executed `sim.thread_quantum`
//! instructions since it was dispatched is preempted (round robin) when
//! another thread is ready for its context. `sched_setaffinity` takes
//! effect at once: a thread on a context its new mask excludes moves.
//!
//! An idle hardware context commits nothing; its core sleeps until the
//! scheduler gives the context a thread and is then ticked at once, exactly
//! as if the context had polled every cycle. The scheduler never looks at
//! host state, so the interleaving is deterministic.
//!
//! # Time, blocking and timeouts
//!
//! A futex wait blocks its thread after the syscall instruction (its return
//! value is 0, or `-ETIMEDOUT` if it times out). Timeouts and sleeps
//! (`nanosleep`, `clock_nanosleep`) are measured on the process clock
//! ([`crate::guest_time`]): the simulated cycle in a timing run, so a timed
//! wait expires when the simulation reaches its deadline, while the other
//! threads keep running. When every live thread is blocked and some wait
//! has a deadline, the simulation advances to it (a functional run moves
//! the clock forward); when none has one, the run stops with a deadlock
//! error that lists every thread and what it waits for.
//!
//! # Operating-system costs
//!
//! `sim.os` charges cycles to hardware contexts in timing runs (all zero by
//! default): every system call, every thread put on a context, and every
//! thread a futex wake wakes. A context paying such cycles fetches nothing
//! until they have passed; they are counted as `os_cycles`.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::isa::{Frontend, RegValue};
use crate::mem::guest::SpecStores;
use crate::mem::GuestMemory;
use crate::syscall::{nr, Abi, LinuxEnv, SysOutcome, PID};
use crate::types::*;

pub use crate::thread_stats::*;

pub(crate) mod inspect;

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
const EFAULT: i64 = 14;
const ENOSYS: i64 = 38;
const ESRCH: i64 = 3;
const ETIMEDOUT: i64 = 110;
const NS: u64 = 1_000_000_000;
const TIMER_ABSTIME: u64 = 1;

/// Most live threads a process may have (`clone` fails with EAGAIN
/// beyond). Exited threads do not count: a program may create and join any
/// number of threads one after another.
pub const MAX_THREADS: usize = 4096;

/// Default `sim.thread_quantum`: instructions a thread runs before it can
/// be preempted in favour of a ready thread.
pub const DEFAULT_QUANTUM: u64 = 100_000;

/// Hardware contexts per core of a configuration: the in-order core's
/// hardware threads (`inorder.threads`), one for an out-of-order core.
/// Context `k` of a run is hardware thread `k / cores` of core `k % cores`.
pub fn contexts_per_core(cfg: &crate::config::SimConfig) -> usize {
    cfg.hw_threads_per_core()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Block {
    /// The futex word (0 for a sleep).
    uaddr: u64,
    bitset: u32,
    /// Process-clock cycle at which the wait times out or the sleep ends.
    deadline: Option<u64>,
    reason: BlockReason,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Running on a hardware context.
    Running(usize),
    /// Runnable, in the ready queue.
    Ready,
    Blocked(Block),
    Exited,
}

/// A set of hardware contexts (CPU numbers), one bit each.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CpuMask(Vec<u64>);

impl CpuMask {
    fn full(n: usize) -> Self {
        let mut w = vec![u64::MAX; n.div_ceil(64)];
        if !n.is_multiple_of(64) {
            *w.last_mut().unwrap() = (1u64 << (n % 64)) - 1;
        }
        CpuMask(w)
    }

    #[inline]
    fn contains(&self, c: usize) -> bool {
        self.0.get(c / 64).is_some_and(|w| w >> (c % 64) & 1 != 0)
    }

    fn is_empty(&self) -> bool {
        self.0.iter().all(|&w| w == 0)
    }

    fn list(&self, n: usize) -> Vec<u32> {
        (0..n).filter(|&c| self.contains(c)).map(|c| c as u32).collect()
    }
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
    yields: u64,
    futex_waits: u64,
    futex_timeouts: u64,
    sleeps: u64,
    affinity: CpuMask,
    /// Its affinity no longer allows the context it runs on.
    must_move: bool,
    /// Bumped at every block, so that a stale timeout finds a newer wait.
    wait_seq: u64,
    /// When the thread entered its current state (process-clock cycles).
    since: u64,
    /// In the ready queue because it was preempted or moved.
    preempted: bool,
    time: ThreadTime,
    context_cycles: Vec<u64>,
    history: VecDeque<ThreadRun>,
    created: u64,
    exited: Option<u64>,
}

impl Thread {
    fn new(tid: u32, state: State, contexts: usize, now: u64) -> Self {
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
            yields: 0,
            futex_waits: 0,
            futex_timeouts: 0,
            sleeps: 0,
            affinity: CpuMask::full(contexts),
            must_move: false,
            wait_seq: 0,
            since: now,
            preempted: false,
            time: ThreadTime::default(),
            context_cycles: Vec::new(),
            history: VecDeque::new(),
            created: now,
            exited: None,
        }
    }

    /// Its cycles by state up to `now` (the current state's included).
    fn time_at(&self, now: u64) -> ThreadTime {
        let mut t = self.time;
        let dt = now.saturating_sub(self.since);
        match self.state {
            State::Running(_) => t.running += dt,
            State::Ready if self.preempted => t.preempted += dt,
            State::Ready => t.ready += dt,
            State::Blocked(b) => match b.reason {
                BlockReason::Futex => t.futex += dt,
                BlockReason::Join => t.join += dt,
                BlockReason::Sleep => t.sleep += dt,
            },
            State::Exited => {}
        }
        t
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Context {
    thread: Option<usize>,
    /// Instructions of the current thread since it was dispatched.
    slice: u64,
    insts: u64,
    /// The context pays operating-system cycles until this cycle.
    busy_until: u64,
    os_cycles: u64,
    busy_cycles: u64,
    dispatches: u64,
}

#[derive(Clone, Copy, Debug)]
struct Spawn {
    thread: usize,
    stack: u64,
    tls: Option<u64>,
}

/// What a timer does when the process clock reaches it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum TimerKind {
    /// Thread `idx`'s timed wait or sleep (number `seq`) ends.
    Thread,
    /// Context `idx` has paid its operating-system cycles.
    Context,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Timer {
    at: u64,
    kind: TimerKind,
    idx: usize,
    seq: u64,
}

/// The process clock as the scheduler sees it during one instruction.
#[derive(Clone, Copy, Debug)]
pub struct Now {
    /// Process-clock cycles.
    pub cycles: u64,
    /// Nanoseconds (what `clock_gettime` returns).
    pub ns: u64,
    /// Core clock in kHz (converts nanoseconds to cycles).
    pub khz: u64,
    /// The clock follows a timing simulation (operating-system costs apply).
    pub timed: bool,
}

impl Default for Now {
    fn default() -> Self {
        Now { cycles: 0, ns: 0, khz: 1_000_000, timed: false }
    }
}

impl Now {
    /// Cycles to wait at least `ns` nanoseconds (rounded up).
    fn cycles_for(&self, ns: u64) -> u64 {
        let c = (ns as u128 * self.khz as u128).div_ceil(1_000_000);
        c.min(u64::MAX as u128 / 2) as u64
    }
}

/// Scheduler settings of a process.
#[derive(Clone, Copy, Debug)]
pub struct SchedParams {
    /// Hardware contexts.
    pub contexts: usize,
    /// Cores they belong to (context `k` is on core `k % cores`).
    pub cores: usize,
    /// Instructions before preemption (0 = never).
    pub quantum: u64,
    pub placement: ThreadPlacement,
    pub os: OsCosts,
}

impl SchedParams {
    /// One core per context, no operating-system costs.
    pub fn new(contexts: usize, quantum: u64) -> Self {
        let contexts = contexts.max(1);
        SchedParams { contexts, cores: contexts, quantum, placement: ThreadPlacement::Spread, os: OsCosts::default() }
    }

    /// The settings of a configuration (`sim.thread_quantum`,
    /// `sim.thread_placement`, `sim.os`).
    pub fn from_config(cfg: &crate::config::SimConfig) -> Self {
        let cores = cfg.cores.max(1) as usize;
        SchedParams {
            contexts: cores * contexts_per_core(cfg).max(1),
            cores,
            quantum: cfg.sim.thread_quantum,
            placement: cfg.sim.thread_placement,
            os: cfg.sim.os,
        }
    }

    /// Contexts in the order idle ones are chosen.
    fn order(&self) -> Vec<usize> {
        let cores = self.cores.clamp(1, self.contexts);
        match self.placement {
            ThreadPlacement::Spread => (0..self.contexts).collect(),
            ThreadPlacement::Compact => {
                let per = self.contexts.div_ceil(cores);
                (0..cores).flat_map(|c| (0..per).map(move |h| h * cores + c)).filter(|&k| k < self.contexts).collect()
            }
        }
    }
}

/// Kernel-side state of a multithreaded process: threads, futex wait
/// queues, timers and the scheduler. It lives in the process's
/// [`LinuxEnv`] so that the syscalls can reach it.
#[derive(Clone, Debug)]
pub struct ThreadTable {
    threads: Vec<Thread>,
    /// Futex wait queues (thread indices in arrival order) by address.
    waiters: BTreeMap<u64, VecDeque<usize>>,
    ready: VecDeque<usize>,
    contexts: Vec<Context>,
    params: SchedParams,
    /// Contexts in placement order.
    order: Vec<usize>,
    /// Index of the thread executing the current instruction.
    current: usize,
    spawn: Option<Spawn>,
    yield_req: bool,
    /// The current thread's affinity excludes its context.
    move_req: bool,
    /// Set when the last thread has exited.
    exit_code: Option<i64>,
    futex_wakeups: u64,
    /// Threads woken since [`ThreadTable::take_woken`].
    woken: u64,
    /// Contexts given a thread (or woken by a timer) since the last
    /// [`Process::step_context`].
    dispatched: Vec<usize>,
    timers: BinaryHeap<Reverse<Timer>>,
    /// The timers changed since the next one was last published.
    timers_changed: bool,
    now: Now,
    /// Threads that have not exited.
    live: usize,
    /// Live threads by child-tid word (to recognize `pthread_join`).
    ctids: BTreeMap<u64, Vec<usize>>,
}

impl ThreadTable {
    /// A process with only its main thread, running on context 0 of
    /// `contexts` (one per core, no operating-system costs).
    pub fn new(contexts: usize, quantum: u64) -> Self {
        Self::with_params(SchedParams::new(contexts, quantum))
    }

    pub fn with_params(params: SchedParams) -> Self {
        let n = params.contexts.max(1);
        let params = SchedParams { contexts: n, cores: params.cores.clamp(1, n), ..params };
        let mut contexts = vec![Context::default(); n];
        contexts[0].thread = Some(0);
        contexts[0].dispatches = 1;
        let mut main = Thread::new(PID as u32, State::Running(0), n, 0);
        main.last_ctx = Some(0);
        main.dispatches = 1;
        main.history.push_back(ThreadRun { ctx: 0, start: 0, end: 0 });
        ThreadTable {
            threads: vec![main],
            waiters: BTreeMap::new(),
            ready: VecDeque::new(),
            contexts,
            order: params.order(),
            params,
            current: 0,
            spawn: None,
            yield_req: false,
            move_req: false,
            exit_code: None,
            futex_wakeups: 0,
            woken: 0,
            dispatched: Vec::new(),
            timers: BinaryHeap::new(),
            timers_changed: false,
            now: Now::default(),
            live: 1,
            ctids: BTreeMap::new(),
        }
    }

    /// The process clock for the instructions that follow.
    pub fn set_now(&mut self, now: Now) {
        self.now = now;
    }

    /// The nanoseconds of the process clock now (set before a system call).
    pub fn set_now_ns(&mut self, ns: u64) {
        self.now.ns = ns;
    }

    fn tid(&self, t: usize) -> i64 {
        self.threads[t].tid as i64
    }

    /// The thread id of the thread executing the current instruction, 0 for
    /// the main thread (for attributing program output).
    pub fn current_tid(&self) -> u32 {
        if self.current == 0 {
            0
        } else {
            self.threads.get(self.current).map_or(0, |t| t.tid)
        }
    }

    /// The thread a `pid` argument names: 0 is the caller, the process id
    /// is the main thread, else a live thread id.
    fn thread_of(&self, pid: u64) -> Option<usize> {
        if pid == 0 {
            return Some(self.current);
        }
        // Thread ids are the process id plus the thread's index.
        let t = usize::try_from(pid.checked_sub(PID)?).ok()?;
        self.threads.get(t).filter(|th| th.state != State::Exited).map(|_| t)
    }

    /// Set thread `t`'s child-tid word.
    fn set_clear_tid(&mut self, t: usize, addr: u64) {
        let old = std::mem::replace(&mut self.threads[t].clear_tid, addr);
        if let Some(v) = self.ctids.get_mut(&old) {
            v.retain(|&k| k != t);
            if v.is_empty() {
                self.ctids.remove(&old);
            }
        }
        if addr != 0 {
            self.ctids.entry(addr).or_default().push(t);
        }
    }

    /// Threads that have not exited.
    pub fn live_threads(&self) -> usize {
        self.live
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
                self.set_clear_tid(self.current, a[0]);
                self.tid(self.current)
            }
            nr::GETTID => self.tid(self.current),
            nr::FUTEX => self.futex(a, mem),
            nr::SCHED_YIELD => {
                self.yield_req = true;
                0
            }
            nr::SCHED_GETAFFINITY => self.get_affinity(a, mem),
            nr::SCHED_SETAFFINITY => self.set_affinity(a, mem),
            nr::GETCPU => {
                let cpu = match self.threads[self.current].state {
                    State::Running(c) => c,
                    _ => self.threads[self.current].last_ctx.unwrap_or(0),
                };
                if a[0] != 0 {
                    mem.write_u32(a[0], cpu as u32);
                }
                if a[1] != 0 {
                    mem.write_u32(a[1], 0);
                }
                0
            }
            nr::NANOSLEEP => self.sleep(1, 0, a[0], mem),
            nr::CLOCK_NANOSLEEP => self.sleep(a[0] as i32, a[1], a[2], mem),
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
        if self.live >= MAX_THREADS || self.threads.len() >= u32::MAX as usize - PID as usize {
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
        let mut th = Thread::new(tid, State::Ready, self.contexts.len(), self.now.cycles);
        // A new thread inherits its creator's affinity (as on Linux).
        th.affinity = self.threads[self.current].affinity.clone();
        self.threads.push(th);
        self.live += 1;
        if flags & CLONE_CHILD_CLEARTID != 0 {
            self.set_clear_tid(t, ctid);
        }
        self.spawn = Some(Spawn { thread: t, stack, tls: (flags & CLONE_SETTLS != 0).then_some(tls) });
        self.make_ready(t, false);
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
        self.set_state(t, State::Exited);
        self.set_clear_tid(t, 0);
        self.threads[t].exit_code = Some(code);
        self.threads[t].exited = Some(self.now.cycles);
        self.live -= 1;
        if self.live == 0 {
            self.exit_code = Some(code);
        }
        0
    }

    /// Bytes of the kernel's CPU mask: one 64-bit word per 64 contexts.
    fn mask_bytes(&self) -> u64 {
        self.contexts.len().div_ceil(64) as u64 * 8
    }

    /// `sched_getaffinity(pid, len, mask)`: the thread's allowed contexts.
    fn get_affinity(&mut self, a: [u64; 6], mem: &mut GuestMemory) -> i64 {
        let Some(t) = self.thread_of(a[0]) else { return -ESRCH };
        let bytes = self.mask_bytes();
        if a[1] < bytes || a[1] & 7 != 0 {
            return -EINVAL;
        }
        if a[2] == 0 {
            return -EFAULT;
        }
        let n = self.contexts.len();
        let full = CpuMask::full(n);
        for (w, (&m, &f)) in self.threads[t].affinity.0.iter().zip(&full.0).enumerate() {
            mem.write_u64(a[2].wrapping_add(8 * w as u64), m & f);
        }
        bytes as i64
    }

    /// `sched_setaffinity(pid, len, mask)` (and `pthread_setaffinity_np`):
    /// bits beyond the hardware contexts are ignored; a mask without any of
    /// them is EINVAL. A thread whose context the new mask excludes moves.
    fn set_affinity(&mut self, a: [u64; 6], mem: &mut GuestMemory) -> i64 {
        let Some(t) = self.thread_of(a[0]) else { return -ESRCH };
        if a[2] == 0 {
            return -EFAULT;
        }
        let n = self.contexts.len();
        let full = CpuMask::full(n);
        // As Linux: a shorter user mask is zero-extended, a longer one cut.
        let len = a[1].min(self.mask_bytes());
        let mut mask = CpuMask(vec![0; full.0.len()]);
        for b in 0..len {
            let byte = mem.read_u8(a[2].wrapping_add(b)) as u64;
            mask.0[(b / 8) as usize] |= byte << (8 * (b % 8));
        }
        for (m, f) in mask.0.iter_mut().zip(&full.0) {
            *m &= f;
        }
        if mask.is_empty() {
            return -EINVAL;
        }
        self.threads[t].affinity = mask;
        match self.threads[t].state {
            State::Running(c) if !self.threads[t].affinity.contains(c) => {
                if t == self.current {
                    self.move_req = true;
                } else {
                    self.threads[t].must_move = true;
                }
            }
            // Straight to an idle context it now allows, if any.
            State::Ready if self.idle_for(t).is_some() => {
                self.ready.retain(|&r| r != t);
                let p = self.threads[t].preempted;
                self.make_ready(t, p);
            }
            _ => {}
        }
        0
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

    /// A `struct timespec` at `p`: nanoseconds, or EINVAL if malformed.
    fn timespec(p: u64, mem: &mut GuestMemory) -> Result<u64, i64> {
        let (sec, nsec) = (mem.read_u64(p) as i64, mem.read_u64(p.wrapping_add(8)));
        if sec < 0 || nsec >= NS {
            return Err(-EINVAL);
        }
        Ok((sec as u64).saturating_mul(NS).saturating_add(nsec))
    }

    /// The deadline (process-clock cycles) of a timeout of `ns`
    /// nanoseconds, relative or absolute (on the monotonic and real-time
    /// clocks, which read the same). `None` if it has already passed.
    fn deadline(&self, ns: u64, relative: bool) -> Option<u64> {
        let wait = if relative { ns } else { ns.checked_sub(self.now.ns).filter(|&d| d > 0)? };
        if wait == 0 {
            return None;
        }
        Some(self.now.cycles.saturating_add(self.now.cycles_for(wait)))
    }

    fn wait(&mut self, uaddr: u64, val: u32, timeout: u64, bitset: u32, relative: bool, mem: &mut GuestMemory) -> i64 {
        if bitset == 0 {
            return -EINVAL;
        }
        let ns = match timeout {
            0 => None,
            p => match Self::timespec(p, mem) {
                Ok(ns) => Some(ns),
                Err(e) => return e,
            },
        };
        if mem.read_u32(uaddr) != val {
            return -EAGAIN;
        }
        let deadline = match ns {
            None => None,
            Some(ns) => match self.deadline(ns, relative) {
                Some(d) => Some(d),
                None => return -ETIMEDOUT,
            },
        };
        let t = self.current;
        // A wait on the child-tid word of one other live thread is
        // pthread_join (a word several threads share is a lock).
        let join = self.ctids.get(&uaddr).is_some_and(|v| v.len() == 1 && v[0] != t);
        let reason = if join { BlockReason::Join } else { BlockReason::Futex };
        self.block(t, Block { uaddr, bitset, deadline, reason });
        self.threads[t].futex_waits += 1;
        self.waiters.entry(uaddr).or_default().push_back(t);
        0
    }

    /// `nanosleep` / `clock_nanosleep(id, flags, req, rem)`: the calling
    /// thread sleeps on the process clock; the others keep running.
    fn sleep(&mut self, id: i32, flags: u64, req: u64, mem: &mut GuestMemory) -> i64 {
        if id == 10 || id > 11 || id == 3 {
            return -EINVAL;
        }
        let ns = match Self::timespec(req, mem) {
            Ok(ns) => ns,
            Err(e) => return e,
        };
        if id < 0 || id == 2 {
            // A CPU-time sleep: CPU time does not pass while asleep.
            return 0;
        }
        let Some(deadline) = self.deadline(ns, flags & TIMER_ABSTIME == 0) else { return 0 };
        let t = self.current;
        self.block(t, Block { uaddr: 0, bitset: 0, deadline: Some(deadline), reason: BlockReason::Sleep });
        self.threads[t].sleeps += 1;
        0
    }

    /// Block thread `t` (it leaves its context after the instruction).
    fn block(&mut self, t: usize, b: Block) {
        self.set_state(t, State::Blocked(b));
        let th = &mut self.threads[t];
        th.wait_seq += 1;
        if let Some(at) = b.deadline {
            let seq = th.wait_seq;
            self.timers.push(Reverse(Timer { at, kind: TimerKind::Thread, idx: t, seq }));
            self.timers_changed = true;
        }
    }

    /// Wake up to `n` waiters on `uaddr` whose bitset intersects `mask`, in
    /// arrival order. Returns how many were woken.
    fn wake(&mut self, uaddr: u64, n: u32, mask: u32) -> u32 {
        let Some(q) = self.waiters.get_mut(&uaddr) else { return 0 };
        let mut woken = Vec::new();
        q.retain(|&t| {
            let hit =
                woken.len() < n as usize && matches!(self.threads[t].state, State::Blocked(b) if b.bitset & mask != 0);
            if hit {
                woken.push(t);
            }
            !hit
        });
        if q.is_empty() {
            self.waiters.remove(&uaddr);
        }
        for &t in &woken {
            if matches!(self.threads[t].state, State::Blocked(b) if b.deadline.is_some()) {
                self.timers_changed = true;
            }
            self.make_ready(t, false);
        }
        self.futex_wakeups += woken.len() as u64;
        self.woken += woken.len() as u64;
        woken.len() as u32
    }

    /// Wake `n` waiters of `uaddr` and move up to `m` more to `uaddr2`.
    fn requeue(&mut self, uaddr: u64, n: u32, m: u32, uaddr2: u64) -> (u32, u32) {
        let woken = self.wake(uaddr, n, MATCH_ANY);
        let mut moved = 0;
        if uaddr2 != uaddr {
            while moved < m {
                let Some(t) = self.waiters.get_mut(&uaddr).and_then(|q| q.pop_front()) else { break };
                if let State::Blocked(b) = &mut self.threads[t].state {
                    b.uaddr = uaddr2;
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

    /// Close the interval of thread `t`'s current state and enter `new`.
    fn set_state(&mut self, t: usize, new: State) {
        let now = self.now.cycles;
        let th = &mut self.threads[t];
        let dt = now.saturating_sub(th.since);
        th.time = th.time_at(now);
        if let State::Running(c) = th.state {
            if th.context_cycles.len() <= c {
                th.context_cycles.resize(c + 1, 0);
            }
            th.context_cycles[c] += dt;
            self.contexts[c].busy_cycles += dt;
            if let Some(r) = th.history.back_mut() {
                r.end = now;
            }
        }
        th.since = now;
        th.state = new;
    }

    /// The first idle context thread `t` may run on: the one it last ran on,
    /// else in placement order.
    fn idle_for(&self, t: usize) -> Option<usize> {
        let th = &self.threads[t];
        let ok = |c: usize| self.contexts[c].thread.is_none() && th.affinity.contains(c);
        th.last_ctx.filter(|&c| ok(c)).or_else(|| self.order.iter().copied().find(|&c| ok(c)))
    }

    /// Thread `t` becomes runnable: on an idle context it may use, else
    /// queued (`preempted` says why, for its statistics).
    fn make_ready(&mut self, t: usize, preempted: bool) {
        match self.idle_for(t) {
            Some(c) => self.dispatch(c, t),
            None => {
                self.set_state(t, State::Ready);
                self.threads[t].preempted = preempted;
                self.ready.push_back(t);
            }
        }
    }

    fn dispatch(&mut self, c: usize, t: usize) {
        self.set_state(t, State::Running(c));
        let now = self.now.cycles;
        let th = &mut self.threads[t];
        th.dispatches += 1;
        th.preempted = false;
        if th.last_ctx.is_some_and(|l| l != c) {
            th.migrations += 1;
        }
        th.last_ctx = Some(c);
        if th.history.len() == HISTORY_RUNS {
            th.history.pop_front();
        }
        th.history.push_back(ThreadRun { ctx: c as u32, start: now, end: now });
        let ctx = &mut self.contexts[c];
        ctx.thread = Some(t);
        ctx.slice = 0;
        ctx.dispatches += 1;
        self.dispatched.push(c);
        let cs = self.params.os.context_switch_cycles;
        if cs > 0 && self.now.timed {
            self.charge(c, t, cs);
        }
    }

    /// Context `c` pays `cycles` of operating-system work for thread `t`
    /// (after any it already owes).
    fn charge(&mut self, c: usize, t: usize, cycles: u64) {
        let ctx = &mut self.contexts[c];
        let until = ctx.busy_until.max(self.now.cycles).saturating_add(cycles);
        ctx.busy_until = until;
        ctx.os_cycles += cycles;
        self.threads[t].time.os += cycles;
        self.timers.push(Reverse(Timer { at: until, kind: TimerKind::Context, idx: c, seq: 0 }));
        self.timers_changed = true;
    }

    /// Whether a queued thread may take context `c`. (Always inlined, as
    /// `preempt`: both run at every step of a timed run.)
    #[inline(always)]
    fn ready_for(&self, c: usize) -> bool {
        !self.ready.is_empty() && self.ready.iter().any(|&t| self.threads[t].affinity.contains(c))
    }

    /// Context `c` gives up its thread and takes the first queued thread
    /// allowed on it.
    fn release(&mut self, c: usize) {
        self.contexts[c].thread = None;
        if let Some(i) = self.ready.iter().position(|&t| self.threads[t].affinity.contains(c)) {
            let t = self.ready.remove(i).expect("queued thread");
            self.dispatch(c, t);
        }
    }

    /// Thread `t` leaves context `c` for another its affinity allows.
    fn move_off(&mut self, c: usize, t: usize) {
        self.release(c);
        self.make_ready(t, true);
    }

    /// Round robin: once the thread on `c` has used its quantum and another
    /// thread is ready for `c`, switch; a thread whose affinity no longer
    /// allows `c` moves. Returns the thread that left.
    #[inline(always)]
    fn preempt(&mut self, c: usize) -> Option<usize> {
        let t = self.contexts[c].thread?;
        if self.threads[t].must_move {
            self.threads[t].must_move = false;
            self.move_off(c, t);
            return Some(t);
        }
        if self.params.quantum == 0 || self.contexts[c].slice < self.params.quantum || !self.ready_for(c) {
            return None;
        }
        self.threads[t].preemptions += 1;
        self.set_state(t, State::Ready);
        self.threads[t].preempted = true;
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
    /// and free the context if the thread blocked, exited, yielded or must
    /// move. Returns true if `t` left the context.
    fn after_step(&mut self, c: usize, t: usize) -> bool {
        self.count(c, t);
        let yielded = std::mem::take(&mut self.yield_req);
        let moved = std::mem::take(&mut self.move_req);
        match self.threads[t].state {
            State::Running(_) if moved => {
                self.move_off(c, t);
                true
            }
            State::Running(_) if yielded && self.ready_for(c) => {
                self.threads[t].yields += 1;
                self.set_state(t, State::Ready);
                self.threads[t].preempted = false;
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

    /// Threads woken since the last call (operating-system costs).
    fn take_woken(&mut self) -> u64 {
        std::mem::take(&mut self.woken)
    }

    /// Whether context `c` is paying operating-system cycles now.
    #[inline]
    fn os_busy(&self, c: usize) -> bool {
        self.contexts[c].busy_until > self.now.cycles
    }

    /// Fire the timers due at the current cycle: timed waits time out,
    /// sleeps end, contexts done with operating-system work wake up.
    pub fn expire(&mut self) {
        while let Some(&Reverse(tm)) = self.timers.peek() {
            if tm.at > self.now.cycles {
                break;
            }
            self.timers.pop();
            self.timers_changed = true;
            match tm.kind {
                TimerKind::Thread => {
                    let t = tm.idx;
                    let State::Blocked(b) = self.threads[t].state else { continue };
                    if self.threads[t].wait_seq != tm.seq {
                        continue;
                    }
                    if b.reason != BlockReason::Sleep {
                        if let Some(q) = self.waiters.get_mut(&b.uaddr) {
                            q.retain(|&w| w != t);
                            if q.is_empty() {
                                self.waiters.remove(&b.uaddr);
                            }
                        }
                        self.threads[t].futex_timeouts += 1;
                        self.threads[t].ret = Some(-ETIMEDOUT);
                    } else {
                        self.threads[t].ret = Some(0);
                    }
                    self.make_ready(t, false);
                }
                TimerKind::Context => {
                    if self.contexts[tm.idx].busy_until == tm.at {
                        self.dispatched.push(tm.idx);
                    }
                }
            }
        }
    }

    /// The next cycle at which a timer fires (stale timers are dropped).
    pub fn next_timer(&mut self) -> Option<u64> {
        while let Some(&Reverse(tm)) = self.timers.peek() {
            let live = match tm.kind {
                TimerKind::Thread => {
                    let th = &self.threads[tm.idx];
                    th.wait_seq == tm.seq && matches!(th.state, State::Blocked(_))
                }
                TimerKind::Context => self.contexts[tm.idx].busy_until == tm.at,
            };
            if live {
                return Some(tm.at);
            }
            self.timers.pop();
        }
        None
    }

    /// When no thread can run and no wait has a deadline, report the
    /// deadlock (with a deadline, time advances to it instead).
    fn check_progress(&mut self) -> Result<(), String> {
        // Quick answer: a thread runs or waits for a context.
        if !self.ready.is_empty() || self.contexts.iter().any(|c| c.thread.is_some()) {
            return Ok(());
        }
        let any = |f: &dyn Fn(&State) -> bool| self.threads.iter().any(|t| f(&t.state));
        if any(&|s| matches!(s, State::Running(_) | State::Ready)) || !any(&|s| matches!(s, State::Blocked(_))) {
            return Ok(());
        }
        if any(&|s| matches!(s, State::Blocked(b) if b.deadline.is_some())) {
            return Ok(());
        }
        let list: Vec<String> = self
            .threads
            .iter()
            .filter_map(|t| match t.state {
                State::Blocked(b) => {
                    let what = match b.reason {
                        BlockReason::Join => match self.ctids.get(&b.uaddr).map(|v| v.as_slice()) {
                            Some(&[o]) => format!(" (joining thread {})", self.threads[o].tid),
                            _ => String::new(),
                        },
                        _ => String::new(),
                    };
                    Some(format!("thread {} on futex 0x{:x}{what}", t.tid, b.uaddr))
                }
                _ => None,
            })
            .collect();
        Err(format!("deadlock: every live thread is blocked ({})", list.join(", ")))
    }

    /// Whether `tid` is a live thread of the process.
    pub fn is_live_thread(&self, tid: u64) -> bool {
        tid != 0 && self.thread_of(tid).is_some()
    }

    /// Per-thread and scheduler statistics at the current cycle.
    pub fn stats(&self) -> ThreadingStats {
        let now = self.now.cycles;
        let n = self.contexts.len();
        let cores = self.params.cores;
        // Busy cycles of the contexts, current stays included.
        let mut busy: Vec<u64> = self.contexts.iter().map(|c| c.busy_cycles).collect();
        let threads: Vec<SwThreadStats> = self
            .threads
            .iter()
            .map(|t| {
                let mut cc = t.context_cycles.clone();
                let mut history: Vec<ThreadRun> = t.history.iter().copied().collect();
                if let State::Running(c) = t.state {
                    let dt = now.saturating_sub(t.since);
                    if cc.len() <= c {
                        cc.resize(c + 1, 0);
                    }
                    cc[c] += dt;
                    busy[c] += dt;
                    if let Some(r) = history.last_mut() {
                        r.end = now;
                    }
                }
                let time = t.time_at(now);
                SwThreadStats {
                    tid: t.tid,
                    insts: t.insts,
                    dispatches: t.dispatches,
                    migrations: t.migrations,
                    preemptions: t.preemptions,
                    yields: t.yields,
                    futex_waits: t.futex_waits,
                    futex_timeouts: t.futex_timeouts,
                    futex_wait_cycles: time.futex + time.join,
                    sleeps: t.sleeps,
                    time,
                    created_cycle: t.created,
                    exit_cycle: t.exited,
                    context_cycles: cc,
                    history,
                    affinity: t.affinity.list(n),
                    exit_code: t.exit_code,
                }
            })
            .collect();
        let context_stats = self
            .contexts
            .iter()
            .enumerate()
            .map(|(k, c)| HwContextStats {
                ctx: k as u32,
                core: (k % cores) as u32,
                hw_thread: (k / cores) as u32,
                insts: c.insts,
                busy_cycles: busy[k],
                os_cycles: c.os_cycles,
                dispatches: c.dispatches,
            })
            .collect();
        ThreadingStats {
            contexts: n as u32,
            cores: cores as u32,
            quantum: self.params.quantum,
            placement: self.params.placement.name().into(),
            cycles: now,
            threads_created: self.threads.len() as u64 - 1,
            context_switches: threads.iter().map(|t| t.dispatches).sum::<u64>() - 1,
            preemptions: threads.iter().map(|t| t.preemptions).sum(),
            migrations: threads.iter().map(|t| t.migrations).sum(),
            futex_waits: threads.iter().map(|t| t.futex_waits).sum(),
            futex_wakeups: self.futex_wakeups,
            futex_timeouts: threads.iter().map(|t| t.futex_timeouts).sum(),
            sleeps: threads.iter().map(|t| t.sleeps).sum(),
            os_cycles: self.contexts.iter().map(|c| c.os_cycles).sum(),
            reservation_breaks: 0,
            context_insts: self.contexts.iter().map(|c| c.insts).collect(),
            context_stats,
            threads,
        }
    }

    /// The scheduler's part of a [`ThreadSnapshot`] (program counters are
    /// filled in by the process).
    fn snapshot(&self) -> ThreadSnapshot {
        let now = self.now.cycles;
        let n = self.contexts.len();
        let cores = self.params.cores;
        let contexts = self
            .contexts
            .iter()
            .enumerate()
            .map(|(k, c)| HwContextSnapshot {
                ctx: k as u32,
                core: (k % cores) as u32,
                hw_thread: (k / cores) as u32,
                tid: c.thread.map(|t| self.threads[t].tid),
                pc: None,
                os_busy_until: (c.busy_until > now).then_some(c.busy_until),
                insts: c.insts,
                slice_insts: if c.thread.is_some() { c.slice } else { 0 },
            })
            .collect();
        let threads = self
            .threads
            .iter()
            .map(|t| {
                let (state, ctx, blocked, futex, wake_at) = match t.state {
                    State::Running(c) => (ThreadState::Running, Some(c as u32), None, None, None),
                    State::Ready => (ThreadState::Ready, None, None, None, None),
                    State::Blocked(b) => (
                        ThreadState::Blocked,
                        None,
                        Some(b.reason),
                        (b.reason != BlockReason::Sleep).then_some(b.uaddr),
                        b.deadline,
                    ),
                    State::Exited => (ThreadState::Exited, None, None, None, None),
                };
                SwThreadSnapshot {
                    tid: t.tid,
                    state,
                    ctx,
                    last_ctx: t.last_ctx.map(|c| c as u32),
                    pc: 0,
                    insts: t.insts,
                    blocked,
                    futex,
                    wake_at,
                    affinity: t.affinity.list(n),
                }
            })
            .collect();
        ThreadSnapshot { cycle: now, multithreaded: true, contexts, threads }
    }
}

/// A CPU list in the kernel's format (`0-3`, `1,5`).
fn cpu_list(cpus: &[usize]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < cpus.len() {
        let mut j = i;
        while j + 1 < cpus.len() && cpus[j + 1] == cpus[j] + 1 {
            j += 1;
        }
        parts.push(if j > i { format!("{}-{}", cpus[i], cpus[j]) } else { cpus[i].to_string() });
        i = j + 1;
    }
    parts.join(",")
}

/// The files that describe the hardware contexts to a program, as Linux
/// provides them: `/sys/devices/system/cpu` (what glibc's `get_nprocs` and
/// `sysconf(_SC_NPROCESSORS_ONLN)` read, and the topology OpenMP runtimes
/// read for `OMP_PLACES`) and `/proc/cpuinfo` (what LLVM's OpenMP runtime
/// reads). Context `k` is hardware thread `k / cores` of core `k % cores`,
/// all on one package.
fn cpu_files(p: &SchedParams, isa: Isa) -> Vec<(String, String)> {
    let n = p.contexts.max(1);
    let cores = p.cores.clamp(1, n);
    let all: Vec<usize> = (0..n).collect();
    let mut files: Vec<(String, String)> = ["online", "possible", "present"]
        .iter()
        .map(|f| (format!("/sys/devices/system/cpu/{f}"), format!("{}\n", cpu_list(&all))))
        .collect();
    let mut info = String::new();
    for k in 0..n {
        let core = k % cores;
        let siblings: Vec<usize> = (0..n).filter(|c| c % cores == core).collect();
        let dir = format!("/sys/devices/system/cpu/cpu{k}/topology");
        for (f, v) in [
            ("thread_siblings_list", cpu_list(&siblings)),
            ("core_cpus_list", cpu_list(&siblings)),
            ("core_siblings_list", cpu_list(&all)),
            ("package_cpus_list", cpu_list(&all)),
            ("core_id", core.to_string()),
            ("physical_package_id", "0".to_string()),
        ] {
            files.push((format!("{dir}/{f}"), format!("{v}\n")));
        }
        info.push_str(&format!("processor\t: {k}\n"));
        match isa {
            Isa::Riscv => info.push_str(&format!("hart\t\t: {k}\nisa\t\t: rv64imafdcv\n")),
            _ => info.push_str("model name\t: simpipe\n"),
        }
        info.push_str(&format!("physical id\t: 0\nsiblings\t: {n}\ncore id\t\t: {core}\ncpu cores\t: {cores}\n\n"));
    }
    files.push(("/proc/cpuinfo".into(), info));
    files
}

/// A process: the shared state and the threads' architectural states.
pub struct Process {
    /// Shared state, parked here while no thread executes.
    mem: Box<GuestMemory>,
    env: Box<LinuxEnv>,
    /// Each thread's frontend (taken out while the thread executes, and
    /// dropped when the thread exits).
    fes: Vec<Option<Box<dyn Frontend>>>,
    /// A frontend without state of its own, which answers questions about
    /// the ISA (register names and counts) whichever threads are alive.
    proto: Box<dyn Frontend>,
    /// LR reservations of the threads, mirrored after every instruction.
    resv: Vec<Option<Addr>>,
    /// Threads in `resv` that hold a reservation (stores skip the scan of
    /// `resv` when no other thread holds one).
    resv_held: usize,
    exit: Option<i64>,
    isa: Isa,
    reservation_breaks: u64,
    /// Contexts that got a thread (or saw the process end) while another
    /// context executed: their cores must be ticked to notice.
    wakeups: Vec<usize>,
    /// Bumped whenever `wakeups` gains entries (read without the lock).
    events: Arc<AtomicU64>,
    /// Simulation cycle of the next timer (`u64::MAX`: none), published for
    /// the simulation loop (read without the lock).
    timer: Arc<AtomicU64>,
    /// Instructions executed by all threads (from the main thread's count
    /// at the start), plus the cycles every thread spent blocked waiting
    /// for a timer: what the process's clock counts in untimed phases.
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
    pub fn new(fe: Box<dyn Frontend>, contexts: usize, quantum: u64) -> SimResult<SharedProcess> {
        Self::with_params(fe, SchedParams::new(contexts, quantum))
    }

    /// Like [`Process::new`], with every scheduler setting.
    pub fn with_params(mut fe: Box<dyn Frontend>, params: SchedParams) -> SimResult<SharedProcess> {
        let isa = fe.isa();
        let clock_insts = fe.instret();
        let Some(parts) = fe.thread_parts() else {
            return Err(SimError::Config(format!("{} programs cannot run multithreaded", isa.name())));
        };
        let mem = std::mem::take(parts.mem);
        let mut env = std::mem::replace(parts.env, Box::new(LinuxEnv::new(0)));
        let Some(proto) = fe.spawn_thread(0, None) else {
            return Err(SimError::Config(format!("{} programs cannot run multithreaded", isa.name())));
        };
        env.threads = Some(Box::new(ThreadTable::with_params(params)));
        for (path, data) in cpu_files(&params, isa) {
            // Files the user gave at these paths win.
            if env.fs().entry(&path).is_none() {
                env.add_file(&path, data.into_bytes()).map_err(SimError::Config)?;
            }
        }
        Ok(Arc::new(Mutex::new(Process {
            mem,
            env,
            fes: vec![Some(fe)],
            proto,
            resv: vec![None],
            resv_held: 0,
            exit: None,
            isa,
            reservation_breaks: 0,
            wakeups: Vec::new(),
            events: Arc::new(AtomicU64::new(0)),
            timer: Arc::new(AtomicU64::new(u64::MAX)),
            clock_insts,
        })))
    }

    /// The frontend of hardware context `ctx` (see the module docs for the
    /// numbering).
    pub fn context(p: &SharedProcess, ctx: usize) -> Box<dyn Frontend> {
        Box::new(Self::hw_context(p, ctx))
    }

    fn hw_context(p: &SharedProcess, ctx: usize) -> HwContext {
        HwContext {
            proc: p.clone(),
            ctx,
            seq: 0,
            insts: 0,
            waiting: false,
            no_mem: GuestMemory::new(),
            spec_thread: None,
            spec_stores: None,
        }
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

    /// The first thread that still has a frontend.
    fn live_frontend(&self) -> Option<usize> {
        self.fes.iter().position(|f| f.is_some())
    }

    /// Threads whose architectural state is kept: the live ones (exited
    /// threads keep only their statistics).
    pub fn live_frontends(&self) -> usize {
        self.fes.iter().filter(|f| f.is_some()).count()
    }

    /// Program output (all threads, stdout and stderr interleaved).
    pub fn output(&self) -> &[u8] {
        &self.env.stdout
    }

    /// The capture behind [`Process::output`].
    pub fn output_capture(&self) -> &crate::syscall::capture::OutputCapture {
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

    /// Statistics of the threads and the scheduler, up to the current cycle.
    pub fn stats(&mut self) -> ThreadingStats {
        self.sync_time();
        let mut s = self.env.threads.as_ref().map(|t| t.stats()).unwrap_or_default();
        s.reservation_breaks = self.reservation_breaks;
        s
    }

    /// Every hardware context and thread right now (see
    /// [`crate::sim::Simulation::thread_snapshot`]).
    pub fn snapshot(&mut self) -> ThreadSnapshot {
        self.sync_time();
        let mut s = self.table().snapshot();
        let tt = self.env.threads.as_ref().expect("process thread table");
        for c in s.contexts.iter_mut() {
            c.pc = tt.contexts[c.ctx as usize].thread.and_then(|t| self.fes[t].as_ref()).map(|f| f.pc());
        }
        for (k, t) in s.threads.iter_mut().enumerate() {
            t.pc = self.fes.get(k).and_then(|f| f.as_ref()).map_or(0, |f| f.pc());
        }
        s
    }

    /// Tell the scheduler the process clock (before an instruction, a timer
    /// check or a statistics snapshot).
    fn sync_time(&mut self) {
        let n = self.clock_insts;
        self.env.clock.set_process_insts(Some(n));
        // Nanoseconds are set by the system calls that need them
        // (`ThreadTable::set_now_ns`), not before every instruction.
        let now = Now {
            cycles: self.env.clock.cycles(n),
            ns: 0,
            khz: self.env.clock.khz(),
            timed: self.env.clock.is_timed(),
        };
        self.table().set_now(now);
    }

    /// Publish the simulation cycle of the next timer for the simulation
    /// loop (timing runs).
    fn publish_timer(&mut self) {
        let next = self.table().next_timer();
        let at = next.and_then(|g| self.env.clock.sim_cycle_of(g)).unwrap_or(u64::MAX);
        self.timer.store(at, Ordering::Relaxed);
    }

    /// Fire the timers due at the current simulation cycle and return the
    /// hardware contexts that got a thread or finished their operating-system
    /// work: their cores must be ticked now.
    pub fn expire_timers(&mut self) -> Vec<usize> {
        if self.exit.is_some() {
            self.timer.store(u64::MAX, Ordering::Relaxed);
            return Vec::new();
        }
        self.sync_time();
        self.table().expire();
        self.table().timers_changed = false;
        self.publish_timer();
        std::mem::take(&mut self.table().dispatched)
    }

    /// Functional runs: every thread is blocked, so let time pass to the
    /// next timer and fire it. Returns false if there is none.
    fn advance_idle(&mut self) -> bool {
        self.sync_time();
        let Some(at) = self.table().next_timer() else { return false };
        let now = self.table().now.cycles;
        self.clock_insts += at.saturating_sub(now);
        self.sync_time();
        self.table().expire();
        self.table().dispatched.clear();
        true
    }

    /// The region of interest between the process's first markers, if the
    /// timing simulation ran through both (see [`crate::multicore`]).
    pub fn roi(&self) -> Option<crate::multicore::RoiStats> {
        crate::multicore::RoiStats::from_marks(&self.env.roi_marks)
    }

    /// Record thread `t`'s reservation.
    #[inline]
    fn set_resv(&mut self, t: usize, v: Option<Addr>) {
        let old = std::mem::replace(&mut self.resv[t], v);
        self.resv_held = self.resv_held + v.is_some() as usize - old.is_some() as usize;
    }

    /// A store by thread `t` to `[addr, addr+size)` breaks the other
    /// threads' reservations on those bytes (8-byte reservation granules).
    #[inline]
    fn break_reservations(&mut self, t: usize, addr: Addr, size: u8) {
        let own = self.resv.get(t).is_some_and(|r| r.is_some()) as usize;
        if self.resv_held == own {
            return;
        }
        for (o, r) in self.resv.iter_mut().enumerate() {
            let Some(ra) = *r else { continue };
            let g = ra & !7;
            if o != t && addr < g.wrapping_add(8) && g < addr.wrapping_add(size as u64) {
                *r = None;
                self.resv_held -= 1;
                if let Some(fe) = self.fes[o].as_mut() {
                    fe.clear_reservation();
                }
                self.reservation_breaks += 1;
            }
        }
    }

    /// Thread `t` left its context: it loses its reservation.
    fn switched_out(&mut self, t: usize) {
        self.set_resv(t, None);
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
        let mut woke: Vec<usize> =
            if tt.dispatched.is_empty() { Vec::new() } else { tt.dispatched.drain(..).filter(|&k| k != c).collect() };
        if !ended && self.exit.is_some() {
            woke = (0..tt.contexts.len()).filter(|&k| k != c).collect();
        }
        if !woke.is_empty() {
            self.wakeups.extend(woke);
            self.events.fetch_add(1, Ordering::Relaxed);
        }
        if self.env.clock.is_timed() {
            if self.exit.is_some() {
                self.timer.store(u64::MAX, Ordering::Relaxed);
            } else if std::mem::take(&mut self.table().timers_changed) {
                self.publish_timer();
            }
        }
        r
    }

    fn step_inner(&mut self, c: usize, out: &mut Vec<MicroOp>) -> SimResult<StepResult> {
        if self.exit.is_some() {
            return Ok(StepResult::Ended);
        }
        // Every thread reads the one process clock (`crate::guest_time`).
        self.sync_time();
        // Timers due now (timing runs fire them before the cycle's ticks,
        // so this matters to functional runs).
        self.table().expire();
        if self.table().os_busy(c) {
            return Ok(StepResult::Idle);
        }
        if let Some(t) = self.table().preempt(c) {
            self.switched_out(t);
            if self.table().os_busy(c) {
                return Ok(StepResult::Idle);
            }
        }
        let Some(t) = self.table().contexts[c].thread else { return Ok(StepResult::Idle) };
        let ret = {
            let tt = self.table();
            tt.current = t;
            tt.take_woken();
            tt.threads[t].ret.take()
        };
        let sys0 = self.env.syscall_count;
        let start = out.len();
        // The thread's frontend stays in its slot (the other threads'
        // frontends are not touched while it executes).
        let Process { fes, mem, env, .. } = self;
        let fe = fes[t].as_mut().expect("thread frontend");
        if let Some(v) = ret {
            fe.set_syscall_return(v);
        }
        let n0 = fe.instret();
        let r = {
            let parts = fe.thread_parts().expect("thread frontend");
            std::mem::swap(parts.mem, mem);
            std::mem::swap(parts.env, env);
            let r = fe.step(out);
            let parts = fe.thread_parts().expect("thread frontend");
            std::mem::swap(parts.mem, mem);
            std::mem::swap(parts.env, env);
            r
        };
        let n1 = fe.instret();
        self.clock_insts += n1.saturating_sub(n0);
        let more = r?;
        let fe = self.fes[t].as_mut().expect("thread frontend");
        let exit = fe.exit_code();
        if !more || exit.is_some() {
            // exit_group, a fatal signal, ebreak or tohost: the process ends.
            self.exit = Some(exit.unwrap_or(0));
            if out.len() > start {
                self.table().count(c, t);
                return Ok(StepResult::Executed);
            }
            return Ok(StepResult::Ended);
        }
        let (suppressed, resv) = (fe.store_suppressed(), fe.reservation());
        // Stores break the other threads' reservations (a failed
        // store-conditional writes nothing).
        if !suppressed {
            for u in &out[start..] {
                if let (true, Some(m)) = (u.is_store(), u.mem) {
                    self.break_reservations(t, m.addr, m.size);
                }
            }
        }
        self.set_resv(t, resv);
        if let Some(s) = self.table().spawn.take() {
            let isa = self.isa;
            let fe = self.fes[t].as_mut().expect("thread frontend");
            let child = fe
                .spawn_thread(s.stack, s.tls)
                .ok_or_else(|| SimError::Other(format!("{} frontends cannot create threads", isa.name())))?;
            if self.fes.len() <= s.thread {
                self.fes.resize_with(s.thread + 1, || None);
                self.resv.resize(s.thread + 1, None);
            }
            self.fes[s.thread] = Some(child);
        }
        // Operating-system time of the system call (timing runs).
        if self.env.syscall_count != sys0 {
            let tt = self.table();
            let os = tt.params.os;
            let woken = tt.take_woken();
            let cost = os.syscall_cycles.saturating_add(os.futex_wake_cycles.saturating_mul(woken));
            if cost > 0 && tt.now.timed {
                tt.charge(c, t, cost);
            }
        }
        if self.table().after_step(c, t) {
            // Only a thread leaving its context can leave none runnable.
            self.switched_out(t);
            if self.table().threads[t].state == State::Exited {
                // Its statistics stay in the table; its registers go.
                self.fes[t] = None;
            }
            self.table().check_progress().map_err(SimError::Other)?;
        }
        if let Some(code) = self.table().exit_code {
            self.exit = Some(code);
        }
        Ok(StepResult::Executed)
    }

    /// [`Process::step_context`] for an untimed step that may run up to
    /// `budget` more plain instructions (see `step_inner_untimed`), counted
    /// in `burst`. Kept out of line, away from the timed step code.
    #[inline(never)]
    fn step_context_untimed(
        &mut self,
        c: usize,
        out: &mut Vec<MicroOp>,
        budget: u64,
        burst: &mut u64,
    ) -> SimResult<StepResult> {
        let ended = self.exit.is_some();
        let r = self.step_inner_untimed(c, out, budget, burst);
        let tt = self.env.threads.as_mut().expect("process thread table");
        let mut woke: Vec<usize> =
            if tt.dispatched.is_empty() { Vec::new() } else { tt.dispatched.drain(..).filter(|&k| k != c).collect() };
        if !ended && self.exit.is_some() {
            woke = (0..tt.contexts.len()).filter(|&k| k != c).collect();
        }
        if !woke.is_empty() {
            self.wakeups.extend(woke);
            self.events.fetch_add(1, Ordering::Relaxed);
        }
        if self.env.clock.is_timed() {
            if self.exit.is_some() {
                self.timer.store(u64::MAX, Ordering::Relaxed);
            } else if std::mem::take(&mut self.table().timers_changed) {
                self.publish_timer();
            }
        }
        r
    }

    #[inline(never)]
    fn step_inner_untimed(
        &mut self,
        c: usize,
        out: &mut Vec<MicroOp>,
        budget: u64,
        burst: &mut u64,
    ) -> SimResult<StepResult> {
        if self.exit.is_some() {
            return Ok(StepResult::Ended);
        }
        // Every thread reads the one process clock (`crate::guest_time`).
        self.sync_time();
        // Timers due now (timing runs fire them before the cycle's ticks,
        // so this matters to functional runs).
        self.table().expire();
        if self.table().os_busy(c) {
            return Ok(StepResult::Idle);
        }
        if let Some(t) = self.table().preempt(c) {
            self.switched_out(t);
            if self.table().os_busy(c) {
                return Ok(StepResult::Idle);
            }
        }
        let Some(t) = self.table().contexts[c].thread else { return Ok(StepResult::Idle) };
        let ret = {
            let tt = self.table();
            tt.current = t;
            tt.take_woken();
            tt.threads[t].ret.take()
        };
        let sys0 = self.env.syscall_count;
        // Untimed steps skip the micro-ops unless another thread holds a
        // reservation (its stores are then needed to break it).
        let emit = self.resv_held > self.resv.get(t).is_some_and(|r| r.is_some()) as usize;
        if !emit {
            out.clear();
        }
        let start = out.len();
        // Untimed, with no timer pending: up to `budget` more instructions of
        // the thread run here while they are plain (no system call, no end),
        // with the bookkeeping that the steps in between would do (they could
        // not preempt, fire a timer or wake a thread).
        let mut budget = if !emit && !self.env.clock.is_timed() && self.table().timers.is_empty() {
            let tt = self.table();
            let q = tt.params.quantum;
            if q > 0 && tt.ready_for(c) {
                budget.min(q.saturating_sub(tt.contexts[c].slice + 1))
            } else {
                budget
            }
        } else {
            0
        };
        let mut first = true;
        let (n0, n1, r) = loop {
            // The thread's frontend stays in its slot (the other threads'
            // frontends are not touched while it executes).
            let Process { fes, mem, env, .. } = &mut *self;
            let fe = fes[t].as_mut().expect("thread frontend");
            if first {
                if let Some(v) = ret {
                    fe.set_syscall_return(v);
                }
                first = false;
            }
            let n0 = fe.instret();
            let r = {
                let parts = fe.thread_parts().expect("thread frontend");
                std::mem::swap(parts.mem, mem);
                std::mem::swap(parts.env, env);
                let r = if emit { fe.step(out) } else { fe.step_untimed(out) };
                let parts = fe.thread_parts().expect("thread frontend");
                std::mem::swap(parts.mem, mem);
                std::mem::swap(parts.env, env);
                r
            };
            let n1 = fe.instret();
            let plain = budget > 0 && matches!(r, Ok(true)) && env.syscall_count == sys0 && fe.exit_code().is_none();
            let resv = if plain { fe.reservation() } else { None };
            self.clock_insts += n1.saturating_sub(n0);
            if !plain {
                break (n0, n1, r);
            }
            self.set_resv(t, resv);
            self.table().count(c, t);
            budget -= 1;
            *burst += 1;
            self.sync_time();
        };
        let more = r?;
        let fe = self.fes[t].as_mut().expect("thread frontend");
        let exit = fe.exit_code();
        if !more || exit.is_some() {
            // exit_group, a fatal signal, ebreak or tohost: the process ends.
            self.exit = Some(exit.unwrap_or(0));
            if if emit { out.len() > start } else { n1 > n0 } {
                self.table().count(c, t);
                return Ok(StepResult::Executed);
            }
            return Ok(StepResult::Ended);
        }
        let (suppressed, resv) = (fe.store_suppressed(), fe.reservation());
        // Stores break the other threads' reservations (a failed
        // store-conditional writes nothing).
        if !suppressed && emit {
            for u in &out[start..] {
                if let (true, Some(m)) = (u.is_store(), u.mem) {
                    self.break_reservations(t, m.addr, m.size);
                }
            }
        }
        self.set_resv(t, resv);
        if let Some(s) = self.table().spawn.take() {
            let isa = self.isa;
            let fe = self.fes[t].as_mut().expect("thread frontend");
            let child = fe
                .spawn_thread(s.stack, s.tls)
                .ok_or_else(|| SimError::Other(format!("{} frontends cannot create threads", isa.name())))?;
            if self.fes.len() <= s.thread {
                self.fes.resize_with(s.thread + 1, || None);
                self.resv.resize(s.thread + 1, None);
            }
            self.fes[s.thread] = Some(child);
        }
        // Operating-system time of the system call (timing runs).
        if self.env.syscall_count != sys0 {
            let tt = self.table();
            let os = tt.params.os;
            let woken = tt.take_woken();
            let cost = os.syscall_cycles.saturating_add(os.futex_wake_cycles.saturating_mul(woken));
            if cost > 0 && tt.now.timed {
                tt.charge(c, t, cost);
            }
        }
        if self.table().after_step(c, t) {
            // Only a thread leaving its context can leave none runnable.
            self.switched_out(t);
            if self.table().threads[t].state == State::Exited {
                // Its statistics stay in the table; its registers go.
                self.fes[t] = None;
            }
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

impl HwContext {
    /// An untimed step (as [`Frontend::step_untimed`]) that may also run up
    /// to `budget` more plain instructions of the same thread under one
    /// lock. Returns whether the process goes on, and how many instructions
    /// it ran after the first.
    fn step_burst(&mut self, scratch: &mut Vec<MicroOp>, budget: u64) -> SimResult<(bool, u64)> {
        let mut extra = 0;
        let r = lock(&self.proc).step_context_untimed(self.ctx, scratch, budget, &mut extra)?;
        self.waiting = matches!(r, StepResult::Idle);
        self.seq += extra;
        self.insts += extra;
        let more = match r {
            StepResult::Executed => {
                self.seq += 1;
                self.insts += 1;
                true
            }
            StepResult::Idle => true,
            StepResult::Ended => false,
        };
        Ok((more, extra))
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
        let t = match self.current(&mut p) {
            Some(t) => t,
            None => match p.live_frontend() {
                Some(t) => t,
                None => return Default::default(),
            },
        };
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
        lock(&self.proc).proto.reg_name(r)
    }

    fn arch_int_regs(&self) -> u32 {
        lock(&self.proc).proto.arch_int_regs()
    }

    fn arch_fp_regs(&self) -> u32 {
        lock(&self.proc).proto.arch_fp_regs()
    }

    fn flags_reg(&self) -> Option<ArchReg> {
        lock(&self.proc).proto.flags_reg()
    }

    fn arch_vec_regs(&self) -> u32 {
        lock(&self.proc).proto.arch_vec_regs()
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
        let mut proc = lock(&self.proc);
        proc.proto.set_uarch(p);
        for fe in proc.fes.iter_mut().flatten() {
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
    let mut ctx = Process::hw_context(&p, 0);
    let mut buf = Vec::with_capacity(8);
    let mut n = 0;
    while n < max_insts {
        let (more, extra) = ctx.step_burst(&mut buf, max_insts - n - 1)?;
        n += extra;
        if !more {
            break;
        }
        if ctx.waiting() {
            // Every thread is blocked: time passes until the next timed
            // wait or sleep ends (without one the deadlock was reported).
            if !lock(&p).advance_idle() {
                break;
            }
            continue;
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
    timer: Arc<AtomicU64>,
    /// The last cycle a timer fired (the deadlock guard counts from it).
    last_timer: u64,
}

impl ProcessHandle {
    pub fn new(proc: SharedProcess) -> Self {
        let (events, timer) = {
            let p = lock(&proc);
            (p.events.clone(), p.timer.clone())
        };
        ProcessHandle { proc, events, seen: 0, timer, last_timer: 0 }
    }

    /// Simulation cycle of the next timer (a timed wait, a sleep or the end
    /// of a context's operating-system work), `u64::MAX` if none.
    #[inline]
    pub fn next_timer(&self) -> u64 {
        self.timer.load(Ordering::Relaxed)
    }

    /// Fire the timers due at cycle `now`; returns the hardware contexts
    /// whose cores must be ticked now.
    pub fn expire(&mut self, now: u64) -> Vec<usize> {
        self.last_timer = now;
        lock(&self.proc).expire_timers()
    }

    /// The last cycle a timer fired.
    pub fn last_timer(&self) -> u64 {
        self.last_timer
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
    let p = Process::with_params(fe, SchedParams::from_config(cfg))?;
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

    /// Set the process clock to cycle `c` of a 1 GHz timing run.
    fn at(t: &mut ThreadTable, c: u64) {
        t.set_now(Now { cycles: c, ns: c, khz: 1_000_000, timed: true });
    }

    /// Thread `k` executes a syscall instruction (and leaves its context if
    /// it blocked, as after the instruction).
    fn sys(t: &mut ThreadTable, m: &mut GuestMemory, k: usize, num: u64, a: &[u64]) -> i64 {
        let c = match t.threads[k].state {
            State::Running(c) => c,
            s => panic!("thread {k} is not running: {s:?}"),
        };
        t.current = k;
        let r = call(t, m, num, a);
        t.after_step(c, k);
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
        assert!(matches!(t.threads[2].state, State::Blocked(_)));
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
        assert!(matches!(t.threads[1].state, State::Blocked(_)));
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
        assert_eq!(
            t.threads[2].state,
            State::Blocked(Block { uaddr: 0x400, bitset: MATCH_ANY, deadline: None, reason: BlockReason::Futex })
        );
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
    fn deadlock_is_reported_but_timed_waits_wait_for_their_deadline() {
        let (mut t, mut m) = table(2, 2);
        wait(&mut t, &mut m, 0, 0x700, MATCH_ANY);
        t.current = 1;
        // A timed wait of 5 s at 1 GHz: deadline at cycle 5e9.
        m.write_u64(0x800, 5);
        let val = m.read_u32(0x710) as u64;
        assert_eq!(call(&mut t, &mut m, nr::FUTEX, &[0x710, FUTEX_WAIT, val, 0x800]), 0);
        t.release(1);
        // Every thread is blocked, but time will end the timed wait.
        assert_eq!(t.check_progress(), Ok(()));
        assert_eq!(t.next_timer(), Some(5 * NS));
        at(&mut t, 5 * NS - 1);
        t.expire();
        assert!(matches!(t.threads[1].state, State::Blocked(_)));
        at(&mut t, 5 * NS);
        t.expire();
        assert_eq!(t.threads[1].ret, Some(-ETIMEDOUT));
        assert!(matches!(t.threads[1].state, State::Running(_)));
        assert!(!t.waiters.contains_key(&0x710));
        assert_eq!(t.next_timer(), None);
        // Now block it for good: every thread waits without a deadline.
        wait(&mut t, &mut m, 1, 0x720, MATCH_ANY);
        let err = t.check_progress().unwrap_err();
        assert!(err.contains("thread 1000 on futex 0x700") && err.contains("thread 1001 on futex 0x720"), "{err}");
    }

    #[test]
    fn a_timed_wait_woken_in_time_returns_zero_and_its_timer_goes_stale() {
        let (mut t, mut m) = table(2, 2);
        at(&mut t, 100);
        m.write_u64(0x800, 0);
        m.write_u64(0x808, 400); // 400 ns = 400 cycles at 1 GHz
        assert_eq!(sys(&mut t, &mut m, 1, nr::FUTEX, &[0x710, FUTEX_WAIT | 128, 0, 0x800]), 0);
        assert_eq!(t.next_timer(), Some(500));
        at(&mut t, 200);
        assert_eq!(sys(&mut t, &mut m, 0, nr::FUTEX, &[0x710, FUTEX_WAKE, 1]), 1);
        assert!(matches!(t.threads[1].state, State::Running(_)));
        assert_eq!(t.threads[1].ret, None, "woken: the wait returns 0");
        // The thread waits again, untimed: the old timer must not end it.
        assert_eq!(sys(&mut t, &mut m, 1, nr::FUTEX, &[0x710, FUTEX_WAIT, 0, 0]), 0);
        assert_eq!(t.next_timer(), None, "the stale timer is dropped");
        at(&mut t, 600);
        t.expire();
        assert!(matches!(t.threads[1].state, State::Blocked(_)));
        assert_eq!(t.threads[1].futex_timeouts, 0);
    }

    #[test]
    fn absolute_and_invalid_timeouts() {
        let (mut t, mut m) = table(2, 2);
        // 3 GHz: 1000 ns are 3000 cycles; 1 ns rounds up to 3 cycles.
        t.set_now(Now { cycles: 9_000, ns: 3_000, khz: 3_000_000, timed: true });
        t.current = 1;
        m.write_u64(0x800, 0);
        // FUTEX_WAIT_BITSET takes an absolute time: 2000 ns is in the past.
        m.write_u64(0x808, 2_000);
        let wait_bitset = [0x710, FUTEX_WAIT_BITSET | 128, 0, 0x800, 0, MATCH_ANY as u64];
        assert_eq!(call(&mut t, &mut m, nr::FUTEX, &wait_bitset), -ETIMEDOUT);
        // The value is checked first.
        m.write_u32(0x710, 1);
        assert_eq!(call(&mut t, &mut m, nr::FUTEX, &wait_bitset), -EAGAIN);
        m.write_u32(0x710, 0);
        // 4000 ns: 1000 ns from now, 3000 cycles.
        m.write_u64(0x808, 4_000);
        assert_eq!(sys(&mut t, &mut m, 1, nr::FUTEX, &wait_bitset), 0);
        assert_eq!(t.next_timer(), Some(12_000));
        // A relative wait of 1 ns: 3 cycles.
        m.write_u64(0x808, 1);
        assert_eq!(sys(&mut t, &mut m, 0, nr::FUTEX, &[0x720, FUTEX_WAIT, 0, 0x800]), 0);
        assert_eq!(t.next_timer(), Some(9_003));
        // Malformed timespecs are EINVAL, before the value check.
        let mut t2 = ThreadTable::new(1, 0);
        m.write_u64(0x808, NS);
        assert_eq!(call(&mut t2, &mut m, nr::FUTEX, &[0x730, FUTEX_WAIT, 7, 0x800]), -EINVAL);
        m.write_u64(0x800, u64::MAX);
        m.write_u64(0x808, 0);
        assert_eq!(call(&mut t2, &mut m, nr::FUTEX, &[0x730, FUTEX_WAIT, 7, 0x800]), -EINVAL);
    }

    #[test]
    fn sleeps_block_only_the_caller_and_end_on_time() {
        let (mut t, mut m) = table(2, 1);
        at(&mut t, 1_000);
        // nanosleep(250 ns) on the only context: the queued thread runs.
        m.write_u64(0x800, 0);
        m.write_u64(0x808, 250);
        assert_eq!(sys(&mut t, &mut m, 0, nr::NANOSLEEP, &[0x800, 0]), 0);
        assert_eq!(t.contexts[0].thread, Some(1));
        assert!(matches!(t.threads[0].state, State::Blocked(Block { reason: BlockReason::Sleep, .. })));
        assert_eq!(t.next_timer(), Some(1_250));
        at(&mut t, 1_250);
        t.expire();
        assert_eq!(t.threads[0].ret, Some(0), "a sleep that ends returns 0");
        assert_eq!(t.threads[0].state, State::Ready, "the context is busy: queued");
        // clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME) until 2000 ns.
        m.write_u64(0x808, 2_000);
        assert_eq!(sys(&mut t, &mut m, 1, nr::CLOCK_NANOSLEEP, &[1, TIMER_ABSTIME, 0x800, 0]), 0);
        assert_eq!(t.next_timer(), Some(2_000));
        // A time already passed, or a CPU-time clock, returns at once.
        m.write_u64(0x808, 10);
        assert_eq!(sys(&mut t, &mut m, 0, nr::CLOCK_NANOSLEEP, &[0, TIMER_ABSTIME, 0x800, 0]), 0);
        assert_eq!(sys(&mut t, &mut m, 0, nr::CLOCK_NANOSLEEP, &[2, 0, 0x800, 0]), 0);
        assert!(matches!(t.threads[0].state, State::Running(0)));
        assert_eq!(sys(&mut t, &mut m, 0, nr::CLOCK_NANOSLEEP, &[3, 0, 0x800, 0]), -EINVAL);
        let st = t.stats();
        assert_eq!((st.sleeps, st.threads[0].sleeps), (2, 1));
        assert_eq!(st.threads[0].time.sleep, 250);
    }

    #[test]
    fn affinity_is_honoured_and_reported() {
        let (mut t, mut m) = table(1, 4);
        // The main thread pins itself to context 2: it moves there.
        m.write_u64(0x900, 0b100);
        assert_eq!(sys(&mut t, &mut m, 0, nr::SCHED_SETAFFINITY, &[0, 8, 0x900]), 0);
        assert_eq!(t.threads[0].state, State::Running(2));
        assert_eq!(t.contexts[0].thread, None);
        assert_eq!(sys(&mut t, &mut m, 0, nr::SCHED_GETAFFINITY, &[0, 8, 0x910]), 8);
        assert_eq!(m.read_u64(0x910), 0b100);
        // getcpu reports the context.
        assert_eq!(sys(&mut t, &mut m, 0, nr::GETCPU, &[0x920, 0x924, 0]), 0);
        assert_eq!((m.read_u32(0x920), m.read_u32(0x924)), (2, 0));
        // Children inherit the mask: they queue for context 2, never 0, 1, 3.
        t.current = 0;
        let child = call(&mut t, &mut m, nr::CLONE, &[FLAGS, 0, 0, 0, 0]);
        t.spawn.take();
        assert_eq!(child, PID as i64 + 1);
        assert_eq!(t.threads[1].state, State::Ready);
        // Widen the child's mask to context 3 (by thread id): it starts there.
        m.write_u64(0x900, 0b1000);
        assert_eq!(sys(&mut t, &mut m, 0, nr::SCHED_SETAFFINITY, &[child as u64, 8, 0x900]), 0);
        assert_eq!(t.threads[1].state, State::Running(3));
        // Another running thread moves at its next step.
        m.write_u64(0x900, 0b0011);
        assert_eq!(sys(&mut t, &mut m, 0, nr::SCHED_SETAFFINITY, &[child as u64, 8, 0x900]), 0);
        assert!(t.threads[1].must_move);
        assert_eq!(t.preempt(3), Some(1));
        assert_eq!(t.threads[1].state, State::Running(0));
        assert_eq!(t.threads[1].migrations, 1);
        // Errors: no allowed context, unknown thread, short buffer.
        m.write_u64(0x900, 0b1_0000);
        assert_eq!(sys(&mut t, &mut m, 0, nr::SCHED_SETAFFINITY, &[0, 8, 0x900]), -EINVAL);
        assert_eq!(sys(&mut t, &mut m, 0, nr::SCHED_SETAFFINITY, &[PID + 9, 8, 0x900]), -ESRCH);
        assert_eq!(sys(&mut t, &mut m, 0, nr::SCHED_GETAFFINITY, &[0, 4, 0x910]), -EINVAL);
        let st = t.stats();
        assert_eq!(st.threads[0].affinity, [2]);
        assert_eq!(st.threads[1].affinity, [0, 1]);
    }

    #[test]
    fn queued_threads_wait_for_a_context_they_may_use() {
        let (mut t, mut m) = table(1, 2);
        // Two children pinned to context 1 by their parent's mask.
        m.write_u64(0x900, 0b10);
        sys(&mut t, &mut m, 0, nr::SCHED_SETAFFINITY, &[0, 8, 0x900]);
        for _ in 0..2 {
            t.current = 0;
            call(&mut t, &mut m, nr::CLONE, &[FLAGS, 0, 0, 0, 0]);
            t.spawn.take();
        }
        // Back to context 0 only for the main thread.
        m.write_u64(0x900, 0b01);
        sys(&mut t, &mut m, 0, nr::SCHED_SETAFFINITY, &[0, 8, 0x900]);
        assert_eq!(t.threads[0].state, State::Running(0));
        assert_eq!(t.threads[1].state, State::Running(1));
        assert_eq!(t.threads[2].state, State::Ready);
        // The main thread blocks: context 0 stays idle, thread 2 may not use it.
        wait(&mut t, &mut m, 0, 0x100, MATCH_ANY);
        assert_eq!(t.contexts[0].thread, None);
        assert_eq!(t.threads[2].state, State::Ready);
        // Thread 1 exits: thread 2 takes context 1.
        sys(&mut t, &mut m, 1, nr::EXIT, &[0]);
        assert_eq!(t.threads[2].state, State::Running(1));
    }

    #[test]
    fn compact_placement_fills_a_core_first() {
        // Two cores with two hardware threads each: contexts 0..4, context k
        // on core k % 2.
        for (placement, second) in [(ThreadPlacement::Spread, 1), (ThreadPlacement::Compact, 2)] {
            let p = SchedParams { contexts: 4, cores: 2, quantum: 0, placement, os: OsCosts::default() };
            let mut t = ThreadTable::with_params(p);
            let mut m = GuestMemory::new();
            call(&mut t, &mut m, nr::CLONE, &[FLAGS, 0, 0, 0, 0]);
            assert_eq!(t.threads[1].state, State::Running(second), "{placement:?}");
            let st = t.stats();
            assert_eq!(st.placement, placement.name());
            assert_eq!((st.context_stats[3].core, st.context_stats[3].hw_thread), (1, 1));
        }
    }

    #[test]
    fn operating_system_costs_occupy_the_context() {
        let os = OsCosts { syscall_cycles: 0, context_switch_cycles: 40, futex_wake_cycles: 0 };
        let mut t = ThreadTable::with_params(SchedParams { os, ..SchedParams::new(2, 0) });
        let mut m = GuestMemory::new();
        at(&mut t, 1_000);
        // The new thread's dispatch costs its context 40 cycles.
        call(&mut t, &mut m, nr::CLONE, &[FLAGS, 0, 0, 0, 0]);
        assert_eq!(t.threads[1].state, State::Running(1));
        assert!(t.os_busy(1) && !t.os_busy(0));
        assert_eq!(t.next_timer(), Some(1_040));
        t.dispatched.clear();
        at(&mut t, 1_040);
        t.expire();
        assert!(!t.os_busy(1));
        assert_eq!(t.dispatched, [1], "the context is woken");
        // Costs are not charged in functional (untimed) runs.
        t.set_now(Now { cycles: 2_000, ns: 2_000, khz: 1_000_000, timed: false });
        call(&mut t, &mut m, nr::CLONE, &[FLAGS, 0, 0, 0, 0]);
        let st = t.stats();
        assert_eq!((st.os_cycles, st.context_stats[1].os_cycles, st.threads[1].time.os), (40, 40, 40));
    }

    #[test]
    fn per_thread_times_add_up_to_each_lifetime() {
        let (mut t, mut m) = table(1, 1);
        at(&mut t, 0);
        // A child is created at cycle 100 and queued (one context).
        at(&mut t, 100);
        t.current = 0;
        call(&mut t, &mut m, nr::CLONE, &[FLAGS, 0, 0, 0, 0x1008]);
        t.spawn.take();
        // The main thread joins at 300: the child runs.
        at(&mut t, 300);
        m.write_u32(0x1008, PID as u32 + 1);
        assert_eq!(sys(&mut t, &mut m, 0, nr::FUTEX, &[0x1008, FUTEX_WAIT, PID + 1, 0]), 0);
        assert!(matches!(t.threads[0].state, State::Blocked(Block { reason: BlockReason::Join, .. })));
        let snap = t.snapshot();
        assert_eq!(snap.threads[0].blocked, Some(BlockReason::Join));
        assert_eq!(snap.threads[0].futex, Some(0x1008));
        assert_eq!(snap.contexts[0].tid, Some(PID as u32 + 1));
        // The child exits at 1000, waking the main thread.
        at(&mut t, 1_000);
        sys(&mut t, &mut m, 1, nr::EXIT, &[7]);
        at(&mut t, 1_500);
        let st = t.stats();
        let (main, child) = (&st.threads[0], &st.threads[1]);
        assert_eq!(main.time, ThreadTime { running: 300 + 500, join: 700, ..Default::default() });
        assert_eq!(main.futex_wait_cycles, 700);
        assert_eq!(child.time, ThreadTime { ready: 200, running: 700, ..Default::default() });
        assert_eq!((child.created_cycle, child.exit_cycle, child.exit_code), (100, Some(1_000), Some(7)));
        assert_eq!(main.lifetime(), 1_500);
        assert_eq!(child.history, [ThreadRun { ctx: 0, start: 300, end: 1_000 }]);
        assert_eq!(main.history.len(), 2);
        assert_eq!(st.context_stats[0].busy_cycles, 1_500);
        assert_eq!(st.cycles, 1_500);
    }

    #[test]
    fn preempted_time_is_told_apart_from_ready_time() {
        let mut t = ThreadTable::new(1, 10);
        let mut m = GuestMemory::new();
        at(&mut t, 0);
        call(&mut t, &mut m, nr::CLONE, &[FLAGS, 0, 0, 0, 0]);
        t.spawn.take();
        for _ in 0..10 {
            t.after_step(0, 0);
        }
        at(&mut t, 50);
        assert_eq!(t.preempt(0), Some(0));
        at(&mut t, 80);
        let st = t.stats();
        assert_eq!(st.threads[0].time.preempted, 30);
        assert_eq!(st.threads[1].time.ready, 50);
        assert_eq!(st.threads[1].time.running, 30);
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

    /// Functional multithreaded runs (`exec --multithreaded`) run plain
    /// instructions in bursts under one lock; they must behave exactly as one
    /// scheduler step per instruction: the same instructions, output, exit code
    /// and per-thread statistics, with preemption at every quantum and with an
    /// instruction limit that ends inside a burst.
    #[test]
    fn functional_bursts_match_single_steps() {
        use crate::sim::Program;
        let bin = |isa: &str, name: &str| {
            let p = format!("{}/../../examples/bin/{isa}/{name}", env!("CARGO_MANIFEST_DIR"));
            Program::from_file(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
        };
        let stepwise = |fe: Box<dyn Frontend>, max: u64, quantum: u64| {
            let p = Process::new(fe, 1, quantum).unwrap();
            let mut ctx = Process::context(&p, 0);
            let (mut buf, mut n) = (Vec::new(), 0u64);
            while n < max {
                buf.clear();
                if !ctx.step(&mut buf).unwrap() {
                    break;
                }
                if ctx.waiting() {
                    if !lock(&p).advance_idle() {
                        break;
                    }
                    continue;
                }
                n += 1;
            }
            (n, p)
        };
        for isa in ["riscv", "x86"] {
            for name in ["mt-counter", "mt-prodcons", "mt-pthreads", "par-locks"] {
                for (max, quantum) in [(u64::MAX, 1_000), (u64::MAX, 37), (60_001, 0)] {
                    let prog = bin(isa, name);
                    let fe = || prog.frontend_io(&["prog".to_string()], &Default::default(), false).unwrap().0;
                    let (na, pa) = run_functional(fe(), max, quantum).unwrap();
                    let (nb, pb) = stepwise(fe(), max, quantum);
                    let (mut a, mut b) = (lock(&pa), lock(&pb));
                    let what = format!("{isa}/{name} max {max} quantum {quantum}");
                    assert_eq!(na, nb, "{what}: instructions");
                    assert_eq!(a.output(), b.output(), "{what}: output");
                    assert_eq!(a.exit_code(), b.exit_code(), "{what}: exit code");
                    assert_eq!(a.stats(), b.stats(), "{what}: statistics");
                }
            }
        }
    }
}
