//! Statistics, scheduler settings and live snapshots of a multithreaded
//! process ([`crate::threads`]).
//!
//! Everything here is plain data with serde defaults, so older JSON results
//! still load. Times are core cycles of the process's clock
//! ([`crate::guest_time`]): the simulated cycle in a timing run, one cycle
//! per instruction (plus the time every thread spent asleep) in a functional
//! run.

use serde::{Deserialize, Serialize};

/// Where the scheduler puts a thread that becomes runnable when several
/// hardware contexts are idle (`sim.thread_placement`). It matters only with
/// more than one hardware context per core.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThreadPlacement {
    /// One thread per core first, then the second hardware context of each
    /// core, and so on (the lowest-numbered idle context).
    #[default]
    Spread,
    /// Fill every hardware context of a core before using the next core.
    Compact,
}

impl ThreadPlacement {
    pub fn name(self) -> &'static str {
        match self {
            ThreadPlacement::Spread => "spread",
            ThreadPlacement::Compact => "compact",
        }
    }
}

/// Operating-system costs charged to the hardware contexts of a
/// multithreaded process in timing runs (`sim.os`). All zero by default:
/// the kernel then takes no time, as in earlier versions.
///
/// While a context pays a cost it fetches nothing (the thread is in the
/// kernel); the cycles are reported as `os_cycles` of the context and of the
/// thread they were charged for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OsCosts {
    /// Cycles every system call takes in the kernel.
    pub syscall_cycles: u64,
    /// Cycles to put a thread on a hardware context (saving and restoring
    /// registers, scheduler work), charged to that context before the thread
    /// runs.
    pub context_switch_cycles: u64,
    /// Extra cycles per thread a futex wake (or a thread exit) wakes, charged
    /// to the waking thread's context.
    pub futex_wake_cycles: u64,
}

impl OsCosts {
    /// Largest accepted cost (cycles).
    pub const MAX: u64 = 1_000_000_000;

    pub fn is_zero(&self) -> bool {
        self.syscall_cycles == 0 && self.context_switch_cycles == 0 && self.futex_wake_cycles == 0
    }
}

/// Why a thread is blocked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BlockReason {
    /// A futex wait (mutexes, condition variables, barriers, semaphores).
    Futex,
    /// A futex wait on another thread's child-tid word: `pthread_join`.
    Join,
    /// `nanosleep` or `clock_nanosleep`.
    Sleep,
}

/// The state of a software thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThreadState {
    /// On a hardware context.
    Running,
    /// Runnable, waiting in the ready queue for a context.
    #[default]
    Ready,
    /// Blocked (see [`BlockReason`]).
    Blocked,
    /// Ended (`exit`).
    Exited,
}

/// Cycles a thread spent in each state. Their sum is the thread's lifetime
/// (from its creation to its exit or the end of the run).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ThreadTime {
    /// On a hardware context, including the operating-system cycles charged
    /// for the thread (`os`).
    pub running: u64,
    /// Runnable in the ready queue after being created, woken or yielding.
    pub ready: u64,
    /// Runnable in the ready queue after being preempted (quantum expired)
    /// or moved off a context its affinity no longer allows.
    pub preempted: u64,
    /// Blocked in futex waits, `pthread_join` excluded.
    pub futex: u64,
    /// Blocked in `pthread_join` (a futex wait on another thread's exit).
    pub join: u64,
    /// Asleep in `nanosleep` or `clock_nanosleep`.
    pub sleep: u64,
    /// Operating-system cycles charged for the thread (`sim.os`; part of
    /// `running`).
    pub os: u64,
}

/// One stay of a thread on a hardware context.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ThreadRun {
    /// Hardware context (see [`HwContextStats`] for its core).
    pub ctx: u32,
    pub start: u64,
    pub end: u64,
}

/// Most recent runs kept per thread in [`SwThreadStats::history`].
pub const HISTORY_RUNS: usize = 64;

/// Statistics of a multithreaded process (`sim.multithreaded`).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ThreadingStats {
    /// Hardware contexts the threads were scheduled on.
    pub contexts: u32,
    /// Cores the contexts belong to (context `k` is hardware thread
    /// `k / cores` of core `k % cores`).
    pub cores: u32,
    /// `sim.thread_quantum` (instructions; 0 = no preemption).
    pub quantum: u64,
    /// `sim.thread_placement`.
    pub placement: String,
    /// The process clock when the statistics were taken (cycles).
    pub cycles: u64,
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
    /// Timed futex waits that expired (`-ETIMEDOUT`).
    pub futex_timeouts: u64,
    /// Sleeps (`nanosleep`, `clock_nanosleep`) that blocked.
    pub sleeps: u64,
    /// Operating-system cycles charged over all contexts (`sim.os`).
    pub os_cycles: u64,
    /// LR reservations broken by another thread's store.
    pub reservation_breaks: u64,
    /// Instructions executed on each hardware context.
    pub context_insts: Vec<u64>,
    /// Each hardware context, by context number.
    pub context_stats: Vec<HwContextStats>,
    pub threads: Vec<SwThreadStats>,
}

impl ThreadingStats {
    /// The thread with Linux thread id `tid`.
    pub fn thread(&self, tid: u32) -> Option<&SwThreadStats> {
        self.threads.iter().find(|t| t.tid == tid)
    }
}

/// One hardware context of a multithreaded run.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct HwContextStats {
    /// Context number (the CPU number the program sees).
    pub ctx: u32,
    pub core: u32,
    /// Hardware thread of the core.
    pub hw_thread: u32,
    pub insts: u64,
    /// Cycles the context had a thread (running or paying `os` cycles).
    pub busy_cycles: u64,
    /// Operating-system cycles charged to the context (`sim.os`).
    pub os_cycles: u64,
    /// Threads put on the context.
    pub dispatches: u64,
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
    /// `sched_yield` calls that gave the context to another thread.
    pub yields: u64,
    pub futex_waits: u64,
    /// Timed futex waits of the thread that expired.
    pub futex_timeouts: u64,
    /// Cycles blocked in futex waits, `pthread_join` included
    /// (`time.futex + time.join`).
    pub futex_wait_cycles: u64,
    pub sleeps: u64,
    /// Cycles by state.
    pub time: ThreadTime,
    /// The process clock at the thread's creation and exit (cycles).
    pub created_cycle: u64,
    pub exit_cycle: Option<u64>,
    /// Cycles run on each hardware context (by context number; trailing
    /// contexts the thread never used may be missing).
    pub context_cycles: Vec<u64>,
    /// The thread's last [`HISTORY_RUNS`] stays on a context, oldest first.
    pub history: Vec<ThreadRun>,
    /// Hardware contexts the thread may run on (`sched_setaffinity`).
    pub affinity: Vec<u32>,
    /// Code passed to `exit` (None if the process ended first).
    pub exit_code: Option<i64>,
}

impl SwThreadStats {
    /// Cycles from creation to exit, or to when the statistics were taken.
    pub fn lifetime(&self) -> u64 {
        let t = &self.time;
        t.running + t.ready + t.preempted + t.futex + t.join + t.sleep
    }

    /// Instructions per cycle while on a context.
    pub fn ipc(&self) -> f64 {
        if self.time.running == 0 {
            0.0
        } else {
            self.insts as f64 / self.time.running as f64
        }
    }
}

/// Live view of a multithreaded process for user interfaces
/// ([`crate::sim::Simulation::thread_snapshot`]): every hardware context
/// with the thread on it, and every thread with its state.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ThreadSnapshot {
    /// The process clock (cycles).
    pub cycle: u64,
    /// Whether the program runs as one multithreaded process. Without
    /// `sim.multithreaded` every hardware context runs its own copy of the
    /// program, shown as one thread per context.
    pub multithreaded: bool,
    pub contexts: Vec<HwContextSnapshot>,
    pub threads: Vec<SwThreadSnapshot>,
}

/// A hardware context in a [`ThreadSnapshot`].
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct HwContextSnapshot {
    pub ctx: u32,
    pub core: u32,
    pub hw_thread: u32,
    /// The thread on the context (`None` while idle).
    pub tid: Option<u32>,
    /// Program counter of the next instruction the thread executes
    /// (functional execution runs at fetch, ahead of commit).
    pub pc: Option<u64>,
    /// The context pays operating-system cycles until this cycle.
    pub os_busy_until: Option<u64>,
    pub insts: u64,
    /// Instructions the current thread has run since it was put on the
    /// context (the quantum counts these).
    pub slice_insts: u64,
}

/// A software thread in a [`ThreadSnapshot`].
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SwThreadSnapshot {
    pub tid: u32,
    pub state: ThreadState,
    /// The context it runs on (state `running`).
    pub ctx: Option<u32>,
    /// The context it last ran on.
    pub last_ctx: Option<u32>,
    /// Program counter of its next instruction.
    pub pc: u64,
    pub insts: u64,
    /// Why it is blocked (state `blocked`).
    pub blocked: Option<BlockReason>,
    /// The futex word it waits on (futex and join waits).
    pub futex: Option<u64>,
    /// When a timed wait or a sleep ends (cycles).
    pub wake_at: Option<u64>,
    /// Hardware contexts it may run on.
    pub affinity: Vec<u32>,
}
