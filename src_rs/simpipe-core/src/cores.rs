//! A live, inspectable view of the CPU cores and their threads.
//!
//! [`crate::sim::Simulation::cores_snapshot`] returns a [`CoresSnapshot`]:
//! for every core its model, progress, the program counters of its hardware
//! threads, the occupancy of its window structures, the oldest instructions
//! in flight and what holds them, the current stall reason, branch and cache
//! behaviour and a short history over recent sampling intervals; for a
//! multithreaded process (`sim.multithreaded`) also every software thread
//! with its state and placement.
//!
//! # Cost
//!
//! The snapshot is built only when asked for, from state the models keep
//! anyway: nothing is recorded on the simulation's hot path to support it.
//! The one exception is the per-core history, a few numbers appended per
//! core at each sampling interval (`sim.sample_interval`, off by default
//! outside the GUI). Building a snapshot reads the window heads, the cache
//! counters and up to [`CoresQuery::trail`] pipeline records per hardware
//! thread, and disassembles a handful of instructions, so it costs
//! microseconds per core: polling it 30 times per second does not slow a
//! simulation measurably.
//!
//! # Program counters
//!
//! The frontends are functional-first: a thread's architectural PC
//! ([`HwContextSnapshot::pc`]) is the next instruction to *execute*, which
//! runs ahead of commit by the instructions in flight. The oldest
//! instruction not yet committed is [`HwContextSnapshot::commit_pc`] (the
//! head of the reorder buffer, or the head of an in-order thread's queue),
//! and the last instructions that did commit are [`HwContextSnapshot::recent_pcs`]
//! (from the pipeline recorder, when `sim.pipeview_capacity` is set).
//!
//! # Extending
//!
//! The types are plain serde structures with `#[serde(default)]`, so fields
//! can be added without breaking older JSON. The state enums carry an
//! `Other` variant that unknown names deserialize to. A core model adds its
//! hardware threads as more entries of [`CoreSnapshot::contexts`] (one per
//! thread context: an SMT out-of-order core lists each of its threads, and
//! [`WindowInst::context`] says which one an instruction belongs to); the
//! per-model inspection lives next to each model (`cpu/ooo/inspect.rs`,
//! `cpu/inorder/inspect.rs`) and the process view in `threads/inspect.rs`.

use serde::{Deserialize, Serialize};

use crate::energy::EnergyReport;
use crate::types::{Addr, Cycle};

/// What a snapshot includes beyond the always-present fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoresQuery {
    /// Oldest in-flight instructions listed per core ([`CoreSnapshot::window`]).
    pub window: usize,
    /// Recently committed PCs per hardware thread ([`HwContextSnapshot::recent_pcs`]).
    pub trail: usize,
    /// Read each thread's stack and thread pointers (one register-file
    /// read per live thread).
    pub registers: bool,
}

impl Default for CoresQuery {
    fn default() -> Self {
        CoresQuery { window: 8, trail: 16, registers: true }
    }
}

/// Most samples kept in [`CoreSnapshot::history`] (the oldest are dropped).
pub const HISTORY_LEN: usize = 120;

/// All cores and threads of a CPU simulation at one instant.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CoresSnapshot {
    /// The simulation's cycle: the next cycle to simulate.
    pub cycle: Cycle,
    /// `riscv` or `x86`.
    pub isa: String,
    /// `ooo` or `inorder`: the model of every core.
    pub model: String,
    /// One process whose threads run on every hardware context.
    pub multithreaded: bool,
    /// The simulation has finished (or stopped).
    pub done: bool,
    /// Core clock (GHz), to turn cycles into time.
    pub freq_ghz: f64,
    /// The current sample interval (`sim.sample_interval`, doubled whenever
    /// the series reached `sim.max_samples`): the spacing of the latest
    /// [`CoreSnapshot::history`] entries (0 = no history).
    pub sample_interval: u64,
    pub cores: Vec<CoreSnapshot>,
    /// Caches shared by several cores (an L3 or its slices).
    pub shared_caches: Vec<CacheSnapshot>,
    /// The process (with `sim.multithreaded`).
    pub process: Option<ProcessSnapshot>,
}

/// The micro-architecture of a core.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoreModelKind {
    #[default]
    Ooo,
    #[serde(rename = "inorder")]
    InOrder,
    #[serde(other)]
    Other,
}

impl CoreModelKind {
    pub fn name(self) -> &'static str {
        match self {
            CoreModelKind::Ooo => "out-of-order",
            CoreModelKind::InOrder => "in-order",
            CoreModelKind::Other => "other",
        }
    }
}

/// One core.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CoreSnapshot {
    pub core: u32,
    pub model: CoreModelKind,
    /// Instructions the core can commit per cycle (commit width, or issue
    /// width of an in-order core): the scale of its IPC.
    pub width: u32,
    /// The core has finished (every thread exited and the window drained).
    pub done: bool,
    /// Cycles of the core: the simulation's cycle, or its finishing cycle.
    pub cycles: Cycle,
    /// Committed instructions and micro-ops (all its hardware threads).
    pub insts: u64,
    pub uops: u64,
    /// Instructions per cycle over the whole run.
    pub ipc: f64,
    /// Instructions per cycle over the last sampling interval (`None`
    /// without `sim.sample_interval` or before the first sample).
    pub ipc_recent: Option<f64>,
    /// Cycle of the last commit.
    pub last_commit: Cycle,
    /// Window structures: (name, entries in use, capacity). Out-of-order:
    /// `rob`, `iq`, `lq`, `sq`, `sb` (store buffer), `fetch` (fetch
    /// buffer), `int_regs`, `fp_regs`; in-order: `fetch` (fetch queues),
    /// `inflight` (issued, not yet complete) and `sb`.
    pub occupancy: Vec<Occupancy>,
    /// The oldest instructions in flight, oldest first, with their state
    /// (at most [`CoresQuery::window`]).
    pub window: Vec<WindowInst>,
    /// Why the core is not committing at full width right now.
    pub stall: Stall,
    /// Branch mispredictions per 1000 instructions, and the predictor's
    /// accuracy, so far.
    pub branch_mpki: f64,
    pub branch_accuracy: f64,
    /// The core's private caches (L1I, L1D, a private L2).
    pub caches: Vec<CacheSnapshot>,
    /// Energy of the core and its private caches so far (J), when the
    /// snapshot was given an energy report ([`CoresSnapshot::attach_energy`]).
    pub energy_j: Option<f64>,
    /// Its hardware thread contexts.
    pub contexts: Vec<HwContextSnapshot>,
    /// Recent sampling intervals, oldest first (at most [`HISTORY_LEN`]).
    pub history: Vec<CoreSample>,
}

impl CoreSnapshot {
    /// Occupancy of the structure `name`, if the core has one.
    pub fn occ(&self, name: &str) -> Option<&Occupancy> {
        self.occupancy.iter().find(|o| o.name == name)
    }

    /// The private cache whose name starts with `prefix` (`l1d`, `l2`, ...).
    pub fn cache(&self, prefix: &str) -> Option<&CacheSnapshot> {
        self.caches.iter().find(|c| c.name.starts_with(prefix))
    }
}

/// Entries of a structure in use against its capacity.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Occupancy {
    pub name: String,
    pub used: u32,
    pub capacity: u32,
}

impl HwContextSnapshot {
    /// The entries this context holds of structure `name` (SMT cores).
    pub fn occ(&self, name: &str) -> Option<&Occupancy> {
        self.occupancy.iter().find(|o| o.name == name)
    }
}

impl Occupancy {
    pub fn new(name: &str, used: usize, capacity: usize) -> Self {
        Occupancy { name: name.into(), used: used as u32, capacity: capacity as u32 }
    }
    /// `used / capacity` in [0, 1] (0 for a structure of no capacity).
    pub fn frac(&self) -> f64 {
        if self.capacity == 0 {
            0.0
        } else {
            (self.used as f64 / self.capacity as f64).min(1.0)
        }
    }
}

/// A cache level of the hierarchy as seen by memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemLevel {
    #[default]
    L1,
    L2,
    /// The last-level cache (L3) or deeper.
    L3,
    Dram,
    /// Waiting for the store buffer (a free entry or a drain).
    StoreBuffer,
    #[serde(other)]
    Other,
}

impl MemLevel {
    /// From a top-down memory level (`cpu::mem_level`: 0 = L1 .. 3 = DRAM).
    pub(crate) fn from_topdown(l: usize) -> Self {
        match l {
            0 => MemLevel::L1,
            1 => MemLevel::L2,
            2 => MemLevel::L3,
            3 => MemLevel::Dram,
            _ => MemLevel::StoreBuffer,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            MemLevel::L1 => "L1",
            MemLevel::L2 => "L2",
            MemLevel::L3 => "L3",
            MemLevel::Dram => "DRAM",
            MemLevel::StoreBuffer => "store buffer",
            MemLevel::Other => "memory",
        }
    }
}

/// Where an in-flight instruction is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstState {
    /// Fetched and decoded, not yet issued (in-order queue head).
    Queued,
    /// Waiting for source operands from older instructions.
    #[default]
    WaitingOperands,
    /// Operands ready; waiting for an issue slot, a functional unit, an
    /// older store (memory dependence) or the head of the window.
    ReadyToIssue,
    /// In a functional unit.
    Executing,
    /// A load (or atomic) waiting for data from [`WindowInst::level`].
    WaitingMemory,
    /// Done; waiting to commit in program order.
    ReadyToCommit,
    /// Must execute alone: waiting for the window (or the store buffer) to drain.
    Serializing,
    #[serde(other)]
    Other,
}

impl InstState {
    pub fn name(self) -> &'static str {
        match self {
            InstState::Queued => "queued",
            InstState::WaitingOperands => "waiting for operands",
            InstState::ReadyToIssue => "ready to issue",
            InstState::Executing => "executing",
            InstState::WaitingMemory => "waiting on memory",
            InstState::ReadyToCommit => "ready to commit",
            InstState::Serializing => "serializing",
            InstState::Other => "in flight",
        }
    }
}

/// One in-flight instruction (micro-op) of a core's window.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct WindowInst {
    pub pc: Addr,
    pub disasm: String,
    /// Operation class (`int_alu`, `load`, ...).
    pub class: String,
    /// Index of the hardware thread context (in [`CoreSnapshot::contexts`]).
    pub context: u32,
    pub state: InstState,
    /// For [`InstState::WaitingMemory`]: the level serving it.
    pub level: Option<MemLevel>,
    /// The cycle it completes (executing or waiting on memory), or its
    /// operands are ready (if known).
    pub until: Option<Cycle>,
    /// Cycle it entered the window (renamed, or fetched in-order).
    pub since: Cycle,
    /// Unissued older instructions it still waits for.
    pub waiting_on: u8,
    /// On the wrong path of a mispredicted branch (it will be squashed).
    pub wrong_path: bool,
    /// Why it has not moved on, in words.
    pub why: String,
}

/// Top-down class of the current stall.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StallKind {
    /// Committing (or renaming) at full width: no stall.
    #[default]
    Retiring,
    /// The front end delivered no instructions (I-cache, fetch bandwidth).
    Frontend,
    /// Recovering from a mispredicted branch or a squash.
    BadSpeculation,
    /// The oldest instruction waits on the memory hierarchy.
    Memory,
    /// Core resources: dependencies, functional units, a full structure.
    Core,
    /// A serializing instruction waits for the window to drain.
    Serialize,
    /// No thread to run (an idle hardware context).
    Idle,
    /// The core has finished.
    Done,
    #[serde(other)]
    Other,
}

impl StallKind {
    pub fn name(self) -> &'static str {
        match self {
            StallKind::Retiring => "Retiring",
            StallKind::Frontend => "Front end",
            StallKind::BadSpeculation => "Bad speculation",
            StallKind::Memory => "Memory",
            StallKind::Core => "Core bound",
            StallKind::Serialize => "Serializing",
            StallKind::Idle => "Idle",
            StallKind::Done => "Done",
            StallKind::Other => "Stalled",
        }
    }
}

/// The current stall of a core: its class and a short explanation.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Stall {
    pub kind: StallKind,
    /// For [`StallKind::Memory`]: the level the oldest instruction waits on.
    pub level: Option<MemLevel>,
    /// The structure that blocked dispatch last cycle (`rob`, `iq`, `lq`,
    /// `sq`, `int_regs`, `fp_regs`, `vec_regs`), if any.
    pub structure: Option<String>,
    /// One line, for example "ROB full: oldest load waits on DRAM".
    pub detail: String,
}

/// Counters of one cache so far.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CacheSnapshot {
    /// Its configured name (`l1d.2`, `l2`, `l3.1`, ...).
    pub name: String,
    pub accesses: u64,
    pub misses: u64,
    pub miss_rate: f64,
    /// Misses per 1000 instructions of its core (of all cores if shared).
    pub mpki: f64,
}

/// The state of a hardware or software thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThreadState {
    /// Executing on a hardware context.
    Running,
    /// Runnable, waiting for a free hardware context.
    Ready,
    /// Waiting on a futex (see the `futex` address).
    Blocked,
    /// Waiting for time to pass (sleep, timed wait).
    Sleeping,
    /// Finished.
    Exited,
    /// A hardware context with no thread to run.
    #[default]
    Idle,
    #[serde(other)]
    Other,
}

impl ThreadState {
    pub fn name(self) -> &'static str {
        match self {
            ThreadState::Running => "running",
            ThreadState::Ready => "ready",
            ThreadState::Blocked => "blocked",
            ThreadState::Sleeping => "sleeping",
            ThreadState::Exited => "exited",
            ThreadState::Idle => "idle",
            ThreadState::Other => "other",
        }
    }
}

/// A hardware thread context of a core.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct HwContextSnapshot {
    /// Machine-wide context number (`threads.rs` numbering: hardware
    /// thread `k / cores` of core `k % cores`).
    pub context: u32,
    /// Index of the hardware thread within its core.
    pub hw_thread: u32,
    /// The hardware thread's id in the run (pipeline records, statistics).
    pub tid: u32,
    /// The software thread on it (multithreaded process), by its Linux tid.
    pub guest_tid: Option<u32>,
    pub state: ThreadState,
    /// Blocked threads: the futex address.
    pub futex: Option<Addr>,
    /// The next instruction to execute (functional PC, ahead of commit).
    pub pc: Addr,
    /// The oldest instruction of this context not yet committed.
    pub commit_pc: Option<Addr>,
    /// Disassembly of `commit_pc` (or of `pc` with nothing in flight).
    pub disasm: String,
    /// Instructions this context has committed.
    pub insts: u64,
    /// Its IPC over the core's cycles.
    pub ipc: f64,
    /// The last committed instructions' PCs, oldest first (needs
    /// `sim.pipeview_capacity`).
    pub recent_pcs: Vec<Addr>,
    /// Stack and thread pointers (`sp`/`tp` on RISC-V, `rsp`/`fs_base` on x86).
    pub sp: Option<u64>,
    pub tls: Option<u64>,
    /// Simultaneously multithreaded out-of-order cores: the entries this
    /// thread holds (`rob`, `iq`, `lq`, `sq`, `sb`, `fetch`) against what it
    /// may fill, its share of a partitioned structure or the whole pool of
    /// a shared one. Empty for single-threaded and in-order cores.
    pub occupancy: Vec<Occupancy>,
    /// The structures split into per-thread shares (`ooo.smt`), by the
    /// names above (`regs` for the renaming registers).
    pub partitioned: Vec<String>,
}

/// A core's state at the end of a sampling interval.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CoreSample {
    pub cycle: Cycle,
    /// Committed instructions so far.
    pub insts: u64,
    /// IPC over the interval that ended here.
    pub ipc: f64,
    /// Occupancy at the sample, as fractions of capacity: the window (the
    /// ROB, or an in-order core's operations in flight against issue width
    /// x execute stages), the queue (issue queue, or the fetch queues) and
    /// memory (load and store queues, or the store buffer).
    pub window: f32,
    pub queue: f32,
    pub mem: f32,
}

/// A software thread of a multithreaded process.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct GuestThreadSnapshot {
    /// Linux thread id (the main thread's is the process id).
    pub tid: u32,
    pub state: ThreadState,
    /// The hardware context and core it runs on (running threads).
    pub context: Option<u32>,
    pub core: Option<u32>,
    /// The context and core it last ran on.
    pub last_context: Option<u32>,
    pub last_core: Option<u32>,
    /// Blocked threads: the futex address, and whether the wait has a timeout.
    pub futex: Option<Addr>,
    pub timed_wait: bool,
    /// Its next instruction (functional PC).
    pub pc: Addr,
    pub insts: u64,
    pub dispatches: u64,
    pub migrations: u64,
    pub preemptions: u64,
    pub futex_waits: u64,
    pub exit_code: Option<i64>,
    pub sp: Option<u64>,
    pub tls: Option<u64>,
    /// Why a blocked or sleeping thread waits (futex, join or sleep).
    pub reason: Option<crate::threads::BlockReason>,
    /// When its timed wait or sleep ends (process-clock cycles).
    pub wake_at: Option<u64>,
}

/// A multithreaded process (`sim.multithreaded`).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ProcessSnapshot {
    pub threads: Vec<GuestThreadSnapshot>,
    /// Hardware contexts its threads are scheduled on.
    pub contexts: u32,
    /// Threads in the ready queue, in queue order (tids).
    pub ready_queue: Vec<u32>,
    pub context_switches: u64,
    pub preemptions: u64,
    pub migrations: u64,
    pub futex_waits: u64,
    pub futex_wakeups: u64,
    pub reservation_breaks: u64,
    /// The process has ended (exit code).
    pub exit_code: Option<i64>,
    /// Coherence traffic between the cores' private caches so far.
    pub coherence: Option<CoherenceSummary>,
}

impl ProcessSnapshot {
    /// Threads in `state`.
    pub fn count(&self, state: ThreadState) -> usize {
        self.threads.iter().filter(|t| t.state == state).count()
    }
}

/// Totals of the coherence directory.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CoherenceSummary {
    pub protocol: String,
    pub c2c_transfers: u64,
    pub invalidations: u64,
    pub upgrades: u64,
    pub coherence_misses: u64,
    pub true_sharing_misses: u64,
    pub false_sharing_misses: u64,
}

impl CoresSnapshot {
    /// Hardware contexts of every core, in core order.
    pub fn contexts(&self) -> impl Iterator<Item = (&CoreSnapshot, &HwContextSnapshot)> {
        self.cores.iter().flat_map(|c| c.contexts.iter().map(move |h| (c, h)))
    }

    /// Fill in [`CoreSnapshot::energy_j`] from an energy report of the
    /// same run (`SimStats::energy`): each core gets its pipeline
    /// structures and its private caches; the DRAM and shared caches belong
    /// to no core.
    pub fn attach_energy(&mut self, e: &EnergyReport) {
        let multi = self.cores.len() > 1;
        let shared: Vec<&str> = self.shared_caches.iter().map(|c| c.name.as_str()).collect();
        for core in self.cores.iter_mut() {
            let sfx = format!(".{}", core.core);
            let private: Vec<&str> = core.caches.iter().map(|c| c.name.as_str()).collect();
            let j: f64 = e
                .components
                .iter()
                .filter(|c| c.name != "dram" && !shared.contains(&c.name.as_str()))
                .filter(|c| private.contains(&c.name.as_str()) || if multi { c.name.ends_with(&sfx) } else { true })
                .map(|c| c.total_j())
                .sum();
            core.energy_j = Some(j);
        }
    }

    /// A text table of the cores (and the process's threads).
    pub fn report(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let _ = writeln!(
            s,
            "Cores at cycle {} ({} {}, {} core{}{})",
            self.cycle,
            self.isa,
            self.model,
            self.cores.len(),
            if self.cores.len() == 1 { "" } else { "s" },
            if self.multithreaded { ", multithreaded" } else { "" }
        );
        let _ = writeln!(
            s,
            "  {:>4}  {:>12}  {:>6}  {:>8}  {:>7}  {:>9}  {:<15}  hardware threads",
            "core", "insts", "ipc", "br mpki", "l1d mr", "energy", "stall"
        );
        for c in &self.cores {
            let l1d = c.cache("l1d").map(|x| format!("{:.2}%", x.miss_rate * 100.0)).unwrap_or_else(|| "-".into());
            let energy = c.energy_j.map(|j| format!("{:.3} mJ", j * 1e3)).unwrap_or_else(|| "-".into());
            let ctx: Vec<String> = c
                .contexts
                .iter()
                .map(|h| {
                    let who = h.guest_tid.map(|t| format!("tid {t} ")).unwrap_or_default();
                    let live = h.state != ThreadState::Exited && h.pc != 0;
                    match h.commit_pc.or(live.then_some(h.pc)) {
                        Some(pc) => format!("{who}{} @{pc:#x}", h.state.name()),
                        None => format!("{who}{}", h.state.name()),
                    }
                })
                .collect();
            let _ = writeln!(
                s,
                "  {:>4}  {:>12}  {:>6.3}  {:>8.2}  {:>7}  {:>9}  {:<15}  {}",
                c.core,
                c.insts,
                c.ipc,
                c.branch_mpki,
                l1d,
                energy,
                c.stall.kind.name(),
                ctx.join(", ")
            );
        }
        if let Some(p) = &self.process {
            let _ = writeln!(
                s,
                "Threads: {} ({} running, {} ready, {} blocked, {} exited); {} context switches, {} migrations, {} futex waits",
                p.threads.len(),
                p.count(ThreadState::Running),
                p.count(ThreadState::Ready),
                p.count(ThreadState::Blocked) + p.count(ThreadState::Sleeping),
                p.count(ThreadState::Exited),
                p.context_switches,
                p.migrations,
                p.futex_waits
            );
            for t in &p.threads {
                let place = match (t.core, t.last_core) {
                    (Some(c), _) => format!("core {c}"),
                    (None, Some(c)) => format!("last core {c}"),
                    _ => "-".into(),
                };
                let extra = t.futex.map(|a| format!(" futex {a:#x}")).unwrap_or_default();
                let _ = writeln!(
                    s,
                    "  tid {:>6}  {:<8}  {:<12}  {:>12} insts  pc {:#x}{}",
                    t.tid,
                    t.state.name(),
                    place,
                    t.insts,
                    t.pc,
                    extra
                );
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_states_deserialize_to_other() {
        let t: ThreadState = serde_json::from_str("\"hibernating\"").unwrap();
        assert_eq!(t, ThreadState::Other);
        let s: InstState = serde_json::from_str("\"teleporting\"").unwrap();
        assert_eq!(s, InstState::Other);
        let k: StallKind = serde_json::from_str("\"cosmic_rays\"").unwrap();
        assert_eq!(k, StallKind::Other);
        let m: CoreModelKind = serde_json::from_str("\"inorder\"").unwrap();
        assert_eq!(m, CoreModelKind::InOrder);
    }

    #[test]
    fn older_json_with_missing_fields_still_loads() {
        let s: CoresSnapshot = serde_json::from_str(r#"{"cycle": 5, "cores": [{"core": 1}]}"#).unwrap();
        assert_eq!(s.cycle, 5);
        assert_eq!(s.cores[0].core, 1);
        assert!(s.cores[0].contexts.is_empty());
        let round: CoresSnapshot = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(round, s);
    }

    #[test]
    fn occupancy_fraction_is_clamped() {
        assert_eq!(Occupancy::new("rob", 3, 0).frac(), 0.0);
        assert_eq!(Occupancy::new("rob", 64, 128).frac(), 0.5);
        assert_eq!(Occupancy::new("sb", 9, 8).frac(), 1.0);
    }

    #[test]
    fn energy_goes_to_the_core_that_spent_it() {
        use crate::energy::EnergyComponent;
        let comp = |n: &str, j: f64| EnergyComponent { name: n.into(), dynamic_j: j, static_j: 0.0 };
        let mut s = CoresSnapshot {
            cores: (0..2)
                .map(|k| CoreSnapshot {
                    core: k,
                    caches: vec![CacheSnapshot { name: format!("l1d.{k}"), ..Default::default() }],
                    ..Default::default()
                })
                .collect(),
            shared_caches: vec![CacheSnapshot { name: "l3.1".into(), ..Default::default() }],
            ..Default::default()
        };
        let e = EnergyReport {
            components: vec![
                comp("fetch.0", 1.0),
                comp("fetch.1", 2.0),
                comp("l1d.0", 4.0),
                comp("l1d.1", 8.0),
                comp("l3.1", 16.0),
                comp("dram", 32.0),
            ],
            ..Default::default()
        };
        s.attach_energy(&e);
        assert_eq!(s.cores[0].energy_j, Some(5.0));
        assert_eq!(s.cores[1].energy_j, Some(10.0));
    }
}
