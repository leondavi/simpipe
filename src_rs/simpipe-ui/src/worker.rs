//! Background simulation worker. The UI thread never touches a
//! `Simulation` directly: it sends [`Cmd`]s and receives [`Event`]s.

use std::collections::BTreeMap;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use simpipe_core::config::SimConfig;
use simpipe_core::gpu::plan::{PlanBuffer, PlanFile};
use simpipe_core::gpu::stream::{CommandState, CommandTiming, LinkStats, PlanRun, PlanScratch};
use simpipe_core::gpu::{Gpu, GpuConfig, GpuCoresSnapshot, LaunchRun, LaunchStats};
use simpipe_core::isa::RegValue;
use simpipe_core::pipeview::PipeRecord;
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;

/// What to simulate on the CPU.
#[derive(Clone, Debug)]
pub enum Source {
    Program { prog: Program, name: String, args: Vec<String>, io: RunSpec },
    Trace { path: String },
}

/// What a program reads besides its arguments: a standard-input file,
/// environment entries and host files or folders it can open (the CLI's
/// `--stdin`, `--env`, `--file` and `--mount`). The host files are read
/// when the program loads, never written.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RunSpec {
    pub stdin: Option<std::path::PathBuf>,
    /// `KEY=VALUE` entries (they extend PATH, HOME and LANG).
    pub env: Vec<String>,
    /// (guest path, host file or folder); a folder maps recursively.
    pub files: Vec<(String, std::path::PathBuf)>,
}

impl RunSpec {
    pub fn is_empty(&self) -> bool {
        self.stdin.is_none() && self.env.is_empty() && self.files.is_empty()
    }

    /// Read the host files into the engine's run inputs.
    pub fn build(&self) -> Result<simpipe_core::sim::RunIo, String> {
        for kv in &self.env {
            if !kv.contains('=') || kv.starts_with('=') {
                return Err(format!("environment entry `{kv}` is not KEY=VALUE"));
            }
        }
        let read = |p: &std::path::Path| {
            simpipe_core::hostpath::read_input(p, simpipe_core::hostpath::MAX_PROGRAM_BYTES)
                .map_err(|e| format!("{}: {e}", p.display()))
        };
        let stdin = match &self.stdin {
            Some(p) => read(p)?,
            None => Vec::new(),
        };
        let mut files = Vec::new();
        for (guest, host) in &self.files {
            if !guest.starts_with('/') {
                return Err(format!("guest path `{guest}` must be absolute (start with /)"));
            }
            if host.is_dir() {
                for (rel, path) in simpipe_core::hostpath::tree_files(host)? {
                    files.push((format!("{}/{rel}", guest.trim_end_matches('/')), read(&path)?));
                }
            } else {
                files.push((guest.clone(), read(host)?));
            }
        }
        Ok(simpipe_core::sim::RunIo { env: self.env.clone(), stdin, files, units: Default::default() })
    }
}

impl Source {
    pub fn name(&self) -> String {
        match self {
            Source::Program { name, .. } => name.clone(),
            Source::Trace { path } => {
                std::path::Path::new(path).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or(path.clone())
            }
        }
    }

    pub fn build(&self, cfg: SimConfig) -> Result<Simulation, String> {
        match self {
            Source::Program { prog, name, args, io } => {
                // With no arguments the program still gets its name as
                // argv[0], as in the CLI, so both give the same results.
                let argv = if args.is_empty() { std::slice::from_ref(name) } else { args.as_slice() };
                let mut sim = if io.is_empty() {
                    Simulation::new(cfg, prog, argv).map_err(|e| e.to_string())?
                } else {
                    Simulation::new_io(cfg, std::slice::from_ref(prog), argv, &io.build()?)
                        .map_err(|e| e.to_string())?
                };
                if let Some(m) = sim.meta.programs.first_mut() {
                    m.name = name.clone();
                }
                Ok(sim)
            }
            Source::Trace { path } => Simulation::from_trace_path(cfg, path, 0).map_err(|e| e.to_string()),
        }
    }
}

/// Element type of a GPU buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufType {
    F32,
    U32,
    I32,
}

impl BufType {
    pub const ALL: [BufType; 3] = [BufType::F32, BufType::U32, BufType::I32];
    pub fn name(self) -> &'static str {
        match self {
            BufType::F32 => "f32",
            BufType::U32 => "u32",
            BufType::I32 => "i32",
        }
    }
}

/// A GPU buffer argument: type, element count and initializer
/// (`zero`, `iota`, `rand`, `ones` or a constant).
#[derive(Clone, Debug, PartialEq)]
pub struct BufSpec {
    pub ty: BufType,
    pub count: usize,
    pub init: String,
}

impl BufSpec {
    /// Produce the initial raw 32-bit words, drawing from `stream`: the
    /// buffers of a launch share one stream, in parameter order, as on the
    /// command line (see `simpipe_core::gpu::init`).
    pub fn initial_words(&self, stream: &mut simpipe_core::gpu::init::Stream) -> Result<Vec<u32>, String> {
        let elem = match self.ty {
            BufType::F32 => simpipe_core::gpu::plan::Elem::F32,
            BufType::U32 => simpipe_core::gpu::plan::Elem::U32,
            BufType::I32 => simpipe_core::gpu::plan::Elem::I32,
        };
        let init = simpipe_core::gpu::init::Init::parse(elem, &self.init)?;
        Ok(stream.take(elem, init, self.count))
    }
}

/// Parse a scalar kernel parameter (see `simpipe_core::gpu::init::parse_scalar`).
pub fn parse_scalar(s: &str) -> Result<u32, String> {
    simpipe_core::gpu::init::parse_scalar(s)
}

pub enum Cmd {
    /// The generation of the commands that follow: a load, reset or new
    /// configuration starts one. Snapshots, load notices and errors carry
    /// it, so the UI can drop those of an earlier program or run that were
    /// already on their way.
    Generation(u64),
    Load {
        source: Source,
        cfg: Box<SimConfig>,
    },
    Run,
    Pause,
    Step(u64),
    /// Step until at least this many more instructions have committed.
    StepInsts(u64),
    /// Run the whole program with SMARTS statistical sampling.
    RunSampled,
    Reset,
    /// Target simulated cycles per second (0 = as fast as possible).
    SetSpeed(u64),
    /// Target committed instructions per second.
    SetInstSpeed(u64),
    /// Disassembly focus for the Code view (None = follow the PC).
    SetCodeFocus(Option<u64>),
    Kanata,
    /// Start a GPU launch session: it runs (when `run`) chunk by chunk,
    /// `chunk` cycles at a time, at `speed`, sending live snapshots.
    GpuLaunch {
        cfg: Box<GpuConfig>,
        source: String,
        grid: [u32; 3],
        block: [u32; 3],
        buffers: Vec<BufSpec>,
        scalars: Vec<u32>,
        chunk: u64,
        speed: GpuSpeed,
        run: bool,
        /// Tags every event of the launch, so that the UI drops those of a
        /// launch it abandoned (a restart).
        epoch: u64,
    },
    /// Start a launch plan session (copies, launches and events on
    /// streams), driven like a launch session.
    GpuPlan {
        cfg: Box<GpuConfig>,
        plan: Box<PlanFile>,
        /// The plan's file name (shown).
        name: String,
        chunk: u64,
        speed: GpuSpeed,
        run: bool,
        epoch: u64,
    },
    /// Control the current GPU launch session.
    Gpu(GpuCmd),
    /// The hardware thread (core, thread) whose registers, PC and code the
    /// snapshots carry (Registers and Code tabs).
    SetContext(usize, usize),
    /// The core whose pipeline the snapshots record (Pipeline tab).
    SetPipelineCore(usize),
    /// The core shown in detail on the Cores tab: its recent PCs come
    /// with disassembly.
    SetCoresFocus(Option<usize>),
    /// The app is closing: stop the GPU launch and any run in the Python
    /// environment (its child process included), answer on the sender once
    /// they have stopped (or after [`SHUTDOWN_WAIT`]), then end the worker.
    Shutdown(Sender<()>),
    /// Panic on the worker thread (tests of the recovery).
    #[cfg(test)]
    TestPanic,
}

/// The longest the worker waits at shutdown for a run in the Python
/// environment to stop: it asks the child to stop, then kills it.
pub const SHUTDOWN_WAIT: Duration = Duration::from_secs(4);

/// The message of a caught panic.
pub(crate) fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown error".into())
}

/// How fast a running GPU launch advances.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuSpeed {
    /// Two chunks per second.
    StepByStep,
    /// Ten chunks per second.
    Watch,
    /// Chunks back to back (views refresh about 15 times per second).
    Max,
}

impl GpuSpeed {
    pub const ALL: [GpuSpeed; 3] = [GpuSpeed::StepByStep, GpuSpeed::Watch, GpuSpeed::Max];
    pub fn label(self) -> &'static str {
        match self {
            GpuSpeed::StepByStep => "Step by step",
            GpuSpeed::Watch => "Watch",
            GpuSpeed::Max => "Max",
        }
    }
    pub fn about(self) -> &'static str {
        match self {
            GpuSpeed::StepByStep => "Two steps per second, views refresh after each",
            GpuSpeed::Watch => "Ten steps per second, views refresh after each",
            GpuSpeed::Max => "As fast as possible",
        }
    }
    /// Pause between chunks (None = back to back).
    fn interval(self) -> Option<Duration> {
        match self {
            GpuSpeed::StepByStep => Some(Duration::from_millis(500)),
            GpuSpeed::Watch => Some(Duration::from_millis(100)),
            GpuSpeed::Max => None,
        }
    }
}

/// Commands to a running GPU launch session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuCmd {
    Run,
    Pause,
    /// Advance one chunk (while paused).
    Step,
    Chunk(u64),
    Speed(GpuSpeed),
    /// Abandon the launch.
    Stop,
    /// The CU whose WGs and SGs the snapshots carry (the Cores tab's
    /// selection); a paused launch sends a fresh snapshot.
    Detail(u32),
}

/// A live view of a GPU launch between chunks.
pub struct GpuSnap {
    /// The launch it belongs to (`Cmd::GpuLaunch::epoch`).
    pub epoch: u64,
    pub stats: Arc<LaunchStats>,
    pub buffers: Vec<(BufSpec, Vec<u32>)>,
    pub running: bool,
    /// The compute units (the Cores tab); `None` for a plan, whose
    /// [`PlanView`] holds those of each launch.
    pub cores: Option<Arc<GpuCoresSnapshot>>,
    /// The plan's progress, for a plan session.
    pub plan: Option<Arc<PlanView>>,
}

/// A launch plan's progress and results, as the GPU tabs show them.
#[derive(Clone, Debug, Default)]
pub struct PlanView {
    /// The plan's file name.
    pub name: String,
    /// Cycles so far (the plan's total once it ended).
    pub cycle: u64,
    pub done: bool,
    pub commands_done: usize,
    /// Every command's timing (`end` is 0 until it completes).
    pub timings: Vec<CommandTiming>,
    /// Statistics of every launch that started: (command index, stats,
    /// still running), in command order.
    pub kernels: Vec<(usize, Arc<LaunchStats>, bool)>,
    /// The name of each buffer of `GpuResult::buffers`.
    pub buffer_names: Vec<String>,
    /// The host link's totals (at the end).
    pub link: Option<LinkStats>,
    /// Where every command stands.
    pub states: Vec<CommandState>,
    /// What every command names in the plan file (its buffer, kernel or
    /// event); empty when unknown.
    pub names: Arc<Vec<String>>,
    /// The compute units of the launches running: (command index,
    /// snapshot), oldest first.
    pub live_cores: Vec<(usize, Arc<GpuCoresSnapshot>)>,
    /// The final compute units of the launches that finished, the last
    /// [`PLAN_FINAL_CORES_KEPT`] of them: (command index, snapshot), in
    /// completion order.
    pub final_cores: Vec<(usize, Arc<GpuCoresSnapshot>)>,
    /// The last live view of each of those launches (see
    /// `gpu_cores::is_live_view`), when one was taken.
    pub last_live_cores: Vec<(usize, Arc<GpuCoresSnapshot>)>,
}

/// The most finished launches of a plan whose final compute units the app
/// keeps (the oldest go first).
pub const PLAN_FINAL_CORES_KEPT: usize = 64;

/// What a plan is doing while no launch runs (see [`PlanView::activity`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanActivity {
    /// `upload` (copies to the device in flight), `download` (only copies
    /// to the host) or `wait` (no copy: a stream waits for an event).
    pub kind: &'static str,
    /// "Copying buffers (stream 0)".
    pub title: String,
    /// The copies in flight and the next launch.
    pub detail: String,
}

impl PlanView {
    /// The launch the GPU tabs show by default (see [`PlanView::focus`]),
    /// as a position in `kernels`.
    pub fn default_kernel(&self) -> Option<usize> {
        let c = self.focus(None)?;
        self.kernels.iter().position(|k| k.0 == c)
    }

    /// The command index of every launch, in command order.
    pub fn launch_cmds(&self) -> impl Iterator<Item = usize> + '_ {
        self.timings.iter().enumerate().filter(|t| t.1.kind == "launch").map(|t| t.0)
    }

    /// Where command `cmd` stands.
    pub fn state(&self, cmd: usize) -> CommandState {
        match self.states.get(cmd) {
            Some(s) => *s,
            None if self.done => CommandState::Done,
            None => CommandState::Queued,
        }
    }

    /// What command `cmd` names: its buffer or event as the plan file
    /// names it, or its kernel's name.
    pub fn name(&self, cmd: usize) -> &str {
        match (self.names.get(cmd), self.timings.get(cmd)) {
            (_, Some(t)) if t.kind == "launch" => &t.label,
            (Some(n), _) if !n.is_empty() => n,
            (_, Some(t)) => &t.label,
            _ => "",
        }
    }

    /// Launch `cmd`'s position among the plan's launches (from 1) and the
    /// number of launches.
    pub fn launch_pos(&self, cmd: usize) -> Option<(usize, usize)> {
        let all: Vec<usize> = self.launch_cmds().collect();
        all.iter().position(|&c| c == cmd).map(|i| (i + 1, all.len()))
    }

    /// "Launch 3 of 10: lud_internal".
    pub fn launch_title(&self, cmd: usize) -> String {
        match self.launch_pos(cmd) {
            Some((i, n)) => format!("Launch {i} of {n}: {}", self.name(cmd)),
            None => self.name(cmd).to_string(),
        }
    }

    /// The launches running, oldest first.
    pub fn running_launches(&self) -> Vec<usize> {
        let mut r: Vec<usize> = self.launch_cmds().filter(|&c| self.state(c) == CommandState::Running).collect();
        r.sort_by_key(|&c| (self.timings[c].start, c));
        r
    }

    /// The launch the GPU tabs show: `pinned` once it has started, else the
    /// launch running (the oldest), else the one that started last (the
    /// last to finish between launches and at the end); `None` before the
    /// first launch starts.
    pub fn focus(&self, pinned: Option<usize>) -> Option<usize> {
        if let Some(p) = pinned.filter(|&p| {
            self.timings.get(p).is_some_and(|t| t.kind == "launch") && self.state(p) != CommandState::Queued
        }) {
            return Some(p);
        }
        if let Some(&c) = self.running_launches().first() {
            return Some(c);
        }
        self.launch_cmds().filter(|&c| self.state(c) == CommandState::Done).max_by_key(|&c| (self.timings[c].start, c))
    }

    /// The compute units of launch `cmd`: live while it runs, its final
    /// state once it finished (when kept).
    pub fn cores_of(&self, cmd: usize) -> Option<&Arc<GpuCoresSnapshot>> {
        self.live_cores.iter().chain(self.final_cores.iter().rev()).find(|c| c.0 == cmd).map(|c| &c.1)
    }

    /// The last live view of launch `cmd`, once it finished.
    pub fn last_live_of(&self, cmd: usize) -> Option<&Arc<GpuCoresSnapshot>> {
        if self.state(cmd) != CommandState::Done {
            return None;
        }
        self.last_live_cores.iter().rev().find(|c| c.0 == cmd).map(|c| &c.1)
    }

    /// The first launch that has not started.
    pub fn next_launch(&self) -> Option<usize> {
        self.launch_cmds().find(|&c| self.state(c) == CommandState::Queued)
    }

    /// What the plan is doing while it runs and no launch does: the copies
    /// in flight (or the wait), and the launch that comes next.
    pub fn activity(&self) -> Option<PlanActivity> {
        if self.done || !self.running_launches().is_empty() {
            return None;
        }
        let copies: Vec<usize> = (0..self.timings.len())
            .filter(|&c| {
                matches!(self.timings[c].kind.as_str(), "upload" | "download") && self.state(c) == CommandState::Running
            })
            .collect();
        let mut streams: Vec<u32> = copies.iter().map(|&c| self.timings[c].stream).collect();
        streams.dedup();
        let on = match streams.as_slice() {
            [] => String::new(),
            [s] => format!(" (stream {s})"),
            _ => format!(" (streams {})", streams.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")),
        };
        let (kind, title) = if copies.is_empty() {
            ("wait", "Waiting for an event".to_string())
        } else if copies.iter().all(|&c| self.timings[c].kind == "download") {
            ("download", format!("Copying results to the host{on}"))
        } else {
            ("upload", format!("Copying buffers{on}"))
        };
        let what: Vec<String> = copies
            .iter()
            .map(|&c| {
                let t = &self.timings[c];
                let verb = if t.kind == "upload" { "Uploading" } else { "Downloading" };
                format!("{verb} {} ({})", self.name(c), crate::wizard::fmt_bytes(t.bytes))
            })
            .collect();
        let next = match self.next_launch() {
            Some(c) => {
                let (i, n) = self.launch_pos(c).unwrap_or((1, 1));
                format!("next up: launch {i} of {n}, {}", self.name(c))
            }
            None => "every launch has finished".to_string(),
        };
        let detail = if what.is_empty() {
            let mut c = next.chars();
            c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
        } else {
            format!("{}  ·  {next}", what.join(", "))
        };
        Some(PlanActivity { kind, title, detail })
    }
}

pub struct Snapshot {
    /// The generation of the load or reset it belongs to (see
    /// [`Cmd::Generation`]): the UI drops snapshots of an earlier one.
    pub gen: u64,
    pub stats: SimStats,
    /// Every core's statistics combined (`SimStats::all_cores`), computed
    /// once per snapshot instead of once per frame.
    pub all_cores: simpipe_core::stats::CoreStats,
    pub pipeview: Vec<PipeRecord>,
    /// Program output since the previous snapshot (the UI appends it).
    pub output_new: String,
    /// The output starts over (a new or reset run): the UI clears it first.
    pub output_reset: bool,
    /// Output bytes left out before `output_new`: the middle of a long
    /// output that the simulator does not keep, or what is beyond the
    /// [`CONSOLE_KEEP`] bytes the UI keeps.
    pub output_skipped: u64,
    /// Where standard error, another guest thread's output, Python component
    /// output or a note starts in `output_new` (empty: all standard output).
    pub output_segs: Vec<crate::console::OutSeg>,
    /// The hardware thread of `regs`, `pc` and `code`: (core, thread).
    pub ctx: (usize, usize),
    pub regs: Vec<RegValue>,
    pub pc: u64,
    pub code: Vec<(u64, String)>,
    pub hot: Vec<(u64, String)>,
    pub running: bool,
    pub done: bool,
    pub cycle: u64,
    /// Committed instructions (all threads).
    pub committed: u64,
    /// The snapshot follows a single step or a slow-speed tick: the UI
    /// highlights what changed since the previous snapshot.
    pub fine: bool,
    /// Every core and thread (Cores tab), shared so that copies are cheap.
    pub cores: std::sync::Arc<simpipe_core::cores::CoresSnapshot>,
    /// The core of `pipeview` (see `Cmd::SetPipelineCore`).
    pub pipe_core: usize,
    /// Disassembly of the focused core's recent PCs (`Cmd::SetCoresFocus`).
    pub cores_disasm: std::collections::HashMap<u64, String>,
}

/// Cycles stepped at most while waiting for instructions to commit.
pub const STEP_INSTS_CAP_CYCLES: u64 = 200_000;

/// Bytes of program output the Console keeps (the most recent ones).
pub const CONSOLE_KEEP: usize = 1 << 20;

/// The last `keep` bytes of `s` or a little more, cut at a character
/// boundary; returns the bytes removed.
pub fn keep_tail(s: &mut String, keep: usize) -> usize {
    if s.len() <= keep {
        return 0;
    }
    let mut cut = s.len() - keep;
    while !s.is_char_boundary(cut) {
        cut -= 1;
    }
    s.drain(..cut);
    cut
}

/// A one-item mailbox from the simulation threads to the UI. A new value
/// replaces one the UI has not taken yet, so a UI that paints rarely (a
/// minimized window) holds one snapshot instead of a growing queue.
pub struct Mailbox<T>(Arc<Mutex<Option<Box<T>>>>);

impl<T> Clone for Mailbox<T> {
    fn clone(&self) -> Self {
        Mailbox(self.0.clone())
    }
}

impl<T> Default for Mailbox<T> {
    fn default() -> Self {
        Mailbox(Arc::new(Mutex::new(None)))
    }
}

impl<T> Mailbox<T> {
    /// Store `v`; `merge` folds the value it replaces into it. Returns true
    /// if the mailbox was empty, that is, the UI needs a notification.
    pub fn put(&self, mut v: Box<T>, merge: impl FnOnce(Box<T>, &mut T)) -> bool {
        let mut slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let empty = match slot.take() {
            Some(old) => {
                merge(old, &mut v);
                false
            }
            None => true,
        };
        *slot = Some(v);
        empty
    }

    pub fn take(&self) -> Option<Box<T>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

/// Merge a snapshot the UI never took into the next one: its output comes
/// first (a gap between them marked in the text), within the Console's
/// limit.
pub(crate) fn merge_snapshots_pub(old: Box<Snapshot>, new: &mut Snapshot) {
    merge_snapshots(old, new)
}

fn merge_snapshots(old: Box<Snapshot>, new: &mut Snapshot) {
    // A snapshot of an earlier generation is dropped, not merged.
    if new.output_reset || old.gen != new.gen {
        return;
    }
    use crate::console::{cut_segs, gap_text, join_segs, OutKind, OutSeg};
    let mut out = old.output_new;
    let mut segs = old.output_segs;
    if new.output_skipped > 0 && !out.is_empty() {
        // A gap between the two: a note row where it is.
        segs.push(OutSeg { at: out.len(), kind: OutKind::Note, tid: 0 });
        out.push_str(&gap_text(new.output_skipped));
        out.push('\n');
    }
    segs = join_segs(segs, out.len(), &new.output_segs);
    out.push_str(&new.output_new);
    let before = if out.is_empty() { new.output_skipped } else { 0 };
    let cut = keep_tail(&mut out, CONSOLE_KEEP);
    cut_segs(&mut segs, cut);
    new.output_skipped = old.output_skipped + before + cut as u64;
    new.output_new = out;
    new.output_segs = segs;
    new.output_reset = old.output_reset;
}

/// A snapshot with only program output, for tests.
#[cfg(test)]
pub(crate) fn test_snapshot(out: &str, reset: bool, skipped: u64) -> Snapshot {
    Snapshot {
        gen: 0,
        stats: Default::default(),
        all_cores: Default::default(),
        pipeview: vec![],
        output_new: out.into(),
        output_reset: reset,
        output_skipped: skipped,
        output_segs: vec![],
        ctx: (0, 0),
        regs: vec![],
        pc: 0,
        code: vec![],
        hot: vec![],
        running: false,
        done: false,
        cycle: 0,
        committed: 0,
        fine: false,
        cores: Default::default(),
        pipe_core: 0,
        cores_disasm: Default::default(),
    }
}

/// A GPU snapshot never replaces one of a newer launch.
#[allow(clippy::boxed_local)] // the mailbox's merge signature
fn merge_gpu(old: Box<GpuSnap>, new: &mut GpuSnap) {
    if old.epoch > new.epoch {
        *new = *old;
    }
}

pub struct GpuResult {
    pub stats: Arc<LaunchStats>,
    pub buffers: Vec<(BufSpec, Vec<u32>)>,
    /// The compute units: live between steps, the final state at the end.
    /// For a plan, those of the launch the GPU tabs show (see
    /// `App::sync_plan_stats`).
    pub cores: Option<Arc<GpuCoresSnapshot>>,
    /// The last live view of a single launch that ended (see
    /// `gpu_cores::is_live_view`): the worker's latest, which a step that
    /// ran the launch whole took where it first issued.
    pub last_live: Option<Arc<GpuCoresSnapshot>>,
    /// A plan's progress and per-launch results (a plan session).
    pub plan: Option<Arc<PlanView>>,
}

/// GPUs with at most this many SG slots in all carry every CU's WGs and
/// SGs in their snapshots; larger ones only those of the selected CU.
pub const CORES_DETAIL_ALL_SLOTS: u64 = 2048;

/// The CUs whose WGs and SGs the Cores tab's snapshots carry: all of them
/// (`None`) on small GPUs, CU `detail` otherwise.
pub fn cores_detail(cfg: &GpuConfig, detail: u32) -> Option<Vec<u32>> {
    // Under MIMD every thread is a slot.
    let per_cu = match cfg.exec_model {
        simpipe_core::gpu::ExecModel::Mimd => cfg.max_warps_per_sm as u64 * cfg.warp_size as u64,
        _ => cfg.max_warps_per_sm as u64,
    };
    (cfg.num_sms as u64 * per_cu > CORES_DETAIL_ALL_SLOTS).then(|| vec![detail])
}

/// The Cores tab's snapshot of a running launch: every CU's summary, and
/// the WGs and SGs of all CUs on small GPUs or of CU `detail` otherwise.
pub fn cores_snapshot(run: &LaunchRun, cfg: &GpuConfig, detail: u32) -> GpuCoresSnapshot {
    match cores_detail(cfg, detail) {
        None => run.cores_snapshot(),
        Some(d) => run.cores_snapshot_for(&d),
    }
}

pub enum Event {
    /// A program loaded, in generation `gen`.
    Loaded {
        gen: u64,
        name: String,
        symbols: BTreeMap<u64, String>,
    },
    /// A user-facing notice (shown as a toast).
    Notice(String),
    /// A new snapshot is waiting in [`WorkerHandle::snapshots`].
    Snapshot,
    Log(String),
    /// A warning for the log panel (a Python component's, for example).
    Warn(String),
    /// A CPU run's error, in its generation.
    Error(u64, String),
    Kanata(String),
    /// A launch ended, with its epoch.
    GpuDone(u64, Box<GpuResult>),
    GpuError(u64, String),
    /// A new GPU snapshot is waiting in [`WorkerHandle::gpu_snapshots`].
    GpuSnapshot,
}

pub struct WorkerHandle {
    pub tx: Sender<Cmd>,
    pub rx: Receiver<Event>,
    /// The latest CPU snapshot (announced by `Event::Snapshot`).
    pub snapshots: Mailbox<Snapshot>,
    /// The latest GPU snapshot (announced by `Event::GpuSnapshot`).
    pub gpu_snapshots: Mailbox<GpuSnap>,
}

pub fn spawn(repaint: impl Fn() + Send + Sync + 'static) -> WorkerHandle {
    let (tx, crx) = mpsc::channel::<Cmd>();
    let (etx, rx) = mpsc::channel::<Event>();
    let (snapshots, gpu_snapshots) = (Mailbox::default(), Mailbox::default());
    let (s, g) = (snapshots.clone(), gpu_snapshots.clone());
    thread::Builder::new()
        .name("simpipe-worker".into())
        .spawn(move || Worker::new(etx, std::sync::Arc::new(repaint), s, g).run(crx))
        .expect("spawn worker thread");
    WorkerHandle { tx, rx, snapshots, gpu_snapshots }
}

type Repaint = std::sync::Arc<dyn Fn() + Send + Sync>;

struct Worker {
    /// The current generation (see [`Cmd::Generation`]).
    gen: u64,
    tx: Sender<Event>,
    repaint: Repaint,
    sim: Option<Simulation>,
    source: Option<Source>,
    cfg: Option<SimConfig>,
    running: bool,
    speed: u64,
    /// `speed` counts committed instructions instead of cycles.
    inst_pace: bool,
    /// Fractional work owed by the pacing clock (cycles or instructions).
    credit: f64,
    last_tick: Instant,
    focus: Option<u64>,
    last_snapshot: Instant,
    chunk: u64,
    fine: bool,
    /// Command channel of the GPU launch session, if one is alive.
    gpu: Option<Sender<GpuCmd>>,
    /// The Pipeline tab's core, and the Cores tab's focused core.
    pipe_core: usize,
    cores_focus: Option<usize>,
    /// The Registers and Code tabs' hardware thread.
    ctx: (usize, usize),
    snapshots: Mailbox<Snapshot>,
    gpu_snapshots: Mailbox<GpuSnap>,
    /// Program output bytes already sent, and whether the next snapshot
    /// starts the output over.
    out_sent: u64,
    out_reset: bool,
    /// The machine has Python components: runs are delegated to the
    /// Python environment (see `delegated.rs`).
    delegated: bool,
    deleg: Option<crate::delegated::Delegated>,
}

impl Worker {
    fn repaint_handle(&self) -> impl Fn() + Send + 'static {
        let r = self.repaint.clone();
        move || r()
    }

    fn new(tx: Sender<Event>, repaint: Repaint, snapshots: Mailbox<Snapshot>, gpu_snapshots: Mailbox<GpuSnap>) -> Self {
        Worker {
            gen: 0,
            tx,
            repaint,
            sim: None,
            source: None,
            cfg: None,
            running: false,
            speed: 0,
            inst_pace: false,
            credit: 0.0,
            last_tick: Instant::now(),
            focus: None,
            last_snapshot: Instant::now(),
            chunk: 20_000,
            fine: false,
            gpu: None,
            pipe_core: 0,
            cores_focus: None,
            ctx: (0, 0),
            snapshots,
            gpu_snapshots,
            out_sent: 0,
            out_reset: true,
            delegated: false,
            deleg: None,
        }
    }

    fn send(&self, e: Event) {
        let _ = self.tx.send(e);
        (self.repaint)();
    }

    fn run(mut self, rx: Receiver<Cmd>) {
        loop {
            // Block while idle; poll while running.
            let cmd = if self.running {
                match rx.try_recv() {
                    Ok(c) => Some(c),
                    Err(mpsc::TryRecvError::Empty) => None,
                    Err(mpsc::TryRecvError::Disconnected) => return,
                }
            } else {
                match rx.recv_timeout(Duration::from_millis(250)) {
                    Ok(c) => Some(c),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            };
            if let Some(Cmd::Shutdown(ack)) = cmd {
                self.shutdown();
                let _ = ack.send(());
                return;
            }
            // A panic in the simulator stops this run with an error instead
            // of ending the worker (which would leave the app waiting).
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if let Some(c) = cmd {
                    self.handle(c);
                } else if self.running {
                    self.advance();
                }
            }));
            if let Err(p) = r {
                self.recover(&panic_text(&*p));
            }
        }
    }

    /// After a panic: drop the simulation (its state may be inconsistent)
    /// and report the error.
    fn recover(&mut self, msg: &str) {
        self.running = false;
        self.sim = None;
        self.send(Event::Error(
            self.gen,
            format!("internal error: {msg}; the simulation was stopped (reset or load the program to start again)"),
        ));
    }

    /// Stop everything this worker started, for the app's exit.
    fn shutdown(&mut self) {
        self.running = false;
        if let Some(g) = self.gpu.take() {
            let _ = g.send(GpuCmd::Stop);
        }
        if let Some(d) = self.deleg.take() {
            d.silence();
            let t0 = Instant::now();
            while !d.finished() && t0.elapsed() < SHUTDOWN_WAIT {
                thread::sleep(Duration::from_millis(10));
            }
        }
    }

    fn handle(&mut self, c: Cmd) {
        if let Cmd::Generation(g) = c {
            self.gen = g;
            return;
        }
        if self.delegated && self.handle_delegated(&c) {
            return;
        }
        match c {
            Cmd::Generation(_) => {}
            Cmd::Load { source, cfg } => {
                self.running = false;
                self.source = Some(source);
                self.cfg = Some(*cfg);
                self.rebuild();
            }
            Cmd::Reset => {
                self.running = false;
                self.rebuild();
            }
            Cmd::Run => {
                // Run after the program finished means "run again".
                if self.sim.as_ref().map(|s| s.is_done()).unwrap_or(true) {
                    self.rebuild();
                }
                if self.sim.is_some() {
                    self.running = true;
                    // The first unit of a slow run happens right away.
                    self.credit = 1.0;
                    self.last_tick = Instant::now();
                    self.snapshot();
                }
            }
            Cmd::Pause => {
                self.running = false;
                self.snapshot();
            }
            Cmd::Step(n) | Cmd::StepInsts(n) => {
                let insts = matches!(c, Cmd::StepInsts(_));
                self.running = false;
                if self.sim.as_ref().map(|s| s.is_done()).unwrap_or(false) {
                    self.send(Event::Notice("The program has finished. Press Run to run it again.".into()));
                } else if insts {
                    self.step_insts(n, true);
                } else {
                    self.step(n);
                }
                self.fine = true;
                self.snapshot();
            }
            Cmd::RunSampled => {
                self.running = false;
                if self.sim.as_ref().map(|s| s.is_done()).unwrap_or(true) {
                    self.rebuild();
                }
                let Some(sim) = self.sim.as_mut() else { return };
                let r = sim.run_sampled();
                match r {
                    Ok(st) => {
                        let msg = match (st.ipc_estimate, st.rel_error_95) {
                            (Some(ipc), Some(rel)) => format!(
                                "Sampled estimate: IPC {:.3} (95% CI +/- {:.1}%) from {} units of {} instructions; \
                                 {} instructions in {:.1} s",
                                ipc,
                                rel * 100.0,
                                st.units,
                                st.unit_insts,
                                st.total_insts,
                                st.host_seconds
                            ),
                            _ => format!(
                                "Sampled run: no estimate ({}); {} instructions in {:.1} s",
                                st.warning().unwrap_or_default(),
                                st.total_insts,
                                st.host_seconds
                            ),
                        };
                        self.send(Event::Log(msg.clone()));
                        self.send(Event::Notice(msg));
                    }
                    Err(e) => self.send(Event::Error(self.gen, format!("sampled run failed: {e}"))),
                }
                self.snapshot();
            }
            Cmd::SetSpeed(s) => {
                self.speed = s;
                self.inst_pace = false;
                self.credit = self.credit.min(1.0);
            }
            Cmd::SetInstSpeed(s) => {
                self.speed = s.max(1);
                self.inst_pace = true;
                self.credit = self.credit.min(1.0);
            }
            Cmd::SetCodeFocus(f) => {
                self.focus = f;
                if !self.running {
                    self.snapshot();
                }
            }
            Cmd::Kanata => {
                if let Some(sim) = self.sim.as_mut() {
                    let k = sim.kanata(self.pipe_core.min(sim.num_cores().saturating_sub(1)));
                    self.send(Event::Kanata(k));
                }
            }
            Cmd::GpuLaunch { cfg, source, grid, block, buffers, scalars, chunk, speed, run, epoch } => {
                self.spawn_gpu(chunk, speed, run, epoch, move |s, grx| {
                    s.run(*cfg, &source, grid, block, &buffers, &scalars, grx)
                });
            }
            Cmd::GpuPlan { cfg, plan, name, chunk, speed, run, epoch } => {
                self.spawn_gpu(chunk, speed, run, epoch, move |s, grx| s.run_plan(*cfg, &plan, &name, grx));
            }
            Cmd::Gpu(c) => {
                if let Some(g) = &self.gpu {
                    if g.send(c).is_err() {
                        self.gpu = None;
                    }
                }
            }
            Cmd::SetPipelineCore(k) => {
                self.pipe_core = k;
                if !self.running {
                    self.snapshot();
                }
            }
            Cmd::SetCoresFocus(k) => {
                self.cores_focus = k;
                if !self.running {
                    self.snapshot();
                }
            }
            Cmd::SetContext(core, thread) => {
                self.ctx = (core, thread);
                if !self.running {
                    self.snapshot();
                }
            }
            #[cfg(test)]
            Cmd::TestPanic => panic!("a test panic"),
            // Handled in `run` (it ends the worker).
            Cmd::Shutdown(ack) => {
                self.shutdown();
                let _ = ack.send(());
            }
        }
    }

    /// Start a GPU session on its own thread, so CPU commands stay
    /// responsive; a new session abandons the previous one.
    fn spawn_gpu(
        &mut self,
        chunk: u64,
        speed: GpuSpeed,
        run: bool,
        epoch: u64,
        body: impl FnOnce(GpuSession<'_>, Receiver<GpuCmd>) -> Option<Result<GpuResult, String>> + Send + 'static,
    ) {
        if let Some(old) = self.gpu.take() {
            let _ = old.send(GpuCmd::Stop);
        }
        let (gtx, grx) = mpsc::channel();
        self.gpu = Some(gtx);
        let tx = self.tx.clone();
        let mailbox = self.gpu_snapshots.clone();
        let repaint = self.repaint_handle();
        thread::Builder::new()
            .name("simpipe-gpu".into())
            .spawn(move || {
                let s = GpuSession {
                    tx: tx.clone(),
                    mailbox,
                    epoch,
                    repaint: &repaint,
                    chunk: chunk.max(1),
                    speed,
                    running: run,
                    detail: 0,
                };
                // A panic in the simulator ends the session with an error
                // instead of leaving the app waiting for it.
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(s, grx)))
                    .unwrap_or_else(|p| Some(Err(format!("internal error: {}", panic_text(&*p)))));
                if let Some(r) = r {
                    let _ = tx.send(match r {
                        Ok(res) => Event::GpuDone(epoch, Box::new(res)),
                        Err(e) => Event::GpuError(epoch, e),
                    });
                }
                repaint();
            })
            .expect("spawn gpu thread");
    }

    fn rebuild(&mut self) {
        let (Some(src), Some(cfg)) = (self.source.clone(), self.cfg.clone()) else { return };
        // A delegated run in progress ends (its last snapshot is dropped).
        if let Some(d) = self.deleg.take() {
            d.silence();
        }
        // A configuration whose units cannot be read fails to build below.
        self.delegated = crate::delegated::python_units(&cfg).is_ok_and(|u| !u.is_empty());
        if self.delegated {
            self.sim = None;
            self.running = false;
            self.send(Event::Loaded { gen: self.gen, name: src.name(), symbols: Default::default() });
            self.send(Event::Log(format!(
                "{} is ready to run in the Python environment (the machine has Python components)",
                src.name()
            )));
            return;
        }
        let t = Instant::now();
        // The output starts over with the new run.
        self.out_sent = 0;
        self.out_reset = true;
        match src.build(cfg) {
            Ok(sim) => {
                let symbols = sim.symbols.clone();
                self.sim = Some(sim);
                self.send(Event::Loaded { gen: self.gen, name: src.name(), symbols });
                self.send(Event::Log(format!("loaded {} in {:.0} ms", src.name(), t.elapsed().as_secs_f64() * 1e3)));
                self.snapshot();
            }
            Err(e) => {
                self.sim = None;
                self.send(Event::Error(self.gen, format!("cannot load {}: {e}", src.name())));
            }
        }
    }

    /// Commands for a machine with Python components; true if handled.
    fn handle_delegated(&mut self, c: &Cmd) -> bool {
        match c {
            Cmd::Run => {
                if self.deleg.as_ref().is_some_and(|d| !d.finished()) {
                    return true;
                }
                let (Some(src), Some(cfg)) = (&self.source, &self.cfg) else { return true };
                match crate::delegated::request(src, cfg) {
                    Ok(req) => {
                        self.deleg = Some(crate::delegated::start(
                            req,
                            self.gen,
                            self.tx.clone(),
                            self.snapshots.clone(),
                            self.repaint.clone(),
                        ));
                    }
                    Err(e) => self.send(Event::Error(self.gen, e)),
                }
                true
            }
            Cmd::Pause => {
                if let Some(d) = &self.deleg {
                    d.stop();
                }
                true
            }
            Cmd::Reset => {
                if let Some(d) = self.deleg.take() {
                    d.silence();
                }
                true
            }
            Cmd::Step(_) | Cmd::StepInsts(_) | Cmd::RunSampled | Cmd::Kanata => {
                self.send(Event::Notice(crate::delegated::NO_STEPPING.into()));
                true
            }
            _ => false,
        }
    }

    fn step(&mut self, n: u64) {
        let Some(sim) = self.sim.as_mut() else { return };
        if let Err(e) = sim.step(n) {
            self.running = false;
            self.send(Event::Error(self.gen, e.to_string()));
        }
    }

    /// Step until `n` more instructions commit (or the program ends).
    /// Returns false when the cycle cap was hit first.
    fn step_insts(&mut self, n: u64, notify: bool) -> bool {
        let Some(sim) = self.sim.as_mut() else { return true };
        let target = sim.committed_insts().saturating_add(n.max(1));
        let cap = STEP_INSTS_CAP_CYCLES.max(n.saturating_mul(1_000)).min(50_000_000);
        let start = sim.now;
        let mut err = None;
        while sim.committed_insts() < target && !sim.is_done() && sim.now - start < cap {
            // Large requests advance in chunks that cannot overshoot by much
            // (no core commits more than 16 instructions per cycle).
            let chunk = ((target - sim.committed_insts()) / 16).max(1);
            if let Err(e) = sim.step(chunk) {
                err = Some(e.to_string());
                break;
            }
        }
        let capped = sim.committed_insts() < target && !sim.is_done() && err.is_none();
        let cycles = sim.now - start;
        if let Some(e) = err {
            self.running = false;
            self.send(Event::Error(self.gen, e));
        }
        if capped && notify {
            self.send(Event::Notice(format!(
                "No instruction committed in {} cycles; stopped stepping. The pipeline may be waiting on memory.",
                cycles
            )));
        }
        !capped
    }

    fn advance(&mut self) {
        let target = Duration::from_millis(40);
        let t0 = Instant::now();
        let mut worked = true;
        if self.speed == 0 {
            self.step(self.chunk);
            // Adapt the chunk so each slice takes ~40 ms of host time.
            let ratio = target.as_secs_f64() / t0.elapsed().as_secs_f64().max(1e-5);
            self.chunk = ((self.chunk as f64) * ratio.clamp(0.25, 4.0)).clamp(1_000.0, 50_000_000.0) as u64;
        } else {
            // A pacing clock: owe `speed` units per second, do whole units.
            let now = Instant::now();
            let owed = self.speed as f64 * now.duration_since(self.last_tick).as_secs_f64();
            self.last_tick = now;
            self.credit = (self.credit + owed).min((self.speed as f64 * 0.25).max(1.0));
            let n = self.credit.floor() as u64;
            worked = n > 0;
            if n > 0 {
                self.credit -= n as f64;
                if self.inst_pace {
                    if !self.step_insts(n, false) {
                        self.running = false;
                        self.send(Event::Notice("Paused: no instruction committed for a long time.".into()));
                    }
                } else {
                    self.step(n);
                }
            }
            // Slow speeds: show every change as it happens.
            self.fine = self.inst_pace || self.speed <= 100;
            let dt = t0.elapsed();
            let slice = if self.speed < 25 || self.inst_pace {
                // Sleep until the next whole unit is due (at most one slice).
                let due = (1.0 - self.credit).max(0.0) / self.speed as f64;
                Duration::from_secs_f64(due.min(target.as_secs_f64()))
            } else {
                target
            };
            if dt < slice {
                thread::sleep(slice - dt);
            }
        }
        if self.fine && worked {
            self.snapshot();
            self.finish_if_done();
            return;
        }
        let done = self.finish_if_done();
        if !done && self.last_snapshot.elapsed() >= Duration::from_millis(70) {
            self.snapshot();
        }
    }

    /// Stop running when the program has finished; returns whether it has.
    fn finish_if_done(&mut self) -> bool {
        let done = self.sim.as_ref().map(|s| s.is_done()).unwrap_or(true);
        if done && self.running {
            self.running = false;
            if let Some(sim) = self.sim.as_mut() {
                let st = sim.stats();
                self.send(Event::Log(format!(
                    "stopped: {} after {} cycles, {} instructions (IPC {:.3})",
                    st.stop_reason, st.cycles, st.insts, st.ipc
                )));
            }
            self.snapshot();
        }
        done
    }

    fn snapshot(&mut self) {
        let running = self.running;
        let focus = self.focus;
        let fine = std::mem::take(&mut self.fine);
        let Some(sim) = self.sim.as_mut() else { return };
        let stats = sim.stats();
        let mut cores = sim.cores_snapshot();
        cores.attach_energy(&stats.energy);
        // The Registers and Code tabs' hardware thread, within the machine.
        let core = self.ctx.0.min(cores.cores.len().saturating_sub(1));
        let nctx = cores.cores.get(core).map(|c| c.contexts.len()).unwrap_or(1);
        let ctx = (core, self.ctx.1.min(nctx.saturating_sub(1)));
        let pc = sim.pc(ctx.0, ctx.1);
        let center = focus.unwrap_or(pc);
        // Start the listing at the enclosing symbol when it is close, so that
        // variable-length encodings stay aligned.
        let start = match sim.symbols.range(..=center).next_back() {
            Some((&a, _)) if center - a <= 96 => a,
            _ => center,
        };
        let code = sim.disasm(start, 48);
        let hot: Vec<(u64, String)> = stats
            .profile
            .iter()
            .take(40)
            .map(|p| (p.pc, sim.disasm(p.pc, 1).first().map(|d| d.1.clone()).unwrap_or_default()))
            .collect();
        let pipe_core = self.pipe_core.min(sim.num_cores().saturating_sub(1));
        // Only the output added since the previous snapshot, at most the
        // part the Console keeps. Positions count every byte the program
        // wrote, so they stay valid when the simulator drops the middle of a
        // long output; the bytes it dropped arrive as a gap.
        let written = sim.output_written();
        let from = self.out_sent.min(written);
        let (skipped, bytes) = sim.output_since(from, CONSOLE_KEEP);
        let end = from + skipped + bytes.len() as u64;
        // A character cut at the very end waits for the next snapshot.
        let valid = match std::str::from_utf8(&bytes) {
            Ok(_) => bytes.len(),
            Err(e) if e.error_len().is_none() && end == written => e.valid_up_to(),
            Err(_) => bytes.len(),
        };
        let output_new = String::from_utf8_lossy(&bytes[..valid]).into_owned();
        let at = from + skipped;
        let output_segs =
            crate::console::segs_from_engine(&sim.output_segs_between(at, at + valid as u64), at, output_new.len());
        let output_skipped = skipped;
        self.out_sent = from + skipped + valid as u64;
        let output_reset = std::mem::take(&mut self.out_reset);
        let mut cores_disasm = std::collections::HashMap::new();
        if let Some(c) = self.cores_focus.and_then(|k| cores.cores.get(k)) {
            for pc in c.contexts.iter().flat_map(|h| h.recent_pcs.iter()) {
                cores_disasm.entry(*pc).or_insert_with(|| sim.disasm(*pc, 1).pop().map(|d| d.1).unwrap_or_default());
            }
        }
        let snap = Snapshot {
            gen: self.gen,
            all_cores: stats.all_cores(),
            committed: sim.committed_insts(),
            fine,
            cycle: sim.now,
            done: sim.is_done(),
            pipeview: sim.pipeview(pipe_core),
            cores: std::sync::Arc::new(cores),
            pipe_core,
            cores_disasm,
            output_new,
            output_reset,
            output_skipped,
            output_segs,
            ctx,
            regs: sim.regs(ctx.0, ctx.1),
            pc,
            code,
            hot,
            running,
            stats,
        };
        self.last_snapshot = Instant::now();
        if self.snapshots.put(Box::new(snap), merge_snapshots) {
            self.send(Event::Snapshot);
        } else {
            (self.repaint)();
        }
    }
}

/// One GPU launch or plan driven chunk by chunk on its own thread.
struct GpuSession<'r> {
    tx: Sender<Event>,
    mailbox: Mailbox<GpuSnap>,
    /// See `Cmd::GpuLaunch::epoch`.
    epoch: u64,
    repaint: &'r (dyn Fn() + Send),
    chunk: u64,
    speed: GpuSpeed,
    running: bool,
    /// See `GpuCmd::Detail`.
    detail: u32,
}

/// A launch or a plan in progress, as [`GpuSession::drive`] advances it.
trait LiveRun {
    /// Advance by at most `n` cycles; false once it ended (finished or
    /// failed: its `finish` reports which).
    fn step(&mut self, n: u64) -> bool;
    /// A live view (`detail`: see `GpuCmd::Detail`).
    fn snap(&mut self, epoch: u64, running: bool, detail: u32) -> GpuSnap;
}

/// A single launch (see [`GpuSession::run`]).
struct LiveLaunch<'a, 'b> {
    run: LaunchRun<'a>,
    buffers: &'b [BufSpec],
    addrs: &'b [u64],
    cfg: &'b GpuConfig,
    /// See `GpuCmd::Detail` (as of the last snapshot).
    detail: u32,
    /// The latest live view (see `GpuResult::last_live`).
    last_live: Option<Arc<GpuCoresSnapshot>>,
}

/// The cycle a launch's first WGs issue at (from its start): the kernel
/// launch latency, then the WG launch latency.
fn first_issue(cfg: &GpuConfig) -> u64 {
    cfg.kernel_launch_latency as u64 + cfg.block_launch_latency as u64 + 1
}

impl LiveLaunch<'_, '_> {
    fn keep_live(&mut self, s: &Arc<GpuCoresSnapshot>) {
        if crate::gpu_cores::is_live_view(s) {
            self.last_live = Some(Arc::clone(s));
        }
    }
}

impl LiveRun for LiveLaunch<'_, '_> {
    fn step(&mut self, n: u64) -> bool {
        // A step across the cycle the first WGs issue at takes a view
        // there: a launch shorter than a step still leaves a live view.
        let (now, first) = (self.run.cycle(), first_issue(self.cfg));
        let mut n = n;
        if now < first && now.saturating_add(n) > first {
            // An error ends the launch; `finish` reports it.
            if !self.run.step(first - now).unwrap_or_default() {
                return false;
            }
            let s = Arc::new(cores_snapshot(&self.run, self.cfg, self.detail));
            self.keep_live(&s);
            n -= first - now;
        }
        self.run.step(n).unwrap_or_default()
    }

    fn snap(&mut self, epoch: u64, running: bool, detail: u32) -> GpuSnap {
        self.detail = detail;
        let cores = Arc::new(cores_snapshot(&self.run, self.cfg, detail));
        self.keep_live(&cores);
        GpuSnap {
            epoch,
            stats: Arc::new(self.run.stats()),
            buffers: self
                .buffers
                .iter()
                .zip(self.addrs)
                .map(|(b, &a)| (b.clone(), self.run.read_u32s(a, b.count.min(1 << 16))))
                .collect(),
            running,
            cores: Some(cores),
            plan: None,
        }
    }
}

/// A launch plan (see [`GpuSession::run_plan`]).
struct LivePlan<'a, 'b> {
    run: PlanRun<'a>,
    bufs: &'b [PlanBuffer],
    specs: &'b [BufSpec],
    name: &'b str,
    cfg: &'b GpuConfig,
    /// See `PlanView::names`.
    names: Arc<Vec<String>>,
    /// The final compute units of the launches that finished (see
    /// `PlanView::final_cores`).
    finals: Vec<(usize, Arc<GpuCoresSnapshot>)>,
    /// The CUs whose WGs and SGs the kept final states carry (see
    /// `cores_detail`).
    final_detail: Option<Option<Vec<u32>>>,
    /// See `GpuCmd::Detail` (as of the last snapshot).
    detail: u32,
    /// The latest live view of each launch (see `PlanView::last_live_cores`).
    lives: Vec<(usize, Arc<GpuCoresSnapshot>)>,
}

impl LivePlan<'_, '_> {
    /// Keep the final states of the launches that finish with the WGs and
    /// SGs of the CUs the Cores tab shows (`detail`: see `GpuCmd::Detail`).
    fn keep_finals(&mut self, detail: u32) {
        let d = cores_detail(self.cfg, detail);
        if self.final_detail.as_ref() != Some(&d) {
            self.run.keep_final_cores(d.clone());
            self.final_detail = Some(d);
        }
    }

    /// Keep `s` as launch `cmd`'s latest live view (the last
    /// [`PLAN_FINAL_CORES_KEPT`] launches keep theirs).
    fn keep_live(&mut self, cmd: usize, s: &Arc<GpuCoresSnapshot>) {
        if !crate::gpu_cores::is_live_view(s) {
            return;
        }
        match self.lives.iter_mut().find(|l| l.0 == cmd) {
            Some(l) => l.1 = Arc::clone(s),
            None => self.lives.push((cmd, Arc::clone(s))),
        }
        if self.lives.len() > PLAN_FINAL_CORES_KEPT {
            self.lives.remove(0);
        }
    }

    /// The plan's view: the launches that finished, those running, and
    /// their compute units (`detail`: see `GpuCmd::Detail`).
    fn view(&mut self, done: bool, detail: u32) -> PlanView {
        self.detail = detail;
        let mut kernels: Vec<(usize, Arc<LaunchStats>, bool)> =
            self.run.finished().iter().map(|(i, st)| (*i, Arc::new(st.clone()), false)).collect();
        kernels.extend(self.run.running().into_iter().map(|(i, st)| (i, Arc::new(st), true)));
        kernels.sort_by_key(|k| k.0);
        self.finals.extend(self.run.take_final_cores().into_iter().map(|(i, s)| (i, Arc::new(s))));
        if self.finals.len() > PLAN_FINAL_CORES_KEPT {
            self.finals.drain(..self.finals.len() - PLAN_FINAL_CORES_KEPT);
        }
        let d = cores_detail(self.cfg, detail);
        let live_cores: Vec<(usize, Arc<GpuCoresSnapshot>)> = if done {
            Vec::new()
        } else {
            self.run.cores_snapshots(d.as_deref()).into_iter().map(|(i, s)| (i, Arc::new(s))).collect()
        };
        for (i, s) in &live_cores {
            self.keep_live(*i, s);
        }
        self.keep_finals(detail);
        let states = self.run.command_states();
        let last_live_cores =
            self.lives.iter().filter(|l| states.get(l.0) == Some(&CommandState::Done)).cloned().collect();
        PlanView {
            name: self.name.to_string(),
            cycle: self.run.cycle(),
            done,
            commands_done: self.run.commands_done(),
            timings: self.run.timings().to_vec(),
            kernels,
            buffer_names: self.bufs.iter().map(|b| b.name.clone()).collect(),
            link: None,
            states,
            names: Arc::clone(&self.names),
            live_cores,
            final_cores: self.finals.clone(),
            last_live_cores,
        }
    }
}

impl LiveRun for LivePlan<'_, '_> {
    fn step(&mut self, n: u64) -> bool {
        // A step ends early where a launch that started during it first
        // issues (`PlanRun::stop_at_first_issue`): a view there, then the
        // rest of the step. Every launch leaves a live view, however short.
        let target = self.run.cycle().saturating_add(n.max(1));
        loop {
            // An error ends the plan; `finish` reports it.
            if !self.run.step(target.saturating_sub(self.run.cycle()).max(1)).unwrap_or_default() {
                return false;
            }
            if self.run.cycle() >= target {
                return true;
            }
            let d = cores_detail(self.cfg, self.detail);
            for (i, s) in self.run.cores_snapshots(d.as_deref()) {
                self.keep_live(i, &Arc::new(s));
            }
        }
    }

    fn snap(&mut self, epoch: u64, running: bool, detail: u32) -> GpuSnap {
        let view = self.view(false, detail);
        let stats = view.default_kernel().map(|i| Arc::clone(&view.kernels[i].1)).unwrap_or_default();
        GpuSnap {
            epoch,
            stats,
            buffers: plan_buffers(self.bufs, self.specs, |a, n| self.run.read_u32s(a, n)),
            running,
            cores: None,
            plan: Some(Arc::new(view)),
        }
    }
}

/// The Launch-tab description of a plan's buffers (shown in the Buffers
/// tab): type and count, initializer as the plan gives it.
pub fn plan_buffer_specs(bufs: &[PlanBuffer]) -> Vec<BufSpec> {
    use simpipe_core::gpu::plan::Elem;
    bufs.iter()
        .map(|b| BufSpec {
            ty: match b.elem {
                Elem::F32 => BufType::F32,
                Elem::U32 => BufType::U32,
                Elem::I32 => BufType::I32,
            },
            count: b.count,
            init: b.init.describe(b.elem, b.count),
        })
        .collect()
}

fn plan_buffers(
    bufs: &[PlanBuffer],
    specs: &[BufSpec],
    mut read: impl FnMut(u64, usize) -> Vec<u32>,
) -> Vec<(BufSpec, Vec<u32>)> {
    bufs.iter().zip(specs).map(|(b, s)| (s.clone(), read(b.addr, b.count.min(1 << 16)))).collect()
}

impl GpuSession<'_> {
    /// Run a launch until it ends (Some(result)) or is abandoned (None).
    #[allow(clippy::too_many_arguments)]
    fn run(
        mut self,
        cfg: GpuConfig,
        source: &str,
        grid: [u32; 3],
        block: [u32; 3],
        buffers: &[BufSpec],
        scalars: &[u32],
        rx: Receiver<GpuCmd>,
    ) -> Option<Result<GpuResult, String>> {
        let snap_cfg = cfg.clone();
        let setup = || -> Result<(Gpu, simpipe_core::gpu::Kernel, Vec<u32>, Vec<u64>), String> {
            let k = Gpu::assemble(source).map_err(|e| e.to_string())?;
            let mut gpu = Gpu::new(cfg).map_err(|e| e.to_string())?;
            let mut addrs = Vec::new();
            let mut stream = simpipe_core::gpu::init::Stream::default();
            for b in buffers {
                let words = b.initial_words(&mut stream)?;
                let addr = gpu.try_alloc(4 * b.count.max(1) as u64).map_err(|e| e.to_string())?;
                gpu.write_u32s(addr, &words);
                addrs.push(addr);
            }
            // Buffers and scalars bind to the parameters by kind when the
            // kernel declares them (OpenCL kernels), else buffers first.
            let words: Vec<u32> = addrs.iter().map(|&a| a as u32).collect();
            let params = k.bind_args(&words, scalars).map_err(|e| e.to_string())?;
            Ok((gpu, k, params, addrs))
        };
        let (mut gpu, k, params, addrs) = match setup() {
            Ok(x) => x,
            Err(e) => return Some(Err(e)),
        };
        // A kernel with a grid barrier (`grid.sync`) launches cooperatively:
        // every WG of the grid resident at once.
        let begun = if k.needs_cooperative() {
            gpu.begin_launch_cooperative(&k, grid, block, &params)
        } else {
            gpu.begin_launch(&k, grid, block, &params)
        };
        let run = match begun {
            Ok(r) => r,
            Err(e) => return Some(Err(e.to_string())),
        };
        let mut live = LiveLaunch { run, buffers, addrs: &addrs, cfg: &snap_cfg, detail: self.detail, last_live: None };
        if !self.drive(&mut live, &rx) {
            return None;
        }
        // Finished (or failed): the final statistics, compute units and
        // buffers.
        let last_live = live.last_live.take();
        let run = live.run;
        let cores = run.is_done().then(|| Arc::new(run.cores_snapshot()));
        let r = run.finish().map_err(|e| e.to_string());
        Some(r.map(|stats| GpuResult {
            stats: Arc::new(stats),
            buffers:
                buffers.iter().zip(&addrs).map(|(b, &a)| (b.clone(), gpu.read_u32s(a, b.count.min(1 << 16)))).collect(),
            cores,
            last_live,
            plan: None,
        }))
    }

    /// Run a launch plan until it ends (Some(result)) or is abandoned
    /// (None).
    fn run_plan(
        mut self,
        cfg: GpuConfig,
        pf: &PlanFile,
        name: &str,
        rx: Receiver<GpuCmd>,
    ) -> Option<Result<GpuResult, String>> {
        let snap_cfg = cfg.clone();
        let setup = || -> Result<(Gpu, simpipe_core::gpu::stream::Plan, Vec<PlanBuffer>), String> {
            let mut gpu = Gpu::new(cfg).map_err(|e| e.to_string())?;
            let (plan, bufs) = pf.build(&mut gpu).map_err(|e| e.to_string())?;
            Ok((gpu, plan, bufs))
        };
        let (mut gpu, plan, bufs) = match setup() {
            Ok(x) => x,
            Err(e) => return Some(Err(e)),
        };
        let specs = plan_buffer_specs(&bufs);
        let mut scratch = PlanScratch::new(&plan);
        let run = match gpu.begin_plan(&plan, &mut scratch) {
            Ok(r) => r,
            Err(e) => return Some(Err(e.to_string())),
        };
        let names = {
            let steps = pf.steps();
            // The names apply when the file's commands are the plan's.
            Arc::new(if steps.len() == plan.len() { steps.into_iter().map(|s| s.2).collect() } else { Vec::new() })
        };
        let (mut view, r) = {
            let mut live = LivePlan {
                run,
                bufs: &bufs,
                specs: &specs,
                name,
                cfg: &snap_cfg,
                names,
                finals: Vec::new(),
                final_detail: None,
                detail: self.detail,
                lives: Vec::new(),
            };
            live.keep_finals(self.detail);
            live.run.stop_at_first_issue(true);
            if !self.drive(&mut live, &rx) {
                return None;
            }
            let view = live.view(true, self.detail);
            (view, live.run.finish().map_err(|e| e.to_string()))
        };
        Some(r.map(|res| {
            // The final statistics of every launch, in command order.
            let launches = res.commands.iter().enumerate().filter(|(_, c)| c.kind == "launch").map(|(i, _)| i);
            view.kernels = launches.zip(&res.kernels).map(|(i, st)| (i, Arc::new(st.clone()), false)).collect();
            view.cycle = res.cycles;
            view.timings = res.commands.clone();
            view.commands_done = res.commands.len();
            view.states = vec![CommandState::Done; res.commands.len()];
            view.link = Some(res.link.clone());
            let stats = view.default_kernel().map(|i| Arc::clone(&view.kernels[i].1)).unwrap_or_default();
            GpuResult {
                stats,
                buffers: plan_buffers(&bufs, &specs, |a, n| gpu.read_u32s(a, n)),
                cores: None,
                last_live: None,
                plan: Some(Arc::new(view)),
            }
        }))
    }

    fn send_snap(&self, live: &mut dyn LiveRun, running: bool) {
        let s = live.snap(self.epoch, running, self.detail);
        if self.mailbox.put(Box::new(s), merge_gpu) {
            let _ = self.tx.send(Event::GpuSnapshot);
        }
        (self.repaint)();
    }

    /// Advance `live` chunk by chunk, following the commands, until it
    /// ends (true) or is abandoned (false).
    fn drive(&mut self, live: &mut dyn LiveRun, rx: &Receiver<GpuCmd>) -> bool {
        let mut last_snap: Option<Instant> = None;
        self.send_snap(live, self.running);
        loop {
            // Commands: poll while running, wait while paused.
            let mut step_once = false;
            let cmd = if self.running {
                match rx.try_recv() {
                    Ok(c) => Some(c),
                    Err(mpsc::TryRecvError::Empty) => None,
                    Err(mpsc::TryRecvError::Disconnected) => return false,
                }
            } else {
                match rx.recv_timeout(Duration::from_millis(250)) {
                    Ok(c) => Some(c),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => return false,
                }
            };
            match cmd {
                Some(GpuCmd::Run) => self.running = true,
                Some(GpuCmd::Pause) => {
                    self.running = false;
                    self.send_snap(live, false);
                }
                Some(GpuCmd::Step) => step_once = !self.running,
                Some(GpuCmd::Chunk(n)) => self.chunk = n.max(1),
                Some(GpuCmd::Speed(s)) => self.speed = s,
                Some(GpuCmd::Stop) => return false,
                Some(GpuCmd::Detail(cu)) => {
                    let changed = cu != self.detail;
                    self.detail = cu;
                    if changed && !self.running {
                        self.send_snap(live, false);
                    }
                }
                None => {}
            }
            if !(self.running || step_once) {
                continue;
            }
            let t0 = Instant::now();
            if !live.step(self.chunk) {
                return true;
            }
            match self.speed.interval() {
                Some(dt) if self.running => {
                    self.send_snap(live, true);
                    // Sleep in short slices so that commands stay responsive.
                    let until = t0 + dt;
                    while Instant::now() < until {
                        match rx.recv_timeout(until.saturating_duration_since(Instant::now())) {
                            Ok(GpuCmd::Stop) | Err(RecvTimeoutError::Disconnected) => return false,
                            Ok(GpuCmd::Pause) => {
                                self.running = false;
                                self.send_snap(live, false);
                                break;
                            }
                            Ok(GpuCmd::Detail(cu)) => self.detail = cu,
                            Ok(GpuCmd::Chunk(n)) => self.chunk = n.max(1),
                            Ok(GpuCmd::Speed(s)) => {
                                self.speed = s;
                                break;
                            }
                            Ok(_) => {}
                            Err(RecvTimeoutError::Timeout) => break,
                        }
                    }
                }
                _ => {
                    // Single steps refresh at once; a fast run every ~60 ms.
                    if step_once || last_snap.is_none_or(|t| t.elapsed() >= Duration::from_millis(60)) {
                        self.send_snap(live, self.running);
                        last_snap = Some(Instant::now());
                    }
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn gpu_launch(
    cfg: GpuConfig,
    source: &str,
    grid: [u32; 3],
    block: [u32; 3],
    buffers: &[BufSpec],
    scalars: &[u32],
) -> Result<GpuResult, String> {
    let k = Gpu::assemble(source).map_err(|e| e.to_string())?;
    let mut gpu = Gpu::new(cfg).map_err(|e| e.to_string())?;
    let mut addrs = Vec::new();
    let mut stream = simpipe_core::gpu::init::Stream::default();
    for b in buffers {
        let words = b.initial_words(&mut stream)?;
        let addr = gpu.try_alloc(4 * b.count.max(1) as u64).map_err(|e| e.to_string())?;
        gpu.write_u32s(addr, &words);
        addrs.push(addr);
    }
    let words: Vec<u32> = addrs.iter().map(|&a| a as u32).collect();
    let params = k.bind_args(&words, scalars).map_err(|e| e.to_string())?;
    let stats = if k.needs_cooperative() {
        gpu.launch_cooperative(&k, grid, block, &params)
    } else {
        gpu.launch(&k, grid, block, &params)
    }
    .map_err(|e| e.to_string())?;
    let out = buffers.iter().zip(addrs).map(|(b, a)| (b.clone(), gpu.read_u32s(a, b.count.min(1 << 16)))).collect();
    Ok(GpuResult { stats: Arc::new(stats), buffers: out, cores: None, last_live: None, plan: None })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programs_without_arguments_get_their_name_as_argv0() {
        // Exits with strlen(argv[0]).
        let src =
            ".text\n_start:\n  ld t0, 8(sp)\n  li a0, 0\n1:\n  lbu t1, 0(t0)\n  beqz t1, 2f\n  addi a0, a0, 1\n  \
                   addi t0, t0, 1\n  j 1b\n2:\n  li a7, 93\n  ecall\n";
        let name = "argv0.s".to_string();
        let source = Source::Program {
            prog: Program::RiscvAsm(src.into()),
            name: name.clone(),
            args: vec![],
            io: Default::default(),
        };
        let mut sim = source.build(simpipe_core::config::preset("ooo-small").unwrap()).unwrap();
        let st = sim.run().unwrap();
        assert_eq!(st.exit_code, Some(name.len() as i64));
        assert_eq!(st.meta.programs[0].name, name);
    }

    #[test]
    fn buffer_initializers() {
        let b = BufSpec { ty: BufType::F32, count: 4, init: "iota".into() };
        let w = b.initial_words(&mut Default::default()).unwrap();
        assert_eq!(w.iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>(), vec![0.0, 1.0, 2.0, 3.0]);
        let b = BufSpec { ty: BufType::I32, count: 3, init: "-7".into() };
        assert_eq!(b.initial_words(&mut Default::default()).unwrap(), vec![(-7i32) as u32; 3]);
        let b = BufSpec { ty: BufType::U32, count: 2, init: "ones".into() };
        assert_eq!(b.initial_words(&mut Default::default()).unwrap(), vec![1, 1]);
        let b = BufSpec { ty: BufType::F32, count: 100, init: "rand".into() };
        assert!(b
            .initial_words(&mut Default::default())
            .unwrap()
            .iter()
            .all(|&x| (0.0..1.0).contains(&f32::from_bits(x))));
        assert!(BufSpec { ty: BufType::U32, count: 1, init: "abc".into() }
            .initial_words(&mut Default::default())
            .is_err());
    }

    #[test]
    fn scalars() {
        assert_eq!(parse_scalar("42").unwrap(), 42);
        assert_eq!(parse_scalar("-1").unwrap(), u32::MAX);
        assert_eq!(parse_scalar("0x10").unwrap(), 16);
        assert_eq!(parse_scalar("2.5").unwrap(), 2.5f32.to_bits());
        assert!(parse_scalar("nope").is_err());
    }

    /// The app's buffers are those of `simpipe gpu --buffer ...` (one
    /// stream over the buffers in order) and, buffer by buffer, those of a
    /// launch plan.
    #[test]
    fn app_buffers_match_the_command_line_and_plans() {
        let specs = [
            BufSpec { ty: BufType::F32, count: 1000, init: "rand".into() },
            BufSpec { ty: BufType::U32, count: 64, init: "zero".into() },
            BufSpec { ty: BufType::U32, count: 300, init: "rand".into() },
        ];
        let mut stream = simpipe_core::gpu::init::Stream::default();
        let app: Vec<Vec<u32>> = specs.iter().map(|b| b.initial_words(&mut stream).unwrap()).collect();
        // The command line's sequence: xorshift32 from 0x12345678 across
        // the buffers (its first f32 values, as documented results show).
        let mut r = 0x1234_5678u32;
        let mut next = || {
            r ^= r << 13;
            r ^= r >> 17;
            r ^= r << 5;
            r
        };
        let cli: Vec<Vec<u32>> = vec![
            (0..1000).map(|_| ((next() % 10000) as f32 / 10000.0).to_bits()).collect(),
            (0..64)
                .map(|_| {
                    next();
                    0
                })
                .collect(),
            (0..300).map(|_| next() % 1000).collect(),
        ];
        assert_eq!(app, cli);
        // A plan's first buffer starts the same stream.
        let plan = simpipe_core::gpu::plan::PlanFile::parse(
            "preset = \"edu-tiny\"\n[buffers]\na = { type = \"f32\", count = 1000, init = \"rand\" }\n\
             [kernels]\nk = { source = \".kernel k\\nexit\" }\n[[command]]\nlaunch = \"k\"\ngrid = 1\nblock = 32\nargs = []\n",
            None,
        )
        .unwrap();
        let mut g = simpipe_core::gpu::Gpu::from_preset("edu-tiny").unwrap();
        let (_, bufs) = plan.build(&mut g).unwrap();
        assert_eq!(bufs[0].host, app[0]);
    }

    #[test]
    fn gpu_launch_vector_add() {
        let src = crate::demos::DEMOS.iter().find(|d| d.kind == crate::demos::DemoKind::Simt).unwrap().source;
        let n = 1000;
        let bufs = vec![
            BufSpec { ty: BufType::F32, count: n, init: "iota".into() },
            BufSpec { ty: BufType::F32, count: n, init: "2".into() },
            BufSpec { ty: BufType::F32, count: n, init: "zero".into() },
        ];
        let mut cfg = simpipe_core::gpu::preset("edu-tiny").unwrap();
        cfg.timeline_interval = 100;
        let r = gpu_launch(cfg, src, [8, 1, 1], [128, 1, 1], &bufs, &[n as u32]).unwrap();
        let c = &r.buffers[2].1;
        for (i, &w) in c.iter().enumerate() {
            assert_eq!(f32::from_bits(w), i as f32 + 2.0);
        }
        assert!(!r.stats.timeline.is_empty());
    }

    #[test]
    fn gpu_launch_steps_pauses_and_matches_a_full_launch() {
        let src = crate::demos::DEMOS.iter().find(|d| d.kind == crate::demos::DemoKind::Simt).unwrap().source;
        let n = 2048;
        let bufs = vec![
            BufSpec { ty: BufType::F32, count: n, init: "iota".into() },
            BufSpec { ty: BufType::F32, count: n, init: "2".into() },
            BufSpec { ty: BufType::F32, count: n, init: "zero".into() },
        ];
        let mut cfg = simpipe_core::gpu::preset("edu-small").unwrap();
        cfg.timeline_interval = 100;
        let reference = gpu_launch(cfg.clone(), src, [8, 1, 1], [256, 1, 1], &bufs, &[n as u32]).unwrap();
        let h = spawn(|| {});
        h.tx.send(Cmd::GpuLaunch {
            cfg: Box::new(cfg),
            source: src.into(),
            grid: [8, 1, 1],
            block: [256, 1, 1],
            buffers: bufs,
            scalars: vec![n as u32],
            chunk: 100,
            speed: GpuSpeed::Max,
            run: false,
            epoch: 1,
        })
        .unwrap();
        let next = |h: &WorkerHandle| loop {
            match h.rx.recv_timeout(Duration::from_secs(20)).expect("an event") {
                Event::GpuSnapshot => return Ok(h.gpu_snapshots.take().expect("a GPU snapshot")),
                Event::GpuDone(_, r) => return Err(r),
                Event::GpuError(_, e) => panic!("{e}"),
                _ => {}
            }
        };
        // Paused at cycle 0, then one step of 100 cycles at a time.
        let s0 = next(&h).ok().unwrap();
        assert_eq!((s0.stats.cycles, s0.running), (0, false));
        for k in 1..=3u64 {
            h.tx.send(Cmd::Gpu(GpuCmd::Step)).unwrap();
            let s = next(&h).ok().unwrap();
            assert_eq!(s.stats.cycles, 100 * k);
            assert!(!s.running);
        }
        // Larger steps, then run to the end: the result equals one launch.
        h.tx.send(Cmd::Gpu(GpuCmd::Chunk(250))).unwrap();
        h.tx.send(Cmd::Gpu(GpuCmd::Step)).unwrap();
        assert_eq!(next(&h).ok().unwrap().stats.cycles, 550);
        h.tx.send(Cmd::Gpu(GpuCmd::Run)).unwrap();
        let done = loop {
            if let Err(r) = next(&h) {
                break r;
            }
        };
        assert_eq!(done.stats, reference.stats);
        assert_eq!(done.buffers, reference.buffers);
    }

    /// A panic on the worker thread becomes an error event; the worker
    /// keeps serving commands, and a shutdown ends it.
    #[test]
    fn a_worker_panic_is_an_error_and_the_worker_lives_on() {
        let h = spawn(|| {});
        h.tx.send(Cmd::Generation(7)).unwrap();
        h.tx.send(Cmd::TestPanic).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let msg = loop {
            assert!(Instant::now() < deadline, "no error event");
            if let Ok(Event::Error(gen, m)) = h.rx.recv_timeout(Duration::from_secs(1)) {
                assert_eq!(gen, 7);
                break m;
            }
        };
        assert!(msg.contains("internal error: a test panic"), "{msg}");
        load_tiny(&h);
        h.tx.send(Cmd::Step(5)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            assert!(Instant::now() < deadline, "the worker stopped serving commands");
            if let Some(s) = snapshot_event(&h, h.rx.recv_timeout(Duration::from_secs(1))) {
                if s.cycle >= 5 {
                    break;
                }
            }
        }
        let (tx, rx) = mpsc::channel();
        h.tx.send(Cmd::Shutdown(tx)).unwrap();
        assert!(rx.recv_timeout(Duration::from_secs(5)).is_ok());
        // The worker has ended: its command channel is closed.
        let t0 = Instant::now();
        while h.tx.send(Cmd::Pause).is_ok() {
            assert!(t0.elapsed() < Duration::from_secs(5), "the worker did not end");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn worker_runs_a_program() {
        let h = spawn(|| {});
        let src = Source::Program {
            prog: Program::RiscvAsm(crate::demos::DEMOS[0].source.into()),
            name: "demo".into(),
            args: vec![],
            io: Default::default(),
        };
        let mut cfg = simpipe_core::config::preset("ooo-small").unwrap();
        cfg.sim.pipeview_capacity = 64;
        h.tx.send(Cmd::Load { source: src, cfg: Box::new(cfg) }).unwrap();
        h.tx.send(Cmd::Run).unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut finished = false;
        while Instant::now() < deadline {
            if let Some(s) = snapshot_event(&h, h.rx.recv_timeout(Duration::from_secs(1))) {
                if s.done {
                    assert!(s.stats.ipc > 0.0);
                    assert_eq!(s.pipeview.len(), 64);
                    finished = true;
                    break;
                }
            }
        }
        assert!(finished, "worker did not finish the demo");
    }

    fn load_tiny(h: &WorkerHandle) {
        let src = Source::Program {
            prog: Program::RiscvAsm(crate::wizard::EXAMPLE_ASM.into()),
            name: "tiny".into(),
            args: vec![],
            io: Default::default(),
        };
        let cfg = simpipe_core::config::preset("ooo-small").unwrap();
        h.tx.send(Cmd::Load { source: src, cfg: Box::new(cfg) }).unwrap();
    }

    /// The snapshot an event announces.
    fn snapshot_event(h: &WorkerHandle, ev: Result<Event, RecvTimeoutError>) -> Option<Box<Snapshot>> {
        match ev {
            Ok(Event::Snapshot) => Some(h.snapshots.take().expect("an announced snapshot")),
            _ => None,
        }
    }

    /// Next snapshot event (skipping logs and notices).
    fn next_snapshot(h: &WorkerHandle) -> Box<Snapshot> {
        let deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < deadline {
            if let Some(s) = snapshot_event(h, h.rx.recv_timeout(Duration::from_secs(1))) {
                return s;
            }
        }
        panic!("no snapshot");
    }

    /// Snapshots carry every core, record the chosen core's pipeline and
    /// disassemble the focused core's recent PCs.
    #[test]
    fn snapshots_carry_the_cores_and_follow_the_pipeline_core() {
        let h = spawn(|| {});
        let src = Source::Program {
            prog: Program::RiscvAsm(crate::demos::DEMOS[0].source.into()),
            name: "demo".into(),
            args: vec![],
            io: Default::default(),
        };
        let mut cfg = simpipe_core::config::preset("ooo-small").unwrap();
        cfg.cores = 2;
        cfg.sim.pipeview_capacity = 64;
        h.tx.send(Cmd::Load { source: src, cfg: Box::new(cfg) }).unwrap();
        let s0 = next_snapshot(&h);
        assert_eq!(s0.cores.cores.len(), 2);
        assert_eq!(s0.pipe_core, 0);
        h.tx.send(Cmd::SetPipelineCore(1)).unwrap();
        let s1 = next_snapshot(&h);
        assert_eq!(s1.pipe_core, 1);
        h.tx.send(Cmd::SetCoresFocus(Some(1))).unwrap();
        let _ = next_snapshot(&h);
        h.tx.send(Cmd::Step(400)).unwrap();
        let s2 = next_snapshot(&h);
        assert_eq!(s2.cycle, 400);
        assert!(s2.pipeview.iter().all(|r| r.tid == 1), "core 1's hardware thread");
        let trail = &s2.cores.cores[1].contexts[0].recent_pcs;
        assert!(!trail.is_empty());
        assert!(trail.iter().all(|pc| s2.cores_disasm.get(pc).is_some_and(|d| !d.is_empty())));
        // A core beyond the machine falls back to the last one.
        h.tx.send(Cmd::SetPipelineCore(9)).unwrap();
        assert_eq!(next_snapshot(&h).pipe_core, 1);
    }

    #[test]
    fn instruction_resolution_stepping() {
        let h = spawn(|| {});
        load_tiny(&h);
        let s0 = next_snapshot(&h);
        assert_eq!((s0.cycle, s0.committed), (0, 0));
        // One cycle at a time: the cycle counter moves by exactly one.
        h.tx.send(Cmd::Step(1)).unwrap();
        let s1 = next_snapshot(&h);
        assert_eq!(s1.cycle, 1);
        assert!(s1.fine);
        // One instruction: step cycles until the first instruction commits.
        h.tx.send(Cmd::StepInsts(1)).unwrap();
        let s2 = next_snapshot(&h);
        assert!(s2.committed >= 1, "{}", s2.committed);
        assert!(s2.cycle > s1.cycle);
        // The next instruction step commits more, in fewer cycles than a pipeline refill.
        h.tx.send(Cmd::StepInsts(1)).unwrap();
        let s3 = next_snapshot(&h);
        assert!(s3.committed > s2.committed);
        // Ten instructions at once.
        h.tx.send(Cmd::StepInsts(10)).unwrap();
        let s4 = next_snapshot(&h);
        assert!(s4.committed >= s3.committed + 10);
        assert!(s4.committed <= s3.committed + 10 + 16, "overshoot {}", s4.committed - s3.committed);
    }

    #[test]
    fn slow_speeds_are_paced() {
        let h = spawn(|| {});
        load_tiny(&h);
        let _ = next_snapshot(&h);
        h.tx.send(Cmd::SetSpeed(10)).unwrap();
        h.tx.send(Cmd::Run).unwrap();
        let t0 = Instant::now();
        let mut last = 0;
        while t0.elapsed() < Duration::from_millis(1050) {
            if let Some(s) = snapshot_event(&h, h.rx.recv_timeout(Duration::from_millis(100))) {
                last = s.cycle;
            }
        }
        h.tx.send(Cmd::Pause).unwrap();
        // About 10 cycles in one second (the first is immediate).
        assert!((8..=13).contains(&last), "{last} cycles at 10 cycles/s");
    }

    /// A UI that does not take the snapshots (a minimized window) holds one
    /// pending snapshot, not a queue; its output is merged, not lost.
    #[test]
    fn snapshots_never_pile_up() {
        let h = spawn(|| {});
        let src = ".data\nm: .ascii \"ab\"\n.text\n_start:\n  li s0, 3000\n1:\n  li a7, 64\n  li a0, 1\n  la a1, m\n  \
                   li a2, 2\n  ecall\n  addi s0, s0, -1\n  bnez s0, 1b\n  li a7, 93\n  li a0, 0\n  ecall\n";
        let prog = Program::RiscvAsm(src.into());
        let source = Source::Program { prog: prog.clone(), name: "ab".into(), args: vec![], io: Default::default() };
        let cfg = simpipe_core::config::preset("ooo-small").unwrap();
        h.tx.send(Cmd::Load { source, cfg: Box::new(cfg.clone()) }).unwrap();
        // Many snapshots, none taken.
        for _ in 0..200 {
            h.tx.send(Cmd::Step(97)).unwrap();
        }
        h.tx.send(Cmd::Run).unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut announced = 0;
        let mut stopped = false;
        while Instant::now() < deadline && !stopped {
            match h.rx.recv_timeout(Duration::from_millis(200)) {
                Ok(Event::Snapshot) => announced += 1,
                Ok(Event::Log(m)) => stopped = m.starts_with("stopped"),
                _ => {}
            }
        }
        assert!(stopped, "the run finishes");
        std::thread::sleep(Duration::from_millis(100));
        while let Ok(e) = h.rx.try_recv() {
            announced += usize::from(matches!(e, Event::Snapshot));
        }
        assert_eq!(announced, 1, "one snapshot announced while none was taken");
        let done = h.snapshots.take().filter(|s| s.done);
        assert!(h.snapshots.take().is_none(), "one pending snapshot");
        let s = done.expect("the run finishes");
        assert!(announced <= 2, "{announced} snapshots announced while none was taken");
        // Its output covers the whole run: the snapshots it replaced were merged into it.
        let mut sim = Simulation::new(cfg, &prog, &["ab".to_string()]).unwrap();
        let st = sim.run().unwrap();
        assert!(st.exit_code == Some(0));
        assert!(s.output_reset, "the first snapshot of the run started the output");
        assert_eq!(s.output_new, sim.output());
    }

    /// Program output arrives in increments that add up to the whole.
    #[test]
    fn output_arrives_in_increments() {
        let h = spawn(|| {});
        let src =
            ".data\nm: .ascii \"line\\n\"\n.text\n_start:\n  li s0, 400\n1:\n  li a7, 64\n  li a0, 1\n  la a1, m\n  \
                   li a2, 5\n  ecall\n  addi s0, s0, -1\n  bnez s0, 1b\n  li a7, 93\n  li a0, 0\n  ecall\n";
        let source = Source::Program {
            prog: Program::RiscvAsm(src.into()),
            name: "lines".into(),
            args: vec![],
            io: Default::default(),
        };
        h.tx.send(Cmd::Load { source, cfg: Box::new(simpipe_core::config::preset("ooo-small").unwrap()) }).unwrap();
        let mut console = crate::console::Console::default();
        let mut pieces = 0;
        loop {
            let mut s = next_snapshot(&h);
            if !s.output_new.is_empty() {
                pieces += 1;
            }
            assert!(s.output_new.len() < 2000, "only the new output: {} bytes", s.output_new.len());
            console.take(&mut s);
            if s.done {
                break;
            }
            h.tx.send(Cmd::Step(300)).unwrap();
        }
        assert!(pieces > 5, "{pieces} increments");
        assert_eq!(console.text(), "line\n".repeat(400));
        // A reset starts the output over.
        h.tx.send(Cmd::Reset).unwrap();
        let mut s = next_snapshot(&h);
        assert!(s.output_reset);
        console.take(&mut s);
        assert!(console.text().is_empty());
    }

    /// 26 MiB of output, read late: the simulator dropped its middle. The
    /// increments say so with a gap, and the Console ends with the
    /// program's last bytes.
    #[test]
    fn truncated_output_reaches_the_console_with_its_gap() {
        let h = spawn(|| {});
        let src = ".data\n.align 3\nbuf: .space 65536\n.text\n_start:\n  la t0, buf\n  li t1, 0\n  li t3, 26\n  \
                   lui s4, 16\nfill:\n  remu t2, t1, t3\n  addi t2, t2, 97\n  add t4, t0, t1\n  sb t2, 0(t4)\n  addi t1, t1, 1\n  \
                   blt t1, s4, fill\n  li s0, 416\nwrite:\n  li a7, 64\n  li a0, 1\n  la a1, buf\n  mv a2, s4\n  \
                   ecall\n  addi s0, s0, -1\n  bnez s0, write\n  li a7, 93\n  li a0, 0\n  ecall\n";
        let source = Source::Program {
            prog: Program::RiscvAsm(src.into()),
            name: "big".into(),
            args: vec![],
            io: Default::default(),
        };
        h.tx.send(Cmd::Load { source, cfg: Box::new(simpipe_core::config::preset("ooo-small").unwrap()) }).unwrap();
        let mut console = crate::console::Console::default();
        let mut s = next_snapshot(&h);
        console.take(&mut s);
        // The whole program in one step, then one more snapshot.
        h.tx.send(Cmd::Step(50_000_000)).unwrap();
        let mut s = next_snapshot(&h);
        assert!(s.done);
        let first = s.output_skipped;
        assert!(s.output_new.len() <= CONSOLE_KEEP);
        console.take(&mut s);
        h.tx.send(Cmd::SetCodeFocus(None)).unwrap();
        let mut s = next_snapshot(&h);
        assert!(s.output_skipped > 0, "the dropped middle arrives as a gap");
        assert!(s.output_new.len() <= CONSOLE_KEEP);
        console.take(&mut s);
        let total = 26u64 << 20;
        let text = console.text();
        let text = text.trim_end_matches('\n').as_bytes();
        assert!(text.len() <= 2 * CONSOLE_KEEP + 200, "{}", text.len());
        // The last bytes are the program's last bytes.
        let tail = &text[text.len() - 4096..];
        for (k, b) in tail.iter().enumerate() {
            let pos = total - 4096 + k as u64;
            assert_eq!(*b as u64, (pos % 65536) % 26 + 97);
        }
        let skipped = console.buf.not_kept();
        assert!(skipped >= total - 3 * CONSOLE_KEEP as u64 - (8 << 20) && first > 0, "{skipped}");
    }

    /// Standard error and output reach the Console apart, also when the UI
    /// takes the snapshots late (merged).
    #[test]
    fn standard_error_is_told_apart() {
        let h = spawn(|| {});
        let src = ".data\no: .ascii \"out\\n\"\ne: .ascii \"err\\n\"\n.text\n_start:\n  li s0, 50\n1:\n  li a7, 64\n  \
                   li a0, 1\n  la a1, o\n  li a2, 4\n  ecall\n  li a7, 64\n  li a0, 2\n  la a1, e\n  li a2, 4\n  ecall\n  \
                   addi s0, s0, -1\n  bnez s0, 1b\n  li a7, 93\n  li a0, 0\n  ecall\n";
        let source = Source::Program {
            prog: Program::RiscvAsm(src.into()),
            name: "streams".into(),
            args: vec![],
            io: Default::default(),
        };
        h.tx.send(Cmd::Load { source, cfg: Box::new(simpipe_core::config::preset("ooo-small").unwrap()) }).unwrap();
        let mut console = crate::console::Console::default();
        loop {
            let mut s = next_snapshot(&h);
            console.take(&mut s);
            if s.done {
                break;
            }
            h.tx.send(Cmd::Step(700)).unwrap();
        }
        let b = &console.buf;
        assert_eq!(b.len(), 100);
        for i in 0..100 {
            let r = b.row(i);
            let want =
                if i % 2 == 0 { ("out", crate::console::OutKind::Out) } else { ("err", crate::console::OutKind::Err) };
            assert_eq!((r.text, r.kind), want, "row {i}");
        }
        assert_eq!(b.err_rows(), 50);
    }

    /// Merged snapshots keep their segments and mark the gap between them.
    #[test]
    fn merged_snapshots_keep_their_streams() {
        use crate::console::{OutKind, OutSeg};
        let mut old = Box::new(test_snapshot("a\nb\n", false, 0));
        old.output_segs = vec![OutSeg { at: 2, kind: OutKind::Err, tid: 0 }];
        let mut new = test_snapshot("c\n", false, 10);
        new.output_segs = vec![OutSeg { at: 0, kind: OutKind::Err, tid: 4 }];
        merge_snapshots(old, &mut new);
        let mut c = crate::console::Console::default();
        c.take(&mut new);
        let rows: Vec<(String, OutKind, u32)> =
            (0..c.buf.len()).map(|i| (c.buf.row(i).text.to_string(), c.buf.row(i).kind, c.buf.row(i).tid)).collect();
        assert_eq!(
            rows,
            vec![
                ("a".into(), OutKind::Out, 0),
                ("b".into(), OutKind::Err, 0),
                ("10 bytes of program output not kept".into(), OutKind::Note, 0),
                ("c".into(), OutKind::Err, 4),
            ]
        );
        assert_eq!(c.buf.not_kept(), 10);
    }

    /// The Registers and Code tabs' hardware thread: its registers and PC,
    /// within the machine.
    #[test]
    fn snapshots_follow_the_chosen_hardware_thread() {
        let h = spawn(|| {});
        let src = Source::Program {
            prog: Program::RiscvAsm(crate::demos::DEMOS[0].source.into()),
            name: "demo".into(),
            args: vec![],
            io: Default::default(),
        };
        let mut cfg = simpipe_core::config::preset("ooo-small").unwrap();
        cfg.cores = 2;
        // The same machine simulated directly, for the expected registers.
        let mut sim = src.build(cfg.clone()).unwrap();
        sim.step(500).unwrap();
        let regs = |v: &[RegValue]| v.iter().map(|r| (r.name.clone(), r.value)).collect::<Vec<_>>();
        h.tx.send(Cmd::Load { source: src, cfg: Box::new(cfg) }).unwrap();
        assert_eq!(next_snapshot(&h).ctx, (0, 0));
        h.tx.send(Cmd::Step(500)).unwrap();
        let s0 = next_snapshot(&h);
        h.tx.send(Cmd::SetContext(1, 0)).unwrap();
        let s1 = next_snapshot(&h);
        assert_eq!(s1.ctx, (1, 0));
        assert_eq!(s1.cycle, s0.cycle);
        assert_eq!(s1.pc, s1.cores.cores[1].contexts[0].pc, "core 1's PC");
        assert_eq!(regs(&s0.regs), regs(&sim.regs(0, 0)));
        assert_eq!(regs(&s1.regs), regs(&sim.regs(1, 0)), "core 1's registers");
        assert_eq!((s0.pc, s1.pc), (sim.pc(0, 0), sim.pc(1, 0)));
        // Beyond the machine: the last core and its last thread.
        h.tx.send(Cmd::SetContext(7, 5)).unwrap();
        assert_eq!(next_snapshot(&h).ctx, (1, 0));
    }

    /// Every GPU event carries its launch's epoch, and a stale launch's
    /// snapshot never replaces a newer one's.
    #[test]
    fn gpu_events_carry_their_launch() {
        let src = crate::demos::DEMOS.iter().find(|d| d.kind == crate::demos::DemoKind::Simt).unwrap().source;
        let bufs = vec![
            BufSpec { ty: BufType::F32, count: 256, init: "iota".into() },
            BufSpec { ty: BufType::F32, count: 256, init: "2".into() },
            BufSpec { ty: BufType::F32, count: 256, init: "zero".into() },
        ];
        let h = spawn(|| {});
        let launch = |epoch: u64, run: bool| Cmd::GpuLaunch {
            cfg: Box::new(simpipe_core::gpu::preset("edu-tiny").unwrap()),
            source: src.into(),
            grid: [2, 1, 1],
            block: [128, 1, 1],
            buffers: bufs.clone(),
            scalars: vec![256],
            chunk: 50,
            speed: GpuSpeed::Max,
            run,
            epoch,
        };
        // A restart: the first launch is abandoned at once.
        h.tx.send(launch(1, true)).unwrap();
        h.tx.send(launch(2, false)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut latest = None;
        while Instant::now() < deadline {
            match h.rx.recv_timeout(Duration::from_millis(300)) {
                Ok(Event::GpuSnapshot) => {
                    // What the app shows: it accepts only the current launch's
                    // snapshots (`gpu_event_current`); a late one from the
                    // abandoned launch may still arrive and is ignored there.
                    if let Some(s) = h.gpu_snapshots.take() {
                        if crate::app::gpu_event_current(true, 2, s.epoch) {
                            latest = Some(s.epoch);
                        }
                    }
                }
                Ok(Event::GpuDone(e, _)) | Ok(Event::GpuError(e, _)) => assert_eq!(e, 1, "only launch 1 can end"),
                Ok(_) => {}
                Err(_) if latest == Some(2) => break,
                Err(_) => {}
            }
        }
        assert_eq!(latest, Some(2), "the paused second launch's snapshot is the last one shown");
        // The mailbox keeps the newer launch's snapshot over a stale one.
        let m: Mailbox<GpuSnap> = Mailbox::default();
        let snap = |epoch| {
            Box::new(GpuSnap {
                epoch,
                stats: Default::default(),
                buffers: vec![],
                running: false,
                cores: None,
                plan: None,
            })
        };
        assert!(m.put(snap(5), merge_gpu));
        assert!(!m.put(snap(4), merge_gpu), "still pending: no second notice");
        assert_eq!(m.take().map(|s| s.epoch), Some(5));
        assert!(m.take().is_none());
    }

    #[test]
    fn random_buffers_differ_per_parameter() {
        let b = BufSpec { ty: BufType::F32, count: 64, init: "rand".into() };
        // The buffers of a launch share one stream: the second continues it.
        let mut stream = Default::default();
        let first = b.initial_words(&mut stream).unwrap();
        assert_ne!(first, b.initial_words(&mut stream).unwrap());
    }

    #[test]
    fn run_after_finish_runs_again() {
        let h = spawn(|| {});
        let src = Source::Program {
            prog: Program::RiscvAsm(crate::demos::DEMOS[0].source.into()),
            name: "demo".into(),
            args: vec![],
            io: Default::default(),
        };
        let mut cfg = simpipe_core::config::preset("ooo-small").unwrap();
        cfg.sim.pipeview_capacity = 16;
        h.tx.send(Cmd::Load { source: src, cfg: Box::new(cfg) }).unwrap();
        let wait_done = |h: &WorkerHandle| {
            let deadline = Instant::now() + Duration::from_secs(30);
            while Instant::now() < deadline {
                if let Some(s) = snapshot_event(h, h.rx.recv_timeout(Duration::from_secs(1))) {
                    if s.done {
                        return Some(s.stats.insts);
                    }
                }
            }
            None
        };
        h.tx.send(Cmd::Run).unwrap();
        let first = wait_done(&h).expect("first run finishes");
        // Running a finished program rebuilds it and runs it again.
        h.tx.send(Cmd::Run).unwrap();
        let second = wait_done(&h).expect("second run finishes");
        assert_eq!(first, second);
    }
}
