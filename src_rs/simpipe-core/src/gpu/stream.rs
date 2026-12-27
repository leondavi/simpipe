//! Streams: in-order queues of host-device copies, kernel launches and
//! events, executed on one clock.
//!
//! * **Copies** move data over the host link (`GpuConfig::host_link`). A
//!   copy of `b` bytes occupies its direction of the link for `ceil(b /
//!   bytes_per_cycle)` cycles (`bandwidth_gbs / clock_ghz` bytes per GPU
//!   cycle) and completes `latency` cycles after its last byte, so an
//!   unloaded copy takes `latency + ceil(b / bytes_per_cycle)` cycles. Copies in one direction queue for the link; with
//!   `full_duplex`, uploads and downloads overlap. An upload's data reaches
//!   device memory, and a download's data is read, when the copy completes.
//!   Copies are limited by the link only: their device-memory traffic is not
//!   simulated.
//! * **Launches** run the cycle-level model. Kernels of different streams
//!   run at the same time and share the L2, the crossbar and the DRAM.
//! * **Events**: `record` marks the point in a stream after everything
//!   submitted to it before; `wait` holds a stream until the most recent
//!   `record` of that event (in submission order) has been reached.
//!
//! Commands of one stream run one after another; commands of different
//! streams overlap whenever their dependences allow.
//!
//! **Work-group dispatch with concurrent kernels (left-over policy, CU
//! granularity).** A CU holds the WGs of one kernel at a time. Every cycle
//! the kernels are visited in launch order; each may dispatch WGs (as a
//! single launch would) to the CUs that hold no WGs of another kernel. An
//! older kernel therefore keeps every CU it can fill, and a younger kernel
//! starts on the CUs the older ones leave free (because they have fewer
//! WGs than CUs, or have no WGs left to dispatch), taking over CUs as they
//! drain. Two small kernels that each need only part of the GPU run side
//! by side.
//!
//! A kernel's statistics count the cycles from its launch to its end; its
//! cache, crossbar and DRAM counters are those of the shared memory system
//! during that time (they include the traffic of kernels that ran at the
//! same time). Caches stay warm from one kernel to the next within a run.
//! The dirty L2 lines are written back to DRAM when a kernel ends with no
//! other kernel running: a kernel that ends while another still runs leaves
//! the shared L2 to it, and the last one writes back the lines of every
//! kernel that overlapped it (`l2_flush_lines`). A kernel alone writes back
//! exactly what it stored, as a launch does.

use super::asm::Kernel;
use super::config::{GpuConfig, HostLinkConfig};
use super::sm;
use super::snapshot::GpuCoresSnapshot;
use super::stats::LaunchStats;
use crate::mem::{CacheStats, Dram, DramStats, GuestMemory, MemSystem, XbarStats};
use crate::types::{SimError, SimResult};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

/// Most streams of one device.
pub const MAX_STREAMS: usize = 64;

/// A command of a stream.
#[derive(Clone, Debug)]
pub enum Command {
    /// Copy `data` from the host to device address `addr`.
    Upload { addr: u64, data: Vec<u8> },
    /// Copy `len` bytes at device address `addr` to the host.
    Download { addr: u64, len: u64 },
    /// Launch a kernel.
    Launch { kernel: Arc<Kernel>, grid: [u32; 3], block: [u32; 3], params: Vec<u32> },
    /// Record an event.
    Record { event: String },
    /// Wait for the most recent record of an event.
    Wait { event: String },
}

impl Command {
    fn kind(&self) -> &'static str {
        match self {
            Command::Upload { .. } => "upload",
            Command::Download { .. } => "download",
            Command::Launch { .. } => "launch",
            Command::Record { .. } => "record",
            Command::Wait { .. } => "wait",
        }
    }
}

/// When a command ran.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CommandTiming {
    pub stream: u32,
    /// `upload`, `download`, `launch`, `record` or `wait`.
    pub kind: String,
    /// Kernel name, event name or buffer description.
    pub label: String,
    /// Cycle the command was submitted.
    pub submit: u64,
    /// Cycle it started (its stream reached it and its dependences were met).
    pub start: u64,
    /// Cycle it completed.
    pub end: u64,
    /// Bytes copied (copies).
    pub bytes: u64,
}

/// Where a command of a plan in progress stands (see
/// [`PlanRun::command_states`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CommandState {
    /// Not started: its stream has not reached it, or it waits for an event.
    #[default]
    Queued,
    /// A copy in flight or a launch running.
    Running,
    Done,
}

/// Host-link counters.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LinkStats {
    pub uploads: u64,
    pub downloads: u64,
    pub upload_bytes: u64,
    pub download_bytes: u64,
    /// Cycles each direction of the link was transferring.
    pub upload_busy_cycles: u64,
    pub download_busy_cycles: u64,
}

/// GPU cycles a copy of `bytes` takes on an unloaded link, at a GPU clock of
/// `clock_ghz`.
pub fn copy_cycles(link: &HostLinkConfig, clock_ghz: f64, bytes: u64) -> u64 {
    (link.latency as u64).saturating_add(transfer_cycles(link, clock_ghz, bytes))
}

fn transfer_cycles(link: &HostLinkConfig, clock_ghz: f64, bytes: u64) -> u64 {
    // Saturates (float to integer casts do) for links slower than the
    // configuration accepts.
    (bytes as f64 / link.bytes_per_cycle(clock_ghz)).ceil() as u64
}

/// Statistics of the shared memory system at one moment.
#[derive(Clone)]
struct MemSnap {
    caches: Vec<CacheStats>,
    dram: DramStats,
    xbar: Option<XbarStats>,
}

impl MemSnap {
    fn take(ms: &MemSystem) -> Self {
        MemSnap {
            caches: ms.caches.iter().map(|c| c.stats_now()).collect(),
            dram: ms.dram.stats.clone(),
            xbar: ms.xbar.as_ref().map(|x| x.stats.clone()),
        }
    }

    fn restore(&self, ms: &mut MemSystem) {
        for (c, s) in ms.caches.iter_mut().zip(&self.caches) {
            c.set_stats(s.clone());
        }
        ms.dram.stats = self.dram.clone();
        if let (Some(x), Some(s)) = (ms.xbar.as_mut(), &self.xbar) {
            x.stats = s.clone();
        }
    }

    /// `self - before`, counter by counter.
    fn minus(&self, before: &MemSnap) -> MemSnap {
        MemSnap {
            caches: self.caches.iter().zip(&before.caches).map(|(a, b)| sub_stats(a, b)).collect(),
            dram: sub_stats(&self.dram, &before.dram),
            xbar: match (&self.xbar, &before.xbar) {
                (Some(a), Some(b)) => Some(sub_stats(a, b)),
                _ => self.xbar.clone(),
            },
        }
    }
}

/// `a - b` for statistics structures: every number, also inside lists and
/// nested structures, is subtracted (unsigned counters saturate at 0),
/// except the values that are not counts: the most MSHR entries live at
/// once (a maximum, see `Running::peaks`) and what the DRAM channels have
/// booked ahead (a level), which keep `a`'s value.
fn sub_stats<T: Serialize + serde::de::DeserializeOwned + Clone>(a: &T, b: &T) -> T {
    use serde_json::Value;
    fn sub(a: &Value, b: &Value) -> Value {
        match (a, b) {
            (Value::Number(x), Value::Number(y)) => match (x.as_u64(), y.as_u64()) {
                (Some(x), Some(y)) => Value::from(x.saturating_sub(y)),
                _ => Value::from(x.as_f64().unwrap_or(0.0) - y.as_f64().unwrap_or(0.0)),
            },
            (Value::Array(x), Value::Array(y)) => {
                Value::Array(x.iter().enumerate().map(|(i, v)| y.get(i).map_or(v.clone(), |w| sub(v, w))).collect())
            }
            (Value::Object(x), Value::Object(y)) => Value::Object(
                x.iter()
                    .map(|(k, v)| {
                        let not_count = k == "mshr_peak_live" || k == "channel_busy_ahead";
                        (k.clone(), y.get(k).filter(|_| !not_count).map_or(v.clone(), |w| sub(v, w)))
                    })
                    .collect(),
            ),
            _ => a.clone(),
        }
    }
    let (va, vb) = (serde_json::to_value(a), serde_json::to_value(b));
    match (va, vb) {
        (Ok(va), Ok(vb)) => serde_json::from_value(sub(&va, &vb)).unwrap_or_else(|_| a.clone()),
        _ => a.clone(),
    }
}

struct Queued {
    id: usize,
    cmd: Command,
    /// For a wait: the record command it waits for.
    dep: Option<usize>,
}

struct Copy {
    id: usize,
    stream: usize,
    end: u64,
    /// Upload: (address, data) written at the end. Download: (address,
    /// length) read at the end.
    upload: Option<(u64, Vec<u8>)>,
    download: Option<(u64, u64)>,
}

struct Running<'a> {
    id: usize,
    stream: usize,
    run: sm::Stepper<'a>,
    snap: MemSnap,
    /// Per cache, the most MSHR entries live at once since the launch,
    /// up to the last launch after it (which restarted the caches' peaks).
    peaks: Vec<u64>,
}

/// Fold the caches' current MSHR peaks into `peaks`.
fn fold_peaks(peaks: &mut [u64], ms: &MemSystem) {
    for (p, c) in peaks.iter_mut().zip(&ms.caches) {
        *p = (*p).max(c.stats_now().mshr_peak_live);
    }
}

/// A device's streams, executed on a clock that the owner advances (see
/// [`Runtime::advance_to`]). [`super::Gpu::run_plan`] drives one to the end
/// of a [`Plan`]; the heterogeneous mode advances one in step with the CPU
/// cores.
pub(crate) struct Runtime<'a> {
    cfg: Arc<GpuConfig>,
    /// Warp size seen by kernels (differs from `cfg.warp_size` under MIMD).
    lws: u32,
    link: HostLinkConfig,
    /// Device memory and its allocations.
    pub mem: GuestMemory,
    pub allocs: Vec<(u64, u64)>,
    /// The memory system shared by all kernels.
    pub ms: MemSystem,
    /// Global-memory placeholders lent to running launches (see
    /// `sm::Stepper::memory_mut`): the device memory is swapped into a
    /// launch only while it runs.
    scratch: Vec<&'a mut GuestMemory>,
    streams: Vec<VecDeque<Queued>>,
    /// Command each stream is executing.
    busy: Vec<Option<usize>>,
    copies: Vec<Copy>,
    /// Running kernels, oldest first.
    kernels: Vec<Running<'a>>,
    /// Every cycle before `now` has been simulated.
    pub now: u64,
    up_free: u64,
    down_free: u64,
    pub timings: Vec<CommandTiming>,
    done: Vec<bool>,
    last_record: HashMap<String, usize>,
    pub events: BTreeMap<String, u64>,
    /// Finished launches: (command id, statistics), in completion order.
    pub finished: Vec<(usize, LaunchStats)>,
    /// Finished downloads: (command id, data), in completion order.
    pub downloaded: Vec<(usize, Vec<u8>)>,
    pub link_stats: LinkStats,
    mem_base: u64,
    /// The DRAM is shared with a CPU (heterogeneous mode): the end-of-launch
    /// write-back does not drain it.
    shared_dram: bool,
    /// A launch that fails while it runs (a fault, a deadlock) ends with an
    /// entry in `failed` instead of stopping the runtime (see
    /// `contain_failures`).
    contain: bool,
    /// Launches that failed: (command id, stream, error), in order.
    pub failed: Vec<(usize, usize, String)>,
    /// The device's custom-unit instances (see `set_units`).
    units: Option<Arc<sm::DeviceUnits>>,
    /// Keep the final compute-unit state of every launch that finishes,
    /// with the WGs and SGs of these CUs (all when the inner value is
    /// `None`); see `PlanRun::keep_final_cores`.
    keep_cores: Option<Option<Vec<u32>>>,
    /// Final compute-unit states kept: (command id, snapshot), in
    /// completion order.
    final_cores: Vec<(usize, GpuCoresSnapshot)>,
    /// End a bounded advance where a launch that started during it first
    /// issues (see `PlanRun::stop_at_first_issue`), and that cycle.
    stop_at_issue: bool,
    stop_at: Option<u64>,
}

impl<'a> Runtime<'a> {
    /// A runtime for a device of configuration `cfg` (the simulated one:
    /// `GpuConfig::effective`), `lws` its logical warp size, `ms` its memory
    /// system (from `gpu::noc::build`), with up to `scratch.len()` kernels
    /// running at once.
    pub(crate) fn new(
        cfg: Arc<GpuConfig>,
        lws: u32,
        link: HostLinkConfig,
        mem: GuestMemory,
        allocs: Vec<(u64, u64)>,
        ms: MemSystem,
        scratch: Vec<&'a mut GuestMemory>,
    ) -> Self {
        Runtime {
            cfg,
            lws,
            link,
            mem,
            allocs,
            ms,
            scratch,
            streams: Vec::new(),
            busy: Vec::new(),
            copies: Vec::new(),
            kernels: Vec::new(),
            now: 0,
            up_free: 0,
            down_free: 0,
            timings: Vec::new(),
            done: Vec::new(),
            last_record: HashMap::new(),
            events: BTreeMap::new(),
            finished: Vec::new(),
            downloaded: Vec::new(),
            link_stats: LinkStats::default(),
            mem_base: 0,
            shared_dram: false,
            contain: false,
            failed: Vec::new(),
            units: None,
            keep_cores: None,
            final_cores: Vec::new(),
            stop_at_issue: false,
            stop_at: None,
        }
    }

    /// The custom-unit instances of the device (`xop`), shared by its
    /// launches.
    pub(crate) fn set_units(&mut self, units: Option<Arc<sm::DeviceUnits>>) {
        self.units = units;
    }

    /// Launches running.
    #[cfg(test)]
    pub(crate) fn kernels_running(&self) -> usize {
        self.kernels.len()
    }

    /// The global-memory placeholders, those lent to launches still
    /// running included (the launches are dropped).
    pub(crate) fn take_scratch(&mut self) -> Vec<&'a mut GuestMemory> {
        let mut all = std::mem::take(&mut self.scratch);
        all.extend(self.kernels.drain(..).map(|k| k.run.into_memory()));
        all
    }

    /// Device memory sits at `base` of a DRAM shared with a CPU (see
    /// `sm::Engine::set_mem_base`); end-of-launch write-backs do not drain it.
    pub(crate) fn share_dram_at(&mut self, base: u64) {
        self.mem_base = base;
        self.shared_dram = true;
    }

    /// Append `cmd` to `stream` at the current cycle; returns its id.
    /// A launch that fails while it runs ends (its stream goes on with the
    /// next command) and is recorded in `failed`, instead of stopping the
    /// runtime with the error.
    pub(crate) fn contain_failures(&mut self) {
        self.contain = true;
    }

    pub(crate) fn submit(&mut self, stream: usize, cmd: Command, label: String) -> SimResult<usize> {
        if stream >= MAX_STREAMS {
            return Err(SimError::Config(format!("stream {stream} out of range (at most {MAX_STREAMS} streams)")));
        }
        if self.streams.len() <= stream {
            self.streams.resize_with(stream + 1, VecDeque::new);
            self.busy.resize(stream + 1, None);
        }
        let id = self.timings.len();
        let dep = match &cmd {
            Command::Wait { event } => Some(*self.last_record.get(event).ok_or_else(|| {
                SimError::Config(format!("wait for event `{event}`, which no earlier command records"))
            })?),
            Command::Record { event } => {
                self.last_record.insert(event.clone(), id);
                None
            }
            Command::Launch { kernel, grid, block, params } => {
                if grid.contains(&0) || block.contains(&0) {
                    return Err(SimError::Config(format!("launch of `{}`: dimensions must be >= 1", kernel.name)));
                }
                // A launch the device can never run is refused here, before
                // anything is simulated. Streams have no cooperative launch.
                sm::needs_cooperative(kernel, "streams have no cooperative launch; use `simpipe gpu --cooperative`")?;
                sm::check_launch(&self.cfg, kernel, params.len(), *grid, *block)
                    .map_err(|e| SimError::Config(format!("launch of `{}`: {e}", kernel.name)))?;
                None
            }
            _ => None,
        };
        let bytes = match &cmd {
            Command::Upload { data, .. } => data.len() as u64,
            Command::Download { len, .. } => *len,
            _ => 0,
        };
        self.timings.push(CommandTiming {
            stream: stream as u32,
            kind: cmd.kind().into(),
            label,
            submit: self.now,
            start: 0,
            end: 0,
            bytes,
        });
        self.done.push(false);
        self.streams[stream].push_back(Queued { id, cmd, dep });
        Ok(id)
    }

    /// Bytes of upload data held by queued or running uploads.
    pub(crate) fn queued_upload_bytes(&self) -> u64 {
        let queued: u64 = self
            .streams
            .iter()
            .flatten()
            .map(|q| match &q.cmd {
                Command::Upload { data, .. } => data.len() as u64,
                _ => 0,
            })
            .sum();
        queued + self.copies.iter().filter_map(|c| c.upload.as_ref()).map(|u| u.1.len() as u64).sum::<u64>()
    }

    /// Nothing queued or running.
    pub(crate) fn idle(&self) -> bool {
        self.kernels.is_empty() && self.copies.is_empty() && self.streams.iter().all(|q| q.is_empty())
    }

    /// Everything submitted to `stream` so far has completed.
    pub(crate) fn stream_idle(&self, stream: usize) -> bool {
        self.streams.get(stream).is_none_or(|q| q.is_empty()) && self.busy.get(stream).is_none_or(|b| b.is_none())
    }

    /// The first cycle at or after `now` at which the state can change by
    /// itself: `now` while kernels run or commands can start, else the next
    /// copy completion. None when idle or blocked forever.
    pub(crate) fn next_event(&self) -> Option<u64> {
        if !self.kernels.is_empty() || self.startable() {
            return Some(self.now);
        }
        self.copies.iter().map(|c| c.end).min()
    }

    /// Some stream's head command can start now.
    fn startable(&self) -> bool {
        self.streams
            .iter()
            .zip(&self.busy)
            .any(|(q, b)| b.is_none() && q.front().is_some_and(|h| h.dep.is_none_or(|d| self.done[d])))
    }

    fn complete(&mut self, id: usize, stream: usize, end: u64) {
        self.timings[id].end = end;
        self.done[id] = true;
        if self.busy[stream] == Some(id) {
            self.busy[stream] = None;
        }
    }

    /// Finish the copies that end at or before `now`.
    fn complete_copies(&mut self) {
        let now = self.now;
        let mut i = 0;
        while i < self.copies.len() {
            if self.copies[i].end > now {
                i += 1;
                continue;
            }
            let c = self.copies.remove(i);
            if let Some((addr, data)) = &c.upload {
                self.mem.write_bytes(*addr, data);
            }
            if let Some((addr, len)) = c.download {
                let mut out = vec![0u8; len as usize];
                self.mem.read_bytes(addr, &mut out);
                self.downloaded.push((c.id, out));
            }
            self.complete(c.id, c.stream, c.end);
        }
    }

    /// Start every command that can start at `now`.
    fn start_ready(&mut self) -> SimResult<()> {
        loop {
            let mut progress = false;
            for s in 0..self.streams.len() {
                while self.busy[s].is_none() {
                    let Some(head) = self.streams[s].front() else { break };
                    if head.dep.is_some_and(|d| !self.done[d]) {
                        break;
                    }
                    let q = self.streams[s].pop_front().expect("head");
                    progress = true;
                    self.start(s, q)?;
                }
            }
            if !progress {
                return Ok(());
            }
        }
    }

    fn start(&mut self, s: usize, q: Queued) -> SimResult<()> {
        let now = self.now;
        self.timings[q.id].start = now;
        match q.cmd {
            Command::Record { event } => {
                self.events.insert(event, now);
                self.complete(q.id, s, now);
            }
            Command::Wait { .. } => self.complete(q.id, s, now),
            Command::Upload { addr, data } => {
                let n = transfer_cycles(&self.link, self.cfg.clock_ghz, data.len() as u64);
                let free = if self.link.full_duplex { &mut self.up_free } else { &mut self.down_free };
                let begin = now.max(*free);
                *free = begin.saturating_add(n);
                self.link_stats.uploads += 1;
                self.link_stats.upload_bytes += data.len() as u64;
                self.link_stats.upload_busy_cycles = self.link_stats.upload_busy_cycles.saturating_add(n);
                let end = begin.saturating_add(n).saturating_add(self.link.latency as u64);
                self.busy[s] = Some(q.id);
                self.copies.push(Copy { id: q.id, stream: s, end, upload: Some((addr, data)), download: None });
            }
            Command::Download { addr, len } => {
                let n = transfer_cycles(&self.link, self.cfg.clock_ghz, len);
                let begin = now.max(self.down_free);
                self.down_free = begin.saturating_add(n);
                self.link_stats.downloads += 1;
                self.link_stats.download_bytes += len;
                self.link_stats.download_busy_cycles = self.link_stats.download_busy_cycles.saturating_add(n);
                let end = begin.saturating_add(n).saturating_add(self.link.latency as u64);
                self.busy[s] = Some(q.id);
                self.copies.push(Copy { id: q.id, stream: s, end, upload: None, download: Some((addr, len)) });
            }
            Command::Launch { kernel, grid, block, params } => {
                let scratch = self.scratch.pop().ok_or_else(|| {
                    SimError::Other(format!("more than {} kernels running at once", self.kernels.len()))
                })?;
                let mut eng =
                    sm::Engine::new_shared(Arc::clone(&self.cfg), kernel, &params, grid, block, scratch, &self.allocs)?;
                eng.set_units(self.units.as_ref())?;
                eng.set_logical_warp(self.lws);
                eng.set_start(now);
                eng.set_mem_base(self.mem_base);
                // The L2 is written back once the last running kernel ends
                // (see `step_kernels`).
                eng.set_end_write_back(false, !self.shared_dram);
                // The kernels running keep their MSHR peaks so far; the
                // caches' peaks start afresh for this one.
                for r in self.kernels.iter_mut() {
                    fold_peaks(&mut r.peaks, &self.ms);
                }
                let snap = MemSnap::take(&self.ms);
                for c in self.ms.caches.iter_mut() {
                    c.restart_mshr_peak();
                }
                let peaks = vec![0; self.ms.caches.len()];
                if self.stop_at_issue {
                    // Its first WGs are resident and issue from here on.
                    let first = now + self.cfg.kernel_launch_latency as u64 + self.cfg.block_launch_latency as u64 + 1;
                    self.stop_at = Some(self.stop_at.map_or(first, |s| s.min(first)));
                }
                self.busy[s] = Some(q.id);
                self.kernels.push(Running { id: q.id, stream: s, run: eng.start(), snap, peaks });
            }
        }
        Ok(())
    }

    /// Simulate every cycle before `target`. With `dram`, the kernels use
    /// that DRAM (shared with its owner) instead of their own.
    pub(crate) fn advance_to(&mut self, target: u64, dram: Option<&mut Dram>) -> SimResult<()> {
        if let Some(d) = &dram {
            debug_assert!(d.cfg.channels > 0);
        }
        let mut dram = dram;
        if let Some(d) = dram.as_deref_mut() {
            std::mem::swap(&mut self.ms.dram, d);
        }
        let r = self.advance_inner(target);
        if let Some(d) = dram {
            std::mem::swap(&mut self.ms.dram, d);
        }
        r
    }

    fn advance_inner(&mut self, target: u64) -> SimResult<()> {
        let mut target = target;
        loop {
            self.complete_copies();
            self.start_ready()?;
            // A bounded advance ends where a launch that started first
            // issues (the run to the end does not stop).
            if let Some(s) = self.stop_at {
                if s <= self.now {
                    self.stop_at = None;
                } else if target != u64::MAX {
                    target = target.min(s);
                }
            }
            if self.now >= target {
                return Ok(());
            }
            if self.idle() {
                // Nothing to simulate: the clock still reaches `target`.
                if target != u64::MAX {
                    self.now = target;
                }
                return Ok(());
            }
            let next_copy = self.copies.iter().map(|c| c.end).min();
            if self.kernels.is_empty() {
                self.now = match next_copy {
                    Some(c) => c.min(target),
                    None if target == u64::MAX => {
                        return Err(SimError::Other(
                            "streams are blocked: a wait can never be satisfied (its record is queued behind it)"
                                .into(),
                        ))
                    }
                    None => target,
                };
                continue;
            }
            // One kernel alone runs to the next copy completion (nothing
            // else can change before then); several run in lockstep.
            let step_to = if self.kernels.len() == 1 { next_copy.unwrap_or(target).min(target) } else { self.now + 1 };
            let end = self.step_kernels(step_to)?;
            self.now = end;
        }
    }

    /// Advance the running kernels to `step_to`; returns the cycle the
    /// runtime has reached (earlier when a kernel finished on the way).
    fn step_kernels(&mut self, step_to: u64) -> SimResult<u64> {
        let n = self.kernels.len();
        let multi = n > 1;
        let mut busy: Vec<Vec<bool>> =
            if multi { self.kernels.iter().map(|k| k.run.cu_busy()).collect() } else { vec![] };
        let parallel = step_to.saturating_sub(self.now) >= 256;
        let mut reached = step_to;
        let mut finished = vec![];
        let mut failed = vec![];
        for i in 0..n {
            if multi {
                let ncu = busy[i].len();
                let mask = (0..ncu).map(|c| !busy.iter().enumerate().any(|(j, b)| j != i && b[c])).collect();
                // The oldest kernel keeps every CU it can fill; younger ones
                // take a fair share of each CU the older ones leave free.
                self.kernels[i].run.set_cu_share(mask, i > 0);
            } else {
                // Alone again (the others ended): every CU.
                self.kernels[i].run.set_cu_share(Vec::new(), false);
            }
            let k = &mut self.kernels[i];
            std::mem::swap(k.run.memory_mut(), &mut self.mem);
            std::mem::swap(k.run.mem_system_mut(), &mut self.ms);
            let r = k.run.advance(step_to, parallel);
            std::mem::swap(k.run.mem_system_mut(), &mut self.ms);
            std::mem::swap(k.run.memory_mut(), &mut self.mem);
            match r {
                Ok(true) => {
                    reached = reached.min(k.run.cycle());
                    finished.push(i);
                }
                Ok(false) => {}
                Err(e) if self.contain => {
                    reached = reached.min(k.run.cycle());
                    failed.push((i, e.to_string()));
                }
                Err(e) => return Err(e),
            }
            if multi {
                busy[i] = self.kernels[i].run.cu_busy();
            }
        }
        // The last kernel to end writes back the shared L2: the dirty lines
        // of the kernels that overlapped it are written back with it, not
        // charged to a kernel that ended while another was still storing.
        if !finished.is_empty() && finished.len() + failed.len() == self.kernels.len() {
            let last = *finished.iter().max_by_key(|&&i| (self.kernels[i].run.cycle(), i)).expect("one finished");
            let k = &mut self.kernels[last];
            std::mem::swap(k.run.memory_mut(), &mut self.mem);
            std::mem::swap(k.run.mem_system_mut(), &mut self.ms);
            k.run.write_back_l2_now();
            std::mem::swap(k.run.mem_system_mut(), &mut self.ms);
            std::mem::swap(k.run.memory_mut(), &mut self.mem);
        }
        let mut ended: Vec<(usize, Option<String>)> =
            finished.into_iter().map(|i| (i, None)).chain(failed.into_iter().map(|(i, e)| (i, Some(e)))).collect();
        ended.sort_unstable_by_key(|e| e.0);
        for (i, err) in ended.into_iter().rev() {
            let k = self.kernels.remove(i);
            match err {
                None => self.finish_kernel(k)?,
                Some(e) => {
                    // Dropped where it failed: its stream goes on.
                    let (id, stream, end) = (k.id, k.stream, k.run.cycle());
                    self.scratch.push(k.run.into_memory());
                    self.failed.push((id, stream, e));
                    self.complete(id, stream, end);
                }
            }
        }
        Ok(reached.max(self.now))
    }

    fn finish_kernel(&mut self, mut k: Running<'a>) -> SimResult<()> {
        let end = k.run.cycle();
        let totals = MemSnap::take(&self.ms);
        let mut own = totals.minus(&k.snap);
        fold_peaks(&mut k.peaks, &self.ms);
        for (c, &p) in own.caches.iter_mut().zip(&k.peaks) {
            c.mshr_peak_live = p;
        }
        own.restore(&mut self.ms);
        std::mem::swap(k.run.mem_system_mut(), &mut self.ms);
        if let Some(detail) = &self.keep_cores {
            // The memory system holds this launch's own counters now.
            self.final_cores.push((k.id, k.run.cores_snapshot(detail.as_deref(), None)));
        }
        let (st, ms, scratch) = k.run.finish_parts()?;
        self.ms = ms;
        totals.restore(&mut self.ms);
        self.scratch.push(scratch);
        self.finished.push((k.id, st));
        self.complete(k.id, k.stream, end);
        Ok(())
    }

    /// The compute units of every launch running: (command id, snapshot),
    /// oldest first. Taking them does not change the run.
    fn running_cores(&mut self, detail: Option<&[u32]>) -> Vec<(usize, GpuCoresSnapshot)> {
        let mut out = Vec::with_capacity(self.kernels.len());
        for k in self.kernels.iter_mut() {
            // The shared memory system holds the L1 counters; those of the
            // launch are the counts since it started.
            std::mem::swap(k.run.mem_system_mut(), &mut self.ms);
            out.push((k.id, k.run.cores_snapshot(detail, Some(&k.snap.caches))));
            std::mem::swap(k.run.mem_system_mut(), &mut self.ms);
        }
        out
    }

    /// Where every command stands.
    fn command_states(&self) -> Vec<CommandState> {
        let mut st: Vec<CommandState> =
            self.done.iter().map(|&d| if d { CommandState::Done } else { CommandState::Queued }).collect();
        for id in self.busy.iter().flatten() {
            if let Some(s) = st.get_mut(*id) {
                if *s == CommandState::Queued {
                    *s = CommandState::Running;
                }
            }
        }
        st
    }

    /// The earliest cycle at which a launch that has not finished started
    /// or can start: the oldest running launch's start, else now.
    pub(crate) fn earliest_unfinished_start(&self) -> u64 {
        self.kernels.iter().map(|k| self.timings[k.id].start).min().unwrap_or(self.now).min(self.now)
    }

    /// Run until every submitted command completed.
    pub(crate) fn run_to_end(&mut self) -> SimResult<()> {
        self.advance_to(u64::MAX, None)
    }
}

/// A sequence of commands on streams, run by [`super::Gpu::run_plan`].
///
/// ```
/// use simpipe_core::gpu::{Gpu, preset, stream::Plan};
/// let mut gpu = Gpu::new(preset("edu-tiny").unwrap()).unwrap();
/// let k = Gpu::assemble("
///     .kernel twice
///     ld.arg r0, [0]
///     mov r1, %lid.x
///     shl r2, r1, 2
///     add r2, r2, r0
///     ld.global.u32 r3, [r2]
///     add r3, r3, r3
///     st.global.u32 [r2], r3
/// ").unwrap();
/// let buf = gpu.alloc(4 * 8);
/// let data: Vec<u8> = (1..=8u32).flat_map(|v| v.to_le_bytes()).collect();
/// let mut plan = Plan::new();
/// plan.upload(0, buf, &data);
/// plan.launch(0, &k, [1, 1, 1], [8, 1, 1], &[buf as u32]);
/// let d = plan.download(0, buf, 32);
/// let res = gpu.run_plan(&plan).unwrap();
/// assert_eq!(res.download_u32s(d), [2, 4, 6, 8, 10, 12, 14, 16]);
/// assert!(res.cycles > res.kernels[0].cycles);
/// ```
#[derive(Clone, Debug, Default)]
pub struct Plan {
    cmds: Vec<(u32, PlanCmd)>,
    kernels: Vec<Kernel>,
}

#[derive(Clone, Debug)]
enum PlanCmd {
    Upload { addr: u64, data: Vec<u8> },
    Download { addr: u64, len: u64 },
    Launch { kernel: usize, grid: [u32; 3], block: [u32; 3], params: Vec<u32> },
    Record(String),
    Wait(String),
}

impl Plan {
    pub fn new() -> Self {
        Plan::default()
    }

    /// Number of commands.
    pub fn len(&self) -> usize {
        self.cmds.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cmds.is_empty()
    }

    /// Copy `data` to device address `addr`. Returns the command index.
    pub fn upload(&mut self, stream: u32, addr: u64, data: &[u8]) -> usize {
        self.push(stream, PlanCmd::Upload { addr, data: data.to_vec() })
    }

    /// Copy `len` bytes from device address `addr` back to the host. Returns
    /// the command index; the data is [`PlanResult::download`] of it.
    pub fn download(&mut self, stream: u32, addr: u64, len: u64) -> usize {
        self.push(stream, PlanCmd::Download { addr, len })
    }

    /// Launch `kernel` (see [`super::Gpu::launch`]).
    pub fn launch(&mut self, stream: u32, kernel: &Kernel, grid: [u32; 3], block: [u32; 3], params: &[u32]) -> usize {
        let k = match self.kernels.iter().position(|x| x == kernel) {
            Some(i) => i,
            None => {
                self.kernels.push(kernel.clone());
                self.kernels.len() - 1
            }
        };
        self.push(stream, PlanCmd::Launch { kernel: k, grid, block, params: params.to_vec() })
    }

    /// Record event `name` in `stream`.
    pub fn record(&mut self, stream: u32, name: &str) -> usize {
        self.push(stream, PlanCmd::Record(name.into()))
    }

    /// Make `stream` wait for the most recent earlier record of `name`.
    pub fn wait(&mut self, stream: u32, name: &str) -> usize {
        self.push(stream, PlanCmd::Wait(name.into()))
    }

    fn push(&mut self, stream: u32, c: PlanCmd) -> usize {
        self.cmds.push((stream, c));
        self.cmds.len() - 1
    }

    /// Number of streams used.
    pub fn streams(&self) -> usize {
        self.cmds.iter().map(|c| c.0 as usize + 1).max().unwrap_or(0)
    }
}

/// The outcome of [`super::Gpu::run_plan`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanResult {
    /// Cycles from the start of the plan to the end of its last command.
    pub cycles: u64,
    /// Timing of every command, in plan order.
    pub commands: Vec<CommandTiming>,
    /// Statistics of every launch, in plan order.
    pub kernels: Vec<LaunchStats>,
    /// Data of every download, in plan order.
    #[serde(skip)]
    pub downloads: Vec<Vec<u8>>,
    /// Cycle of the last record of every event.
    pub events: BTreeMap<String, u64>,
    pub link: LinkStats,
    /// For each plan command, its index among the launches or downloads.
    #[serde(skip)]
    index: Vec<usize>,
}

impl PlanResult {
    /// The data of download command `cmd` (an index returned by
    /// [`Plan::download`]).
    pub fn download(&self, cmd: usize) -> &[u8] {
        &self.downloads[self.index[cmd]]
    }

    pub fn download_u32s(&self, cmd: usize) -> Vec<u32> {
        self.download(cmd).chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    pub fn download_f32s(&self, cmd: usize) -> Vec<f32> {
        self.download_u32s(cmd).into_iter().map(f32::from_bits).collect()
    }

    /// Statistics of launch command `cmd` (an index returned by [`Plan::launch`]).
    pub fn launch_stats(&self, cmd: usize) -> &LaunchStats {
        &self.kernels[self.index[cmd]]
    }

    /// Cycles between the records of two events.
    pub fn elapsed(&self, from: &str, to: &str) -> Option<u64> {
        Some(self.events.get(to)?.saturating_sub(*self.events.get(from)?))
    }

    /// Pretty JSON, with `schema_version` ([`crate::stats::SCHEMA_VERSION`])
    /// first.
    pub fn to_json(&self) -> String {
        crate::stats::versioned_json(self)
    }

    /// Short human-readable report: one line per command.
    pub fn summary(&self) -> String {
        let mut s = format!("plan: {} commands, {} cycles\n", self.commands.len(), self.cycles);
        for (i, c) in self.commands.iter().enumerate() {
            s.push_str(&format!(
                "  [{i:>3}] stream {:<2} {:<8} {:<24} {:>10} .. {:<10} ({} cycles{})\n",
                c.stream,
                c.kind,
                c.label,
                c.start,
                c.end,
                c.end - c.start,
                if c.bytes > 0 { format!(", {} bytes", c.bytes) } else { String::new() }
            ));
        }
        let l = &self.link;
        if l.uploads + l.downloads > 0 {
            s.push_str(&format!(
                "host link: {} uploads ({} B), {} downloads ({} B)\n",
                l.uploads, l.upload_bytes, l.downloads, l.download_bytes
            ));
        }
        s
    }
}

impl super::Gpu {
    /// Run `plan` on this device: copies over the host link, kernel
    /// launches and events on their streams, all on one clock starting at
    /// 0 (see the [module documentation](self)). Device memory keeps what
    /// the plan wrote; `last_stats` becomes the statistics of the last
    /// launch to finish.
    pub fn run_plan(&mut self, plan: &Plan) -> SimResult<PlanResult> {
        let mut scratch = PlanScratch::new(plan);
        let run = self.begin_plan(plan, &mut scratch)?;
        run.finish()
    }

    /// [`super::Gpu::run_plan`] in steps sized by `pace`, calling `stop`
    /// between them (to check for an interrupt). Returns the results of
    /// `run_plan` (whatever the steps), or `Ok(None)` once `stop` returned
    /// true: the plan is then abandoned, and device memory keeps what it
    /// wrote so far.
    pub fn run_plan_paced(
        &mut self,
        plan: &Plan,
        pace: &mut crate::pace::Pacer,
        stop: &mut dyn FnMut() -> bool,
    ) -> SimResult<Option<PlanResult>> {
        let mut scratch = PlanScratch::new(plan);
        let mut run = self.begin_plan(plan, &mut scratch)?;
        loop {
            let t0 = std::time::Instant::now();
            if !run.step(pace.cycles())? {
                break;
            }
            pace.took(t0.elapsed());
            if stop() {
                return Ok(None);
            }
        }
        run.finish().map(Some)
    }

    /// Start `plan` so that it can be advanced step by step (see
    /// [`PlanRun`]), for example to watch it while it runs. `scratch`
    /// holds the per-stream working memory of the launches (make it with
    /// [`PlanScratch::new`]). Running it to the end, in steps of any size,
    /// gives exactly the results of [`Gpu::run_plan`].
    ///
    /// ```
    /// use simpipe_core::gpu::{Gpu, preset, stream::{Plan, PlanScratch}};
    /// let mut gpu = Gpu::new(preset("edu-tiny").unwrap()).unwrap();
    /// let k = Gpu::assemble("
    ///     .kernel inc
    ///     ld.arg r0, [0]
    ///     mov r1, %lid.x
    ///     shl r2, r1, 2
    ///     add r2, r2, r0
    ///     ld.global.u32 r3, [r2]
    ///     add r3, r3, 1
    ///     st.global.u32 [r2], r3
    /// ").unwrap();
    /// let buf = gpu.alloc(4 * 8);
    /// let mut plan = Plan::new();
    /// plan.upload(0, buf, &[0u8; 32]);
    /// plan.launch(0, &k, [1, 1, 1], [8, 1, 1], &[buf as u32]);
    /// let d = plan.download(0, buf, 32);
    /// let mut scratch = PlanScratch::new(&plan);
    /// let mut run = gpu.begin_plan(&plan, &mut scratch).unwrap();
    /// while run.step(50).unwrap() {
    ///     assert!(run.commands_done() <= run.commands());
    /// }
    /// let res = run.finish().unwrap();
    /// assert_eq!(res.download_u32s(d), [1; 8]);
    /// ```
    pub fn begin_plan<'a>(&'a mut self, plan: &Plan, scratch: &'a mut PlanScratch) -> SimResult<PlanRun<'a>> {
        let units = self.custom_units()?;
        let eff = self.cfg.effective().into_owned();
        let lws = self.cfg.warp_size;
        let ms = self.take_warm_memory(&eff).unwrap_or_else(|| super::noc::build(&eff).ms);
        let mem = std::mem::take(&mut self.mem);
        let mut rt = Runtime::new(
            Arc::new(eff.clone()),
            lws,
            self.cfg.host_link,
            mem,
            self.allocations().to_vec(),
            ms,
            scratch.0.iter_mut().collect(),
        );
        rt.set_units(units);
        let label = |c: &PlanCmd| -> String {
            match c {
                PlanCmd::Upload { addr, data } => format!("{addr:#x} ({} B)", data.len()),
                PlanCmd::Download { addr, len } => format!("{addr:#x} ({len} B)"),
                PlanCmd::Launch { kernel, .. } => plan.kernels[*kernel].name.clone(),
                PlanCmd::Record(e) | PlanCmd::Wait(e) => e.clone(),
            }
        };
        let kernels: Vec<Arc<Kernel>> = plan.kernels.iter().cloned().map(Arc::new).collect();
        let mut submitted = Ok(());
        for (s, c) in &plan.cmds {
            let cmd = match c {
                PlanCmd::Upload { addr, data } => Command::Upload { addr: *addr, data: data.clone() },
                PlanCmd::Download { addr, len } => Command::Download { addr: *addr, len: *len },
                PlanCmd::Launch { kernel, grid, block, params } => Command::Launch {
                    kernel: Arc::clone(&kernels[*kernel]),
                    grid: *grid,
                    block: *block,
                    params: params.clone(),
                },
                PlanCmd::Record(e) => Command::Record { event: e.clone() },
                PlanCmd::Wait(e) => Command::Wait { event: e.clone() },
            };
            if let Err(e) = rt.submit(*s as usize, cmd, label(c)) {
                submitted = Err(e);
                break;
            }
        }
        let kinds = plan
            .cmds
            .iter()
            .map(|(_, c)| match c {
                PlanCmd::Launch { .. } => CmdKind::Launch,
                PlanCmd::Download { .. } => CmdKind::Download,
                _ => CmdKind::Other,
            })
            .collect();
        let run = PlanRun { gpu: self, rt: Some(rt), eff: Some(eff), kinds, error: None };
        // On an error the memory goes back to the device (see `Drop`).
        submitted?;
        Ok(run)
    }

    /// The time a copy of `bytes` takes on this device's idle host link.
    pub fn copy_cycles(&self, bytes: u64) -> u64 {
        copy_cycles(&self.cfg.host_link, self.cfg.clock_ghz, bytes)
    }
}

/// The working memory of a [`PlanRun`]: one placeholder per stream for the
/// global memory lent to its running launch.
pub struct PlanScratch(Vec<GuestMemory>);

impl PlanScratch {
    /// Room for `plan`'s streams.
    pub fn new(plan: &Plan) -> Self {
        PlanScratch((0..plan.streams()).map(|_| GuestMemory::new()).collect())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CmdKind {
    Launch,
    Download,
    Other,
}

/// A plan in progress, started by [`super::Gpu::begin_plan`]. It borrows
/// the device until it is finished or dropped (dropping it abandons the
/// plan; device memory keeps what the plan wrote so far).
///
/// The plan can be advanced in steps of any number of cycles and its
/// progress inspected between steps; the final results do not depend on
/// the steps taken.
pub struct PlanRun<'a> {
    gpu: &'a mut super::Gpu,
    /// None once finished or abandoned.
    rt: Option<Runtime<'a>>,
    /// The simulated configuration.
    eff: Option<GpuConfig>,
    kinds: Vec<CmdKind>,
    /// The error that ended the plan.
    error: Option<SimError>,
}

impl<'a> PlanRun<'a> {
    fn rt(&self) -> &Runtime<'a> {
        self.rt.as_ref().expect("a plan in progress")
    }

    /// Advance by at most `cycles` simulated cycles. Returns `Ok(true)`
    /// while the plan is unfinished. After an error the plan is over, later
    /// steps return `Ok(false)` and [`PlanRun::finish`] returns the error
    /// again.
    pub fn step(&mut self, cycles: u64) -> SimResult<bool> {
        if self.is_done() {
            return Ok(false);
        }
        let rt = self.rt.as_mut().expect("a plan in progress");
        let r = if rt.next_event().is_none() {
            // Blocked for ever (a wait whose record never comes): the run
            // to the end reports it.
            rt.run_to_end()
        } else {
            let target = rt.now.saturating_add(cycles.max(1));
            rt.advance_to(target, None)
        };
        match r {
            Ok(()) => Ok(!self.rt().idle()),
            Err(e) => {
                self.error = Some(e.clone());
                Err(e)
            }
        }
    }

    /// The plan ended, successfully or with an error.
    pub fn is_done(&self) -> bool {
        self.error.is_some() || self.rt().idle()
    }

    /// The error that ended the plan, if any.
    pub fn error(&self) -> Option<&SimError> {
        self.error.as_ref()
    }

    /// Cycles simulated so far (the end of the last command once the plan
    /// finished).
    pub fn cycle(&self) -> u64 {
        let rt = self.rt();
        let end = rt.timings.iter().map(|t| t.end).max().unwrap_or(0);
        if rt.idle() {
            end
        } else {
            rt.now
        }
    }

    /// Commands in the plan.
    pub fn commands(&self) -> usize {
        self.kinds.len()
    }

    /// Commands completed so far.
    pub fn commands_done(&self) -> usize {
        self.rt().done.iter().filter(|d| **d).count()
    }

    /// Timing of every command so far (`end` is 0 for those not completed).
    pub fn timings(&self) -> &[CommandTiming] {
        &self.rt().timings
    }

    /// The launches that finished: (command index, statistics), in
    /// completion order.
    pub fn finished(&self) -> &[(usize, LaunchStats)] {
        &self.rt().finished
    }

    /// Statistics so far of the launches still running: (command index,
    /// statistics), oldest first.
    pub fn running(&mut self) -> Vec<(usize, LaunchStats)> {
        let rt = self.rt.as_mut().expect("a plan in progress");
        let mut out = Vec::with_capacity(rt.kernels.len());
        for k in rt.kernels.iter_mut() {
            // The shared memory system holds the launch's memory counters.
            std::mem::swap(k.run.mem_system_mut(), &mut rt.ms);
            out.push((k.id, k.run.stats()));
            std::mem::swap(k.run.mem_system_mut(), &mut rt.ms);
        }
        out
    }

    /// Where every command stands, in command order.
    pub fn command_states(&self) -> Vec<CommandState> {
        self.rt().command_states()
    }

    /// The compute units of the launches running (see
    /// [`super::LaunchRun::cores_snapshot`]): (command index, snapshot),
    /// oldest first, with the WGs and SGs of the CUs in `detail` (all when
    /// `None`). The L1 counters are each launch's own. Taking them does not
    /// change the plan.
    pub fn cores_snapshots(&mut self, detail: Option<&[u32]>) -> Vec<(usize, GpuCoresSnapshot)> {
        self.rt.as_mut().expect("a plan in progress").running_cores(detail)
    }

    /// From now on, keep the final compute-unit state of each launch that
    /// finishes (with the WGs and SGs of the CUs in `detail`, all when
    /// `None`), for [`PlanRun::take_final_cores`]. Off by default: a plan
    /// run without it takes no snapshot.
    pub fn keep_final_cores(&mut self, detail: Option<Vec<u32>>) {
        self.rt.as_mut().expect("a plan in progress").keep_cores = Some(detail);
    }

    /// From now on (`on`), a step during which a launch starts ends where
    /// that launch's first WGs issue (`kernel_launch_latency +
    /// block_launch_latency + 1` cycles after its start) when that comes
    /// before the step's end, so that a viewer stepping the plan sees every
    /// launch with resident WGs, however short. The results do not depend
    /// on it, as on any steps.
    pub fn stop_at_first_issue(&mut self, on: bool) {
        let rt = self.rt.as_mut().expect("a plan in progress");
        rt.stop_at_issue = on;
        if !on {
            rt.stop_at = None;
        }
    }

    /// The final compute-unit states kept since the last call: (command
    /// index, snapshot), in completion order (see
    /// [`PlanRun::keep_final_cores`]).
    pub fn take_final_cores(&mut self) -> Vec<(usize, GpuCoresSnapshot)> {
        std::mem::take(&mut self.rt.as_mut().expect("a plan in progress").final_cores)
    }

    /// Device memory as the plan has written it so far.
    pub fn read_u32s(&self, addr: u64, n: usize) -> Vec<u32> {
        let mut b = vec![0u8; n * 4];
        self.rt().mem.peek_bytes(addr, &mut b);
        b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    /// Run the plan to its end and return its results, exactly those of
    /// [`super::Gpu::run_plan`].
    pub fn finish(mut self) -> SimResult<PlanResult> {
        if let Some(e) = self.error.take() {
            return Err(e);
        }
        let mut rt = self.rt.take().expect("a plan in progress");
        let run = rt.run_to_end();
        let Runtime { mem, ms, timings, finished, downloaded, events, link_stats, .. } = rt;
        self.gpu.mem = mem;
        run?;
        let mut index = vec![0; self.kinds.len()];
        let mut kernels = Vec::new();
        let mut downloads = Vec::new();
        let mut fin: HashMap<usize, LaunchStats> = finished.iter().cloned().collect();
        let mut dl: HashMap<usize, Vec<u8>> = downloaded.into_iter().collect();
        for (i, k) in self.kinds.iter().enumerate() {
            match k {
                CmdKind::Launch => {
                    index[i] = kernels.len();
                    kernels.push(fin.remove(&i).expect("every launch finished"));
                }
                CmdKind::Download => {
                    index[i] = downloads.len();
                    downloads.push(dl.remove(&i).expect("every download finished"));
                }
                CmdKind::Other => {}
            }
        }
        if let Some((_, st)) = finished.last() {
            self.gpu.last_stats = Some(st.clone());
        }
        if let Some(eff) = self.eff.take() {
            self.gpu.keep_warm_memory(&eff, ms);
        }
        Ok(PlanResult {
            cycles: timings.iter().map(|t| t.end).max().unwrap_or(0),
            commands: timings,
            kernels,
            downloads,
            events,
            link: link_stats,
            index,
        })
    }
}

impl Drop for PlanRun<'_> {
    fn drop(&mut self) {
        // Abandoned: the device keeps its memory as written so far.
        if let Some(rt) = self.rt.take() {
            self.gpu.mem = rt.mem;
        }
    }
}
