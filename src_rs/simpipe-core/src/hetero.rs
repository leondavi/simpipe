//! Heterogeneous mode: a CPU program drives a simulated GPU in the same
//! simulation.
//!
//! **Host interface.** The program talks to the device through a few
//! simpipe system calls (numbers in [`nr`]; `examples/hetero/simpipe_gpu.h`
//! wraps them for C). They allocate device memory, load a kernel (a bundled
//! example by name, or SIMT assembly text), queue uploads, downloads and
//! launches on streams, and query whether a stream has finished. Queued
//! commands run asynchronously, exactly as the streams of
//! [`crate::gpu::stream`]: an upload copies the host buffer when it is
//! queued (the program may reuse it at once), and a download's data lands in
//! host memory when the program's next query of that stream reports it
//! finished. Waiting is polling: `simpipe_gpu_sync` calls the query until it
//! succeeds, so a waiting CPU core keeps executing (as a driver spinning on
//! a completion flag would).
//!
//! **One clock.** The CPU cores and the GPU share one clock and run in
//! lockstep: the simulation loop simulates the GPU's cycles up to the
//! current cycle, then the cores' current cycle. The GPU therefore runs at
//! the CPU's clock frequency. When the GPU is idle (or only copies are in
//! flight) the loop skips cycles as usual. Results are deterministic.
//!
//! **One DRAM.** The GPU's L2 misses go to the CPU's DRAM (its configuration
//! is the CPU's `mem.dram`, not the GPU preset's), so CPU and GPU traffic
//! contend for the same channels, banks and buses. Device memory is a
//! separate region of the same channels: its addresses are placed at
//! [`GPU_MEM_BASE`] in the physical address space.
//!
//! Host-device copies use the GPU's `host_link` and are not DRAM traffic.

use crate::gpu::stream::{Command, CommandTiming, LinkStats, Runtime, MAX_STREAMS};
use crate::gpu::{GpuConfig, Kernel, LaunchStats, GLOBAL_BASE, GLOBAL_LIMIT};
use crate::mem::{Dram, GuestMemory};
use crate::types::{SimError, SimResult};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

/// Physical address of device address 0 in the shared DRAM.
pub const GPU_MEM_BASE: u64 = 1 << 46;

/// System call numbers of the device interface (RISC-V and x86-64).
pub mod nr {
    /// `alloc(bytes) -> device address`, or a negative errno.
    pub const GPU_ALLOC: u64 = 0x5160;
    /// `kernel(text, name) -> kernel id`: `text` is a NUL-terminated
    /// bundled kernel name (`"vector_add"`, `"reduce_shared.simt"`) or SIMT
    /// assembly; `name` (0 = the first) selects a kernel of the text.
    pub const GPU_KERNEL: u64 = 0x5161;
    /// `upload(stream, device address, host pointer, bytes) -> 0`.
    pub const GPU_UPLOAD: u64 = 0x5162;
    /// `download(stream, host pointer, device address, bytes) -> 0`.
    pub const GPU_DOWNLOAD: u64 = 0x5163;
    /// `launch(stream, kernel id, dims, params, nparams) -> 0`: `dims`
    /// points to six u32 (grid x, y, z, then WG x, y, z), `params` to
    /// `nparams` u32 kernel parameters.
    pub const GPU_LAUNCH: u64 = 0x5164;
    /// `query(stream) -> 1 if everything queued on it has finished, else
    /// 0`; stream -1 means all streams. A finished stream's downloads are
    /// written to host memory by this call. If a launch on the stream (on
    /// any stream, for -1) failed while it ran (a fault, a deadlock), the
    /// query that finds it finished returns -EIO instead of 1, once.
    pub const GPU_QUERY: u64 = 0x5165;
    /// `cycle() -> the current cycle` (of the shared clock).
    pub const GPU_CYCLE: u64 = 0x5166;
    pub const FIRST: u64 = GPU_ALLOC;
    pub const LAST: u64 = GPU_CYCLE;
}

const EIO: i64 = -5;
const EINVAL: i64 = -22;
const ENOMEM: i64 = -12;
const EFAULT: i64 = -14;

/// The `gpu` section of a CPU configuration.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HeteroConfig {
    /// GPU preset attached to the CPU (empty: no GPU).
    pub preset: String,
    /// `KEY=VALUE` overrides of the GPU configuration (dotted paths, as
    /// `simpipe gpu -s`).
    pub set: Vec<String>,
}

impl HeteroConfig {
    pub fn enabled(&self) -> bool {
        !self.preset.is_empty()
    }

    /// The GPU configuration, if a GPU is attached.
    pub fn gpu_config(&self) -> SimResult<Option<GpuConfig>> {
        if !self.enabled() {
            return Ok(None);
        }
        gpu_config_with(&self.preset, &self.set).map(Some)
    }
}

/// Rewrite the custom-unit `path`s of one GPU override `KEY=VALUE` that
/// sets the custom units (`custom_units=[...]`, the only key that can:
/// dotted paths do not index lists): `f` maps a path to its replacement
/// (`None` keeps it). Returns the new override when a path changed. Used
/// to make the paths of a file's `gpu.set` units absolute and to point the
/// units of an installed architecture at their copies.
pub fn map_setting_unit_paths(kv: &str, f: &mut dyn FnMut(&str) -> Option<String>) -> Option<String> {
    let (k, val) = kv.split_once('=')?;
    let (k, val) = (k.trim(), val.trim());
    if k != "custom_units" {
        return None;
    }
    let mut v = crate::config::parse_setting(val);
    let mut changed = false;
    for u in v.as_array_mut()? {
        let Some(p) = u.get("path").and_then(serde_json::Value::as_str).filter(|p| !p.is_empty()) else { continue };
        if let Some(n) = f(p) {
            u["path"] = serde_json::Value::String(n);
            changed = true;
        }
    }
    changed.then(|| format!("{k}={}", serde_json::to_string(&v).expect("JSON serializes")))
}

/// A GPU preset with `KEY=VALUE` overrides by dotted path, validated.
pub fn gpu_config_with(preset: &str, set: &[String]) -> SimResult<GpuConfig> {
    let gcfg = crate::gpu::preset(preset).ok_or_else(|| {
        SimError::Config(format!("unknown GPU preset `{preset}` (available: {})", crate::gpu::PRESETS.join(", ")))
    })?;
    let c = apply_gpu_sets(gcfg, set)?;
    c.validate()?;
    Ok(c)
}

/// `KEY=VALUE` overrides by dotted path over a GPU configuration (not
/// validated). `dram.preset=NAME` loads that DRAM technology; a
/// prefetcher's `kind` is set before the other keys and resets that
/// prefetcher to the new kind's defaults, as in
/// [`crate::config::SimConfig::set_all`].
pub fn apply_gpu_sets(gcfg: GpuConfig, set: &[String]) -> SimResult<GpuConfig> {
    if set.is_empty() {
        return Ok(gcfg);
    }
    let mut pairs = Vec::with_capacity(set.len());
    for kv in set {
        let (k, val) =
            kv.split_once('=').ok_or_else(|| SimError::Config(format!("GPU setting expects KEY=VALUE, got `{kv}`")))?;
        pairs.push((k.trim(), val.trim()));
    }
    crate::mem::prefetch::kind_first(&mut pairs, |kv| kv.0);
    let mut v = serde_json::to_value(&gcfg).expect("GPU configuration serializes");
    for (k, val) in pairs {
        let parsed = crate::config::parse_setting(val);
        let kind_of = crate::mem::prefetch::kind_target(k);
        let old_kind = kind_of
            .as_ref()
            .and_then(|p| v.pointer(&format!("{p}/kind")))
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        let mut node = &mut v;
        let parts: Vec<&str> = k.split('.').collect();
        for (i, part) in parts.iter().enumerate() {
            node = match node {
                serde_json::Value::Object(m) if !m.contains_key(*part) => {
                    if i > 0 && parts[i - 1] == "prefetcher" && m.contains_key("kind") {
                        return Err(SimError::Config(crate::mem::prefetch::unknown_param(k, part, m)));
                    }
                    return Err(SimError::Config(format!("unknown GPU config key `{k}`")));
                }
                n => n.get_mut(*part).ok_or_else(|| SimError::Config(format!("unknown GPU config key `{k}`")))?,
            };
        }
        *node = parsed;
        crate::mem::dram_presets::after_set(&mut v, k)?;
        if let Some(p) = &kind_of {
            crate::mem::prefetch::after_kind_set(&mut v, p, old_kind.as_deref());
        }
    }
    serde_json::from_value(v).map_err(|e| SimError::Config(format!("GPU configuration: {e}")))
}

/// GPU results of a heterogeneous run (in the CPU's statistics).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HeteroStats {
    /// GPU configuration name.
    pub gpu: String,
    /// The first finished launches (up to 256), in completion order, with
    /// their full statistics except the per-CU timeline. The `dram`
    /// counters of a launch are those of the shared DRAM during the launch
    /// (CPU traffic included). Every launch counts in `launches`,
    /// `kernel_totals` and `energy`.
    pub kernels: Vec<LaunchStats>,
    /// Finished launches in all.
    pub launches: u64,
    /// Every finished launch, totalled per kernel (in the order the kernels
    /// first finished).
    pub kernel_totals: Vec<KernelTotals>,
    /// Every command the program queued, in order.
    pub commands: Vec<CommandTiming>,
    pub link: LinkStats,
    /// Device memory allocated, in bytes.
    pub allocated_bytes: u64,
    /// Launches that failed while they ran (a fault, a deadlock), the first
    /// 256: stream, kernel and error. The program's query of the stream
    /// returned -EIO; failed launches are not in `launches`.
    pub failed: Vec<FailedLaunch>,
    /// Energy of the GPU's kernels: their CU, L1, L2 and crossbar
    /// components. Activity (dynamic) energy is summed over the launches;
    /// the device's static energy and CU clock energy are counted once over
    /// the cycles at least one kernel ran (the union of the launches' busy
    /// intervals), so kernels that overlap on several streams do not pay
    /// for the device twice; `seconds` is that busy time. The DRAM is
    /// shared with the CPU, so its energy, GPU traffic included, is in the
    /// CPU's energy report and not here.
    pub energy: crate::energy::EnergyReport,
}

/// A launch that failed while it ran.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FailedLaunch {
    pub stream: u32,
    pub kernel: String,
    /// Cycle at which it failed.
    pub cycle: u64,
    pub error: String,
}

/// Totals of every launch of one kernel in a heterogeneous run.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct KernelTotals {
    pub kernel: String,
    pub launches: u64,
    pub cycles: u64,
    pub warp_insts: u64,
    pub thread_insts: u64,
    pub dram_reads: u64,
    pub dram_writes: u64,
}

/// Launches whose full statistics a heterogeneous run keeps (the first
/// ones): a program that launches kernels in a loop would otherwise make
/// the host hold about 15 KB per launch.
const FULL_LAUNCHES: usize = 256;

/// The statistics of finished launches, folded as they finish.
#[derive(Default)]
struct Finished {
    kept: Vec<LaunchStats>,
    launches: u64,
    totals: Vec<KernelTotals>,
    /// The kernels' energy without their DRAM components (see
    /// `HeteroStats::energy`): seconds, SG instructions, components.
    seconds: f64,
    insts: u64,
    parts: Vec<crate::energy::EnergyComponent>,
    /// Busy intervals `[start, end)` of finished launches, in cycles,
    /// merged and sorted, that a launch still running or not yet started
    /// may overlap (older ones are dropped, see `forget_before`).
    busy: Vec<(u64, u64)>,
}

/// The energy component that, besides static power, is paid per cycle for
/// the whole device whatever a kernel does (the CU clock tree).
const PER_CYCLE: &str = "cu.clock";

impl Finished {
    /// Fold in launch `k`, which started at cycle `start`.
    fn add(&mut self, mut k: LaunchStats, start: u64) {
        self.launches += 1;
        // The launch's time base (see `energy::gpu_report`) and the part of
        // it no launch folded in before was running in: the device's
        // per-cycle energy of that part only is new.
        let span = k.cycles + k.l2_flush_cycles;
        let new = self.charge(start, start.saturating_add(span));
        let frac = if new == span { None } else { Some(new as f64 / span as f64) };
        let scale = |j: f64| frac.map_or(j, |f| j * f);
        self.seconds += scale(k.energy.seconds);
        self.insts += k.warp_insts;
        for c in k.energy.components.iter().filter(|c| c.name != "dram" && !c.name.starts_with("dram.")) {
            let dynamic_j = if c.name == PER_CYCLE { scale(c.dynamic_j) } else { c.dynamic_j };
            let static_j = scale(c.static_j);
            match self.parts.iter_mut().find(|p| p.name == c.name) {
                Some(p) => {
                    p.dynamic_j += dynamic_j;
                    p.static_j += static_j;
                }
                None => self.parts.push(crate::energy::EnergyComponent { dynamic_j, static_j, ..c.clone() }),
            }
        }
        let i = match self.totals.iter().position(|t| t.kernel == k.kernel) {
            Some(i) => i,
            None => {
                self.totals.push(KernelTotals { kernel: k.kernel.clone(), ..Default::default() });
                self.totals.len() - 1
            }
        };
        let t = &mut self.totals[i];
        t.launches += 1;
        t.cycles += k.cycles;
        t.warp_insts += k.warp_insts;
        t.thread_insts += k.thread_insts;
        t.dram_reads += k.dram.reads;
        t.dram_writes += k.dram.writes;
        if self.kept.len() < FULL_LAUNCHES {
            k.timeline = Vec::new();
            self.kept.push(k);
        }
    }

    /// Add the busy interval `[s, e)`; returns how many of its cycles were
    /// not busy yet.
    fn charge(&mut self, s: u64, e: u64) -> u64 {
        let (mut lo, mut hi, mut covered) = (s, e, 0);
        self.busy.retain(|&(a, b)| {
            // Disjoint and not adjacent: kept apart.
            if b < s || a > e {
                return true;
            }
            covered += b.min(e).saturating_sub(a.max(s));
            lo = lo.min(a);
            hi = hi.max(b);
            false
        });
        let i = self.busy.partition_point(|&(a, _)| a < lo);
        self.busy.insert(i, (lo, hi));
        (e - s) - covered
    }

    /// Forget the busy intervals that end by cycle `t`: every launch that
    /// has yet to finish started at or after `t`.
    fn forget_before(&mut self, t: u64) {
        self.busy.retain(|&(_, b)| b > t);
    }

    fn energy(&self) -> crate::energy::EnergyReport {
        let (seconds, insts, parts) = (self.seconds, self.insts, &self.parts);
        let dynamic_j: f64 = parts.iter().map(|c| c.dynamic_j).sum();
        let static_j: f64 = parts.iter().map(|c| c.static_j).sum();
        let total_j = dynamic_j + static_j;
        crate::energy::EnergyReport {
            seconds,
            total_j,
            dynamic_j,
            static_j,
            avg_power_w: if seconds > 0.0 { total_j / seconds } else { 0.0 },
            energy_per_inst_nj: if insts > 0 { total_j * 1e9 / insts as f64 } else { 0.0 },
            edp_js: total_j * seconds,
            components: parts.clone(),
            note: "GPU kernels only; the shared DRAM is in the CPU report".into(),
        }
    }
}

/// Global-memory placeholders lent to launches (see `gpu::stream`), reused
/// from device to device: at most one per stream of the devices that exist
/// at once.
static SCRATCH: Mutex<Vec<&'static mut GuestMemory>> = Mutex::new(Vec::new());

fn scratch(n: usize) -> Vec<&'static mut GuestMemory> {
    let mut pool = SCRATCH.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    (0..n).map(|_| pool.pop().unwrap_or_else(|| Box::leak(Box::new(GuestMemory::new())))).collect()
}

/// Streams a program may use (one kernel at a time per stream).
const STREAMS: usize = 8;
/// Largest single copy (256 MiB), queued upload data at once (1 GiB),
/// download data queued or finished but not yet delivered to the guest
/// (1 GiB) and kernels a program may load: limits on what one guest can
/// make the host hold.
const MAX_COPY: u64 = 1 << 28;
const MAX_QUEUED_UPLOADS: u64 = 1 << 30;
/// (The unit tests use a smaller download limit, to keep their memory low.)
const MAX_QUEUED_DOWNLOADS: u64 = if cfg!(test) { 4 << 20 } else { 1 << 30 };
const MAX_KERNELS: usize = 1024;

struct Pending {
    id: usize,
    stream: usize,
    host: u64,
    len: u64,
}

/// The device of a heterogeneous simulation.
pub struct HeteroDevice {
    cfg: GpuConfig,
    rt: Runtime<'static>,
    /// The kernels the program loaded (dropped with the device).
    kernels: Vec<Arc<Kernel>>,
    alloc_top: u64,
    downloads: Vec<Pending>,
    /// Finished downloads not yet delivered: (stream, host pointer, data).
    ready: Vec<(usize, u64, Vec<u8>)>,
    /// Statistics of the finished launches.
    finished: Finished,
    /// Launches that failed (the first `FULL_LAUNCHES`).
    failed: Vec<FailedLaunch>,
    /// Streams with a failed launch that no query has reported yet.
    stream_error: [bool; STREAMS],
}

impl Drop for HeteroDevice {
    fn drop(&mut self) {
        let mut pool = SCRATCH.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        pool.extend(self.rt.take_scratch());
    }
}

/// A shared handle to the device (held by the simulation and by every
/// hardware thread's system-call layer).
#[derive(Clone)]
pub struct DeviceHandle(Arc<Mutex<HeteroDevice>>);

impl std::fmt::Debug for DeviceHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DeviceHandle({})", self.lock().cfg.name)
    }
}

impl DeviceHandle {
    /// A device of configuration `cfg` whose custom units use `units` for
    /// their `python:` implementations.
    /// A `python:` unit without a provider fails at the first launch of a
    /// kernel that uses it.
    pub fn with_units(cfg: &GpuConfig, units: crate::ext::Units) -> SimResult<Self> {
        cfg.validate()?;
        let eff = Arc::new(cfg.effective().into_owned());
        let ms = crate::gpu::noc::build(&eff).ms;
        let mut rt =
            Runtime::new(eff, cfg.warp_size, cfg.host_link, GuestMemory::new(), Vec::new(), ms, scratch(STREAMS));
        rt.set_units(crate::gpu::sm::DeviceUnits::build(cfg, &units)?);
        rt.share_dram_at(GPU_MEM_BASE);
        rt.contain_failures();
        Ok(DeviceHandle(Arc::new(Mutex::new(HeteroDevice {
            cfg: cfg.clone(),
            rt,
            kernels: Vec::new(),
            alloc_top: GLOBAL_BASE,
            downloads: Vec::new(),
            ready: Vec::new(),
            finished: Finished::default(),
            failed: Vec::new(),
            stream_error: [false; STREAMS],
        }))))
    }

    /// A device of configuration `cfg`.
    pub fn new(cfg: &GpuConfig) -> SimResult<Self> {
        Self::with_units(cfg, crate::ext::Units::default())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HeteroDevice> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Simulate the GPU's cycles before `now`, with `dram` (the CPU's) as
    /// its DRAM.
    pub fn advance(&self, now: u64, dram: &mut Dram) -> SimResult<()> {
        let mut d = self.lock();
        if d.rt.now >= now {
            return Ok(());
        }
        let res = d.rt.advance_to(now, Some(dram));
        d.collect_downloads();
        d.collect_launches();
        res
    }

    /// The first cycle at which the device needs simulating (None: idle).
    pub fn next_event(&self) -> Option<u64> {
        self.lock().rt.next_event()
    }

    pub fn stats(&self) -> HeteroStats {
        let mut d = self.lock();
        d.collect_launches();
        let f = &d.finished;
        HeteroStats {
            gpu: d.cfg.name.clone(),
            kernels: f.kept.clone(),
            launches: f.launches,
            kernel_totals: f.totals.clone(),
            commands: d.rt.timings.clone(),
            link: d.rt.link_stats.clone(),
            allocated_bytes: d.rt.allocs.iter().map(|a| a.1).sum(),
            failed: d.failed.clone(),
            energy: f.energy(),
        }
    }

    /// Handle device system call `num` with arguments `a` for a thread
    /// whose memory is `mem`. Errors are negative errno values; a launch
    /// that fails while it runs is reported by the query of its stream.
    pub fn syscall(&self, num: u64, a: [u64; 6], mem: &mut GuestMemory) -> i64 {
        let mut d = self.lock();
        let stream = |s: u64| (s < STREAMS as u64).then_some(s as usize);
        match num {
            nr::GPU_ALLOC => d.alloc(a[0]),
            nr::GPU_KERNEL => d.load_kernel(mem, a[0], a[1]),
            nr::GPU_UPLOAD => {
                let Some(s) = stream(a[0]) else { return EINVAL };
                if a[3] > MAX_COPY || !d.in_device(a[1], a[3]) {
                    return EINVAL;
                }
                if a[2] == 0 || !mem.range_accessible(a[2], a[3]) {
                    return EFAULT;
                }
                // Queued uploads hold a copy of their data until they complete.
                if d.rt.queued_upload_bytes() + a[3] > MAX_QUEUED_UPLOADS {
                    return ENOMEM;
                }
                let mut data = vec![0u8; a[3] as usize];
                mem.read_bytes(a[2], &mut data);
                let label = format!("{:#x} ({} B)", a[1], a[3]);
                d.submit(s, Command::Upload { addr: a[1], data }, label)
            }
            nr::GPU_DOWNLOAD => {
                let Some(s) = stream(a[0]) else { return EINVAL };
                if a[3] > MAX_COPY || !d.in_device(a[2], a[3]) {
                    return EINVAL;
                }
                if a[1] == 0 || !mem.range_accessible(a[1], a[3]) {
                    return EFAULT;
                }
                // A download holds its data from when it runs until the
                // guest collects it (`GPU_QUERY`).
                if d.download_bytes() + a[3] > MAX_QUEUED_DOWNLOADS {
                    return ENOMEM;
                }
                let label = format!("{:#x} ({} B)", a[2], a[3]);
                match d.rt.submit(s, Command::Download { addr: a[2], len: a[3] }, label) {
                    Ok(id) => {
                        d.downloads.push(Pending { id, stream: s, host: a[1], len: a[3] });
                        0
                    }
                    Err(_) => EINVAL,
                }
            }
            nr::GPU_LAUNCH => {
                let Some(s) = stream(a[0]) else { return EINVAL };
                let Some(k) = d.kernels.get(a[1] as usize).cloned() else { return EINVAL };
                if a[4] > 256 {
                    return EINVAL;
                }
                if a[2] == 0
                    || !mem.range_accessible(a[2], 24)
                    || (a[4] > 0 && (a[3] == 0 || !mem.range_accessible(a[3], 4 * a[4])))
                {
                    return EFAULT;
                }
                let dim: Vec<u32> = (0..6).map(|i| mem.read_u32(a[2].wrapping_add(4 * i))).collect();
                // Sizes the device can never run are refused here, with
                // EINVAL, instead of failing the simulation when the launch
                // starts.
                let prod = |d: &[u32]| d.iter().fold(1u64, |p, &x| p.saturating_mul(x as u64));
                if dim.contains(&0) || prod(&dim[3..]) > 4096 || prod(&dim[..3]) > u32::MAX as u64 {
                    return EINVAL;
                }
                if (a[4] as u32) < k.params_used {
                    return EINVAL;
                }
                let params: Vec<u32> = (0..a[4]).map(|i| mem.read_u32(a[3].wrapping_add(4 * i))).collect();
                let label = k.name.clone();
                let cmd = Command::Launch {
                    kernel: k,
                    grid: [dim[0], dim[1], dim[2]],
                    block: [dim[3], dim[4], dim[5]],
                    params,
                };
                d.submit(s, cmd, label)
            }
            nr::GPU_QUERY => {
                let all = a[0] as i64 == -1;
                let done = if all {
                    d.rt.idle()
                } else {
                    match stream(a[0]) {
                        Some(s) => d.rt.stream_idle(s),
                        None => return EINVAL,
                    }
                };
                if !done {
                    return 0;
                }
                let mut i = 0;
                while i < d.ready.len() {
                    if all || d.ready[i].0 == a[0] as usize {
                        let (_, host, data) = d.ready.remove(i);
                        mem.write_bytes(host, &data);
                    } else {
                        i += 1;
                    }
                }
                // A failed launch is reported once, by the first query that
                // finds its stream finished.
                let failed = if all {
                    std::mem::replace(&mut d.stream_error, [false; STREAMS]).contains(&true)
                } else {
                    std::mem::take(&mut d.stream_error[a[0] as usize])
                };
                if failed {
                    EIO
                } else {
                    1
                }
            }
            nr::GPU_CYCLE => d.rt.now as i64,
            _ => -38,
        }
    }
}

impl HeteroDevice {
    fn submit(&mut self, s: usize, cmd: Command, label: String) -> i64 {
        match self.rt.submit(s, cmd, label) {
            Ok(_) => 0,
            Err(_) => EINVAL,
        }
    }

    /// Bytes of the downloads queued, running or finished and not yet
    /// delivered.
    fn download_bytes(&self) -> u64 {
        self.downloads.iter().map(|p| p.len).sum::<u64>() + self.ready.iter().map(|r| r.2.len() as u64).sum::<u64>()
    }

    /// `len` bytes at `addr` lie within one allocation (not across two, nor
    /// in the guard between them).
    fn in_device(&self, addr: u64, len: u64) -> bool {
        let Some(end) = addr.checked_add(len) else { return false };
        // Allocations are made at increasing addresses.
        let allocs = &self.rt.allocs;
        let i = allocs.partition_point(|&(s, _)| s <= addr);
        i > 0 && end <= allocs[i - 1].0 + allocs[i - 1].1
    }

    /// Reserve `bytes` of device memory (256-byte aligned, followed by an
    /// unmapped guard). The device address space is the limit
    /// (`GLOBAL_BASE..GLOBAL_LIMIT`, 3.5 GiB); nothing is written, because
    /// the device never frees memory, so a fresh range is still zero, and a
    /// reservation costs no host memory until data is copied in.
    fn alloc(&mut self, bytes: u64) -> i64 {
        const ALIGN: u64 = 256;
        let addr = self.alloc_top;
        let top = bytes
            .max(1)
            .checked_next_multiple_of(ALIGN)
            .and_then(|size| size.checked_add(ALIGN))
            .and_then(|span| addr.checked_add(span))
            .filter(|&t| t <= GLOBAL_LIMIT);
        let Some(top) = top else { return ENOMEM };
        self.alloc_top = top;
        self.rt.allocs.push((addr, bytes));
        addr as i64
    }

    fn load_kernel(&mut self, mem: &mut GuestMemory, text: u64, name: u64) -> i64 {
        if self.kernels.len() >= MAX_KERNELS {
            return ENOMEM;
        }
        let read = |mem: &mut GuestMemory, p: u64, max: usize| -> String {
            let mut v = Vec::new();
            for i in 0..max as u64 {
                match mem.read_u8(p.wrapping_add(i)) {
                    0 => break,
                    c => v.push(c),
                }
            }
            String::from_utf8_lossy(&v).into_owned()
        };
        let src = read(mem, text, 1 << 20);
        let kname = (name != 0).then(|| read(mem, name, 256));
        let k = if src.contains('\n') || src.contains(".kernel") {
            match &kname {
                Some(n) => crate::gpu::assemble_all(&src).ok().and_then(|ks| ks.into_iter().find(|k| &k.name == n)),
                None => crate::gpu::assemble(&src).ok(),
            }
        } else {
            bundled_kernel(&src).and_then(|p| Kernel::from_file(&p, kname.as_deref()).ok()).map(|x| x.0)
        };
        match k {
            Some(k) => {
                // One copy of each distinct kernel the program loads.
                let k = match self.kernels.iter().find(|x| ***x == k) {
                    Some(x) => Arc::clone(x),
                    None => Arc::new(k),
                };
                self.kernels.push(k);
                (self.kernels.len() - 1) as i64
            }
            None => EINVAL,
        }
    }

    /// Fold the statistics of the launches that finished into `finished`,
    /// and note the launches that failed.
    fn collect_launches(&mut self) {
        for (id, stream, error) in std::mem::take(&mut self.rt.failed) {
            self.stream_error[stream] = true;
            if self.failed.len() < FULL_LAUNCHES {
                let t = &self.rt.timings[id];
                self.failed.push(FailedLaunch { stream: stream as u32, kernel: t.label.clone(), cycle: t.end, error });
            }
        }
        for (id, st) in std::mem::take(&mut self.rt.finished) {
            let start = self.rt.timings[id].start;
            self.finished.add(st, start);
        }
        self.finished.forget_before(self.rt.earliest_unfinished_start());
    }

    /// Move finished downloads to `ready`.
    fn collect_downloads(&mut self) {
        for (id, data) in std::mem::take(&mut self.rt.downloaded) {
            if let Some(i) = self.downloads.iter().position(|p| p.id == id) {
                let p = self.downloads.remove(i);
                self.ready.push((p.stream, p.host, data));
            }
        }
    }
}

/// The file of a bundled GPU kernel: `vector_add`, `vector_add.simt`,
/// `opencl/saxpy.cl`.
fn bundled_kernel(name: &str) -> Option<String> {
    let mut names = vec![name.to_string()];
    if !name.contains('.') {
        names.push(format!("{name}.simt"));
    }
    names.iter().find_map(|n| {
        crate::examples::resolve(&format!("gpu/{n}"))
            .or_else(|| crate::examples::resolve(n))
            .map(|p| p.to_string_lossy().into_owned())
    })
}

/// Stream count check at compile time.
const _: () = assert!(STREAMS <= MAX_STREAMS);

#[cfg(test)]
mod tests {
    use super::map_setting_unit_paths;

    #[test]
    fn setting_unit_paths_are_rewritten() {
        let mut f = |p: &str| (p == "rel").then(|| "/abs/rel".to_string());
        assert_eq!(
            map_setting_unit_paths(
                r#" custom_units = [{"name":"a","path":"rel"},{"name":"b","path":"/x"},{"name":"c"}]"#,
                &mut f
            )
            .as_deref(),
            Some(r#"custom_units=[{"name":"a","path":"/abs/rel"},{"name":"b","path":"/x"},{"name":"c"}]"#)
        );
        // Nothing to change, or not the units.
        assert_eq!(map_setting_unit_paths(r#"custom_units=[{"name":"b","path":"/x"}]"#, &mut f), None);
        assert_eq!(map_setting_unit_paths("custom_units=not json", &mut f), None);
        assert_eq!(map_setting_unit_paths("custom_units.0.path=rel", &mut f), None);
        assert_eq!(map_setting_unit_paths("num_sms=4", &mut f), None);
        assert_eq!(map_setting_unit_paths("no equals sign", &mut f), None);
        // A Windows path written with single backslashes, as in a TOML
        // literal string.
        let mut g = |p: &str| (p == r"units\mac").then(|| r"C:\arch\units\mac".to_string());
        assert_eq!(
            map_setting_unit_paths(r#"custom_units=[{"name":"a","path":"units\mac"}]"#, &mut g).as_deref(),
            Some(r#"custom_units=[{"name":"a","path":"C:\\arch\\units\\mac"}]"#)
        );
    }

    #[test]
    fn gpu_settings_take_windows_paths_as_written() {
        let units = |set: &str| {
            let c = super::apply_gpu_sets(crate::gpu::preset("edu-small").unwrap(), &[set.to_string()]).unwrap();
            c.custom_units.iter().map(|u| (u.name.clone(), u.impl_.clone(), u.path.clone())).collect::<Vec<_>>()
        };
        let want = vec![("x".to_string(), "python:m:X".to_string(), r"C:\Users\me\AppData\Local\Temp\t0".to_string())];
        // As written, JSON-escaped, and with an escaped `impl` too.
        assert_eq!(
            units(r#"custom_units=[{"name":"x","impl":"python:m:X","path":"C:\Users\me\AppData\Local\Temp\t0"}]"#),
            want
        );
        assert_eq!(
            units(
                r#"custom_units=[{"name":"x","impl":"python:m:X","path":"C:\\Users\\me\\AppData\\Local\\Temp\\t0"}]"#
            ),
            want
        );
        assert_eq!(
            units(
                r#"custom_units=[{"name":"x","impl":"pyth\u006fn:m:X","path":"C:\\Users\\me\\AppData\\Local\\Temp\\t0"}]"#
            ),
            want
        );
    }

    use super::*;

    fn dev() -> (DeviceHandle, GuestMemory) {
        let d = DeviceHandle::new(&crate::gpu::preset("edu-tiny").unwrap()).unwrap();
        let mut m = GuestMemory::new();
        // A host buffer with launch dimensions and parameters.
        m.write_bytes(0x1000, &[0u8; 256]);
        (d, m)
    }

    fn dims(m: &mut GuestMemory, d: [u32; 6]) -> u64 {
        for (i, v) in d.iter().enumerate() {
            m.write_u32(0x2000 + 4 * i as u64, *v);
        }
        0x2000
    }

    /// Guest-supplied sizes, addresses, counts and dimensions at the edges
    /// of their ranges give an errno, never a panic or a huge host
    /// allocation.
    #[test]
    fn extreme_syscall_arguments_return_errors() {
        let (d, mut m) = dev();
        let call = |m: &mut GuestMemory, n: u64, a: [u64; 6]| d.syscall(n, a, m);
        // Allocation: sizes that overflow, or exceed the address space.
        for bytes in [u64::MAX, u64::MAX - 300, u64::MAX - 255, 1 << 63, 0xF000_0000] {
            assert_eq!(call(&mut m, nr::GPU_ALLOC, [bytes, 0, 0, 0, 0, 0]), ENOMEM, "alloc({bytes:#x})");
        }
        // Most of the address space in one go: a reservation, no host memory.
        let big = call(&mut m, nr::GPU_ALLOC, [0xD000_0000, 0, 0, 0, 0, 0]);
        assert_eq!(big as u64, GLOBAL_BASE);
        assert_eq!(call(&mut m, nr::GPU_ALLOC, [0x1000_0000, 0, 0, 0, 0, 0]), ENOMEM);
        let buf = call(&mut m, nr::GPU_ALLOC, [64, 0, 0, 0, 0, 0]) as u64;
        assert!(buf > GLOBAL_BASE);
        assert_eq!(d.lock().rt.mem.read_u32(buf), 0, "fresh device memory reads zero");
        // Copies: bad streams, lengths and ranges.
        for (s, dst, len) in [
            (8, buf, 4),
            (u64::MAX, buf, 4),
            (0, buf, MAX_COPY + 1),
            (0, buf, u64::MAX),
            (0, u64::MAX - 2, 4),
            (0, 0, 4),
            (0, buf, 0x100_0000),
        ] {
            assert_eq!(call(&mut m, nr::GPU_UPLOAD, [s, dst, 0x1000, len, 0, 0]), EINVAL, "upload {s} {dst:#x} {len}");
            assert_eq!(
                call(&mut m, nr::GPU_DOWNLOAD, [s, 0x1000, dst, len, 0, 0]),
                EINVAL,
                "download {s} {dst:#x} {len}"
            );
        }
        assert_eq!(call(&mut m, nr::GPU_UPLOAD, [0, buf, 0x1000, 64, 0, 0]), 0);
        // Kernels: unknown ids, unreadable text.
        assert_eq!(call(&mut m, nr::GPU_KERNEL, [0x9_0000_0000, 0, 0, 0, 0, 0]), EINVAL);
        let src = b".kernel k\n ld.param r0, [0]\n st.global.u32 [r0], r0\n\0";
        m.write_bytes(0x3000, src);
        let k = call(&mut m, nr::GPU_KERNEL, [0x3000, 0, 0, 0, 0, 0]);
        assert_eq!(k, 0);
        m.write_u32(0x1000, buf as u32);
        let ok = dims(&mut m, [1, 1, 1, 1, 1, 1]);
        for (s, kid, dp, np) in
            [(0, 5, ok, 1), (u64::MAX, 0, ok, 1), (0, 0, ok, 257), (0, 0, ok, 0), (0, u64::MAX, ok, 1)]
        {
            assert_eq!(call(&mut m, nr::GPU_LAUNCH, [s, kid, dp, 0x1000, np, 0]), EINVAL, "launch {s} {kid} {np}");
        }
        for bad in [
            [0, 1, 1, 1, 1, 1],
            [u32::MAX, u32::MAX, u32::MAX, 1, 1, 1],
            [65536, 65536, 2, 1, 1, 1],
            [1, 1, 1, u32::MAX, u32::MAX, u32::MAX],
            [1, 1, 1, 4097, 1, 1],
            [1, 1, 1, 64, 64, 2],
        ] {
            let p = dims(&mut m, bad);
            assert_eq!(call(&mut m, nr::GPU_LAUNCH, [0, 0, p, 0x1000, 1, 0]), EINVAL, "dims {bad:?}");
        }
        let ok = dims(&mut m, [1, 1, 1, 1, 1, 1]);
        assert_eq!(call(&mut m, nr::GPU_LAUNCH, [0, 0, ok, 0x1000, 1, 0]), 0);
        // Queries: streams out of range.
        assert_eq!(call(&mut m, nr::GPU_QUERY, [8, 0, 0, 0, 0, 0]), EINVAL);
        assert_eq!(call(&mut m, nr::GPU_QUERY, [u64::MAX - 1, 0, 0, 0, 0, 0]), EINVAL);
        // The queued work still runs.
        let mut dram = crate::mem::Dram::new(crate::config::preset("ooo-small").unwrap().mem.dram);
        d.advance(1_000_000, &mut dram).unwrap();
        assert_eq!(call(&mut m, nr::GPU_QUERY, [u64::MAX, 0, 0, 0, 0, 0]), 1);
        assert_eq!(d.lock().rt.mem.read_u32(buf), buf as u32);
    }

    #[test]
    fn queued_uploads_are_bounded() {
        let (d, mut m) = dev();
        let buf = d.syscall(nr::GPU_ALLOC, [MAX_COPY, 0, 0, 0, 0, 0], &mut m) as u64;
        let mut ok = 0;
        loop {
            match d.syscall(nr::GPU_UPLOAD, [0, buf, 0x1000, MAX_COPY, 0, 0], &mut m) {
                0 => ok += 1,
                e => {
                    assert_eq!(e, ENOMEM);
                    break;
                }
            }
        }
        assert_eq!(ok, (MAX_QUEUED_UPLOADS / MAX_COPY) as i32);
    }

    /// The device owns the kernels it loaded (one copy per distinct kernel)
    /// and frees them when it is dropped, with a launch still running; the
    /// running launch's placeholder memory goes back to the pool.
    #[test]
    fn dropping_a_device_frees_its_kernels() {
        let (d, mut m) = dev();
        let buf = d.syscall(nr::GPU_ALLOC, [64, 0, 0, 0, 0, 0], &mut m) as u64;
        m.write_bytes(0x3000, b".kernel k\n ld.param r0, [0]\n st.global.u32 [r0], r0\n\0");
        assert_eq!(d.syscall(nr::GPU_KERNEL, [0x3000, 0, 0, 0, 0, 0], &mut m), 0);
        assert_eq!(d.syscall(nr::GPU_KERNEL, [0x3000, 0, 0, 0, 0, 0], &mut m), 1);
        let k = {
            let dev = d.lock();
            assert!(Arc::ptr_eq(&dev.kernels[0], &dev.kernels[1]), "one copy of a kernel loaded twice");
            Arc::downgrade(&dev.kernels[0])
        };
        m.write_u32(0x1000, buf as u32);
        let p = dims(&mut m, [1, 1, 1, 1, 1, 1]);
        assert_eq!(d.syscall(nr::GPU_LAUNCH, [0, 0, p, 0x1000, 1, 0], &mut m), 0);
        let mut dram = crate::mem::Dram::new(crate::config::preset("ooo-small").unwrap().mem.dram);
        d.advance(2, &mut dram).unwrap();
        {
            let mut dev = d.lock();
            assert_eq!(dev.rt.kernels_running(), 1, "the launch is still running");
            // Every placeholder is recovered, the running launch's too.
            let all = dev.rt.take_scratch();
            assert_eq!(all.len(), STREAMS);
            assert_eq!(dev.rt.kernels_running(), 0);
            SCRATCH.lock().unwrap().extend(all);
        }
        drop(d);
        assert!(k.upgrade().is_none(), "the kernel is freed with the device");
    }

    /// Copies stay within one allocation, and host pointers the guest
    /// cannot access give EFAULT.
    #[test]
    fn copies_check_allocations_and_host_pointers() {
        let (d, mut m) = dev();
        let a = d.syscall(nr::GPU_ALLOC, [64, 0, 0, 0, 0, 0], &mut m) as u64;
        let b = d.syscall(nr::GPU_ALLOC, [64, 0, 0, 0, 0, 0], &mut m) as u64;
        for (dst, len) in [(a, 65), (a + 32, 64), (a + 64, 4), (b - 4, 8), (b + 60, 8)] {
            assert_eq!(d.syscall(nr::GPU_UPLOAD, [0, dst, 0x1000, len, 0, 0], &mut m), EINVAL, "upload {dst:#x} {len}");
            assert_eq!(
                d.syscall(nr::GPU_DOWNLOAD, [0, 0x1000, dst, len, 0, 0], &mut m),
                EINVAL,
                "download {dst:#x} {len}"
            );
        }
        assert_eq!(d.syscall(nr::GPU_UPLOAD, [0, a, 0x1000, 64, 0, 0], &mut m), 0);
        assert_eq!(d.syscall(nr::GPU_UPLOAD, [0, b + 60, 0x1000, 4, 0, 0], &mut m), 0);
        // Null and unmapped host pointers (strict guest memory).
        assert_eq!(d.syscall(nr::GPU_UPLOAD, [0, a, 0, 4, 0, 0], &mut m), EFAULT);
        assert_eq!(d.syscall(nr::GPU_DOWNLOAD, [0, 0, a, 4, 0, 0], &mut m), EFAULT);
        let mut strict = GuestMemory::new();
        strict.map_region(0x1000, 0x1000);
        strict.set_strict(true);
        assert_eq!(d.syscall(nr::GPU_UPLOAD, [0, a, 0x1000, 64, 0, 0], &mut strict), 0);
        assert_eq!(d.syscall(nr::GPU_UPLOAD, [0, a, 0x1fe0, 64, 0, 0], &mut strict), EFAULT);
        assert_eq!(d.syscall(nr::GPU_DOWNLOAD, [0, 0x9000, a, 4, 0, 0], &mut strict), EFAULT);
        m.write_bytes(0x3000, b".kernel k\n ld.param r0, [0]\n st.global.u32 [r0], r0\n\0");
        assert_eq!(d.syscall(nr::GPU_KERNEL, [0x3000, 0, 0, 0, 0, 0], &mut m), 0);
        assert_eq!(d.syscall(nr::GPU_LAUNCH, [0, 0, 0x9000, 0x1000, 1, 0], &mut strict), EFAULT);
        assert_eq!(d.syscall(nr::GPU_LAUNCH, [0, 0, 0x1000, 0x9000, 1, 0], &mut strict), EFAULT);
        assert!(!strict.has_fault(), "refused before touching guest memory");
    }

    /// A program that launches kernels in a loop: the first launches keep
    /// their full statistics, every launch counts in the totals and the
    /// energy.
    #[test]
    fn launch_statistics_are_bounded() {
        let (d, mut m) = dev();
        let buf = d.syscall(nr::GPU_ALLOC, [64, 0, 0, 0, 0, 0], &mut m) as u64;
        let src = b".kernel k\n ld.param r0, [0]\n st.global.u32 [r0], r0\n\0";
        m.write_bytes(0x3000, src);
        assert_eq!(d.syscall(nr::GPU_KERNEL, [0x3000, 0, 0, 0, 0, 0], &mut m), 0);
        m.write_u32(0x1000, buf as u32);
        let p = dims(&mut m, [1, 1, 1, 1, 1, 1]);
        let mut dram = crate::mem::Dram::new(crate::config::preset("ooo-small").unwrap().mem.dram);
        let n = FULL_LAUNCHES as u64 + 44;
        let mut now = 0;
        for _ in 0..n {
            assert_eq!(d.syscall(nr::GPU_LAUNCH, [0, 0, p, 0x1000, 1, 0], &mut m), 0);
            while let Some(e) = d.next_event() {
                now = now.max(e) + 1;
                d.advance(now, &mut dram).unwrap();
            }
        }
        let st = d.stats();
        assert_eq!(st.launches, n);
        assert_eq!(st.kernels.len(), FULL_LAUNCHES);
        assert!(st.kernels.iter().all(|k| k.timeline.is_empty()));
        assert_eq!(st.kernel_totals.len(), 1);
        let t = &st.kernel_totals[0];
        assert_eq!((t.kernel.as_str(), t.launches), ("k", n));
        assert_eq!(t.warp_insts, n * st.kernels[0].warp_insts);
        let kept_cycles: u64 = st.kernels.iter().map(|k| k.cycles).sum();
        let min_cycles = st.kernels.iter().map(|k| k.cycles).min().unwrap();
        assert!(t.cycles >= kept_cycles + (n - FULL_LAUNCHES as u64) * min_cycles);
        // The energy counts every launch, not only the kept ones.
        let kept_seconds: f64 = st.kernels.iter().map(|k| k.energy.seconds).sum();
        let min_seconds = st.kernels.iter().map(|k| k.energy.seconds).fold(f64::MAX, f64::min);
        assert!(st.energy.seconds >= kept_seconds + 0.999 * (n - FULL_LAUNCHES as u64) as f64 * min_seconds);
        assert!(st.energy.total_j > 0.0);
    }

    /// Launch `n` copies of a small kernel on `streams` streams (stream `i
    /// % streams`) at once, then run the device until it is idle.
    fn concurrent(n: usize, streams: u64) -> HeteroStats {
        let (d, mut m) = dev();
        let buf = d.syscall(nr::GPU_ALLOC, [4096, 0, 0, 0, 0, 0], &mut m) as u64;
        let src = b".kernel k\n ld.param r0, [0]\n mov r1, %tid.x\n shl r2, r1, 2\n add r2, r2, r0\n st.global.u32 [r2], r1\n\0";
        m.write_bytes(0x3000, src);
        assert_eq!(d.syscall(nr::GPU_KERNEL, [0x3000, 0, 0, 0, 0, 0], &mut m), 0);
        m.write_u32(0x1000, buf as u32);
        let p = dims(&mut m, [1, 1, 1, 32, 1, 1]);
        for i in 0..n as u64 {
            assert_eq!(d.syscall(nr::GPU_LAUNCH, [i % streams, 0, p, 0x1000, 1, 0], &mut m), 0);
        }
        let mut dram = crate::mem::Dram::new(crate::config::preset("ooo-small").unwrap().mem.dram);
        while let Some(e) = d.next_event() {
            d.advance(e + 1, &mut dram).unwrap();
        }
        d.stats()
    }

    /// The device's static and clock energy is paid once for the cycles in
    /// which any kernel runs: kernels overlapping on eight streams cost the
    /// static energy of their busy span, not of the sum of their durations,
    /// while their activity energy adds up. On one stream (no overlap) the
    /// totals are exactly the sums of the launches' own energy. (Every
    /// launch used to be charged the whole device for its duration, so
    /// eight streams reported the seconds and static energy of one.)
    #[test]
    fn overlapping_kernels_pay_the_device_static_energy_once() {
        let one = concurrent(16, 1);
        let eight = concurrent(16, 8);
        let span = |st: &HeteroStats| {
            let l = st.commands.iter().filter(|c| c.kind == "launch");
            l.clone().map(|c| c.end).max().unwrap() - l.map(|c| c.start).min().unwrap()
        };
        let busy =
            |st: &HeteroStats| st.commands.iter().filter(|c| c.kind == "launch").map(|c| c.end - c.start).sum::<u64>();
        // One stream: no overlap, and the sums are bit-identical.
        assert_eq!(span(&one), busy(&one));
        let sum = |f: &dyn Fn(&LaunchStats) -> f64| one.kernels.iter().fold(0.0, |a, k| a + f(k));
        assert_eq!(one.energy.seconds, sum(&|k| k.energy.seconds));
        let parts = |k: &LaunchStats, stat: bool| {
            k.energy
                .components
                .iter()
                .filter(|c| !c.name.starts_with("dram"))
                .map(|c| if stat { c.static_j } else { c.dynamic_j })
                .collect::<Vec<f64>>()
        };
        for (i, c) in one.energy.components.iter().enumerate() {
            assert_eq!(c.static_j, sum(&|k| parts(k, true)[i]), "{}", c.name);
            assert_eq!(c.dynamic_j, sum(&|k| parts(k, false)[i]), "{}", c.name);
        }
        // Eight streams: the kernels overlap.
        assert!(span(&eight) * 3 < busy(&eight), "span {} busy {}", span(&eight), busy(&eight));
        let freq = one.energy.seconds * 1e9 / busy(&one) as f64;
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs().max(1e-30);
        assert!(near(eight.energy.seconds, freq * span(&eight) as f64 / 1e9), "{}", eight.energy.seconds);
        let static_w = one.energy.static_j / one.energy.seconds;
        assert!(near(eight.energy.static_j, static_w * eight.energy.seconds), "{}", eight.energy.static_j);
        // Activity energy (all but the clock) is that of every launch.
        let act = |st: &HeteroStats| {
            st.energy.components.iter().filter(|c| c.name != PER_CYCLE).map(|c| c.dynamic_j).sum::<f64>()
        };
        let each = |st: &HeteroStats| {
            st.kernels
                .iter()
                .flat_map(|k| k.energy.components.iter())
                .filter(|c| c.name != PER_CYCLE && !c.name.starts_with("dram"))
                .map(|c| c.dynamic_j)
                .sum::<f64>()
        };
        assert!(near(act(&eight), each(&eight)));
        assert!(eight.energy.static_j < 0.5 * one.energy.static_j);
    }

    /// The busy-interval bookkeeping: overlaps are charged once, adjacent
    /// and disjoint intervals in full, and forgotten intervals are gone.
    #[test]
    fn busy_intervals_merge() {
        let mut f = Finished::default();
        assert_eq!(f.charge(10, 20), 10);
        assert_eq!(f.charge(15, 30), 10);
        assert_eq!(f.charge(30, 40), 10);
        assert_eq!(f.charge(50, 60), 10);
        assert_eq!(f.charge(0, 100), 100 - 30 - 10);
        assert_eq!(f.busy, [(0, 100)]);
        f.forget_before(100);
        assert!(f.busy.is_empty());
        assert_eq!(f.charge(200, 210), 10);
        assert_eq!(f.charge(100, 150), 50);
        assert_eq!(f.busy, [(100, 150), (200, 210)]);
    }

    /// Run the device until it is idle.
    fn drain(d: &DeviceHandle) {
        let mut dram = crate::mem::Dram::new(crate::config::preset("ooo-small").unwrap().mem.dram);
        while let Some(e) = d.next_event() {
            d.advance(e + 1, &mut dram).unwrap();
        }
    }

    /// Load SIMT text `src` (NUL-terminated here) as a kernel.
    fn kernel(d: &DeviceHandle, m: &mut GuestMemory, src: &str) -> u64 {
        m.write_bytes(0x3000, format!("{src}\0").as_bytes());
        let k = d.syscall(nr::GPU_KERNEL, [0x3000, 0, 0, 0, 0, 0], m);
        assert!(k >= 0, "{src}");
        k as u64
    }

    /// Launches the device can never run are refused with an errno: a
    /// kernel that needs a cooperative launch (`grid.sync`), one whose WG
    /// does not fit on a CU, and a null parameter pointer. (A `grid.sync`
    /// kernel used to stop the whole simulation when it ran.)
    #[test]
    fn launches_that_can_never_run_are_refused() {
        let (d, mut m) = dev();
        let buf = d.syscall(nr::GPU_ALLOC, [4096, 0, 0, 0, 0, 0], &mut m) as u64;
        m.write_u32(0x1000, buf as u32);
        let p = dims(&mut m, [1, 1, 1, 32, 1, 1]);
        let gs = kernel(&d, &mut m, ".kernel gs\n grid.sync\n");
        assert_eq!(d.syscall(nr::GPU_LAUNCH, [0, gs, p, 0x1000, 1, 0], &mut m), EINVAL);
        let big = kernel(&d, &mut m, ".kernel big\n .shared 1000000\n mov r0, 1\n");
        assert_eq!(d.syscall(nr::GPU_LAUNCH, [0, big, p, 0x1000, 1, 0], &mut m), EINVAL);
        let fill = kernel(&d, &mut m, ".kernel fill\n ld.param r0, [0]\n st.global.u32 [r0], r0\n");
        assert_eq!(d.syscall(nr::GPU_LAUNCH, [0, fill, p, 0, 1, 0], &mut m), EFAULT);
        assert_eq!(d.syscall(nr::GPU_LAUNCH, [0, fill, p, 0x1000, 1, 0], &mut m), 0);
        drain(&d);
        assert_eq!(d.syscall(nr::GPU_QUERY, [0, 0, 0, 0, 0, 0], &mut m), 1);
        assert_eq!(d.stats().launches, 1);
    }

    /// A kernel that faults or deadlocks while it runs fails its stream
    /// instead of stopping the simulation: the query that finds the stream
    /// finished returns -EIO once, other streams and later launches run
    /// normally, and the failures are in the statistics.
    #[test]
    fn a_failed_kernel_fails_its_stream_not_the_simulation() {
        let (d, mut m) = dev();
        let buf = d.syscall(nr::GPU_ALLOC, [4096, 0, 0, 0, 0, 0], &mut m) as u64;
        m.write_u32(0x1000, buf as u32);
        let w32 = dims(&mut m, [1, 1, 1, 32, 1, 1]);
        let oob = kernel(
            &d,
            &mut m,
            ".kernel oob\n ld.param r0, [0]\n mov r1, 0x7ffffff0\n add r2, r1, r0\n st.global.u32 [r2], r1\n",
        );
        let fill = kernel(
            &d,
            &mut m,
            ".kernel fill\n ld.param r0, [0]\n mov r1, %tid.x\n shl r2, r1, 2\n add r2, r2, r0\n st.global.u32 [r2], r1\n",
        );
        assert_eq!(d.syscall(nr::GPU_LAUNCH, [1, oob, w32, 0x1000, 1, 0], &mut m), 0);
        assert_eq!(d.syscall(nr::GPU_LAUNCH, [2, fill, w32, 0x1000, 1, 0], &mut m), 0);
        // Queued behind the failing kernel on its stream: still runs.
        assert_eq!(d.syscall(nr::GPU_LAUNCH, [1, fill, w32, 0x1000, 1, 0], &mut m), 0);
        drain(&d);
        let q = |m: &mut GuestMemory, s: i64| d.syscall(nr::GPU_QUERY, [s as u64, 0, 0, 0, 0, 0], m);
        assert_eq!(q(&mut m, 2), 1);
        assert_eq!(q(&mut m, 1), EIO);
        assert_eq!(q(&mut m, 1), 1, "reported once");
        assert_eq!(q(&mut m, -1), 1);
        assert_eq!(d.lock().rt.mem.read_u32(buf + 4 * 31), 31);
        // A deadlock (two barriers that never fill), reported by query(-1).
        let dead = kernel(
            &d,
            &mut m,
            ".kernel dead\n mov r1, %tid.x\n setp.lt.u32 p0, r1, 32\n @p0 bra F\n bar.sync 0\n exit\nF:\n bar.sync 1\n",
        );
        let w128 = dims(&mut m, [1, 1, 1, 128, 1, 1]);
        assert_eq!(d.syscall(nr::GPU_LAUNCH, [3, dead, w128, 0x1000, 1, 0], &mut m), 0);
        drain(&d);
        assert_eq!(q(&mut m, -1), EIO);
        assert_eq!(q(&mut m, 3), 1, "query(-1) reported it");
        let st = d.stats();
        assert_eq!(st.launches, 2, "failed launches are not counted as finished");
        let failed: Vec<(u32, &str)> = st.failed.iter().map(|f| (f.stream, f.kernel.as_str())).collect();
        assert_eq!(failed, [(1, "oob"), (3, "dead")]);
        assert!(st.failed[0].error.contains("out-of-bounds"), "{}", st.failed[0].error);
        assert!(st.failed[1].error.contains("deadlocked"), "{}", st.failed[1].error);
        assert!(st.failed.iter().all(|f| f.cycle > 0));
    }

    /// Downloads hold their data until the guest collects it: queued and
    /// undelivered download bytes are bounded (ENOMEM past the limit), and
    /// collecting them frees room again.
    #[test]
    fn queued_downloads_are_bounded() {
        let (d, mut m) = dev();
        const CHUNK: u64 = 1 << 20;
        let buf = d.syscall(nr::GPU_ALLOC, [CHUNK, 0, 0, 0, 0, 0], &mut m) as u64;
        let fits = (MAX_QUEUED_DOWNLOADS / CHUNK) as usize;
        for i in 0..fits {
            assert_eq!(d.syscall(nr::GPU_DOWNLOAD, [0, 0x10_0000, buf, CHUNK, 0, 0], &mut m), 0, "download {i}");
        }
        assert_eq!(d.syscall(nr::GPU_DOWNLOAD, [0, 0x10_0000, buf, 64, 0, 0], &mut m), ENOMEM);
        // Finished but not collected: still held.
        let mut dram = crate::mem::Dram::new(crate::config::preset("ooo-small").unwrap().mem.dram);
        let mut now = 1u64 << 20;
        while d.next_event().is_some() {
            d.advance(now, &mut dram).unwrap();
            now *= 2;
        }
        assert_eq!(d.lock().download_bytes(), MAX_QUEUED_DOWNLOADS);
        assert_eq!(d.syscall(nr::GPU_DOWNLOAD, [0, 0x10_0000, buf, 64, 0, 0], &mut m), ENOMEM);
        // Delivered to the guest: room again.
        let mut small = GuestMemory::new();
        assert_eq!(d.syscall(nr::GPU_QUERY, [u64::MAX, 0, 0, 0, 0, 0], &mut small), 1);
        assert_eq!(d.lock().download_bytes(), 0);
        assert_eq!(d.syscall(nr::GPU_DOWNLOAD, [0, 0x10_0000, buf, 64, 0, 0], &mut m), 0);
    }
}
