//! High-level simulation facade used by the CLI, the Python API and the GUI.

use std::collections::BTreeMap;
use std::time::Instant;

use crate::bpred::BranchUnit;
use crate::config::{CoreModel, SimConfig};
use crate::cpu::inorder::InOrderCore;
use crate::cpu::ooo::OooCore;
use crate::cpu::{CoreMemPorts, ThreadCtx};
use crate::guest_time::SimClock;
use crate::isa::riscv::RiscvFrontend;
use crate::isa::x86::X86Frontend;
use crate::isa::{run_functional, set_clock_timed, Frontend, RegValue};
use crate::loader::{elf_isa, is_elf, load_elf, LoadedImage};
use crate::mem::{GuestMemory, MemSystem};
use crate::meta::{sha256_hex, ProgramMeta, RunMeta};
use crate::pipeview::PipeRecord;
use crate::stats::{NamedCacheStats, PcProfile, Sample, SimStats};
use crate::trace::Gem5CsvTrace;
use crate::types::*;

mod cores_view;

/// A program to simulate.
#[derive(Clone, Debug)]
pub enum Program {
    /// A statically linked ELF executable (RISC-V or x86-64) or an x86-64 object.
    Elf(Vec<u8>),
    /// RISC-V assembly source assembled by the built-in assembler.
    RiscvAsm(String),
    /// Raw x86-64 machine code loaded at 0x400000 (entry at its start).
    X86Code(Vec<u8>),
    /// Legacy gem5 CSV trace text.
    Gem5Csv(String),
    /// A program continued from a saved state ([`crate::checkpoint`]).
    Checkpoint(crate::checkpoint::Checkpoint),
}

/// Environment every guest program starts with, identical on every host so
/// runs are reproducible. Entries given by the user override or extend it.
pub const DEFAULT_ENV: [&str; 3] = ["PATH=/usr/bin:/bin", "HOME=/", "LANG=C"];

/// Cycles [`Simulation::run`] advances per step ([`Simulation::run_step`],
/// which may go further while every core sleeps): a caller that runs in
/// steps of any size (to poll for interruption between them) gets the
/// results of `run`.
pub const RUN_STEP: u64 = 1 << 20;

/// The last cycle a run reaches, whatever `sim.max_cycles` (0 included):
/// about 4.3 days of simulated time at 3 GHz. Only jumps over sleeps get
/// there (simulating that many busy cycles would take years), and below it
/// counters of cycles times a width cannot overflow.
pub const MAX_CYCLES: u64 = 1 << 50;

/// The guest environment: [`DEFAULT_ENV`] with `extra` `KEY=VALUE` entries
/// replacing same-named defaults or appended.
pub fn guest_env(extra: &[String]) -> Vec<String> {
    let mut env: Vec<String> = DEFAULT_ENV.iter().map(|s| s.to_string()).collect();
    for kv in extra {
        let key = kv.split('=').next().unwrap_or("");
        match env.iter_mut().find(|e| e.split('=').next() == Some(key)) {
            Some(e) => *e = kv.clone(),
            None => env.push(kv.clone()),
        }
    }
    env
}

/// Inputs of a run besides the program and its arguments.
#[derive(Clone, Debug, Default)]
pub struct RunIo {
    /// Extra `KEY=VALUE` environment entries (see [`guest_env`]).
    pub env: Vec<String>,
    /// Bytes the program reads from standard input.
    pub stdin: Vec<u8>,
    /// Files the program can open: (guest path, contents). They are the
    /// initial contents of its in-memory file system: what it writes is
    /// never written back (see [`Simulation::written_files`]).
    pub files: Vec<(String, Vec<u8>)>,
    /// The implementations of `python:` custom units (none: only
    /// `builtin:` units can run).
    pub units: crate::ext::Units,
}

impl Program {
    /// Guess the program kind from a file path.
    pub fn from_file(path: &str) -> SimResult<Program> {
        let p = std::path::Path::new(path);
        if p.is_dir() {
            return Err(SimError::Load(format!(
                "{path} is a directory: use Simulation::from_trace_path (`simpipe trace`) for gem5 trace directories"
            )));
        }
        let data = crate::hostpath::read_input(path, crate::hostpath::MAX_PROGRAM_BYTES)
            .map_err(|e| SimError::Load(format!("{path}: {e}")))?;
        if is_elf(&data) {
            return Ok(Program::Elf(data));
        }
        if crate::checkpoint::Checkpoint::is_checkpoint(&data) {
            return crate::checkpoint::Checkpoint::from_bytes(&data)
                .map(Program::Checkpoint)
                .map_err(|e| SimError::Load(format!("{path}: {}", e.to_string().trim_start_matches("load error: "))));
        }
        let lower = path.to_lowercase();
        let text =
            String::from_utf8(data).map_err(|_| SimError::Load(format!("{path}: unrecognized binary format")))?;
        if lower.ends_with(".csv") {
            Ok(Program::Gem5Csv(text))
        } else if lower.ends_with(".simt") {
            Err(SimError::Load("SIMT kernels run on the GPU model (`simpipe gpu`), not the CPU".into()))
        } else {
            Ok(Program::RiscvAsm(text))
        }
    }

    /// Kind and SHA-256 of this program for [`RunMeta`] (no file name: the
    /// caller that loaded it from a file fills that in).
    pub fn meta(&self) -> ProgramMeta {
        let (kind, sha256) = match self {
            Program::Elf(d) => ("elf", sha256_hex(d)),
            Program::RiscvAsm(s) => ("riscv-asm", sha256_hex(s.as_bytes())),
            Program::X86Code(d) => ("x86-code", sha256_hex(d)),
            Program::Gem5Csv(s) => ("gem5-trace", sha256_hex(s.as_bytes())),
            Program::Checkpoint(c) => ("checkpoint", c.digest()),
        };
        ProgramMeta { name: String::new(), kind: kind.into(), sha256 }
    }

    /// The executable address ranges `(start, end)` of the program's image,
    /// so a listing can stop at the end of the code; `None` where the image
    /// does not say (checkpoints, traces).
    pub fn text_ranges(&self) -> Option<Vec<(Addr, Addr)>> {
        match self {
            Program::Elf(data) => load_elf(data, &mut GuestMemory::new()).ok().map(|img| img.text_ranges),
            Program::RiscvAsm(src) => crate::isa::riscv::asm::assemble(src)
                .ok()
                .map(|p| p.sections.iter().filter(|s| s.2).map(|s| (s.0, s.0 + s.1.len() as u64)).collect()),
            Program::X86Code(code) => Some(vec![(X86_CODE_BASE, X86_CODE_BASE + code.len() as u64)]),
            Program::Gem5Csv(_) | Program::Checkpoint(_) => None,
        }
    }

    pub fn isa(&self) -> SimResult<Isa> {
        Ok(match self {
            Program::Elf(d) => elf_isa(d)?,
            Program::RiscvAsm(_) => Isa::Riscv,
            Program::X86Code(_) => Isa::X86,
            Program::Gem5Csv(_) => Isa::Trace,
            Program::Checkpoint(c) => c.isa()?,
        })
    }

    /// Build a functional frontend for this program. `envs` extends the
    /// default guest environment ([`DEFAULT_ENV`]).
    pub fn frontend(
        &self,
        args: &[String],
        envs: &[String],
        echo: bool,
    ) -> SimResult<(Box<dyn Frontend>, BTreeMap<Addr, String>)> {
        self.frontend_io(args, &RunIo { env: envs.to_vec(), ..Default::default() }, echo)
    }

    /// Build a functional frontend with an environment and standard input.
    pub fn frontend_io(
        &self,
        args: &[String],
        io: &RunIo,
        echo: bool,
    ) -> SimResult<(Box<dyn Frontend>, BTreeMap<Addr, String>)> {
        let envs = guest_env(&io.env);
        match self {
            Program::Elf(data) => {
                let mut mem = GuestMemory::new();
                let img = load_elf(data, &mut mem)?;
                let syms = img.symbol_map();
                Ok((build_cpu_frontend(mem, &img, args, &envs, io, echo)?, syms))
            }
            Program::RiscvAsm(src) => {
                let prog = crate::isa::riscv::asm::assemble(src)?;
                let mut mem = GuestMemory::new();
                let img = prog.load(&mut mem);
                let syms = img.symbol_map();
                let mut fe = RiscvFrontend::new(mem, &img, args, &envs)?;
                fe.set_echo(echo);
                fe.set_stdin(io.stdin.clone());
                add_files(&mut fe.env, io)?;
                Ok((Box::new(fe), syms))
            }
            Program::X86Code(code) => {
                let mut fe = X86Frontend::from_code(code, X86_CODE_BASE);
                fe.set_echo(echo);
                fe.set_stdin(&io.stdin);
                add_files(&mut fe.env, io)?;
                Ok((Box::new(fe), BTreeMap::new()))
            }
            Program::Gem5Csv(text) => Ok((Box::new(Gem5CsvTrace::from_csv(text)?), BTreeMap::new())),
            Program::Checkpoint(c) => {
                // The saved process keeps its own arguments, environment,
                // standard input and files.
                if !io.env.is_empty() || !io.stdin.is_empty() || !io.files.is_empty() {
                    return Err(SimError::Config(
                        "a checkpoint carries its own environment, standard input and files: none can be given \
                         when restoring one"
                            .into(),
                    ));
                }
                // argv[0] (the file name a front end passes) is allowed.
                if args.len() > 1 {
                    return Err(SimError::Config(
                        "a checkpoint keeps the arguments the program was started with: none can be given when \
                         restoring one"
                            .into(),
                    ));
                }
                c.restore(echo)
            }
        }
    }
}

/// Where an x86-64 object's code is placed.
const X86_CODE_BASE: Addr = 0x40_0000;

/// Give the guest the run's input files.
fn add_files(env: &mut crate::syscall::LinuxEnv, io: &RunIo) -> SimResult<()> {
    for (path, data) in &io.files {
        env.add_file(path, data.clone()).map_err(SimError::Config)?;
    }
    Ok(())
}

fn build_cpu_frontend(
    mem: GuestMemory,
    img: &LoadedImage,
    args: &[String],
    envs: &[String],
    io: &RunIo,
    echo: bool,
) -> SimResult<Box<dyn Frontend>> {
    match img.isa {
        Isa::Riscv => {
            let mut fe = RiscvFrontend::new(mem, img, args, envs)?;
            fe.set_echo(echo);
            fe.set_stdin(io.stdin.clone());
            add_files(&mut fe.env, io)?;
            Ok(Box::new(fe))
        }
        Isa::X86 => {
            let mut fe = X86Frontend::new(mem, img, args, envs)?;
            fe.set_echo(echo);
            fe.set_stdin(&io.stdin);
            add_files(&mut fe.env, io)?;
            Ok(Box::new(fe))
        }
        other => Err(SimError::Load(format!("ISA {} cannot run on a CPU core", other.name()))),
    }
}

enum Core {
    Ooo(Box<OooCore>),
    InOrder(Box<InOrderCore>),
}

impl Core {
    fn tick(&mut self, now: Cycle, mem: &mut MemSystem) -> bool {
        match self {
            Core::Ooo(c) => c.tick(now, mem),
            Core::InOrder(c) => c.tick(now, mem),
        }
    }
    fn done(&self) -> bool {
        match self {
            Core::Ooo(c) => c.done,
            Core::InOrder(c) => c.done,
        }
    }
    fn next_event(&mut self, now: Cycle) -> Cycle {
        match self {
            Core::Ooo(c) => {
                if c.done {
                    Cycle::MAX
                } else {
                    c.next_event(now)
                }
            }
            Core::InOrder(c) => {
                if c.done {
                    Cycle::MAX
                } else {
                    c.next_event(now)
                }
            }
        }
    }
    fn skip_idle(&mut self, now: Cycle, k: u64) {
        match self {
            Core::Ooo(c) => c.skip_idle(now, k),
            Core::InOrder(c) => c.skip_idle(now, k),
        }
    }
    fn last_commit(&self) -> Cycle {
        match self {
            Core::Ooo(c) => c.last_commit,
            Core::InOrder(c) => c.last_commit,
        }
    }
    fn insts(&self) -> u64 {
        match self {
            Core::Ooo(c) => c.stats.insts,
            Core::InOrder(c) => c.stats.insts,
        }
    }
    /// Hardware threads of this core (no allocation: called every cycle).
    fn threads(&mut self) -> impl Iterator<Item = &mut ThreadCtx> {
        let (one, many) = match self {
            Core::Ooo(c) => (Some(c.threads_mut()), None),
            Core::InOrder(c) => (None, Some(c.threads_mut())),
        };
        one.into_iter().flatten().chain(many.into_iter().flatten())
    }
    /// The first error a hardware thread raised (cleared), with where it
    /// happened (checked every cycle).
    fn take_error(&mut self) -> Option<(SimError, String)> {
        let take = |th: &mut ThreadCtx| th.error.take().map(|e| (thread_error(&e, th), e));
        let found = match self {
            Core::Ooo(c) => c.threads_mut().find_map(take),
            Core::InOrder(c) => c.threads_mut().find_map(take),
        };
        found.map(|(msg, e)| (e, msg))
    }
    fn pipeview(&self) -> &crate::pipeview::PipeView {
        match self {
            Core::Ooo(c) => &c.pipeview,
            Core::InOrder(c) => &c.pipeview,
        }
    }
    fn resume(&mut self) {
        match self {
            Core::Ooo(c) => c.resume(),
            Core::InOrder(c) => c.resume(),
        }
    }
    fn mispredicts(&self) -> u64 {
        match self {
            Core::Ooo(c) => c.bpred.stats.mispredicts,
            Core::InOrder(c) => c.bpred.stats.mispredicts,
        }
    }
    /// An upper bound on the instructions this core commits in one cycle:
    /// twice its commit (or issue) width per hardware thread, which also
    /// covers fused pairs.
    fn max_commits_per_cycle(&mut self) -> u64 {
        let width = match self {
            Core::Ooo(c) => c.cfg.commit_width,
            Core::InOrder(c) => c.cfg.issue_width,
        };
        2 * u64::from(width.max(1)) * self.threads().count() as u64
    }
}

/// Live state of a running simulation.
pub struct Simulation {
    pub cfg: SimConfig,
    pub mem: MemSystem,
    cores: Vec<Core>,
    pub now: Cycle,
    pub isa: Isa,
    pub symbols: BTreeMap<Addr, String>,
    stop_reason: Option<String>,
    error: Option<SimError>,
    host_start: Option<Instant>,
    host_elapsed: f64,
    samples: Vec<Sample>,
    sample_last: (Cycle, u64, u64, u64, u64),
    /// Cumulative (L1D accesses, L1D misses, mispredictions) at each sample,
    /// so that merged samples (`sim.max_samples`) get exact window rates.
    sample_raw: Vec<[u64; 3]>,
    /// The current sample interval: `sim.sample_interval`, doubled at each
    /// merge of the series.
    sample_every: u64,
    l1d_nodes: Vec<usize>,
    /// Per cache node: the core owning it (private caches), `None` if shared.
    cache_core: Vec<Option<usize>>,
    /// Provenance reported with the statistics (callers may fill in
    /// `command` and the program file names).
    pub meta: RunMeta,
    /// Per core: next cycle at which it must be ticked (it is idle before).
    wake: Vec<Cycle>,
    /// Per core: first cycle not yet ticked or accounted as idle.
    acct: Vec<Cycle>,
    /// Skip the idle cycles of each core (`next_event`); off ticks every
    /// core every cycle, the reference the skipping must match exactly.
    idle_skip: bool,
    /// The core clock the programs' guest clocks follow (`crate::guest_time`).
    clock: SimClock,
    /// The process whose threads run on every hardware context
    /// (`sim.multithreaded`).
    process: Option<crate::threads::ProcessHandle>,
    /// GPU driven by the program (heterogeneous mode, see `hetero`).
    gpu: Option<crate::hetero::DeviceHandle>,
    /// Scratch of `step`: the cores ticked in the current cycle, and which
    /// cores have not finished (kept so that a cycle costs time for the
    /// cores it ticks, not for every core of a many-core machine).
    ticked: Vec<usize>,
    alive: Vec<bool>,
    /// Per core: its recent sampling intervals (`cores_snapshot`).
    core_hist: Vec<std::collections::VecDeque<crate::cores::CoreSample>>,
    /// The custom units of every core (`custom.units`; empty without units).
    custom: Vec<crate::ext::CustomPort>,
    /// The queued custom-unit operations were completed at the end of the run.
    custom_done: bool,
}

impl Simulation {
    /// Create a simulation where every hardware thread of every core runs
    /// its own copy of `program`.
    pub fn new(cfg: SimConfig, program: &Program, args: &[String]) -> SimResult<Self> {
        Self::new_multi(cfg, std::slice::from_ref(program), args)
    }

    /// Create a simulation with a list of programs assigned round-robin to
    /// hardware threads (multi-programmed workloads).
    pub fn new_multi(cfg: SimConfig, programs: &[Program], args: &[String]) -> SimResult<Self> {
        Self::new_io(cfg, programs, args, &RunIo::default())
    }

    /// Like [`Simulation::new_multi`], with an environment and standard input
    /// given to every hardware thread.
    pub fn new_io(cfg: SimConfig, programs: &[Program], args: &[String], io: &RunIo) -> SimResult<Self> {
        cfg.validate()?;
        if programs.is_empty() {
            return Err(SimError::Config("no program given".into()));
        }
        let isa = programs[0].isa()?;
        for p in programs {
            if let Program::Checkpoint(c) = p {
                let lb = cfg.mem.l1d.line_bytes;
                if c.meta.line_bytes != 0 && c.meta.line_bytes != lb {
                    return Err(SimError::Config(format!(
                        "the checkpoint was taken with {}-byte cache blocks but mem.l1d.line_bytes is {lb}: restore \
                         it with -s mem.l1d.line_bytes={} (the program may have read the block size)",
                        c.meta.line_bytes, c.meta.line_bytes
                    )));
                }
                if c.meta.vlen != 0 && c.meta.vlen != cfg.vector.vlen {
                    return Err(SimError::Config(format!(
                        "the checkpoint was taken with VLEN {} bits but vector.vlen is {}: restore it with -s \
                         vector.vlen={} (a vector register file cannot change size)",
                        c.meta.vlen, cfg.vector.vlen, c.meta.vlen
                    )));
                }
            }
        }
        let mut mem = MemSystem::new(cfg.mem.dram.at_clock(cfg.freq_ghz));
        mem.set_phys_alloc(cfg.mem.phys_alloc);
        let mut shared_next = None;
        if let Some(l3) = &cfg.mem.l3 {
            shared_next = Some(mem.add_cache(l3.clone(), None));
        }
        // L2 is private per core; L3 (if any) is shared.
        let threads_per_core = cfg.hw_threads_per_core();
        let gpu = match cfg.gpu.gpu_config()? {
            Some(mut g) => {
                // The GPU runs on the CPU's clock (see `hetero`): its one
                // clock, for energy seconds and roofline rates, is freq_ghz.
                g.clock_ghz = cfg.freq_ghz;
                // Its misses go to the CPU's DRAM: describe that one, so its
                // roofline and energy see the DRAM it really uses.
                g.dram = cfg.mem.dram.clone();
                Some(crate::hetero::DeviceHandle::with_units(&g, io.units.clone())?)
            }
            None => None,
        };
        let mut cores = Vec::new();
        let mut symbols = BTreeMap::new();
        let mut l1d_nodes = Vec::new();
        let mut cache_core = vec![None; mem.caches.len()];
        // Every thread exited during the fast-forward (see `warn_untimed_exit`).
        let mut exited_in_ff = true;
        let mut prog_idx = 0;
        let clock = SimClock::new();
        let process = match cfg.sim.multithreaded {
            true => {
                let (p, syms) = crate::threads::process_for(&cfg, programs, args, io)?;
                symbols = syms;
                Some(p)
            }
            false => None,
        };
        let mut custom = Vec::new();
        for core_id in 0..cfg.cores {
            // The core's custom units, given to its harts before they run a
            // single instruction (fast-forward and warm-up call them too).
            let port = crate::ext::CustomPort::for_core(&cfg, core_id, threads_per_core, &io.units)?;
            custom.extend(port.clone());
            let l2 = cfg.mem.l2.as_ref().map(|l2| {
                let mut c = l2.clone();
                c.name = format!("{}{}", c.name, if cfg.cores > 1 { format!(".{core_id}") } else { String::new() });
                mem.add_cache(c, shared_next)
            });
            let next = l2.or(shared_next);
            let suffix = if cfg.cores > 1 { format!(".{core_id}") } else { String::new() };
            let mut l1i = cfg.mem.l1i.clone();
            l1i.name = format!("{}{suffix}", l1i.name);
            let mut l1d = cfg.mem.l1d.clone();
            l1d.name = format!("{}{suffix}", l1d.name);
            let l1i_n = mem.add_cache(l1i, next);
            let l1d_n = mem.add_cache(l1d, next);
            l1d_nodes.push(l1d_n);
            cache_core.resize(mem.caches.len(), Some(core_id as usize));
            let ports = CoreMemPorts {
                l1i: l1i_n,
                l1d: l1d_n,
                perfect: cfg.mem.perfect,
                l1i_latency: cfg.mem.l1i.hit_latency,
                l1d_latency: cfg.mem.l1d.hit_latency,
                // Threads of one process share their addresses.
                addr_offset: if process.is_some() { 0 } else { (core_id as u64) << 48 },
            };
            let mut threads = Vec::new();
            for t in 0..threads_per_core {
                let prog = &programs[prog_idx % programs.len()];
                prog_idx += 1;
                let tid = (core_id as usize * threads_per_core + t) as u32;
                let (mut fe, syms) = match &process {
                    Some(p) => {
                        let ctx = t * cfg.cores as usize + core_id as usize;
                        (crate::threads::Process::context(p, ctx), BTreeMap::new())
                    }
                    None => prog.frontend_io(args, io, cfg.sim.echo_stdout && tid == 0)?,
                };
                fe.set_hart_id(tid as u64);
                fe.set_strict_syscalls(cfg.sim.strict_syscalls);
                fe.set_memory_protection(cfg.sim.strict_memory, cfg.sim.max_guest_mem_mb);
                if let Some(g) = &gpu {
                    fe.attach_gpu(g.clone());
                }
                if let Some(p) = &port {
                    fe.attach_custom(p.clone(), t as u32);
                }
                fe.set_uarch(&crate::isa::UarchParams {
                    vlen: cfg.vector.vlen,
                    vec_datapath_bits: cfg.vector.datapath_bits,
                    line_bytes: cfg.mem.l1d.line_bytes,
                });
                fe.attach_clock(&clock, cfg.freq_ghz);
                if symbols.is_empty() {
                    symbols = syms;
                }
                if cfg.sim.fast_forward_insts > 0 {
                    run_functional(fe.as_mut(), cfg.sim.fast_forward_insts)?;
                    exited_in_ff &= fe.exit_code().is_some();
                }
                if cfg.sim.roi_only {
                    // Fast-forward to the first ROI-begin marker.
                    let mut buf = Vec::new();
                    while fe.roi_events().iter().all(|e| !e.1) {
                        if !fe.step_untimed(&mut buf)? {
                            break;
                        }
                    }
                    if fe.roi_events().iter().all(|e| !e.1) {
                        return Err(SimError::Other(format!(
                            "sim.roi_only is set but thread {tid} ended after {} instructions without reaching a \
                             region-of-interest marker (simpipe_roi(1) from examples/third_party/simpipe_roi.h)",
                            fe.instret()
                        )));
                    }
                }
                // From here on the program's clock follows the core clock.
                set_clock_timed(fe.as_mut(), true);
                let mut ctx = ThreadCtx::new(tid, fe);
                ctx.stop_at_roi_end = cfg.sim.roi_only;
                threads.push(ctx);
            }
            let bp = BranchUnit::new(cfg.bpred.clone());
            let pv = cfg.sim.pipeview_capacity as usize;
            let core = match cfg.model {
                CoreModel::Ooo => {
                    if core_id == 0 {
                        check_smt_registers(&cfg, &threads[0])?;
                    }
                    let mut ooo = cfg.ooo.clone();
                    ooo.fus.extend(crate::ext::custom_pools(&cfg));
                    Core::Ooo(Box::new(OooCore::new(core_id, ooo, threads, ports, bp, pv, cfg.sim.profile)))
                }
                CoreModel::InOrder => Core::InOrder(Box::new(InOrderCore::new(
                    core_id,
                    {
                        let mut ino = cfg.inorder.clone();
                        ino.fus.extend(crate::ext::custom_pools(&cfg));
                        ino
                    },
                    threads,
                    ports,
                    bp,
                    pv,
                    cfg.sim.profile,
                ))),
            };
            cores.push(core);
        }
        if process.is_some() {
            for c in cores.iter_mut() {
                for th in c.threads() {
                    th.addr_space = 0;
                }
            }
        }
        crate::mem::coherence::attach(&mut mem, &cfg, &mut cache_core);
        let cfg_cores = cores.len();
        let cfg_sample_every = cfg.sim.sample_interval;
        let meta = RunMeta::new(&cfg, programs.iter().map(Program::meta).collect());
        let mut sim = Simulation {
            cfg,
            mem,
            cores,
            now: 0,
            isa,
            symbols,
            stop_reason: None,
            error: None,
            host_start: None,
            host_elapsed: 0.0,
            samples: Vec::new(),
            sample_last: (0, 0, 0, 0, 0),
            sample_raw: Vec::new(),
            sample_every: cfg_sample_every,
            l1d_nodes,
            cache_core,
            meta,
            wake: vec![0; cfg_cores],
            acct: vec![0; cfg_cores],
            idle_skip: true,
            ticked: Vec::new(),
            alive: Vec::new(),
            clock,
            process: process.map(crate::threads::ProcessHandle::new),
            gpu,
            core_hist: vec![Default::default(); cfg_cores],
            custom,
            custom_done: false,
        };
        if sim.cfg.sim.warmup_insts > 0 {
            sim.warmup(sim.cfg.sim.warmup_insts)?;
        }
        sim.warn_untimed_exit(exited_in_ff);
        // The units' statistics count the timed part of the run.
        for p in &sim.custom {
            p.lock().reset_stats();
        }
        sim.limit_streams();
        Ok(sim)
    }

    /// Simulate a legacy gem5 trace directory or file (`histtab_tid_*` files).
    pub fn from_trace_path(cfg: SimConfig, path: &str, max_insts: usize) -> SimResult<Self> {
        let (traces, program) = load_trace(path, max_insts)?;
        Self::from_gem5_trace(cfg, &traces, program)
    }

    /// Simulate parsed gem5 traces (see [`load_trace`]): hardware thread `k`
    /// replays its own copy of `traces[k]`, round-robin when there are fewer
    /// traces than threads (one trace: every thread replays it). `program`
    /// describes them in the metadata.
    pub fn from_gem5_trace(cfg: SimConfig, traces: &[Gem5CsvTrace], program: ProgramMeta) -> SimResult<Self> {
        if traces.is_empty() {
            return Err(SimError::Load("no trace to replay".into()));
        }
        let mut sim = Self::new(cfg, &Program::Gem5Csv("pc,m_inst\n".into()), &[])?;
        let hw_threads: usize = sim.cores.iter_mut().map(|c| c.threads().count()).sum();
        if traces.len() > hw_threads {
            return Err(SimError::Config(format!(
                "{} holds {} thread traces but the configuration has {hw_threads} hardware threads: \
                 raise inorder.threads, ooo.threads or cores to replay them all",
                program.name,
                traces.len()
            )));
        }
        sim.meta.programs = vec![program];
        // Warnings about the placeholder program do not apply to the traces.
        sim.meta.warnings.clear();
        let mut k = 0;
        for core in sim.cores.iter_mut() {
            for th in core.threads() {
                let space = th.addr_space;
                *th = ThreadCtx::new(th.tid, Box::new(traces[k % traces.len()].clone()));
                th.addr_space = space;
                k += 1;
            }
        }
        sim.limit_streams();
        Ok(sim)
    }

    /// `max_insts` is per thread: each stream ends after exactly that many
    /// detailed instructions, so no thread overshoots (wide issue or commit)
    /// or runs ahead of the others (multithreading).
    fn limit_streams(&mut self) {
        let limit = self.cfg.sim.max_insts;
        // A multithreaded process stops at `max_insts` over all its threads
        // (see `step`) instead of per hardware context.
        if limit > 0 && self.process.is_none() {
            for c in self.cores.iter_mut() {
                for th in c.threads() {
                    let p = th.pulled();
                    th.set_limit(p + limit);
                }
            }
        }
    }

    /// When the fast-forward or the warm-up (after a checkpoint restore too)
    /// ran the program to its exit, nothing is left to time: the results
    /// would show no instructions. Say so in the run's warnings
    /// (`meta.warnings`, printed by the CLI and raised by the Python API).
    fn warn_untimed_exit(&mut self, exited_in_ff: bool) {
        let (ff, wu) = (self.cfg.sim.fast_forward_insts, self.cfg.sim.warmup_insts);
        if ff == 0 && wu == 0 {
            return;
        }
        let (mut all_exited, mut insts) = (true, 0);
        for core in self.cores.iter_mut() {
            for th in core.threads() {
                all_exited &= th.fe.exit_code().is_some();
                insts = insts.max(th.fe.instret());
            }
        }
        if !all_exited {
            return;
        }
        let (phase, key, flag, n) = if ff > 0 && exited_in_ff {
            ("fast-forward", "sim.fast_forward_insts", "--fast-forward", ff)
        } else {
            ("warm-up", "sim.warmup_insts", "--warmup", wu)
        };
        self.meta.warnings.push(format!(
            "the program exited during the {phase} after {insts} instructions ({key} = {n}), so nothing was \
             timed: lower {flag} below the program's length"
        ));
    }

    /// Functional warm-up of caches and branch predictors.
    fn warmup(&mut self, n: u64) -> SimResult<()> {
        let mut clock: Cycle = 0;
        for core in self.cores.iter_mut() {
            let (bp, threads, ports): (&mut BranchUnit, Vec<&mut ThreadCtx>, CoreMemPorts) = match core {
                Core::Ooo(c) => c.warm_parts(),
                Core::InOrder(c) => c.warm_parts(),
            };
            for (i, th) in threads.into_iter().enumerate() {
                warm_thread(th, i, bp, ports, &mut self.mem, n, &mut clock)?;
            }
            bp.stats = Default::default();
        }
        self.mem.reset_stats();
        self.mem.reset_timing();
        Ok(())
    }

    pub fn is_done(&self) -> bool {
        self.stop_reason.is_some() || self.cores.iter().all(|c| c.done())
    }

    pub fn error(&self) -> Option<&SimError> {
        self.error.as_ref()
    }

    pub fn committed_insts(&self) -> u64 {
        self.cores.iter().map(|c| c.insts()).sum()
    }

    /// Tick every core every cycle instead of skipping idle cycles. Results
    /// are identical either way; this exists to check that they are.
    #[doc(hidden)]
    pub fn set_idle_skip(&mut self, on: bool) {
        self.idle_skip = on;
    }

    /// Advance the simulation by at most `max_cycles` cycles.
    /// Returns `Ok(true)` while the simulation can continue.
    pub fn step(&mut self, max_cycles: u64) -> SimResult<bool> {
        self.step_inner(max_cycles, false)
    }

    /// One step of [`Simulation::run`]: up to [`RUN_STEP`] cycles, or
    /// further when every live core is idle until a timer (a sleep or timed
    /// wait of a multithreaded process) beyond them, which is then reached
    /// at once. The cycles skipped change nothing, so the results are those
    /// of stepping through them, and a long sleep costs no host time.
    pub fn run_step(&mut self) -> SimResult<bool> {
        self.step_inner(RUN_STEP, true)
    }

    /// [`Simulation::run_step`] with steps of `max_cycles` cycles instead
    /// of [`RUN_STEP`] (see [`crate::pace::Pacer`]): running to the end in
    /// steps of any sizes gives the results of [`Simulation::run`].
    pub fn run_step_for(&mut self, max_cycles: u64) -> SimResult<bool> {
        self.step_inner(max_cycles, true)
    }

    fn step_inner(&mut self, max_cycles: u64, past_limit: bool) -> SimResult<bool> {
        if self.is_done() {
            return Ok(false);
        }
        let t0 = Instant::now();
        self.host_start.get_or_insert(t0);
        let limit = self.now.saturating_add(max_cycles);
        let max_cyc = match self.cfg.sim.max_cycles {
            0 => MAX_CYCLES,
            m => m.min(MAX_CYCLES),
        };
        let max_insts = self.cfg.sim.max_insts;
        let deadlock = self.cfg.sim.deadlock_cycles;
        let mut interval = self.sample_every;
        // Per-cycle bookkeeping is kept incremental, so that a cycle costs
        // host time only for the cores it ticks: which cores are alive, the
        // committed instructions and (for the deadlock check) the latest
        // commit of a live core, which only grows until a core finishes.
        let mut alive = std::mem::take(&mut self.alive);
        alive.clear();
        alive.extend(self.cores.iter().map(|c| !c.done()));
        let mut live = alive.iter().filter(|&&a| a).count();
        let mut insts = if max_insts > 0 { self.committed_insts() } else { 0 };
        let mut last_live: Option<Cycle> = None;
        let mut ticked = std::mem::take(&mut self.ticked);
        let result = loop {
            if self.now >= limit || live == 0 {
                break Ok(());
            }
            let now = self.now;
            self.clock.set(now);
            // The GPU's cycles before `now` (heterogeneous mode), then the
            // cores' cycle `now`, on one clock and one DRAM.
            if let Some(g) = &self.gpu {
                if let Err(e) = g.advance(now, &mut self.mem.dram) {
                    self.stop_reason = Some(format!("error: GPU: {e}"));
                    self.error = Some(e.clone());
                    break Err(e);
                }
            }
            self.mem.advance(now);
            // Timed waits, sleeps and operating-system work of a
            // multithreaded process that end now, before the cores tick.
            if let Some(p) = self.process.as_mut() {
                if p.next_timer() <= now {
                    let n = self.wake.len();
                    for k in p.expire(now) {
                        self.wake[k % n] = self.wake[k % n].min(now);
                    }
                }
            }
            // Each core is ticked only when it can make progress. Cores are
            // independent between their own memory accesses, so an idle core
            // skips its idle cycles even while other cores are busy; the
            // skipped cycles are accounted lazily (`skip_idle`) exactly as
            // idle ticks would have been.
            ticked.clear();
            for (i, c) in self.cores.iter_mut().enumerate() {
                if now < self.wake[i] || !alive[i] {
                    continue;
                }
                let idle = now.saturating_sub(self.acct[i]);
                if idle > 0 {
                    c.skip_idle(self.acct[i].saturating_sub(1), idle);
                }
                self.acct[i] = now + 1;
                let before = if max_insts > 0 { c.insts() } else { 0 };
                let busy = c.tick(now, &mut self.mem);
                if max_insts > 0 {
                    insts += c.insts() - before;
                }
                ticked.push(i);
                if c.done() {
                    alive[i] = false;
                    live -= 1;
                    last_live = None;
                }
                self.wake[i] = if busy || !self.idle_skip { now + 1 } else { c.next_event(now).max(now + 1) };
                // Threads put on hardware contexts of other cores (or the
                // end of the process): tick those cores now.
                if let Some(ctxs) = self.process.as_mut().and_then(|p| p.wakeups()) {
                    let n = self.wake.len();
                    for k in ctxs {
                        self.wake[k % n] = self.wake[k % n].min(now);
                    }
                }
            }
            // Thread errors (illegal instruction, unsupported feature...):
            // a thread fails only while its core is ticked.
            let mut failed = None;
            for &i in &ticked {
                if let Some((e, msg)) = self.cores[i].take_error() {
                    failed = Some((msg, e));
                    break;
                }
            }
            if let Some((msg, e)) = failed {
                self.error = Some(e);
                self.stop_reason = Some(format!("error: {msg}"));
                break Err(SimError::Other(msg));
            }
            if interval > 0 && now.is_multiple_of(interval) && now > 0 {
                self.take_sample(now);
                interval = self.sample_every;
            }
            if now + 1 >= max_cyc {
                self.stop_reason = Some(if (1..=MAX_CYCLES).contains(&self.cfg.sim.max_cycles) {
                    "max_cycles reached".into()
                } else {
                    format!("cycle limit reached ({MAX_CYCLES} cycles)")
                });
                self.now += 1;
                break Ok(());
            }
            if max_insts > 0 && insts >= max_insts * self.total_threads() as u64 {
                self.stop_reason = Some("max_insts reached".into());
                self.now += 1;
                break Ok(());
            }
            if deadlock > 0 {
                // The latest commit of a live core only grows while no core
                // finishes, so it is recomputed only when that happens or when
                // the cached value would report a deadlock.
                let stale = last_live.is_none_or(|l| now > l + deadlock);
                if stale {
                    last_live = Some(
                        self.cores
                            .iter()
                            .zip(&alive)
                            .filter(|(_, &a)| a)
                            .map(|(c, _)| c.last_commit())
                            .max()
                            .unwrap_or(now),
                    );
                }
                let mut last = last_live.unwrap_or(now);
                if let Some(p) = &self.process {
                    // Threads asleep or in timed waits are not a deadlock:
                    // count from the last timer, and not at all while one is
                    // pending.
                    last = last.max(p.last_timer());
                    if p.next_timer() != u64::MAX {
                        last = now;
                    }
                }
                if now > last + deadlock {
                    let msg = format!("deadlock: no instruction committed for {deadlock} cycles (cycle {now})");
                    self.stop_reason = Some(msg.clone());
                    self.alive = alive;
                    self.ticked = ticked;
                    return Err(SimError::Other(msg));
                }
            }
            // Jump to the next cycle at which some core has work.
            let next = self.wake.iter().zip(&alive).filter(|(_, &a)| a).map(|(&w, _)| w).min();
            let mut next = next.unwrap_or(now + 1);
            if let Some(e) = self.gpu.as_ref().and_then(|g| g.next_event()) {
                next = next.min(e.max(now + 1));
            }
            let mut timer = u64::MAX;
            if let Some(p) = &self.process {
                timer = p.next_timer();
                next = next.min(timer.max(now + 1));
            }
            if let Some(q) = now.checked_div(interval) {
                next = next.min((q + 1).saturating_mul(interval));
            }
            next = next.min(max_cyc - 1);
            // Past the step's end only while a timer is pending (which also
            // keeps the deadlock check off): nothing happens before `next`.
            if !(past_limit && timer != u64::MAX && next > limit) {
                next = next.min(limit);
            }
            self.now = next.max(now + 1);
        };
        self.alive = alive;
        self.ticked = ticked;
        if let Err(e) = result {
            self.host_elapsed += t0.elapsed().as_secs_f64();
            return Err(e);
        }
        self.flush_idle();
        self.host_elapsed += t0.elapsed().as_secs_f64();
        if self.cores.iter().all(|c| c.done()) && self.stop_reason.is_none() {
            self.finish_untimed()?;
            self.stop_reason = Some("program exited".into());
        }
        if !self.custom.is_empty() && self.is_done() {
            self.finish_custom()?;
        }
        Ok(!self.is_done())
    }

    /// At the end of the run, complete every hart's queued custom-unit
    /// operations in its own memory (once).
    #[cold]
    fn finish_custom(&mut self) -> SimResult<()> {
        if std::mem::replace(&mut self.custom_done, true) {
            return Ok(());
        }
        for (c, port) in self.cores.iter_mut().zip(&self.custom) {
            for (hart, th) in c.threads().enumerate() {
                let pc = th.fe.pc();
                let r = port.lock().flush_hart(hart as u32, pc, &mut crate::ext::GuestUnitMemory(th.fe.memory()));
                if let Err(e) = r {
                    let msg = e.to_string();
                    self.error = Some(e);
                    self.stop_reason = Some(format!("error: {msg}"));
                    return Err(SimError::Other(msg));
                }
            }
        }
        Ok(())
    }

    /// With `sim.roi_only`, run each program to completion functionally once
    /// its region of interest has been timed, so that the output and exit
    /// code are those of the whole program. Host time excludes this part.
    fn finish_untimed(&mut self) -> SimResult<()> {
        if !self.cfg.sim.roi_only {
            return Ok(());
        }
        for c in self.cores.iter_mut() {
            for th in c.threads() {
                set_clock_timed(th.fe.as_mut(), false);
                if let Err(e) = th.finish_untimed() {
                    let msg = thread_error(&e, th);
                    self.error = Some(e);
                    self.stop_reason = Some(format!("error: {msg}"));
                    return Err(SimError::Other(msg));
                }
            }
        }
        Ok(())
    }

    /// Account the idle cycles of cores that skipped up to `self.now`.
    fn flush_idle(&mut self) {
        let now = self.now;
        for (i, c) in self.cores.iter_mut().enumerate() {
            if self.acct[i] < now && self.acct[i] > 0 && !c.done() {
                c.skip_idle(self.acct[i] - 1, now - self.acct[i]);
            }
            self.acct[i] = self.acct[i].max(now);
        }
    }

    /// Tick every core at the current cycle again (after a resume).
    fn rewake(&mut self) {
        self.wake.fill(self.now);
        self.acct.fill(self.now);
    }

    fn total_threads(&self) -> usize {
        if self.process.is_some() {
            return 1;
        }
        self.cores.len() * self.cfg.hw_threads_per_core()
    }

    fn take_sample(&mut self, now: Cycle) {
        let insts = self.committed_insts();
        let (acc, miss) = self
            .l1d_nodes
            .iter()
            .map(|&n| (self.mem.caches[n].stats.accesses, self.mem.caches[n].stats.misses))
            .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        let mp: u64 = self.cores.iter().map(|c| c.mispredicts()).sum();
        let (lc, li, la, lm, lmp) = self.sample_last;
        let dc = (now - lc).max(1);
        let di = insts - li;
        // Mean over the out-of-order cores (0 for in-order cores).
        let robs: Vec<f64> = self
            .cores
            .iter()
            .filter_map(|c| match c {
                Core::Ooo(c) => Some(c.rob_len() as f64),
                _ => None,
            })
            .collect();
        let rob = if robs.is_empty() { 0.0 } else { robs.iter().sum::<f64>() / robs.len() as f64 };
        self.samples.push(Sample {
            cycle: now,
            insts,
            ipc: di as f64 / dc as f64,
            l1d_miss_rate: if acc > la { (miss - lm) as f64 / (acc - la) as f64 } else { 0.0 },
            branch_mpki: if di > 0 { (mp - lmp) as f64 * 1000.0 / di as f64 } else { 0.0 },
            rob_occupancy: rob,
        });
        self.sample_raw.push([acc, miss, mp]);
        self.sample_last = (now, insts, acc, miss, mp);
        self.record_core_history(now);
        // An odd cap counts as the even number below it: the series is
        // full at an even count, so every merged sample covers two windows.
        let cap = self.cfg.sim.max_samples & !1;
        if cap >= 2 && self.samples.len() as u64 >= cap {
            self.coarsen_samples();
        }
    }

    /// Merge adjacent samples in pairs and double the sample interval
    /// (`sim.max_samples`). Every second sample boundary is kept, with the
    /// rates of its merged window recomputed from the cumulative counts, so
    /// the series equals the one a run with the doubled interval records.
    fn coarsen_samples(&mut self) {
        let mut prev: (Cycle, u64, [u64; 3]) = (0, 0, [0; 3]);
        let n = self.samples.len();
        let mut out = Vec::with_capacity(n / 2 + 1);
        let mut raw = Vec::with_capacity(n / 2 + 1);
        // An odd count keeps the last sample on its own.
        for i in (1..n).step_by(2).chain((n % 2 == 1).then_some(n - 1)) {
            let (s, r) = (&self.samples[i], self.sample_raw[i]);
            let dc = (s.cycle - prev.0).max(1);
            let di = s.insts - prev.1;
            let (da, dm, dp) = (r[0] - prev.2[0], r[1] - prev.2[1], r[2] - prev.2[2]);
            out.push(Sample {
                ipc: di as f64 / dc as f64,
                l1d_miss_rate: if da > 0 { dm as f64 / da as f64 } else { 0.0 },
                branch_mpki: if di > 0 { dp as f64 * 1000.0 / di as f64 } else { 0.0 },
                ..s.clone()
            });
            raw.push(r);
            prev = (s.cycle, s.insts, r);
        }
        self.samples = out;
        self.sample_raw = raw;
        self.sample_every = self.sample_every.saturating_mul(2);
    }

    /// The current time-series sample interval in cycles: `sim.sample_interval`,
    /// doubled each time the series reached `sim.max_samples` and merged.
    pub fn sample_interval(&self) -> u64 {
        self.sample_every
    }

    /// SMARTS-style statistical sampling: alternate functional warming
    /// (caches and branch predictors stay warm) with short detailed windows
    /// (`detail_warmup_insts` unmeasured + `unit_insts` measured) every
    /// `interval_insts`, and estimate CPI with a 95% confidence interval.
    pub fn run_sampled(&mut self) -> SimResult<crate::stats::SampledStats> {
        if self.process.is_some() {
            return Err(SimError::Config("sampled simulation is not supported with sim.multithreaded".into()));
        }
        let sc = self.cfg.sim.sampling.clone();
        let unit = sc.unit_insts.max(crate::stats::MIN_SAMPLE_UNIT);
        let wu = sc.detail_warmup_insts;
        let detail = unit + wu;
        let interval = sc.interval_insts.max(detail);
        let t0 = Instant::now();
        // `sim.max_insts` bounds each thread's instructions, detailed and
        // warmed alike, from where its stream stands now.
        let max = self.cfg.sim.max_insts;
        let caps: Vec<Vec<u64>> = self
            .cores
            .iter_mut()
            .map(|c| c.threads().map(|t| if max > 0 { t.pulled().saturating_add(max) } else { u64::MAX }).collect())
            .collect();
        let mut windows: Vec<(u64, u64)> = Vec::new();
        // The detailed warm-up and the unit end at the first cycle their
        // instructions have all been counted: stepping at most
        // `remaining / max_commits` cycles at a time cannot overshoot it, so
        // the unit is measured whole even when it is shorter than one
        // 64-cycle step.
        let max_commits: u64 = self.cores.iter_mut().map(Core::max_commits_per_cycle).sum::<u64>().max(1);
        loop {
            // Threads still running: sampling continues until all have ended
            // or reached `max_insts`.
            let nthreads = self
                .cores
                .iter_mut()
                .zip(&caps)
                .map(|(c, cap)| c.threads().zip(cap).filter(|(t, &m)| !t.program_ended() && t.pulled() < m).count())
                .sum::<usize>() as u64;
            if nthreads == 0 {
                break;
            }
            // ---- detailed window
            let mut window = 0;
            for (c, cap) in self.cores.iter_mut().zip(&caps) {
                for (th, &m) in c.threads().zip(cap) {
                    let p = th.pulled();
                    let limit = (p + detail).min(m);
                    window += limit - p;
                    th.set_limit(limit);
                }
                c.resume();
            }
            self.rewake();
            let start_commit = self.committed_insts();
            let target = start_commit + wu * nthreads;
            let end = start_commit + window;
            // The unit runs from the cycle the warm-up's last instruction is
            // counted to the cycle its own last one is, both found exactly;
            // the pipeline drain after it is not measured.
            let mut measuring: Option<(Cycle, u64)> = if wu == 0 { Some((self.now, start_commit)) } else { None };
            let mut measured: Option<(Cycle, u64)> = None;
            while !self.cores.iter().all(|c| c.done()) {
                let next = match (measuring, measured) {
                    (None, _) => target,
                    (Some(_), None) => end,
                    _ => u64::MAX,
                };
                let cycles = match next {
                    u64::MAX => 64,
                    n => (n.saturating_sub(self.committed_insts()) / max_commits).clamp(1, 64),
                };
                self.step(cycles)?;
                if self.stop_reason.as_deref() == Some("program exited") {
                    self.stop_reason = None;
                }
                if self.stop_reason.is_some() {
                    break;
                }
                let done = self.committed_insts();
                if measuring.is_none() && done >= target {
                    measuring = Some((self.now, done));
                }
                if measuring.is_some() && measured.is_none() && done >= end {
                    measured = Some((self.now, done));
                }
            }
            if let Some((c0, i0)) = measuring {
                // A program that exits within the unit ends it.
                let (c1, i1) = measured.unwrap_or((self.now, self.committed_insts()));
                let insts = i1 - i0;
                let cycles = c1 - c0;
                if insts * 2 >= unit * nthreads && cycles > 0 {
                    windows.push((insts, cycles));
                }
            }
            let ended = self.sampling_ended(&caps);
            if ended || self.stop_reason.is_some() {
                break;
            }
            // ---- functional warming until the next unit
            let warm = interval - detail;
            let mut clock = self.now;
            // Warming updates predictor and cache *state* only: statistics
            // must describe the detailed windows, so save and restore them.
            self.mem.settle_mshr_stats();
            let cache_stats: Vec<_> = self.mem.caches.iter().map(|c| c.stats.clone()).collect();
            let dram_stats = self.mem.dram.stats.clone();
            for (core, cap) in self.cores.iter_mut().zip(&caps) {
                let (bp, threads, ports): (&mut BranchUnit, Vec<&mut ThreadCtx>, CoreMemPorts) = match core {
                    Core::Ooo(c) => c.warm_parts(),
                    Core::InOrder(c) => c.warm_parts(),
                };
                let bp_stats = bp.stats.clone();
                for ((i, th), &m) in threads.into_iter().enumerate().zip(cap) {
                    let p = th.pulled();
                    let n = warm.min(m.saturating_sub(p));
                    th.set_limit(p + n);
                    warm_thread(th, i, bp, ports, &mut self.mem, n, &mut clock)?;
                }
                bp.stats = bp_stats;
            }
            // The next detailed window goes on at `self.now`.
            self.mem.reset_timing_at(self.now);
            for (c, st) in self.mem.caches.iter_mut().zip(cache_stats) {
                c.set_stats(st);
            }
            self.mem.dram.stats = dram_stats;
            if self.sampling_ended(&caps) {
                break;
            }
        }
        if self.stop_reason.is_none() {
            let all_ended = self.cores.iter_mut().all(|c| c.threads().all(|t| t.program_ended()));
            self.stop_reason = Some(if all_ended { "program exited" } else { "max_insts reached" }.into());
        }
        let total_insts: u64 = self.cores.iter_mut().map(|c| c.threads().map(|t| t.pulled()).sum::<u64>()).sum();
        let n = windows.len() as f64;
        let cpis: Vec<f64> = windows.iter().map(|&(i, c)| c as f64 / i as f64).collect();
        // No estimate (and no confidence interval) from fewer than
        // `MIN_SAMPLE_UNITS` units: a mean of one unit has no variance.
        let enough = windows.len() as u64 >= crate::stats::MIN_SAMPLE_UNITS;
        let mean = cpis.iter().sum::<f64>() / n;
        let sd = (cpis.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let ci = 1.96 * sd / n.sqrt();
        let detailed = self.stats();
        let some = |v: f64| enough.then_some(v);
        // CPI is per thread-instruction; total throughput scales with threads.
        let ipc = if mean > 0.0 { 1.0 / mean } else { 0.0 };
        Ok(crate::stats::SampledStats {
            units: windows.len() as u64,
            unit_insts: unit,
            detail_warmup_insts: wu,
            interval_insts: interval,
            requested_unit_insts: sc.unit_insts,
            requested_interval_insts: sc.interval_insts,
            total_insts,
            measured_insts: windows.iter().map(|w| w.0).sum(),
            measured_cycles: windows.iter().map(|w| w.1).sum(),
            cpi_mean: some(mean),
            cpi_stddev: some(sd),
            cpi_ci95: some(ci),
            rel_error_95: some(if mean > 0.0 { ci / mean } else { 0.0 }),
            ipc_estimate: some(ipc),
            cycles_estimate: some(mean * total_insts as f64),
            unit_samples: windows,
            host_seconds: t0.elapsed().as_secs_f64(),
            detailed,
        })
    }

    /// Every thread of a sampled run has ended or pulled its `max_insts`
    /// (`caps`, per core and thread).
    fn sampling_ended(&mut self, caps: &[Vec<u64>]) -> bool {
        self.cores
            .iter_mut()
            .zip(caps)
            .all(|(c, cap)| c.threads().zip(cap).all(|(t, &m)| t.program_ended() || t.pulled() >= m))
    }

    /// Run to completion (or until a stop condition) and return statistics.
    pub fn run(&mut self) -> SimResult<SimStats> {
        while self.run_step()? {}
        Ok(self.stats())
    }

    /// Snapshot of the statistics so far.
    pub fn stats(&mut self) -> SimStats {
        self.mem.settle_mshr_stats();
        let cycles = self.now.max(1);
        let mut cores = Vec::new();
        let mut profile: Vec<PcProfile> = Vec::new();
        for c in self.cores.iter_mut() {
            match c {
                Core::Ooo(core) => {
                    cores.push(core.finalize(cycles));
                    profile.extend(core.profile());
                }
                Core::InOrder(core) => {
                    cores.push(core.finalize(cycles));
                    profile.extend(core.profile());
                }
            }
        }
        if self.cores.len() > 1 {
            // Threads on different cores run the same code: one entry per PC.
            profile = PcProfile::merge_by_pc(profile);
        }
        profile.sort_by_key(|p| std::cmp::Reverse(p.stall_cycles + p.count));
        let insts: u64 = cores.iter().map(|c| c.insts).sum();
        let cycles = cores.iter().map(|c| c.cycles).max().unwrap_or(cycles);
        // MPKI of a private cache is per instruction of its own core; of a
        // shared cache, per instruction of all cores.
        let caches = self
            .mem
            .caches
            .iter()
            .enumerate()
            .map(|(n, c)| {
                let own = match self.cache_core.get(n).copied().flatten() {
                    Some(k) => cores.get(k).map(|cs| cs.insts).unwrap_or(0),
                    None => insts,
                };
                NamedCacheStats {
                    name: c.cfg.name.clone(),
                    stats: c.stats.clone(),
                    miss_rate: c.stats.miss_rate(),
                    mpki: if own > 0 { c.stats.misses as f64 * 1000.0 / own as f64 } else { 0.0 },
                }
            })
            .collect::<Vec<_>>();
        let mut caches = caches;
        caches.sort_by_key(|c| {
            let order = ["l1i", "l1d", "l2", "l3"];
            (order.iter().position(|o| c.name.starts_with(o)).unwrap_or(9), c.name.clone())
        });
        let exit_code = self.cores.first_mut().and_then(|c| c.threads().next().and_then(|t| t.fe.exit_code()));
        let host = self.host_elapsed;
        let mut unknown_syscalls = BTreeMap::new();
        for c in self.cores.iter_mut() {
            for th in c.threads() {
                for (n, k) in th.fe.unknown_syscalls() {
                    *unknown_syscalls.entry(n).or_insert(0) += k;
                }
            }
        }
        let mut st = SimStats {
            config_name: self.cfg.name.clone(),
            isa: self.isa.name().into(),
            cycles,
            insts,
            ipc: if cycles > 0 { insts as f64 / cycles as f64 } else { 0.0 },
            sim_seconds: cycles as f64 / (self.cfg.freq_ghz.max(0.001) * 1e9),
            host_seconds: host,
            kips: if host > 0.0 { insts as f64 / host / 1000.0 } else { 0.0 },
            cores,
            caches,
            dram: self.mem.dram.snapshot(cycles),
            samples: self.samples.clone(),
            profile,
            exit_code,
            stop_reason: self.stop_reason.clone().unwrap_or_else(|| "running".into()),
            unknown_syscalls,
            meta: self.meta.clone(),
            coherence: self.mem.uncore.as_ref().and_then(|u| u.coherence_stats()),
            noc: self.mem.noc_stats(),
            threading: self.process.as_ref().map(|p| {
                // The threads' times run to the end of the simulated time.
                self.clock.set(cycles);
                crate::threads::locked(&p.proc).stats()
            }),
            energy: Default::default(),
            gpu: self.gpu.as_ref().map(|g| g.stats()),
            roi: self.process.as_ref().and_then(|p| crate::threads::locked(&p.proc).roi()),
            custom_units: self.custom.iter().flat_map(|p| p.lock().stats()).collect(),
            python_components: self.custom_reports(),
        };
        st.energy = crate::energy::cpu_report(&self.cfg, &st);
        st
    }

    /// Host-side reports of the custom units' implementations, by unit name
    /// (the name alone for core 0, `name.N` for core N).
    fn custom_reports(&self) -> BTreeMap<String, serde_json::Value> {
        let mut out = BTreeMap::new();
        for (core, p) in self.custom.iter().enumerate() {
            for (name, r) in p.lock().reports() {
                let key = if core == 0 { name } else { format!("{name}.{core}") };
                out.insert(key, r);
            }
        }
        out
    }

    /// Program output of thread 0 of core 0 (of the process, with
    /// `sim.multithreaded`).
    ///
    /// Long output is kept as its start and end with a note in between (see
    /// [`crate::syscall::capture`]).
    pub fn output(&mut self) -> String {
        self.with_output(|b| String::from_utf8_lossy(b).into_owned())
    }

    /// Bytes the program has written so far, kept or not: the positions of
    /// [`Simulation::output_since`].
    pub fn output_written(&mut self) -> u64 {
        self.with_capture(|c, b| c.map_or(b.len() as u64, |c| c.written()))
    }

    /// For a live view that follows the output as it grows without copying
    /// all of it each time: what the program wrote from position `from` on
    /// (positions count every byte written, kept or not), at most its last
    /// `max` bytes. Returns the bytes left out before the returned ones (the
    /// output's omitted middle, or what is beyond `max`) and the next
    /// contiguous kept bytes. Asking again from `from + skipped + len`
    /// continues where this left off; the bytes may end inside a UTF-8
    /// character.
    pub fn output_since(&mut self, from: u64, max: usize) -> (u64, Vec<u8>) {
        self.with_capture(|c, b| {
            let (skip, bytes) = match c {
                Some(c) => c.since(from),
                None => (0, b.get(from.min(b.len() as u64) as usize..).unwrap_or_default()),
            };
            let cut = bytes.len().saturating_sub(max);
            (skip + cut as u64, bytes[cut..].to_vec())
        })
    }

    /// The streams and threads of the output at positions `from..to` (as in
    /// [`Simulation::output_since`]): where standard error or another guest
    /// thread's output starts. Empty while it is all standard output of the
    /// main thread.
    pub fn output_segs_between(&mut self, from: u64, to: u64) -> Vec<crate::syscall::capture::OutputSeg> {
        self.with_capture(|c, _| c.map_or_else(Vec::new, |c| c.segs_between(from, to)))
    }

    /// Run `f` on the output's capture (when it can be truncated) and its kept bytes.
    fn with_capture<R>(&mut self, f: impl FnOnce(Option<&crate::syscall::capture::OutputCapture>, &[u8]) -> R) -> R {
        if let Some(p) = &self.process {
            let proc = crate::threads::locked(&p.proc);
            let c = proc.output_capture();
            return f(Some(c), c);
        }
        match self.cores.first_mut().and_then(|c| c.threads().next()) {
            Some(t) => f(t.fe.output_capture(), t.fe.output()),
            None => f(None, &[]),
        }
    }

    /// Run `f` on the program output of [`Simulation::output`] as bytes,
    /// without copying it.
    pub fn with_output<R>(&mut self, f: impl FnOnce(&[u8]) -> R) -> R {
        if let Some(p) = &self.process {
            return f(crate::threads::locked(&p.proc).output());
        }
        match self.cores.first_mut().and_then(|c| c.threads().next()) {
            Some(t) => f(t.fe.output()),
            None => f(&[]),
        }
    }

    /// Regular files the program of thread 0 of core 0 created or changed
    /// in its guest file system: (guest path, contents), in path order.
    /// Every hardware thread runs its own copy of a program with its own
    /// file system; see [`Simulation::written_files_of`] for the others.
    pub fn written_files(&mut self) -> Vec<(String, Vec<u8>)> {
        self.written_files_of(0, 0)
    }

    /// Like [`Simulation::written_files`], for a given hardware thread. The
    /// threads of a multithreaded process share one file system.
    pub fn written_files_of(&mut self, core: usize, thread: usize) -> Vec<(String, Vec<u8>)> {
        if let Some(p) = &self.process {
            return crate::threads::locked(&p.proc).written_files();
        }
        self.cores.get_mut(core).and_then(|c| c.threads().nth(thread).map(|t| t.fe.written_files())).unwrap_or_default()
    }

    /// Architectural registers of a hardware thread.
    pub fn regs(&mut self, core: usize, thread: usize) -> Vec<RegValue> {
        self.cores.get_mut(core).and_then(|c| c.threads().nth(thread).map(|t| t.fe.regs())).unwrap_or_default()
    }

    /// Disassemble `n` instructions starting at `pc` (using core 0 / thread 0 memory).
    pub fn disasm(&mut self, pc: Addr, n: usize) -> Vec<(Addr, String)> {
        let mut out = Vec::with_capacity(n.min(1 << 16));
        self.disasm_each(pc, n, |a, s| {
            out.push((a, s));
            true
        });
        out
    }

    /// Disassemble up to `n` instructions from `pc`, handing each `(address,
    /// text)` to `f` as it is decoded, until `f` returns false; nothing is
    /// buffered, so a listing of any length takes constant memory.
    pub fn disasm_each(&mut self, pc: Addr, n: usize, mut f: impl FnMut(Addr, String) -> bool) {
        let Some(core) = self.cores.first_mut() else { return };
        let Some(th) = core.threads().next() else { return };
        let mut a = pc;
        for _ in 0..n {
            let (s, len) = th.fe.disasm(a);
            if !f(a, s) {
                return;
            }
            // The listing ends at the top of the address space.
            match a.checked_add(len.max(1) as u64) {
                Some(next) => a = next,
                None => return,
            }
        }
    }

    /// Recent pipeline records (with disassembly) of a core, in fetch order
    /// (then program order), so a replay follows the squashed attempt.
    pub fn pipeview(&mut self, core: usize) -> Vec<PipeRecord> {
        let Some(c) = self.cores.get_mut(core) else { return vec![] };
        let mut recs: Vec<PipeRecord> = c.pipeview().records.iter().cloned().collect();
        recs.sort_by_key(|r| r.fetch_order());
        let mut cache: std::collections::HashMap<(u32, Addr), String> = Default::default();
        let mut ths: Vec<&mut ThreadCtx> = c.threads().collect();
        let base_tid = ths.first().map(|t| t.tid).unwrap_or(0);
        for r in recs.iter_mut() {
            let key = (r.tid, r.pc);
            if let Some(s) = cache.get(&key) {
                r.disasm = s.clone();
                continue;
            }
            let idx = (r.tid.saturating_sub(base_tid)) as usize;
            let last = ths.len().saturating_sub(1);
            if let Some(t) = ths.get_mut(idx.min(last)) {
                let s = t.fe.disasm(r.pc).0;
                cache.insert(key, s.clone());
                r.disasm = s;
            }
        }
        recs
    }

    /// Kanata (Konata viewer) log of the recorded pipeline window.
    pub fn kanata(&mut self, core: usize) -> String {
        let recs = self.pipeview(core);
        let pv = crate::pipeview::PipeView { capacity: recs.len(), records: recs.into() };
        pv.to_kanata()
    }

    pub fn num_cores(&self) -> usize {
        self.cores.len()
    }

    /// What every hardware thread of every core is doing now (core order,
    /// then thread order): its PC, state, committed instructions and the
    /// window entries it holds. Cheap enough to call for every live view.
    pub fn hw_threads(&self) -> Vec<crate::cpu::HwThreadState> {
        let mut out = Vec::new();
        for c in &self.cores {
            match c {
                Core::Ooo(c) => out.extend(c.hw_threads()),
                Core::InOrder(c) => out.extend(c.hw_threads()),
            }
        }
        out
    }

    /// Completion times each out-of-order core keeps for idle skipping
    /// (0 for in-order cores); bounded by the micro-ops in flight.
    #[doc(hidden)]
    pub fn pending_completions(&self) -> Vec<usize> {
        self.cores
            .iter()
            .map(|c| match c {
                Core::Ooo(c) => c.pending_completions(),
                Core::InOrder(_) => 0,
            })
            .collect()
    }

    /// Current PC of a hardware thread.
    pub fn pc(&mut self, core: usize, thread: usize) -> Addr {
        self.cores.get_mut(core).and_then(|c| c.threads().nth(thread).map(|t| t.fe.pc())).unwrap_or(0)
    }

    /// Every hardware context and software thread right now: which thread
    /// each context runs, its program counter and operating-system work, and
    /// each thread's state (running, ready, blocked and why, exited), wake-up
    /// time and affinity. Cheap enough to call between [`Simulation::step`]
    /// calls for a live view; it changes nothing.
    ///
    /// Context `k` is hardware thread `k / cores` of core `k % cores`. With
    /// `sim.multithreaded` the threads are those of the process; without it
    /// every context runs its own copy of the program, listed as one thread
    /// per context whose `tid` is the context number.
    pub fn thread_snapshot(&mut self) -> crate::threads::ThreadSnapshot {
        use crate::threads::{HwContextSnapshot, SwThreadSnapshot, ThreadSnapshot, ThreadState};
        if let Some(p) = &self.process {
            return crate::threads::locked(&p.proc).snapshot();
        }
        let cores = self.cores.len().max(1);
        let mut contexts = Vec::new();
        let mut threads = Vec::new();
        for (i, c) in self.cores.iter_mut().enumerate() {
            for (h, th) in c.threads().enumerate() {
                let ctx = (h * cores + i) as u32;
                let ended = th.program_ended() || th.fe.exit_code().is_some();
                let pc = th.fe.pc();
                let insts = th.fe.instret();
                contexts.push(HwContextSnapshot {
                    ctx,
                    core: i as u32,
                    hw_thread: h as u32,
                    tid: (!ended).then_some(ctx),
                    pc: (!ended).then_some(pc),
                    os_busy_until: None,
                    insts,
                    slice_insts: insts,
                });
                threads.push(SwThreadSnapshot {
                    tid: ctx,
                    state: if ended { ThreadState::Exited } else { ThreadState::Running },
                    ctx: (!ended).then_some(ctx),
                    last_ctx: Some(ctx),
                    pc,
                    insts,
                    affinity: vec![ctx],
                    ..Default::default()
                });
            }
        }
        contexts.sort_by_key(|c| c.ctx);
        threads.sort_by_key(|t| t.tid);
        ThreadSnapshot { cycle: self.now, multithreaded: false, contexts, threads }
    }

    /// Read `out.len()` bytes of a hardware thread's guest memory at `addr`,
    /// for inspection: it changes no state and costs no simulated time, and
    /// memory never written reads as zero. The memory is the functional
    /// state, which runs ahead of commit by the instructions in flight
    /// (at most the window of the core).
    pub fn read_mem(&mut self, core: usize, thread: usize, addr: Addr, out: &mut [u8]) -> SimResult<()> {
        let th = self.thread_mut(core, thread)?;
        th.fe.memory().peek_bytes(addr, out);
        Ok(())
    }

    /// Write `data` into a hardware thread's guest memory at `addr` (pages
    /// are mapped as needed), costing no simulated time. Instructions that
    /// the frontend has already executed do not see the change; write before
    /// the first step for results that do not depend on the step sizes.
    pub fn write_mem(&mut self, core: usize, thread: usize, addr: Addr, data: &[u8]) -> SimResult<()> {
        let th = self.thread_mut(core, thread)?;
        th.fe.memory().write_bytes(addr, data);
        Ok(())
    }

    /// An error unless core `core` exists.
    pub fn check_core(&self, core: usize) -> SimResult<()> {
        let n = self.cores.len();
        if core < n {
            Ok(())
        } else {
            Err(SimError::Config(format!("no core {core} (there are {n})")))
        }
    }

    /// An error unless hardware thread `thread` of core `core` exists.
    pub fn check_thread(&mut self, core: usize, thread: usize) -> SimResult<()> {
        self.thread_mut(core, thread).map(|_| ())
    }

    /// Hardware thread `thread` of core `core`.
    fn thread_mut(&mut self, core: usize, thread: usize) -> SimResult<&mut ThreadCtx> {
        let n = self.cores.len();
        let c = self.cores.get_mut(core).ok_or_else(|| SimError::Config(format!("no core {core} (there are {n})")))?;
        c.threads().nth(thread).ok_or_else(|| SimError::Config(format!("core {core} has no hardware thread {thread}")))
    }
}

/// A thread's error with where it happened. Errors that name their own pc
/// (illegal or unsupported instructions, memory faults) are not given it twice.
fn thread_error(e: &SimError, th: &ThreadCtx) -> String {
    let n = th.fe.instret();
    match e.pc() {
        Some(_) => format!("{e} (thread {}, after {n} instructions)", th.tid),
        None => format!("{e} (thread {}, after {n} instructions, pc 0x{:x})", th.tid, th.fe.pc()),
    }
}

/// Parse a gem5 trace file, or the `histtab_tid_*.csv` files of a
/// directory (one trace per thread id, see
/// [`Gem5CsvTrace::threads_in_dir`]), keeping the first `max_insts` rows of
/// each (0: all), with their metadata.
/// A file that does not exist is looked up among the bundled examples, so
/// `examples/legacy/traces/histtab_tid_0_ctr_0.csv` works from any directory.
pub fn load_trace(path: &str, max_insts: usize) -> SimResult<(Vec<Gem5CsvTrace>, ProgramMeta)> {
    let bundled = (!std::path::Path::new(path).exists())
        .then(|| crate::examples::resolve(path))
        .flatten()
        .map(|p| p.to_string_lossy().into_owned());
    let path = bundled.as_deref().unwrap_or(path);
    // A file is one trace for every hardware thread; a directory holds one
    // trace per thread id, in ascending tid.
    let is_dir = std::path::Path::new(path).is_dir();
    let prefix = if is_dir { "histtab_tid_" } else { "" };
    let mut traces =
        if is_dir { Gem5CsvTrace::threads_in_dir(path, prefix)? } else { vec![Gem5CsvTrace::from_path(path, prefix)?] };
    if max_insts > 0 {
        traces.iter_mut().for_each(|t| t.truncate(max_insts));
    }
    let meta = ProgramMeta {
        name: crate::meta::file_name(path),
        kind: "gem5-trace".into(),
        sha256: trace_sha256(path, prefix),
    };
    Ok((traces, meta))
}

/// SHA-256 of a trace file, or of the `prefix*` files of a trace directory
/// in name order (empty if they cannot be read).
fn trace_sha256(path: &str, prefix: &str) -> String {
    let p = std::path::Path::new(path);
    if !p.is_dir() {
        return crate::meta::sha256_file(p, |_| true).unwrap_or_default();
    }
    let mut files: Vec<_> = std::fs::read_dir(p)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|f| f.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix)))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    // The files' bytes one after the other, streamed.
    let mut h = crate::meta::Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    for f in files {
        use std::io::Read;
        let Ok(mut file) = std::fs::File::open(f) else { continue };
        while let Ok(n @ 1..) = file.read(&mut buf) {
            h.update(&buf[..n]);
        }
    }
    h.finish_hex()
}

/// A simultaneously multithreaded out-of-order core reserves every
/// thread's architectural registers out of the physical files: the files
/// must leave at least two renaming registers (one micro-op's destinations)
/// once they are taken, or a thread could never rename.
fn check_smt_registers(cfg: &SimConfig, th: &ThreadCtx) -> SimResult<()> {
    let o = &cfg.ooo;
    let n = o.threads;
    if n <= 1 {
        return Ok(());
    }
    let per = if o.smt.regs == crate::config::SmtSharing::Partitioned { n } else { 1 };
    let mut errs = Vec::new();
    for (k, phys, arch) in [
        ("int_phys_regs", o.int_phys_regs, th.fe.arch_int_regs()),
        ("fp_phys_regs", o.fp_phys_regs, th.fe.arch_fp_regs()),
        ("vec_phys_regs", o.vec_regs(), th.fe.arch_vec_regs()),
    ] {
        let min = arch * n + 2 * per;
        if arch > 0 && phys < min {
            errs.push(format!(
                "ooo.{k} must be >= {min} with ooo.threads = {n} ({arch} architectural registers per thread on this \
                 ISA plus 2 to rename{}; got {phys})",
                if per > 1 { " in each thread's share" } else { "" }
            ));
        }
    }
    if errs.is_empty() {
        Ok(())
    } else {
        Err(SimError::Config(errs.join("; ")))
    }
}

/// Functional warming of one hardware thread (`hw` = its index in the core).
fn warm_thread(
    th: &mut ThreadCtx,
    hw: usize,
    bp: &mut BranchUnit,
    ports: CoreMemPorts,
    mem: &mut MemSystem,
    n: u64,
    clock: &mut Cycle,
) -> SimResult<()> {
    // Functional warming is untimed: the program's clock counts instructions.
    set_clock_timed(th.fe.as_mut(), false);
    let mut done = 0;
    let mut last_line = u64::MAX;
    while done < n {
        let Some(u) = th.pop() else { break };
        // Warming accesses are made in increasing clock order.
        mem.advance(*clock);
        if u.first_uop() && u.pc >> 6 != last_line {
            last_line = u.pc >> 6;
            *clock += 200;
            ports.fetch(mem, u.pc.wrapping_add(th.addr_space), *clock);
        }
        if let Some(b) = u.branch {
            if u.class.is_ctrl() {
                bp.warm(hw, u.pc, u.pc + u.inst_bytes as u64, &b);
            }
        }
        if let Some(m) = u.mem {
            *clock += 200;
            let addr = m.addr.wrapping_add(th.addr_space);
            if u.is_store() {
                ports.store(mem, addr, m.size as u32, u.pc, *clock);
            } else {
                ports.load(mem, addr, u.pc, *clock);
            }
        }
        if u.last_uop {
            done += 1;
        }
    }
    set_clock_timed(th.fe.as_mut(), true);
    match th.error.take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Convenience: run a program with a preset and return statistics.
pub fn simulate(program: &Program, preset: &str) -> SimResult<SimStats> {
    let cfg = crate::config::preset(preset).ok_or_else(|| SimError::Config(format!("unknown preset {preset}")))?;
    Simulation::new(cfg, program, &[])?.run()
}
