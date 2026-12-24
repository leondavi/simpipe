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
        let data = std::fs::read(path).map_err(|e| SimError::Load(format!("{path}: {e}")))?;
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
                let mut fe = X86Frontend::from_code(code, 0x40_0000);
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
            Core::Ooo(c) => (Some(&mut c.thread), None),
            Core::InOrder(c) => (None, Some(c.threads_mut())),
        };
        one.into_iter().chain(many.into_iter().flatten())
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
        let threads_per_core = if cfg.model == CoreModel::InOrder { cfg.inorder.threads as usize } else { 1 };
        let gpu = match cfg.gpu.gpu_config()? {
            Some(mut g) => {
                // The GPU runs on the CPU's clock (see `hetero`): its one
                // clock, for energy seconds and roofline rates, is freq_ghz.
                g.clock_ghz = cfg.freq_ghz;
                // Its misses go to the CPU's DRAM: describe that one, so its
                // roofline and energy see the DRAM it really uses.
                g.dram = cfg.mem.dram.clone();
                Some(crate::hetero::DeviceHandle::new(&g)?)
            }
            None => None,
        };
        let mut cores = Vec::new();
        let mut symbols = BTreeMap::new();
        let mut l1d_nodes = Vec::new();
        let mut cache_core = vec![None; mem.caches.len()];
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
        for core_id in 0..cfg.cores {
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
                }
                if cfg.sim.roi_only {
                    // Fast-forward to the first ROI-begin marker.
                    let mut buf = Vec::new();
                    while fe.roi_events().iter().all(|e| !e.1) {
                        buf.clear();
                        if !fe.step(&mut buf)? {
                            break;
                        }
                    }
                    if fe.roi_events().iter().all(|e| !e.1) {
                        return Err(SimError::Other(format!(
                            "sim.roi_only is set but thread {tid} ended after {} instructions without reaching a \
                             region-of-interest marker (simpipe_roi(1), RISC-V only)",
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
                    let t = threads.pop().unwrap();
                    Core::Ooo(Box::new(OooCore::new(core_id, cfg.ooo.clone(), t, ports, bp, pv, cfg.sim.profile)))
                }
                CoreModel::InOrder => Core::InOrder(Box::new(InOrderCore::new(
                    core_id,
                    cfg.inorder.clone(),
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
            l1d_nodes,
            cache_core,
            meta,
            wake: vec![0; cfg_cores],
            acct: vec![0; cfg_cores],
            idle_skip: true,
            clock,
            process: process.map(crate::threads::ProcessHandle::new),
            gpu,
        };
        if sim.cfg.sim.warmup_insts > 0 {
            sim.warmup(sim.cfg.sim.warmup_insts)?;
        }
        sim.limit_streams();
        Ok(sim)
    }

    /// Simulate a legacy gem5 trace directory or file (`histtab_tid_*` files).
    pub fn from_trace_path(cfg: SimConfig, path: &str, max_insts: usize) -> SimResult<Self> {
        let prefix = if std::path::Path::new(path).is_dir() { "histtab_tid_" } else { "" };
        // Parse once; every hardware thread replays its own copy.
        let mut t = Gem5CsvTrace::from_path(path, prefix)?;
        if max_insts > 0 {
            t.truncate(max_insts);
        }
        let mut sim = Self::new(cfg, &Program::Gem5Csv("pc,m_inst\n".into()), &[])?;
        sim.meta.programs = vec![ProgramMeta {
            name: crate::meta::file_name(path),
            kind: "gem5-trace".into(),
            sha256: trace_sha256(path, prefix),
        }];
        for core in sim.cores.iter_mut() {
            for th in core.threads() {
                let space = th.addr_space;
                *th = ThreadCtx::new(th.tid, Box::new(t.clone()));
                th.addr_space = space;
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

    /// Functional warm-up of caches and branch predictors.
    fn warmup(&mut self, n: u64) -> SimResult<()> {
        let mut clock: Cycle = 0;
        for core in self.cores.iter_mut() {
            let (bp, threads, ports): (&mut BranchUnit, Vec<&mut ThreadCtx>, CoreMemPorts) = match core {
                Core::Ooo(c) => {
                    let c = &mut **c;
                    (&mut c.bpred, vec![&mut c.thread], c.ports)
                }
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
        if self.is_done() {
            return Ok(false);
        }
        let t0 = Instant::now();
        self.host_start.get_or_insert(t0);
        let limit = self.now.saturating_add(max_cycles);
        let max_cyc = self.cfg.sim.max_cycles;
        let max_insts = self.cfg.sim.max_insts;
        let deadlock = self.cfg.sim.deadlock_cycles;
        let interval = self.cfg.sim.sample_interval;
        while self.now < limit {
            if self.cores.iter().all(|c| c.done()) {
                break;
            }
            let now = self.now;
            self.clock.set(now);
            // The GPU's cycles before `now` (heterogeneous mode), then the
            // cores' cycle `now`, on one clock and one DRAM.
            if let Some(g) = &self.gpu {
                if let Err(e) = g.advance(now, &mut self.mem.dram) {
                    self.stop_reason = Some(format!("error: GPU: {e}"));
                    self.error = Some(e.clone());
                    self.host_elapsed += t0.elapsed().as_secs_f64();
                    return Err(e);
                }
            }
            self.mem.advance(now);
            // Each core is ticked only when it can make progress. Cores are
            // independent between their own memory accesses, so an idle core
            // skips its idle cycles even while other cores are busy; the
            // skipped cycles are accounted lazily (`skip_idle`) exactly as
            // idle ticks would have been.
            for (i, c) in self.cores.iter_mut().enumerate() {
                if now < self.wake[i] || c.done() {
                    continue;
                }
                let idle = now.saturating_sub(self.acct[i]);
                if idle > 0 {
                    c.skip_idle(self.acct[i].saturating_sub(1), idle);
                }
                self.acct[i] = now + 1;
                let busy = c.tick(now, &mut self.mem);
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
            // Thread errors (illegal instruction, unsupported feature...).
            for c in self.cores.iter_mut() {
                for th in c.threads() {
                    if let Some(e) = th.error.take() {
                        let msg = thread_error(&e, th);
                        self.error = Some(e);
                        self.stop_reason = Some(format!("error: {msg}"));
                        self.host_elapsed += t0.elapsed().as_secs_f64();
                        return Err(SimError::Other(msg));
                    }
                }
            }
            if interval > 0 && now.is_multiple_of(interval) && now > 0 {
                self.take_sample(now);
            }
            if max_cyc > 0 && now + 1 >= max_cyc {
                self.stop_reason = Some("max_cycles reached".into());
                self.now += 1;
                break;
            }
            if max_insts > 0 && self.committed_insts() >= max_insts * self.total_threads() as u64 {
                self.stop_reason = Some("max_insts reached".into());
                self.now += 1;
                break;
            }
            let last = self.cores.iter().filter(|c| !c.done()).map(|c| c.last_commit()).max().unwrap_or(now);
            if deadlock > 0 && now > last + deadlock {
                let msg = format!("deadlock: no instruction committed for {deadlock} cycles (cycle {now})");
                self.stop_reason = Some(msg.clone());
                return Err(SimError::Other(msg));
            }
            // Jump to the next cycle at which some core has work.
            let next = self.cores.iter().zip(&self.wake).filter(|(c, _)| !c.done()).map(|(_, &w)| w).min();
            let mut next = next.unwrap_or(now + 1).min(limit);
            if let Some(e) = self.gpu.as_ref().and_then(|g| g.next_event()) {
                next = next.min(e.max(now + 1));
            }
            if let Some(q) = now.checked_div(interval) {
                next = next.min((q + 1) * interval);
            }
            if max_cyc > 0 {
                next = next.min(max_cyc.saturating_sub(1));
            }
            self.now = next.max(now + 1);
        }
        self.flush_idle();
        self.host_elapsed += t0.elapsed().as_secs_f64();
        if self.cores.iter().all(|c| c.done()) && self.stop_reason.is_none() {
            self.finish_untimed()?;
            self.stop_reason = Some("program exited".into());
        }
        Ok(!self.is_done())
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
        match self.cfg.model {
            CoreModel::Ooo => self.cores.len(),
            CoreModel::InOrder => self.cores.len() * self.cfg.inorder.threads as usize,
        }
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
        self.sample_last = (now, insts, acc, miss, mp);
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
        let unit = sc.unit_insts.max(100);
        let wu = sc.detail_warmup_insts;
        let detail = unit + wu;
        let interval = sc.interval_insts.max(detail);
        let t0 = Instant::now();
        let mut windows: Vec<(u64, u64)> = Vec::new();
        loop {
            // Threads still running: sampling continues until all have ended.
            let nthreads =
                self.cores.iter_mut().map(|c| c.threads().filter(|t| !t.program_ended()).count()).sum::<usize>() as u64;
            if nthreads == 0 {
                break;
            }
            // ---- detailed window
            for c in self.cores.iter_mut() {
                for th in c.threads() {
                    let p = th.pulled();
                    th.set_limit(p + detail);
                }
                c.resume();
            }
            self.rewake();
            let start_commit = self.committed_insts();
            let target = start_commit + wu * nthreads;
            let mut measuring: Option<(Cycle, u64)> = if wu == 0 { Some((self.now, start_commit)) } else { None };
            while !self.cores.iter().all(|c| c.done()) {
                self.step(64)?;
                if self.stop_reason.as_deref() == Some("program exited") {
                    self.stop_reason = None;
                }
                if self.stop_reason.is_some() {
                    break;
                }
                if measuring.is_none() && self.committed_insts() >= target {
                    measuring = Some((self.now, self.committed_insts()));
                }
            }
            if let Some((c0, i0)) = measuring {
                let insts = self.committed_insts() - i0;
                let cycles = self.now - c0;
                if insts * 2 >= unit * nthreads && cycles > 0 {
                    windows.push((insts, cycles));
                }
            }
            let ended = self.cores.iter_mut().all(|c| c.threads().all(|t| t.program_ended()));
            if ended || self.stop_reason.is_some() {
                break;
            }
            // ---- functional warming until the next unit
            let warm = interval - detail;
            let mut clock = self.now;
            // Warming updates predictor and cache *state* only: statistics
            // must describe the detailed windows, so save and restore them.
            let cache_stats: Vec<_> = self.mem.caches.iter().map(|c| c.stats.clone()).collect();
            let dram_stats = self.mem.dram.stats.clone();
            for core in self.cores.iter_mut() {
                let (bp, threads, ports): (&mut BranchUnit, Vec<&mut ThreadCtx>, CoreMemPorts) = match core {
                    Core::Ooo(c) => {
                        let c = &mut **c;
                        (&mut c.bpred, vec![&mut c.thread], c.ports)
                    }
                    Core::InOrder(c) => c.warm_parts(),
                };
                let bp_stats = bp.stats.clone();
                for (i, th) in threads.into_iter().enumerate() {
                    let p = th.pulled();
                    th.set_limit(p + warm);
                    warm_thread(th, i, bp, ports, &mut self.mem, warm, &mut clock)?;
                }
                bp.stats = bp_stats;
            }
            for (c, st) in self.mem.caches.iter_mut().zip(cache_stats) {
                c.stats = st;
            }
            self.mem.dram.stats = dram_stats;
            self.mem.reset_timing();
            let ended = self.cores.iter_mut().all(|c| c.threads().all(|t| t.program_ended()));
            if ended {
                break;
            }
        }
        if self.stop_reason.is_none() {
            self.stop_reason = Some("program exited".into());
        }
        let total_insts: u64 = self.cores.iter_mut().map(|c| c.threads().map(|t| t.pulled()).sum::<u64>()).sum();
        let n = windows.len() as f64;
        let cpis: Vec<f64> = windows.iter().map(|&(i, c)| c as f64 / i as f64).collect();
        let mean = if n > 0.0 { cpis.iter().sum::<f64>() / n } else { 0.0 };
        let var = if n > 1.0 { cpis.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0) } else { 0.0 };
        let sd = var.sqrt();
        let ci = if n > 0.0 { 1.96 * sd / n.sqrt() } else { 0.0 };
        let detailed = self.stats();
        // CPI is per thread-instruction; total throughput scales with threads.
        let ipc = if mean > 0.0 { 1.0 / mean } else { 0.0 };
        Ok(crate::stats::SampledStats {
            units: windows.len() as u64,
            unit_insts: unit,
            detail_warmup_insts: wu,
            interval_insts: interval,
            total_insts,
            measured_insts: windows.iter().map(|w| w.0).sum(),
            measured_cycles: windows.iter().map(|w| w.1).sum(),
            cpi_mean: mean,
            cpi_stddev: sd,
            cpi_ci95: ci,
            rel_error_95: if mean > 0.0 { ci / mean } else { 0.0 },
            ipc_estimate: ipc,
            cycles_estimate: mean * total_insts as f64,
            unit_samples: windows,
            host_seconds: t0.elapsed().as_secs_f64(),
            detailed,
        })
    }

    /// Run to completion (or until a stop condition) and return statistics.
    pub fn run(&mut self) -> SimResult<SimStats> {
        while self.step(1 << 20)? {}
        Ok(self.stats())
    }

    /// Snapshot of the statistics so far.
    pub fn stats(&mut self) -> SimStats {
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
            noc: self.mem.uncore.as_ref().and_then(|u| u.noc_stats()),
            threading: self.process.as_ref().map(|p| crate::threads::locked(&p.proc).stats()),
            energy: Default::default(),
            gpu: self.gpu.as_ref().map(|g| g.stats()),
        };
        st.energy = crate::energy::cpu_report(&self.cfg, &st);
        st
    }

    /// Program output of thread 0 of core 0 (of the process, with
    /// `sim.multithreaded`).
    pub fn output(&mut self) -> String {
        if let Some(p) = &self.process {
            return String::from_utf8_lossy(crate::threads::locked(&p.proc).output()).into_owned();
        }
        self.cores
            .first_mut()
            .and_then(|c| c.threads().next().map(|t| String::from_utf8_lossy(t.fe.output()).into_owned()))
            .unwrap_or_default()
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
        let Some(core) = self.cores.first_mut() else { return vec![] };
        let Some(th) = core.threads().next() else { return vec![] };
        let mut out = Vec::with_capacity(n);
        let mut a = pc;
        for _ in 0..n {
            let (s, len) = th.fe.disasm(a);
            out.push((a, s));
            a += len.max(1) as u64;
        }
        out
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

    /// Current PC of a hardware thread.
    pub fn pc(&mut self, core: usize, thread: usize) -> Addr {
        self.cores.get_mut(core).and_then(|c| c.threads().nth(thread).map(|t| t.fe.pc())).unwrap_or(0)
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

/// SHA-256 of a trace file, or of the `prefix*` files of a trace directory
/// in name order (empty if they cannot be read).
fn trace_sha256(path: &str, prefix: &str) -> String {
    let p = std::path::Path::new(path);
    if !p.is_dir() {
        return std::fs::read(p).map(|d| sha256_hex(&d)).unwrap_or_default();
    }
    let mut files: Vec<_> = std::fs::read_dir(p)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|f| f.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix)))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    let mut all = Vec::new();
    for f in files {
        all.extend(std::fs::read(f).unwrap_or_default());
    }
    sha256_hex(&all)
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
                ports.store(mem, addr, u.pc, *clock);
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
