//! `simpipe` — command-line front end of the simpipe simulator.

use std::io::Write;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use clap::{Parser, Subcommand};
use simpipe_core::config::{self, SimConfig};
use simpipe_core::gpu::{self, Gpu};
use simpipe_core::isa::run_functional;
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::PcProfile;
use simpipe_core::SimError;

/// Standard output or error has been closed by its reader, or failed.
static STDOUT_CLOSED: AtomicBool = AtomicBool::new(false);
static STDERR_CLOSED: AtomicBool = AtomicBool::new(false);
/// A write to standard output or error failed for another reason than a
/// reader that has gone (a full disk, a file size limit, an I/O error):
/// the output is incomplete, so the exit status is 2.
static WRITE_FAILED: AtomicBool = AtomicBool::new(false);

/// Whether a write error means the reader of a pipe has gone (`EPIPE`; on
/// Windows `ERROR_BROKEN_PIPE` or `ERROR_NO_DATA`, which Rust also reports
/// as a broken pipe). Any other error is a failure of the output itself.
fn reader_gone(e: &std::io::Error) -> bool {
    e.kind() == std::io::ErrorKind::BrokenPipe || (cfg!(windows) && matches!(e.raw_os_error(), Some(109 | 232)))
}

/// Record a failed write to stdout (`err` false) or stderr: once the reader
/// has gone (a closed pipe, as in `simpipe ... | head`) further output to
/// that stream is dropped quietly, so the run still finishes and writes its
/// files; any other error is reported once on stderr and makes the exit
/// status 2.
fn write_failed(err: bool, e: &std::io::Error) {
    let closed = if err { &STDERR_CLOSED } else { &STDOUT_CLOSED };
    closed.store(true, Ordering::Relaxed);
    if reader_gone(e) || WRITE_FAILED.swap(true, Ordering::Relaxed) {
        return;
    }
    if !STDERR_CLOSED.load(Ordering::Relaxed) {
        let which = if err { "standard error" } else { "standard output" };
        let _ = writeln!(std::io::stderr(), "simpipe: error writing {which}: {e} (the output is incomplete)");
    }
}

/// Write to stdout or stderr (see [`write_failed`] for errors).
fn write_stream(err: bool, args: std::fmt::Arguments) {
    let closed = if err { &STDERR_CLOSED } else { &STDOUT_CLOSED };
    if closed.load(Ordering::Relaxed) {
        return;
    }
    let res = if err {
        // Program output printed so far comes before simpipe's messages.
        flush_stdout();
        std::io::stderr().lock().write_fmt(args)
    } else {
        std::io::stdout().lock().write_fmt(args)
    };
    if let Err(e) = res {
        write_failed(err, &e);
    }
}

/// Flush what is buffered for standard output (see [`write_failed`]).
fn flush_stdout() {
    if STDOUT_CLOSED.load(Ordering::Relaxed) {
        return;
    }
    if let Err(e) = std::io::stdout().flush() {
        write_failed(false, &e);
    }
}

macro_rules! out {
    ($($t:tt)*) => { $crate::write_stream(false, format_args!($($t)*)) };
}
macro_rules! outln {
    () => { out!("\n") };
    ($($t:tt)*) => { $crate::write_stream(false, format_args!("{}\n", format_args!($($t)*))) };
}
macro_rules! err {
    ($($t:tt)*) => { $crate::write_stream(true, format_args!($($t)*)) };
}
macro_rules! errln {
    ($($t:tt)*) => { $crate::write_stream(true, format_args!("{}\n", format_args!($($t)*))) };
}

mod arch;
mod delegate;
mod interrupt;
mod legacy;
mod opencl;
mod outputs;
mod python;

#[derive(Parser)]
#[command(name = "simpipe", version = simpipe_core::meta::LONG_VERSION, about = "simpipe — fast, flexible CPU/GPU micro-architecture simulator", long_about = None)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone)]
struct CfgArgs {
    /// Configuration preset (see `simpipe presets`) [default: ooo-medium;
    /// simpipe-mt for `trace`].
    #[arg(short, long, value_name = "PRESET")]
    preset: Option<String>,
    /// JSON/TOML configuration file overriding parts of a preset: the one it
    /// names with `preset = ...`, else --preset, else the default. Also the
    /// name of an architecture (`simpipe arch list`).
    #[arg(short, long, value_name = "FILE|NAME")]
    config: Option<String>,
    /// Override a configuration value by dotted path, e.g. `ooo.rob_size=256`.
    #[arg(short = 's', long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
    /// Stop after N committed instructions (per thread).
    #[arg(long, value_name = "N")]
    max_insts: Option<u64>,
    /// Stop after N cycles.
    #[arg(long, value_name = "N")]
    max_cycles: Option<u64>,
    /// Functionally warm caches and predictors for N instructions first.
    #[arg(long, value_name = "N")]
    warmup: Option<u64>,
    /// Fast-forward N instructions functionally (no warming).
    #[arg(long, value_name = "N")]
    fast_forward: Option<u64>,
    /// Run the program as one multithreaded process whose threads share its
    /// memory and run on every core (sets sim.multithreaded=true).
    #[arg(long)]
    multithreaded: bool,
    /// Attach a GPU of this preset that the program drives (heterogeneous
    /// mode, see examples/hetero); the same as `-s gpu.preset=PRESET`.
    #[arg(long, value_name = "PRESET")]
    gpu_preset: Option<String>,
    /// Override a value of the attached GPU's configuration, e.g.
    /// `l2_slices=4` (repeatable).
    #[arg(long = "gpu-set", value_name = "KEY=VALUE")]
    gpu_set: Vec<String>,
}

#[derive(clap::Args, Clone)]
struct IoArgs {
    /// File whose contents the program reads from standard input.
    #[arg(long, value_name = "FILE")]
    stdin: Option<String>,
    /// Guest environment entry KEY=VALUE (repeatable); extends the default
    /// PATH=/usr/bin:/bin HOME=/ LANG=C.
    #[arg(long = "env", value_name = "KEY=VALUE")]
    env: Vec<String>,
    /// Host file the program can open at GUEST path (repeatable); its
    /// contents are read once, before the run. The program may change or
    /// delete it, in memory only: the host file is never written.
    #[arg(long = "file", value_name = "GUEST=HOST")]
    files: Vec<String>,
    /// Host directory whose files the program can open under the GUEST
    /// directory (repeatable, recursive; read before the run, never written).
    #[arg(long = "mount", value_name = "GUEST=HOST")]
    mounts: Vec<String>,
    /// After the run, write the files the program created or changed into
    /// DIR, each at its guest path below DIR (thread 0 of core 0; with
    /// `sweep`, each run in DIR/<row>, numbered from 0 in CSV order).
    #[arg(long, value_name = "DIR")]
    out_dir: Option<String>,
}

impl IoArgs {
    fn build(&self) -> Result<simpipe_core::sim::RunIo, SimError> {
        for kv in &self.env {
            if !kv.contains('=') {
                return Err(SimError::Config(format!("--env expects KEY=VALUE, got `{kv}`")));
            }
        }
        let stdin = match &self.stdin {
            Some(p) => read_guest_input(std::path::Path::new(p))?,
            None => Vec::new(),
        };
        let split = |kv: &str, flag: &str| -> Result<(String, String), SimError> {
            kv.split_once('=')
                .map(|(g, h)| (g.to_string(), h.to_string()))
                .ok_or_else(|| SimError::Config(format!("--{flag} expects GUEST=HOST, got `{kv}`")))
        };
        let mut files = Vec::new();
        for kv in &self.files {
            let (guest, host) = split(kv, "file")?;
            files.push((guest, read_guest_input(std::path::Path::new(&host))?));
        }
        for kv in &self.mounts {
            let (guest, host) = split(kv, "mount")?;
            for (rel, path) in mount_files(&host)? {
                files.push((format!("{}/{rel}", guest.trim_end_matches('/')), read_guest_input(&path)?));
            }
        }
        Ok(simpipe_core::sim::RunIo { env: self.env.clone(), stdin, files, units: Default::default() })
    }
}

/// A host file the guest reads (`--stdin`, `--file`, `--mount`): a regular
/// file or a pipe, up to the program size limit.
fn read_guest_input(p: &std::path::Path) -> Result<Vec<u8>, SimError> {
    simpipe_core::hostpath::read_input(p, simpipe_core::hostpath::MAX_PROGRAM_BYTES)
        .map_err(|e| SimError::Load(format!("{}: {e}", p.display())))
}

/// The files below the `--mount` directory `host` (see
/// [`simpipe_core::hostpath::tree_files`]: a symbolic link loop is an error).
pub(crate) fn mount_files(host: &str) -> Result<Vec<(String, std::path::PathBuf)>, SimError> {
    simpipe_core::hostpath::tree_files(std::path::Path::new(host))
        .map_err(|e| SimError::Load(format!("--mount {host}: {e}")))
}

/// Write the guest files a run created or changed under `dir` (`--out-dir`);
/// returns how many were written. A guest file the host cannot store under
/// its own name (on Windows `CON` or `a:b`; a name that differs only in case
/// from another where case is ignored) is written under another name, and
/// a note says which.
fn write_out_dir(dir: impl AsRef<std::path::Path>, files: &[(String, Vec<u8>)]) -> Result<usize, SimError> {
    let w = simpipe_core::guestfs::write_tree_report(dir.as_ref(), files)?;
    for (guest, host) in &w.renamed {
        errln!("note: guest file {guest} written as {} (its name is not usable on this host)", host.display());
    }
    Ok(w.count)
}

impl CfgArgs {
    fn build(&self) -> Result<SimConfig, SimError> {
        self.build_over("ooo-medium")
    }

    /// The configuration, starting from preset `default` unless --preset or
    /// the --config file names another.
    fn build_over(&self, default: &str) -> Result<SimConfig, SimError> {
        self.build_with(default, &[])
    }

    /// Like [`CfgArgs::build_over`], with `extra` overrides applied after
    /// the --set ones (a sweep point's parameters). The two lists are
    /// applied together, prefetcher kinds first (`SimConfig::set_all`).
    fn build_with(&self, default: &str, extra: &[(String, String)]) -> Result<SimConfig, SimError> {
        let base = self.preset.as_deref().unwrap_or(default);
        if config::preset(base).is_none() {
            return Err(unknown_cpu_preset(base));
        }
        let mut c = match &self.config {
            Some(path) => arch::cpu_config(path, base)?,
            None => config::preset(base).unwrap(),
        };
        let mut sets = Vec::with_capacity(self.set.len() + extra.len());
        for kv in &self.set {
            let (k, v) =
                kv.split_once('=').ok_or_else(|| SimError::Config(format!("--set expects KEY=VALUE, got `{kv}`")))?;
            sets.push((k.to_string(), v.to_string()));
        }
        sets.extend(extra.iter().cloned());
        c.set_all(&sets)?;
        if self.multithreaded {
            c.sim.multithreaded = true;
        }
        if let Some(n) = self.max_insts {
            c.sim.max_insts = n;
        }
        if let Some(n) = self.max_cycles {
            c.sim.max_cycles = n;
        }
        if let Some(n) = self.warmup {
            c.sim.warmup_insts = n;
        }
        if let Some(n) = self.fast_forward {
            c.sim.fast_forward_insts = n;
        }
        if let Some(p) = &self.gpu_preset {
            c.gpu.preset = p.clone();
        }
        if !self.gpu_set.is_empty() && !c.gpu.enabled() {
            return Err(SimError::Config(
                "--gpu-set changes the attached GPU, but none is attached: add --gpu-preset PRESET (or set gpu.preset)"
                    .into(),
            ));
        }
        c.gpu.set.extend(self.gpu_set.iter().cloned());
        c.validate()?;
        Ok(c)
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Simulate a program (ELF, x86-64 .o, RISC-V assembly, gem5 CSV trace or checkpoint) on a CPU model.
    Run {
        #[arg(required_unless_present = "restore")]
        program: Option<String>,
        /// Continue a program from a checkpoint written by `simpipe
        /// checkpoint` (the same as giving the checkpoint file as PROGRAM).
        #[arg(long, value_name = "FILE", conflicts_with = "program")]
        restore: Option<String>,
        #[command(flatten)]
        cfg: CfgArgs,
        /// Write full statistics as JSON to FILE, or to standard output with
        /// `-` (with --sample: the sampling estimate, its detailed statistics
        /// under `detailed`). Program output then goes to standard error.
        #[arg(long, value_name = "FILE")]
        json: Option<String>,
        /// Write a Kanata log of the last --pipeview instructions to FILE, or
        /// to standard output with `-` (open with Konata).
        #[arg(long, value_name = "FILE")]
        kanata: Option<String>,
        /// Pipeline window size for --kanata, in instructions.
        #[arg(long, value_name = "N", default_value_t = 20000)]
        pipeview: u32,
        /// Print the N hottest PCs (cycle attribution; 0 = all).
        #[arg(long, value_name = "N")]
        profile: Option<usize>,
        /// Sort the --profile table by a column: cycles (executions + stall
        /// cycles), count, stall, misses (L1D), l2_misses, l3_misses,
        /// mispredicts, load_latency (total) or bad_spec.
        #[arg(long, value_name = "COLUMN", default_value = "cycles", requires = "profile")]
        profile_sort: String,
        /// Echo program output while simulating.
        #[arg(long)]
        echo: bool,
        /// Only print the summary line.
        #[arg(short, long)]
        quiet: bool,
        /// Print the energy and power estimate with its per-component breakdown.
        #[arg(long)]
        energy: bool,
        /// Report every core and thread: the multicore section of a
        /// multithreaded run in full (by default, runs with more than eight
        /// cores or threads show the busiest ones and a summary), then the
        /// state of each core and thread at the end (the GUI's Cores tab:
        /// per core IPC, branch and L1D figures, energy and stall; per thread
        /// its state, last core and PC). With -q, only these follow the
        /// summary line.
        #[arg(long, alias = "threads-report", conflicts_with = "sample")]
        cores_report: bool,
        /// Statistical sampling (SMARTS): UNIT:INTERVAL instructions, e.g. 10000:1000000.
        /// Configure detailed warm-up with -s sim.sampling.detail_warmup_insts=N.
        #[arg(long, value_name = "UNIT:INTERVAL", conflicts_with_all = ["kanata", "profile"])]
        sample: Option<String>,
        #[command(flatten)]
        io: IoArgs,
        /// Run the Python components of this architecture without asking
        /// (Python mode must be on; see `simpipe python`).
        #[arg(long)]
        allow_python: bool,
        /// Program arguments.
        #[arg(last = true)]
        args: Vec<String>,
    },
    /// Replay legacy simpipe gem5 traces (a CSV file or a directory of histtab_tid_*.csv).
    Trace {
        path: String,
        #[command(flatten)]
        cfg: CfgArgs,
        /// Write full statistics as JSON to FILE (`-`: standard output).
        #[arg(long, value_name = "FILE")]
        json: Option<String>,
    },
    /// Original simpipe (v1) parameters and regression on gem5 traces.
    ///
    /// Maps the parameters of the original Python model onto the simpipe-mt
    /// in-order core. The v1 model's sources are at
    /// https://github.com/leondavi/legacy_simpipe.
    Legacy {
        #[command(subcommand)]
        cmd: legacy::LegacyCmd,
    },
    /// Run a program purely functionally (no timing) and report speed.
    Exec {
        program: String,
        /// Stop after N instructions [default: no limit].
        #[arg(long, value_name = "N", default_value_t = u64::MAX, hide_default_value = true)]
        max_insts: u64,
        /// Write SimPoint basic-block vectors (.bb text format) to FILE.
        #[arg(long, value_name = "FILE", requires = "bbv_interval")]
        bbv: Option<String>,
        /// Instructions per basic-block-vector interval.
        #[arg(long, value_name = "N", requires = "bbv")]
        bbv_interval: Option<u64>,
        /// Run a multithreaded (pthreads) program: its threads take turns,
        /// switching every 10000 instructions or when they block.
        #[arg(long)]
        multithreaded: bool,
        #[command(flatten)]
        io: IoArgs,
        #[arg(last = true)]
        args: Vec<String>,
    },
    /// Simulate several programs and/or configurations in parallel; writes CSV (and JSON with --json).
    /// Every program runs at every point of the cartesian product of the
    /// --param axes (with no --param, each program runs once: a batch run).
    Sweep {
        /// Programs to simulate.
        #[arg(required = true, num_args = 1..)]
        programs: Vec<String>,
        #[command(flatten)]
        cfg: CfgArgs,
        /// Parameter to sweep: KEY=V1,V2,... (repeatable). Commas inside JSON
        /// values ({...}, [...], "...") do not separate values.
        #[arg(long = "param", value_name = "KEY=V1,V2")]
        params: Vec<String>,
        /// Output CSV path (`-` or omitted: standard output, unless --json
        /// writes there).
        #[arg(long, value_name = "FILE")]
        csv: Option<String>,
        /// Also write the results as JSON to FILE (`-`: standard output): a
        /// list with one entry per run, holding the program, the parameter
        /// values and the full statistics (or the error).
        #[arg(long, value_name = "FILE")]
        json: Option<String>,
        /// Parallel jobs (default: number of CPUs). Results do not depend on it.
        #[arg(short, long, value_name = "N", value_parser = crate::jobs_arg)]
        jobs: Option<usize>,
        #[command(flatten)]
        io: IoArgs,
        /// Program arguments (the same for every program and point).
        #[arg(last = true)]
        args: Vec<String>,
    },
    /// Save a program's architectural state, run functionally to an
    /// instruction count or its region-of-interest marker, into a checkpoint
    /// that `simpipe run CHECKPOINT` continues under any configuration.
    // A checkpoint keeps the files in its saved state: --out-dir belongs to
    // the run that continues it, so it is hidden here (and refused).
    #[command(mut_arg("out_dir", |a| a.hide(true)))]
    Checkpoint {
        program: String,
        /// Where to save: an instruction count or `roi` (repeatable or
        /// comma-separated).
        #[arg(long = "at", value_name = "N|roi", value_delimiter = ',', required_unless_present = "simpoints")]
        at: Vec<String>,
        /// Output file. With several --at positions it must contain `{at}`,
        /// replaced by each position. With --simpoints, a directory.
        #[arg(short, long, value_name = "PATH")]
        output: String,
        /// SimPoint simulation points (`<interval> <cluster>` lines): save one
        /// checkpoint per point into the --output directory, with the plan
        /// `simpoints.json` that `simpipe simpoint` runs.
        #[arg(long, value_name = "FILE", requires_all = ["weights", "interval"], conflicts_with = "at")]
        simpoints: Option<String>,
        /// SimPoint weights (`<weight> <cluster>` lines).
        #[arg(long, value_name = "FILE", requires = "simpoints")]
        weights: Option<String>,
        /// Instructions per interval (the --bbv-interval of the vectors).
        #[arg(long, value_name = "N", requires = "simpoints")]
        interval: Option<u64>,
        /// Instructions of functional cache and predictor warm-up before each
        /// simulation point (the checkpoint is taken that much earlier).
        #[arg(long, value_name = "N", default_value_t = 0, requires = "simpoints")]
        warmup: u64,
        /// RISC-V vector length in bits: the `vector.vlen` the checkpoints
        /// will be restored with (they keep their vector registers).
        #[arg(long, value_name = "BITS", default_value_t = 128)]
        vlen: u32,
        /// RISC-V cache-block size in bytes (Zicbo instructions): the
        /// `mem.l1d.line_bytes` the checkpoints will be restored with.
        #[arg(long, value_name = "BYTES", default_value_t = 64)]
        line_bytes: u32,
        #[command(flatten)]
        io: IoArgs,
        /// Program arguments.
        #[arg(last = true)]
        args: Vec<String>,
    },
    /// Simulate the points of a `simpipe checkpoint --simpoints` directory and
    /// combine their CPI with the SimPoint weights. Each point is warmed up
    /// and simulated for one interval, as its plan says.
    Simpoint {
        /// Directory with the checkpoints and simpoints.json.
        dir: String,
        #[command(flatten)]
        cfg: CfgArgs,
        /// Write the results as JSON to FILE (`-`: standard output; the
        /// report then goes to standard error).
        #[arg(long, value_name = "FILE")]
        json: Option<String>,
        /// Parallel jobs (default: number of CPUs). Results do not depend on it.
        #[arg(short, long, value_name = "N", value_parser = crate::jobs_arg)]
        jobs: Option<usize>,
    },
    /// Assemble RISC-V source and print a listing.
    Asm { file: String },
    /// Disassemble instructions of a program starting at its entry (or --addr).
    Disasm {
        program: String,
        /// Start address: hex (0x10030), a symbol name, or decimal [default: the entry point].
        #[arg(long, value_name = "ADDR|SYMBOL")]
        addr: Option<String>,
        /// Number of instructions; the listing ends earlier at the end of the
        /// code (at most 1048576).
        #[arg(short, long, value_name = "N", default_value_t = 40)]
        n: usize,
    },
    /// Run a GPU kernel: SIMT assembly (.simt), OpenCL C (.cl) or SPIR-V (.spv),
    /// or a launch plan of copies, launches and events on streams (--plan).
    Gpu {
        #[arg(required_unless_present = "plan")]
        kernel: Option<String>,
        /// Kernel to run when the file defines several (default: the first).
        #[arg(long = "kernel", value_name = "NAME")]
        kernel_name: Option<String>,
        /// GPU preset [default: edu-small, or the plan's `preset`].
        #[arg(short, long, value_name = "PRESET")]
        preset: Option<String>,
        /// JSON/TOML GPU configuration file overriding parts of a preset: the
        /// one it names with `preset = ...`, else --preset. Also the name of
        /// a GPU architecture (`simpipe arch list --kind gpu`).
        #[arg(short, long, value_name = "FILE|NAME")]
        config: Option<String>,
        /// Override a GPU configuration value by dotted path, e.g. `num_sms=8`.
        #[arg(short = 's', long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
        /// Grid size X[,Y[,Z]], in work-groups (WGs).
        #[arg(long, value_name = "X[,Y[,Z]]", default_value = "1")]
        grid: String,
        /// Work-group (WG) size X[,Y[,Z]]: threads per WG.
        #[arg(long, visible_alias = "wg", value_name = "X[,Y[,Z]]", default_value = "32")]
        block: String,
        /// Buffer parameter TYPE:COUNT:INIT, TYPE in f32|u32|i32, INIT in zero|iota|rand|ones|<value>.
        #[arg(long = "buffer", value_name = "TYPE:COUNT:INIT")]
        buffers: Vec<String>,
        /// Scalar parameter, bound to the kernel's next scalar parameter
        /// (buffers and scalars bind by kind): an integer (`7`, `-1`,
        /// `0x10`) or an f32 (`2.5`, `1e-3`, `2.0f`). Repeatable.
        #[arg(long = "scalar", value_name = "VALUE")]
        scalars: Vec<String>,
        /// Print the first N elements of each buffer after the launch.
        #[arg(long, value_name = "N", default_value_t = 8)]
        show: usize,
        /// Print the kernel listing with reconvergence points.
        #[arg(long)]
        listing: bool,
        /// Write the launch statistics as JSON to FILE, or to standard output
        /// with `-` (with `--model all`, a list with one entry per execution
        /// model). The summary then goes to standard error.
        #[arg(long, value_name = "FILE")]
        json: Option<String>,
        /// Host threads simulating the compute units (0 = automatic, 1 = sequential).
        /// Results do not depend on it.
        #[arg(short = 't', long, value_name = "N")]
        threads: Option<u32>,
        /// Execution model: simt, its or mimd (default: the preset's, simt;
        /// with --plan, of every launch of the plan). `all` runs the kernel
        /// under each model and prints a comparison.
        #[arg(short, long, value_name = "MODEL")]
        model: Option<String>,
        /// Time the host-device copies too: upload every buffer over the host
        /// link, launch, download every buffer (one stream).
        #[arg(long, conflicts_with = "plan")]
        copy_timing: bool,
        /// Run a launch plan (TOML: buffers, kernels, and upload / launch /
        /// download / record / wait commands on streams) instead of one kernel.
        /// The plan gives its own kernels, grids, WGs and buffers.
        #[arg(
            long,
            value_name = "FILE",
            conflicts_with_all = ["kernel", "kernel_name", "buffers", "scalars", "grid", "block", "listing", "profile", "energy"]
        )]
        plan: Option<String>,
        /// Print the kernel profile: operations by precision, bytes per
        /// memory level, the roofline, and the N instructions that took the
        /// most issue slots (default 20; 0 = all).
        #[arg(long, value_name = "N", num_args = 0..=1, default_missing_value = "20")]
        profile: Option<usize>,
        /// Print the energy and power estimate of the launch with its breakdown.
        #[arg(long)]
        energy: bool,
        /// Launch cooperatively: every WG of the grid is resident at once,
        /// so the kernel may synchronize the whole grid with `grid.sync`. A
        /// grid larger than the device holds at once is rejected.
        #[arg(long, conflicts_with_all = ["plan", "copy_timing"])]
        cooperative: bool,
        /// Run the Python components of this architecture without asking
        /// (Python mode must be on; see `simpipe python`).
        #[arg(long)]
        allow_python: bool,
    },
    /// Compile an OpenCL C kernel (or translate SPIR-V) to SIMT assembly, or
    /// set up OpenCL support (`enable`, `status`, `disable`).
    ///
    /// OpenCL C needs a clang with the SPIR-V backend: `simpipe opencl
    /// enable` installs one (the open-source ziglang package) in a private
    /// environment after asking, and `simpipe opencl enable --use PATH`
    /// records one you already have.
    #[command(args_conflicts_with_subcommands = true, subcommand_negates_reqs = true)]
    Opencl {
        #[command(subcommand)]
        cmd: Option<opencl::OpenclCmd>,
        /// OpenCL C source (.cl) or SPIR-V binary (.spv).
        #[arg(required = true)]
        file: Option<String>,
        /// Kernel to translate (default: the first).
        #[arg(long = "kernel", value_name = "NAME")]
        kernel_name: Option<String>,
        /// Write the SIMT assembly to this file instead of standard output (`-`).
        #[arg(short, long, value_name = "FILE")]
        output: Option<String>,
        /// Print the assembled listing with reconvergence points instead.
        #[arg(long)]
        listing: bool,
    },
    /// List CPU and GPU presets.
    Presets,
    /// Print a complete configuration (JSON by default): a preset, or the
    /// result of a --config file and --set overrides.
    Config {
        /// Preset to print [default: ooo-medium, or edu-small with --gpu].
        #[arg(value_name = "PRESET")]
        preset: Option<String>,
        /// Same as the positional PRESET (as in `simpipe run -p`).
        #[arg(short = 'p', long = "preset", value_name = "PRESET", conflicts_with = "preset")]
        preset_opt: Option<String>,
        /// JSON/TOML configuration file to resolve (merged over its `preset`,
        /// else the positional preset, else ooo-medium; with --gpu, edu-small),
        /// or the name of an architecture (`simpipe arch list`).
        #[arg(short, long, value_name = "FILE|NAME")]
        config: Option<String>,
        /// Override a value by dotted path, e.g. `ooo.rob_size=256`.
        #[arg(short = 's', long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
        /// Print TOML instead of JSON.
        #[arg(long)]
        toml: bool,
        /// GPU preset instead of CPU.
        #[arg(long)]
        gpu: bool,
        /// Print the energy model's parameter table (per-event energies and
        /// static powers, after `energy.*` overrides) instead.
        #[arg(long, conflicts_with = "toml")]
        energy_table: bool,
    },
    /// Architectures: list the built-in library and your own, show one,
    /// install a file (so `-c NAME` finds it), draw a figure.
    Arch {
        #[command(subcommand)]
        cmd: arch::ArchCmd,
    },
    /// Print a shell completion script to standard output.
    ///
    /// For example `simpipe completions bash > ~/.local/share/bash-completion/completions/simpipe`,
    /// `simpipe completions zsh > ~/.zfunc/_simpipe` (with ~/.zfunc in fpath) or
    /// `simpipe completions fish > ~/.config/fish/completions/simpipe.fish`.
    /// In PowerShell, add the line
    /// `simpipe completions powershell | Out-String | Invoke-Expression` to
    /// your profile (`notepad $PROFILE`).
    Completions {
        /// Shell to complete for.
        #[arg(value_enum)]
        shell: clap_complete::Shell,
    },
    /// Turn Python mode on or off: a private Python environment for
    /// architectures with custom hardware components written in Python.
    Python {
        #[command(subcommand)]
        cmd: python::PythonCmd,
    },
    /// Print the manual page (roff) to standard output.
    ///
    /// For example `simpipe manpage > simpipe.1 && man ./simpipe.1`, or install
    /// it as `man1/simpipe.1` under a directory of your MANPATH. Where there
    /// is no `man` (Windows), `simpipe help COMMAND` shows the same text.
    Manpage,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let code = match real_main(cli) {
        Ok(code) => code,
        Err(e) => {
            errln!("simpipe: {e}");
            ExitCode::from(2)
        }
    };
    // Flush here, where a failure can still change the exit status.
    flush_stdout();
    if WRITE_FAILED.load(Ordering::Relaxed) {
        return ExitCode::from(2);
    }
    code
}

fn load_program(path: &str) -> Result<Program, SimError> {
    // A bundled program by name (`coremark`, `x86/coremark`, `dep_chain.s`)
    // when no such file exists here, so `simpipe run coremark` works right
    // after installing.
    if !std::path::Path::new(path).exists() {
        if let Some(p) = simpipe_core::examples::resolve(path) {
            return load_program(&p.to_string_lossy());
        }
        if !path.contains(['/', '\\']) {
            if let Some(root) = simpipe_core::examples::root() {
                let names = simpipe_core::examples::benchmarks_in(&root);
                if !names.is_empty() {
                    return Err(SimError::Load(format!(
                        "{path}: no such file, and no bundled program of that name (bundled benchmarks: {}; \
                         x86-64 builds as x86/NAME; examples in {})",
                        names.join(", "),
                        root.join("examples").display()
                    )));
                }
            }
        }
    }
    let prog = Program::from_file(path)?;
    // Text files other than traces are assembled as RISC-V: say so when a
    // file that does not look like assembly fails to assemble.
    if let Program::RiscvAsm(src) = &prog {
        let lower = path.to_lowercase();
        if ![".s", ".asm"].iter().any(|e| lower.ends_with(e)) {
            if let Err(e) = simpipe_core::isa::riscv::asm::assemble(src) {
                return Err(SimError::Load(format!(
                    "{path} is not an ELF executable, so it was read as RISC-V assembly, which failed: {e}"
                )));
            }
        }
    }
    Ok(prog)
}

/// The guest's `argv[0]` for a program path: its file name, so results do
/// not depend on the directory simpipe is run from.
fn file_name(path: &str) -> String {
    simpipe_core::meta::file_name(path)
}

/// Record the command line and program file names in the result metadata.
fn describe(sim: &mut Simulation, programs: &[&str]) {
    // args_os: an argument that is not valid Unicode (possible in file
    // names on Linux and Windows) must not abort the run.
    let mut cmd: Vec<String> = std::env::args_os().map(|a| a.to_string_lossy().into_owned()).collect();
    if let Some(a0) = cmd.first_mut() {
        *a0 = "simpipe".into();
    }
    sim.meta.command = cmd;
    for (m, p) in sim.meta.programs.iter_mut().zip(programs) {
        m.name = file_name(p);
    }
}

/// A process exit status from a guest exit code (0..=255, truncated like a
/// Linux `exit()` status).
fn exit_code(code: Option<i64>) -> ExitCode {
    ExitCode::from((code.unwrap_or(0) & 0xff) as u8)
}

/// Program output, to standard error when a result file takes standard output.
fn print_output_to(to_err: bool, out: &str) {
    if !out.is_empty() {
        say(to_err, out);
        if !out.ends_with('\n') {
            say(to_err, "\n");
        }
    }
}

/// The run's warnings (`meta.warnings`, such as a warm-up that ran the
/// program to its exit) and its unimplemented system calls, on stderr.
fn warn_about_run(stats: &simpipe_core::stats::SimStats) {
    for w in &stats.meta.warnings {
        errln!("warning: {w}");
    }
    if !stats.unknown_syscalls.is_empty() {
        let list: Vec<String> = stats.unknown_syscalls.iter().map(|(n, k)| format!("{n} (x{k})")).collect();
        errln!(
            "warning: unimplemented syscalls returned -ENOSYS: {} (stop instead with -s sim.strict_syscalls=true)",
            list.join(", ")
        );
        // clone (RISC-V 220, x86-64 56) and clone3 (435) create threads.
        let clone = if stats.isa == "x86" { [56, 435] } else { [220, 435] };
        if stats.threading.is_none() && clone.iter().any(|n| stats.unknown_syscalls.contains_key(n)) {
            errln!("note: the program creates threads; run it with --multithreaded (and -s cores=N)");
        }
    }
}

/// The values of a `--param KEY=V1,V2,...` list: split at the commas that
/// are not inside a JSON object, array or string, so values like
/// `{"kind":"stride","degree":4}` stay whole.
fn split_values(list: &str) -> Result<Vec<String>, SimError> {
    let bad = |why: &str| SimError::Config(format!("--param values `{list}`: {why}"));
    let (mut vals, mut cur) = (Vec::new(), String::new());
    let (mut depth, mut in_str, mut escaped) = (0i32, false, false);
    for ch in list.chars() {
        if in_str {
            match ch {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_str = false,
                _ => {}
            }
        } else {
            match ch {
                '"' => in_str = true,
                '{' | '[' => depth += 1,
                '}' | ']' => {
                    depth -= 1;
                    if depth < 0 {
                        return Err(bad("unbalanced brackets"));
                    }
                }
                ',' if depth == 0 => {
                    vals.push(std::mem::take(&mut cur).trim().to_string());
                    continue;
                }
                _ => {}
            }
        }
        cur.push(ch);
    }
    if in_str || depth != 0 {
        return Err(bad(if in_str { "unterminated string" } else { "unbalanced brackets" }));
    }
    vals.push(cur.trim().to_string());
    Ok(vals)
}

/// A `--jobs` value: a number of parallel jobs, at least 1.
fn jobs_arg(s: &str) -> Result<usize, String> {
    match s.parse::<usize>() {
        Ok(0) => Err("at least 1 job is needed".into()),
        Ok(n) => Ok(n),
        Err(_) => Err(format!("`{s}` is not a number of jobs")),
    }
}

/// A CSV field, quoted when it contains a separator, quote or line break.
fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Output path `-`: standard output.
fn is_stdout(path: &Option<String>) -> bool {
    path.as_deref() == Some("-")
}

/// Write `text` to the file `path`, or to standard output when it is `-`.
fn write_output(path: &str, text: &str) -> Result<(), SimError> {
    if path == "-" {
        out!("{text}");
        if !text.ends_with('\n') {
            outln!();
        }
        Ok(())
    } else {
        std::fs::write(path, text).map_err(|e| SimError::Other(format!("{path}: {e}")))
    }
}

/// At most one of the outputs `(flag, path)` may be standard output.
fn one_stdout(outputs: &[(&str, &Option<String>)]) -> Result<bool, SimError> {
    let flags: Vec<&str> = outputs.iter().filter(|o| is_stdout(o.1)).map(|o| o.0).collect();
    if flags.len() > 1 {
        let both = if flags.len() == 2 { "both" } else { "all" };
        return Err(SimError::Config(format!("{} cannot {both} write to standard output (`-`)", flags.join(" and "))));
    }
    Ok(!flags.is_empty())
}

/// Text for standard output, or for standard error when a result file
/// (`--json -`) takes standard output.
fn say(to_err: bool, text: &str) {
    write_stream(to_err, format_args!("{text}"));
}

/// The command line definition, for completions and the manual page.
fn command() -> clap::Command {
    use clap::CommandFactory;
    Cli::command()
}

/// The roff manual page: the top-level command, then one section per
/// subcommand with its synopsis, description and every option, so the single
/// page documents the whole command line.
fn manpage() -> Result<String, SimError> {
    use clap_mangen::Man;
    let io = |e: std::io::Error| SimError::Other(e.to_string());
    let mut cmd = command();
    cmd.build();
    // The NAME section reads `simpipe - <about>`: an about without the
    // program name (the --help banner has it).
    let top = Man::new(cmd.clone().about("fast, flexible CPU/GPU micro-architecture simulator"));
    let mut buf = Vec::new();
    top.render_title(&mut buf).map_err(io)?;
    top.render_name_section(&mut buf).map_err(io)?;
    top.render_synopsis_section(&mut buf).map_err(io)?;
    top.render_description_section(&mut buf).map_err(io)?;
    top.render_options_section(&mut buf).map_err(io)?;
    let mut page = String::from_utf8_lossy(&buf).into_owned();
    // Commands with subcommands (`legacy`) get a section per subcommand too.
    let mut subs: Vec<(String, clap::Command)> = Vec::new();
    for sub in cmd.get_subcommands().filter(|s| !s.is_hide_set() && s.get_name() != "help") {
        subs.push((sub.get_name().to_string(), sub.clone()));
        for inner in sub.get_subcommands().filter(|s| !s.is_hide_set() && s.get_name() != "help") {
            subs.push((format!("{} {}", sub.get_name(), inner.get_name()), inner.clone()));
        }
    }
    for (name, sub) in subs {
        let m = Man::new(sub);
        let mut part = Vec::new();
        m.render_synopsis_section(&mut part).map_err(io)?;
        m.render_description_section(&mut part).map_err(io)?;
        m.render_options_section(&mut part).map_err(io)?;
        page.push_str(&format!(".SH \"COMMAND: {name}\"\n"));
        // The subcommand's own sections become subsections of its section.
        for line in String::from_utf8_lossy(&part).lines() {
            match line.strip_prefix(".SH ") {
                Some(rest) => page.push_str(&format!(".SS {rest}\n")),
                None => {
                    page.push_str(line);
                    page.push('\n');
                }
            }
        }
    }
    let mut tail = Vec::new();
    top.render_version_section(&mut tail).map_err(io)?;
    page.push_str(&String::from_utf8_lossy(&tail));
    Ok(page)
}

/// The completion script for `shell`.
fn completions(shell: clap_complete::Shell) -> String {
    let mut buf = Vec::new();
    clap_complete::generate(shell, &mut command(), "simpipe", &mut buf);
    String::from_utf8_lossy(&buf).into_owned()
}

/// A GPU configuration: preset `preset`, or the one the `config` file names
/// (`GpuConfig::from_file_over`: `[arch]` metadata stripped, unknown keys
/// rejected, custom-unit paths made absolute), with the file's values and
/// then the `KEY=VALUE` overrides applied.
fn gpu_config_from(preset: &str, config: Option<&str>, set: &[String]) -> Result<gpu::GpuConfig, SimError> {
    match config {
        Some(arg) => apply_gpu_sets(arch::gpu_config(arg, preset)?, set),
        None => gpu_config(preset, set),
    }
}

/// A GPU preset with `KEY=VALUE` overrides by dotted path.
fn gpu_config(preset: &str, set: &[String]) -> Result<gpu::GpuConfig, SimError> {
    let gcfg = gpu::preset(preset).ok_or_else(|| unknown_gpu_preset(preset))?;
    apply_gpu_sets(gcfg, set)
}

/// Whether `name` is the name of an architecture (`simpipe arch list`).
fn is_arch_name(name: &str) -> bool {
    !simpipe_core::archlib::is_file_arg(name) && simpipe_core::archlib::resolve(name).is_ok()
}

/// The error for an unknown CPU preset, with a hint when `name` is a GPU
/// preset or an architecture.
pub(crate) fn unknown_cpu_preset(name: &str) -> SimError {
    let hint = if gpu::preset(name).is_some() {
        format!(
            ": `{name}` is a GPU preset (`simpipe gpu KERNEL -p {name}` runs kernels on it, \
             `--gpu-preset {name}` attaches it to a CPU, `simpipe config --gpu {name}` prints it)"
        )
    } else if is_arch_name(name) {
        format!(": `{name}` is an architecture, selected with `-c {name}`")
    } else {
        let names: Vec<&str> = config::PRESETS.iter().map(|p| p.0).collect();
        format!(" (CPU presets: {}; see `simpipe presets`)", names.join(", "))
    };
    SimError::Config(format!("unknown preset `{name}`{hint}"))
}

/// The error for an unknown GPU preset, with a hint when `name` is a CPU
/// preset or an architecture.
pub(crate) fn unknown_gpu_preset(name: &str) -> SimError {
    let hint = if config::preset(name).is_some() {
        format!(
            ": `{name}` is a CPU preset (`simpipe run PROGRAM -p {name}` runs programs on it, \
             `simpipe config {name}` prints it)"
        )
    } else if is_arch_name(name) {
        format!(": `{name}` is an architecture, selected with `-c {name}`")
    } else {
        format!(" (GPU presets: {}; see `simpipe presets`)", gpu::PRESETS.join(", "))
    };
    SimError::Config(format!("unknown GPU preset `{name}`{hint}"))
}

/// `KEY=VALUE` overrides by dotted path over a GPU configuration.
fn apply_gpu_sets(gcfg: gpu::GpuConfig, set: &[String]) -> Result<gpu::GpuConfig, SimError> {
    if let Some(kv) = set.iter().find(|kv| !kv.contains('=')) {
        return Err(SimError::Config(format!("--set expects KEY=VALUE, got `{kv}`")));
    }
    simpipe_core::hetero::apply_gpu_sets(gcfg, set)
}

/// Launch `k` (cooperatively with `cooperative`, see `--cooperative`).
fn gpu_launch(
    dev: &mut Gpu,
    k: &gpu::Kernel,
    grid: &str,
    block: &str,
    params: &[u32],
    cooperative: bool,
) -> Result<gpu::LaunchStats, SimError> {
    let (g, b) = (parse_dims(grid)?, parse_dims(block)?);
    if cooperative {
        dev.launch_cooperative(k, g, b, params)
    } else {
        dev.launch(k, g, b, params)
    }
}

fn parse_dims(s: &str) -> Result<[u32; 3], SimError> {
    let v: Result<Vec<u32>, _> = s.split([',', 'x']).map(|p| p.trim().parse::<u32>()).collect();
    let v = v.map_err(|_| SimError::Config(format!("bad dimensions `{s}`")))?;
    if v.is_empty() || v.len() > 3 {
        return Err(SimError::Config(format!("bad dimensions `{s}`")));
    }
    Ok([v[0], *v.get(1).unwrap_or(&1), *v.get(2).unwrap_or(&1)])
}

/// The parts (`TYPE`, `COUNT`, `INIT`) and element count of each `--buffer
/// TYPE:COUNT:INIT`. Every size is checked against the device's global
/// memory before any buffer is built, so an impossible count fails at once
/// instead of filling host memory.
fn gpu_buffer_specs(specs: &[String]) -> Result<Vec<BufferSpec>, SimError> {
    let mut counts = Vec::with_capacity(specs.len());
    let mut used = 0u64;
    for b in specs {
        let parts: Vec<&str> = b.split(':').collect();
        if parts.len() != 3 {
            return Err(SimError::Config(format!("--buffer expects TYPE:COUNT:INIT, got `{b}`")));
        }
        let n: u64 =
            parts[1].parse().map_err(|_| SimError::Config(format!("bad buffer count `{}` in `{b}`", parts[1])))?;
        let fits = n
            .checked_mul(4)
            .and_then(Gpu::alloc_footprint)
            .and_then(|f| used.checked_add(f))
            .filter(|&u| u <= gpu::GLOBAL_BYTES);
        let Some(u) = fits else {
            let bytes = n.checked_mul(4).map(|b| format!("{b} bytes")).unwrap_or_else(|| "too many bytes".into());
            let others = if used > 0 { " with the buffers before it" } else { "" };
            return Err(SimError::Config(format!(
                "--buffer `{b}`: {n} elements ({bytes}) do not fit{others} in the device's {} MiB of global memory",
                gpu::GLOBAL_BYTES >> 20
            )));
        };
        used = u;
        let elem = match parts[0] {
            "f32" => gpu::plan::Elem::F32,
            "u32" => gpu::plan::Elem::U32,
            "i32" => gpu::plan::Elem::I32,
            t => return Err(SimError::Config(format!("--buffer `{b}`: bad type `{t}` (f32, u32 or i32)"))),
        };
        let init =
            gpu::init::Init::parse(elem, parts[2]).map_err(|e| SimError::Config(format!("--buffer `{b}`: {e}")))?;
        counts.push(BufferSpec { ty: parts[0].to_string(), elem, n: n as usize, init });
    }
    Ok(counts)
}

/// A checked `--buffer TYPE:COUNT:INIT`.
struct BufferSpec {
    ty: String,
    elem: gpu::plan::Elem,
    n: usize,
    init: gpu::init::Init,
}

/// Elements of a `--buffer` generated at a time.
const BUFFER_CHUNK: usize = 16 << 10;

/// Generate the values of buffer `b` in chunks of at most
/// [`BUFFER_CHUNK`] elements, calling `out(first_index, chunk)` for each.
/// `stream` is shared by the buffers in order (see `gpu::init`); the values
/// do not depend on the chunks.
fn gpu_buffer_fill(b: &BufferSpec, stream: &mut gpu::init::Stream, mut out: impl FnMut(usize, &[u32])) {
    let mut chunk = vec![0u32; b.n.min(BUFFER_CHUNK)];
    let mut first = 0;
    while first < b.n {
        let m = (b.n - first).min(BUFFER_CHUNK);
        stream.fill(b.elem, b.init, first, &mut chunk[..m]);
        out(first, &chunk[..m]);
        first += m;
    }
}

/// The type, element count and initial contents (little-endian bytes) of
/// each `--buffer TYPE:COUNT:INIT`, for a run in the Python environment;
/// the contents of an all-zero buffer are empty (a new buffer reads as
/// zero).
fn gpu_buffer_bytes(specs: &[String]) -> Result<Vec<(String, usize, Vec<u8>)>, SimError> {
    let mut bufs = vec![];
    let mut stream = gpu::init::Stream::default();
    for b in gpu_buffer_specs(specs)? {
        let mut bytes = Vec::with_capacity(4 * b.n);
        let mut zero = true;
        gpu_buffer_fill(&b, &mut stream, |_, c| {
            zero &= c.iter().all(|&v| v == 0);
            bytes.extend(c.iter().flat_map(|v| v.to_le_bytes()));
        });
        if zero {
            bytes = Vec::new();
        }
        bufs.push((b.ty, b.n, bytes));
    }
    Ok(bufs)
}

/// Allocate and initialize `--buffer TYPE:COUNT:INIT` buffers; returns
/// (type, address, count) of each. The values go to the device a chunk at
/// a time (no host copy of a whole buffer), and all-zero chunks are not
/// written: a new allocation reads as zero.
fn gpu_buffers(dev: &mut Gpu, specs: &[String]) -> Result<Vec<(String, u64, usize)>, SimError> {
    let mut bufs = vec![];
    let mut stream = gpu::init::Stream::default();
    for b in gpu_buffer_specs(specs)? {
        let addr = dev.try_alloc(4 * b.n as u64)?;
        gpu_buffer_fill(&b, &mut stream, |i, c| {
            if c.iter().any(|&v| v != 0) {
                dev.write_u32s(addr + 4 * i as u64, c);
            }
        });
        bufs.push((b.ty, addr, b.n));
    }
    Ok(bufs)
}

/// `--scalar` values (see `gpu::init::parse_scalar`): integers (decimal,
/// negative, `0x` hex) or `f32` (`2.5`, `1e-3`, `2.0f`).
fn parse_scalars(scalars: &[String]) -> Result<Vec<u32>, SimError> {
    scalars.iter().map(|s| gpu::init::parse_scalar(s).map_err(SimError::Config)).collect()
}

/// The GPU part of a heterogeneous run's report.
fn gpu_run_report(g: &simpipe_core::hetero::HeteroStats) -> String {
    let mut s = format!(
        "GPU {}: {} kernels, {} uploads ({} B), {} downloads ({} B)\n",
        g.gpu,
        g.launches.max(g.kernels.len() as u64),
        g.link.uploads,
        g.link.upload_bytes,
        g.link.downloads,
        g.link.download_bytes
    );
    for k in &g.kernels {
        s.push_str(&format!(
            "  {:<20} {:>10} cycles  IPC {:.3}  L2 hit {:.1}%  DRAM reads {}\n",
            k.kernel,
            k.cycles,
            k.ipc,
            k.l2_hit_rate * 100.0,
            k.dram.reads
        ));
    }
    // Only the first launches are kept one by one: the rest in totals.
    if g.launches > g.kernels.len() as u64 {
        s.push_str(&format!("  ... {} more launches; every launch by kernel:\n", g.launches - g.kernels.len() as u64));
        for t in &g.kernel_totals {
            s.push_str(&format!(
                "  {:<20} {:>10} launches  {:>12} cycles  {:>12} SG-insts  DRAM reads {}\n",
                t.kernel, t.launches, t.cycles, t.warp_insts, t.dram_reads
            ));
        }
    }
    for f in &g.failed {
        let first = f.error.lines().next().unwrap_or("");
        s.push_str(&format!("  failed: {} on stream {} at cycle {}: {first}\n", f.kernel, f.stream, f.cycle));
    }
    s
}

/// Print a plan's command timeline and the first `show` elements of every
/// downloaded buffer.
fn print_plan(to_err: bool, r: &gpu::stream::PlanResult, bufs: &[gpu::plan::PlanBuffer], show: usize) {
    say(to_err, &r.summary());
    for k in &r.kernels {
        let line = format!(
            "kernel {}: {} cycles, IPC {:.3}, L2 hit {:.1}%\n",
            k.kernel,
            k.cycles,
            k.ipc,
            k.l2_hit_rate * 100.0
        );
        say(to_err, &line);
    }
    let mut d = 0;
    for c in &r.commands {
        if c.kind != "download" {
            continue;
        }
        let data = &r.downloads[d];
        d += 1;
        let addr =
            c.label.split_whitespace().next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok());
        let Some(b) = bufs.iter().find(|b| Some(b.addr) == addr) else { continue };
        let vals: Vec<String> = data
            .chunks_exact(4)
            .take(show)
            .map(|c| b.elem.show(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect();
        if !vals.is_empty() {
            let line = format!(
                "{} ({}[{}]): [{}{}]\n",
                b.name,
                b.elem.name(),
                b.count,
                vals.join(", "),
                if show < b.count { ", ..." } else { "" }
            );
            say(to_err, &line);
        }
    }
}

/// A row of the model comparison: label and how to format it.
type StatRow = (&'static str, Box<dyn Fn(&gpu::LaunchStats) -> String>);

/// Fraction of issue slots in the stall category `name`.
fn stall_fraction(s: &gpu::LaunchStats, name: &str) -> f64 {
    s.stalls.fractions().iter().find(|f| f.0 == name).map(|f| f.1).unwrap_or(0.0)
}

/// Side-by-side statistics of one kernel under several execution models.
fn gpu_model_table(rows: &[(gpu::LaunchStats, Vec<Vec<u32>>)]) -> String {
    let pct = |v: f64| format!("{:.1}%", v * 100.0);
    let lines: Vec<StatRow> = vec![
        ("cycles", Box::new(|s| s.cycles.to_string())),
        ("issue slots used", Box::new(|s| s.warp_insts.to_string())),
        ("thread instructions", Box::new(|s| s.thread_insts.to_string())),
        ("thread IPC", Box::new(|s| format!("{:.2}", s.thread_ipc))),
        ("issue IPC", Box::new(|s| format!("{:.2}", s.ipc))),
        ("issue-slot utilization", Box::new(move |s| pct(s.issue_utilization))),
        ("issue units / CU", Box::new(|s| s.issue_units_per_sm.to_string())),
        ("SIMD efficiency", Box::new(move |s| pct(s.simd_efficiency))),
        ("divergent branches", Box::new(|s| s.divergent_branches.to_string())),
        ("reconvergences (its)", Box::new(|s| s.reconvergences.to_string())),
        ("yields (its)", Box::new(|s| s.its_yields.to_string())),
        ("collectives (mimd)", Box::new(|s| s.collectives.to_string())),
        ("global load transactions", Box::new(|s| s.global_load_transactions.to_string())),
        ("global store transactions", Box::new(|s| s.global_store_transactions.to_string())),
        ("coalescing efficiency", Box::new(move |s| pct(s.coalescing_efficiency))),
        ("merged requests (mimd)", Box::new(|s| s.coalesce_merges.to_string())),
        ("L1 accesses", Box::new(|s| s.l1.accesses.to_string())),
        ("L1 hit rate", Box::new(move |s| pct(s.l1_hit_rate))),
        ("memory stall slots", Box::new(move |s| pct(stall_fraction(s, "memory")))),
        ("memory back-pressure slots", Box::new(move |s| pct(stall_fraction(s, "mem_throttle")))),
        ("barrier/sync stall slots", Box::new(move |s| pct(stall_fraction(s, "barrier")))),
    ];
    let mut out = format!("kernel {}  grid {:?} WG {:?}\n\n", rows[0].0.kernel, rows[0].0.grid, rows[0].0.block);
    out.push_str(&format!("{:<28}", "execution model"));
    for (s, _) in rows {
        out.push_str(&format!("{:>14}", s.exec_model));
    }
    out.push('\n');
    for (name, f) in &lines {
        out.push_str(&format!("{name:<28}"));
        for (s, _) in rows {
            out.push_str(&format!("{:>14}", f(s)));
        }
        out.push('\n');
    }
    let same = rows.iter().all(|r| r.1 == rows[0].1);
    out.push_str(&format!(
        "\nbuffers after the launch: {}\n",
        if same { "identical under every model" } else { "DIFFER between models" }
    ));
    out
}

/// The main cause of a profile entry's head-of-window stalls, as a suffix.
fn stall_cause(p: &PcProfile) -> String {
    let causes = [
        (p.stall_l1, "L1"),
        (p.stall_l2, "L2"),
        (p.stall_l3, "L3"),
        (p.stall_dram, "DRAM"),
        (p.stall_store, "store buffer"),
        (p.stall_core, "core"),
    ];
    match causes.iter().filter(|c| c.0 > 0).max_by_key(|c| c.0) {
        Some(&(n, what)) if p.stall_cycles > 0 => {
            format!("  [{what} {:.0}%]", n as f64 * 100.0 / p.stall_cycles as f64)
        }
        _ => String::new(),
    }
}

fn real_main(cli: Cli) -> Result<ExitCode, SimError> {
    match cli.cmd {
        Cmd::Run {
            program,
            restore,
            cfg,
            json,
            kanata,
            pipeview,
            profile,
            profile_sort,
            echo,
            quiet,
            energy,
            cores_report,
            sample,
            io,
            allow_python,
            args,
        } => {
            let restoring = restore.is_some();
            let program = restore.or(program).expect("clap requires a program or --restore");
            let to_stdout = one_stdout(&[("--json", &json), ("--kanata", &kanata)])?;
            if to_stdout && echo {
                return Err(SimError::Config(
                    "--echo writes program output to standard output; it cannot be combined with `-` as an output file"
                        .into(),
                ));
            }
            outputs::check_opt("--json", &json)?;
            outputs::check_opt("--kanata", &kanata)?;
            outputs::check_dir_opt("--out-dir", &io.out_dir)?;
            let mut c = cfg.build()?;
            // Architectures with Python components run in the Python environment.
            let py_units = delegate::cpu_python_units(&c)?;
            if !py_units.is_empty() {
                for (on, flag) in [
                    (kanata.is_some(), "--kanata"),
                    (cores_report, "--cores-report"),
                    (profile.is_some(), "--profile"),
                    (sample.is_some(), "--sample"),
                    (restoring, "--restore"),
                ] {
                    if on {
                        return Err(delegate::live_only(flag));
                    }
                }
                delegate::gate(&py_units, arch::arch_file(cfg.config.as_deref()).as_deref(), allow_python)?;
                c.sim.echo_stdout = false;
                let mut argv = vec![file_name(&program)];
                argv.extend(args);
                return delegate::run_cpu(
                    c,
                    delegate::CpuRun { units: py_units, program: &program, argv, io: &io, json, echo, quiet, energy },
                );
            }
            PcProfile::sort_by(&mut [], &profile_sort).map_err(SimError::Config)?;
            if kanata.is_some() {
                c.sim.pipeview_capacity = pipeview;
            }
            if profile.is_some() {
                c.sim.profile = true;
            }
            c.sim.echo_stdout = echo;
            let prog = load_program(&program)?;
            let mut argv = vec![file_name(&program)];
            argv.extend(args);
            if let Some(spec) = &sample {
                let (u, i) =
                    spec.split_once(':').ok_or_else(|| SimError::Config("--sample expects UNIT:INTERVAL".into()))?;
                c.sim.sampling.unit_insts =
                    u.parse().map_err(|_| SimError::Config(format!("bad sample unit `{u}`")))?;
                c.sim.sampling.interval_insts =
                    i.parse().map_err(|_| SimError::Config(format!("bad sample interval `{i}`")))?;
            }
            let mut sim = Simulation::new_io(c, std::slice::from_ref(&prog), &argv, &io.build()?)?;
            describe(&mut sim, &[&program]);
            if sample.is_some() {
                let st = sim.run_sampled()?;
                if !echo && !quiet {
                    sim.with_output(|b| print_output_to(to_stdout, &String::from_utf8_lossy(b)));
                }
                if quiet {
                    let f = |v: Option<f64>| v.map_or_else(|| "n/a".to_string(), |v| format!("{v:.4}"));
                    say(
                        to_stdout,
                        &format!(
                            "{}: sampled ipc={} cpi={}+-{} units={} insts={}\n",
                            st.detailed.config_name,
                            f(st.ipc_estimate),
                            f(st.cpi_mean),
                            f(st.cpi_ci95),
                            st.units,
                            st.total_insts
                        ),
                    );
                    for w in st.adjustment().into_iter().chain(st.warning()) {
                        errln!("warning: {w}");
                    }
                } else {
                    err!("{}", st.report());
                }
                if energy {
                    errln!("--- energy of the detailed windows");
                    err!("{}", st.detailed.energy.report());
                }
                warn_about_run(&st.detailed);
                let mut w = outputs::Writes::default();
                if let Some(path) = json {
                    w.file(&path, &st.to_json());
                }
                if let Some(dir) = &io.out_dir {
                    if let Some(n) = w.keep(write_out_dir(dir, &sim.written_files())) {
                        if !quiet {
                            errln!("{n} guest files written to {dir}");
                        }
                    }
                }
                w.finish()?;
                return Ok(exit_code(st.detailed.exit_code));
            }
            let stats = match sim.run() {
                Ok(st) => st,
                Err(e) => {
                    // A GPU error (heterogeneous mode) ends the run: show
                    // what the program printed and where the CPU got to
                    // before reporting it.
                    let st = sim.stats();
                    if st.stop_reason.starts_with("error: GPU") {
                        if !echo && !quiet {
                            sim.with_output(|b| print_output_to(to_stdout, &String::from_utf8_lossy(b)));
                        }
                        if !quiet {
                            err!("{}", st.report_with(cores_report));
                            if let Some(g) = &st.gpu {
                                err!("{}", gpu_run_report(g));
                            }
                        }
                    }
                    return Err(e);
                }
            };
            if !echo && !quiet {
                sim.with_output(|b| print_output_to(to_stdout, &String::from_utf8_lossy(b)));
            }
            if quiet {
                say(
                    to_stdout,
                    &format!(
                        "{}: cycles={} insts={} ipc={:.4} kips={:.0}\n",
                        stats.config_name, stats.cycles, stats.insts, stats.ipc, stats.kips
                    ),
                );
            } else {
                err!("{}", stats.report_with(cores_report));
                if let Some(g) = &stats.gpu {
                    err!("{}", gpu_run_report(g));
                }
            }
            if cores_report && quiet && stats.threading.is_some() {
                err!("{}", simpipe_core::multicore::report_section(&stats, true));
            }
            if energy {
                err!("{}", stats.energy.report());
                if let Some(g) = &stats.gpu {
                    err!("GPU {} (kernels; the shared DRAM is counted above):\n{}", g.gpu, g.energy.report());
                }
            }
            if cores_report {
                let mut cores = sim.cores_snapshot();
                cores.attach_energy(&stats.energy);
                err!("{}", cores.report());
            }
            warn_about_run(&stats);
            if let Some(n) = profile {
                let mut prof = stats.profile.clone();
                PcProfile::sort_by(&mut prof, &profile_sort).map_err(SimError::Config)?;
                errln!(
                    "--- hottest PCs by {profile_sort} (stall = head-of-window stall cycles, top cause in brackets)"
                );
                errln!(
                    "  {:>10} {:>10} {:>10} {:>8} {:>8} {:>8} {:>8} {:>7}  {:<28} instruction",
                    "pc",
                    "count",
                    "stall",
                    "L1D-miss",
                    "L2-miss",
                    "L3-miss",
                    "mispred",
                    "ld-lat",
                    "function"
                );
                for p in prof.iter().take(if n == 0 { usize::MAX } else { n }) {
                    let name = sim
                        .symbols
                        .range(..=p.pc)
                        .next_back()
                        .map(|(a, s)| format!("{s}+0x{:x}", p.pc - a))
                        .unwrap_or_default();
                    let dis = sim.disasm(p.pc, 1).first().map(|d| d.1.clone()).unwrap_or_default();
                    let lat = if p.loads > 0 { format!("{:.1}", p.avg_load_latency) } else { "-".into() };
                    errln!(
                        "  {:#10x} {:>10} {:>10} {:>8} {:>8} {:>8} {:>8} {:>7}  {:<28} {}{}",
                        p.pc,
                        p.count,
                        p.stall_cycles,
                        p.l1d_misses,
                        p.l2_misses,
                        p.l3_misses,
                        p.mispredicts,
                        lat,
                        name,
                        dis,
                        stall_cause(p)
                    );
                }
            }
            let mut w = outputs::Writes::default();
            if let Some(path) = json {
                w.file(&path, &stats.to_json());
            }
            if let Some(path) = kanata {
                if w.file(&path, &sim.kanata(0)) && path != "-" {
                    errln!("pipeline log written to {path} (open with Konata)");
                }
            }
            if let Some(dir) = &io.out_dir {
                if let Some(n) = w.keep(write_out_dir(dir, &sim.written_files())) {
                    if !quiet {
                        errln!("{n} guest files written to {dir}");
                    }
                }
            }
            w.finish()?;
            Ok(exit_code(stats.exit_code))
        }
        Cmd::Trace { path, cfg, json } => {
            outputs::check_opt("--json", &json)?;
            let c = cfg.build_over("simpipe-mt")?;
            if !delegate::cpu_python_units(&c)?.is_empty() {
                return Err(delegate::no_python_command("trace"));
            }
            // A trace has no program to share memory with or to drive a GPU.
            if c.sim.multithreaded {
                return Err(SimError::Config(
                    "simpipe trace replays one trace per hardware thread: --multithreaded (sim.multithreaded) \
                     applies to programs, not traces"
                        .into(),
                ));
            }
            if c.gpu.enabled() {
                return Err(SimError::Config(
                    "simpipe trace cannot attach a GPU: --gpu-preset (gpu.preset) needs a program that drives it"
                        .into(),
                ));
            }
            let max = cfg.max_insts.unwrap_or(0) as usize;
            let mut sim = Simulation::from_trace_path(c, &path, max)?;
            describe(&mut sim, &[]);
            let stats = sim.run()?;
            err!("{}", stats.report());
            if let Some(p) = json {
                write_output(&p, &stats.to_json())?;
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Legacy { cmd } => legacy::run(cmd),
        Cmd::Exec { program, max_insts, bbv, bbv_interval, multithreaded, io, args } => {
            if bbv.as_deref() != Some("-") {
                outputs::check_opt("--bbv", &bbv)?;
            }
            outputs::check_dir_opt("--out-dir", &io.out_dir)?;
            let prog = load_program(&program)?;
            let mut argv = vec![file_name(&program)];
            argv.extend(args);
            let (mut fe, _) = prog.frontend_io(&argv, &io.build()?, true)?;
            if multithreaded {
                if bbv.is_some() {
                    return Err(SimError::Config(
                        "--bbv records one thread: it cannot be combined with --multithreaded".into(),
                    ));
                }
                let t = Instant::now();
                let (n, p) = simpipe_core::threads::run_functional(fe, max_insts, 10_000)?;
                let dt = t.elapsed().as_secs_f64();
                let mut p = simpipe_core::threads::locked(&p);
                let st = p.stats();
                // The threads share one file system.
                let written = match &io.out_dir {
                    Some(dir) => format!(", {} guest files written to {dir}", write_out_dir(dir, &p.written_files())?),
                    None => String::new(),
                };
                errln!(
                    "[simpipe exec] {} instructions in {:.3}s ({:.1} MIPS), {} threads, exit code {}{written}",
                    n,
                    dt,
                    n as f64 / dt.max(1e-9) / 1e6,
                    st.threads.len(),
                    p.exit_code().map_or_else(|| "none".to_string(), |c| c.to_string())
                );
                return Ok(exit_code(p.exit_code()));
            }
            let t = Instant::now();
            let n = match (&bbv, bbv_interval) {
                (Some(path), _) if path == "-" => {
                    return Err(SimError::Config(
                        "--bbv needs a file: standard output carries the program's output".into(),
                    ));
                }
                (Some(path), Some(interval)) => {
                    let f = std::fs::File::create(path).map_err(|e| SimError::Other(format!("{path}: {e}")))?;
                    let mut w = std::io::BufWriter::new(f);
                    let s = simpipe_core::bbv::run_bbv(fe.as_mut(), interval, max_insts, &mut w)?;
                    w.flush().map_err(|e| SimError::Other(format!("{path}: {e}")))?;
                    errln!(
                        "[simpipe exec] basic-block vectors written to {path}: {} intervals of {interval} \
                         instructions, {} blocks",
                        s.intervals,
                        s.blocks
                    );
                    s.insts
                }
                _ => run_functional(fe.as_mut(), max_insts)?,
            };
            let dt = t.elapsed().as_secs_f64();
            let written = match &io.out_dir {
                Some(dir) => format!(", {} guest files written to {dir}", write_out_dir(dir, &fe.written_files())?),
                None => String::new(),
            };
            errln!(
                "[simpipe exec] {} instructions in {:.3}s ({:.1} MIPS), exit code {}{written}",
                n,
                dt,
                n as f64 / dt.max(1e-9) / 1e6,
                fe.exit_code().map_or_else(|| "none".to_string(), |c| c.to_string())
            );
            Ok(exit_code(fe.exit_code()))
        }
        Cmd::Sweep { programs, cfg, params, csv, json, jobs, io, args } => {
            let json_stdout = one_stdout(&[("--csv", &csv), ("--json", &json)])? && is_stdout(&json);
            outputs::check_opt("--csv", &csv)?;
            outputs::check_opt("--json", &json)?;
            outputs::check_dir_opt("--out-dir", &io.out_dir)?;
            let base = cfg.build()?;
            if !delegate::cpu_python_units(&base)?.is_empty() {
                return Err(delegate::no_python_command("sweep"));
            }
            let progs = programs.iter().map(|p| load_program(p)).collect::<Result<Vec<_>, _>>()?;
            let out_dir = io.out_dir.clone();
            let io = io.build()?;
            let mut axes: Vec<(String, Vec<String>)> = vec![];
            for p in &params {
                let (k, vs) = p
                    .split_once('=')
                    .ok_or_else(|| SimError::Config(format!("--param expects KEY=V1,V2, got `{p}`")))?;
                let k = k.trim();
                if k.is_empty() {
                    return Err(SimError::Config(format!("--param `{p}`: no parameter name before `=`")));
                }
                if axes.iter().any(|(a, _)| a == k) {
                    return Err(SimError::Config(format!("--param {k} is given twice")));
                }
                let vals = split_values(vs)?;
                if vals.iter().any(|v| v.is_empty()) {
                    return Err(SimError::Config(format!("--param `{p}`: empty value")));
                }
                // An unknown parameter or a value of the wrong type fails here,
                // before anything runs; combinations are checked per run.
                for v in &vals {
                    base.clone().set(k, v).map_err(|e| match e {
                        SimError::Config(m) => SimError::Config(format!("--param {k}={v}: {m}")),
                        e => e,
                    })?;
                }
                axes.push((k.to_string(), vals));
            }
            let mut points: Vec<Vec<(String, String)>> = vec![vec![]];
            for (k, vs) in &axes {
                points = points
                    .into_iter()
                    .flat_map(|p| {
                        vs.iter().map(move |v| {
                            let mut q = p.clone();
                            q.push((k.clone(), v.clone()));
                            q
                        })
                    })
                    .collect();
            }
            // One run per (program, point), program-major.
            let runs: Vec<(usize, usize)> =
                (0..progs.len()).flat_map(|pi| (0..points.len()).map(move |i| (pi, i))).collect();
            let jobs = jobs.unwrap_or_else(simpipe_core::par::available_threads);
            errln!("simulating {} runs on {} threads", runs.len(), jobs.min(runs.len()));
            let results = simpipe_core::par::map_indexed(runs.len(), jobs, |r| {
                let (pi, i) = runs[r];
                // The point's parameters and --set apply together, so a
                // prefetcher kind among them comes first.
                let mut c = if points[i].is_empty() { base.clone() } else { cfg.build_with("ooo-medium", &points[i])? };
                // Parallel runs never echo program output: standard output
                // carries the CSV or JSON results.
                c.sim.echo_stdout = false;
                let mut argv = vec![file_name(&programs[pi])];
                argv.extend(args.iter().cloned());
                let mut sim = Simulation::new_io(c, std::slice::from_ref(&progs[pi]), &argv, &io)?;
                let stats = sim.run()?;
                if let Some(dir) = &out_dir {
                    write_out_dir(std::path::Path::new(dir).join(r.to_string()), &sim.written_files())?;
                }
                Ok::<_, SimError>(stats)
            });
            let multi = progs.len() > 1;
            let mut out = String::new();
            let mut keys: Vec<&str> = axes.iter().map(|a| a.0.as_str()).collect();
            if multi {
                keys.insert(0, "program");
            }
            out.push_str(&keys.join(","));
            if !keys.is_empty() {
                out.push(',');
            }
            out.push_str("cycles,insts,ipc,branch_mpki,l1d_miss_rate,l2_miss_rate,kips,error\n");
            for (&(pi, i), r) in runs.iter().zip(&results) {
                let mut vals: Vec<&str> = points[i].iter().map(|x| x.1.as_str()).collect();
                if multi {
                    vals.insert(0, programs[pi].as_str());
                }
                let vals: Vec<String> = vals.iter().map(|v| csv_field(v)).collect();
                out.push_str(&vals.join(","));
                if !vals.is_empty() {
                    out.push(',');
                }
                match r {
                    Ok(st) => {
                        // Over all cores: every private L1D/L2 and every core's branches.
                        let mr = |n: &str| st.level_miss_rate(n).unwrap_or(0.0);
                        out.push_str(&format!(
                            "{},{},{:.5},{:.3},{:.5},{:.5},{:.0},\n",
                            st.cycles,
                            st.insts,
                            st.ipc,
                            st.branch_mpki(),
                            mr("l1d"),
                            mr("l2"),
                            st.kips
                        ));
                    }
                    Err(e) => out.push_str(&format!(",,,,,,,{}\n", csv_field(&e.to_string()))),
                }
            }
            let mut w = outputs::Writes::default();
            match csv.as_deref() {
                Some(path) if path != "-" => {
                    if w.file(path, &out) {
                        errln!("results written to {path}");
                    }
                }
                _ if json_stdout => {}
                _ => out!("{out}"),
            }
            if let Some(path) = json {
                let entries: Vec<serde_json::Value> =
                    runs.iter().zip(&results).map(|(&(pi, i), r)| sweep_entry(&programs[pi], &points[i], r)).collect();
                if w.file(&path, &serde_json::to_string_pretty(&entries).unwrap()) && path != "-" {
                    errln!("results written to {path}");
                }
            }
            // Every row is written; a failed run still fails the command.
            let failed = results.iter().filter(|r| r.is_err()).count();
            if let Some(e) = w.error() {
                if failed > 0 {
                    errln!("simpipe: {failed} of {} runs failed (see the error column)", results.len());
                }
                return Err(e);
            }
            if failed > 0 {
                return Err(SimError::Other(format!(
                    "{failed} of {} runs failed (see the error column)",
                    results.len()
                )));
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Checkpoint { program, at, output, simpoints, weights, interval, warmup, vlen, line_bytes, io, args } => {
            use simpipe_core::checkpoint::{take_checkpoints, CkptAt};
            let prog = load_program(&program)?;
            if matches!(prog, Program::Checkpoint(_) | Program::Gem5Csv(_)) {
                return Err(SimError::Config(format!("{program}: only programs can be checkpointed")));
            }
            if output == "-" {
                return Err(SimError::Config("checkpoints are binary files: --output needs a path, not `-`".into()));
            }
            if io.out_dir.is_some() {
                return Err(SimError::Config(
                    "--out-dir writes the files a finished run created; a checkpoint keeps them in its saved state \
                     instead (use --out-dir when running the checkpoint)"
                        .into(),
                ));
            }
            let mut argv = vec![file_name(&program)];
            argv.extend(args);
            let (mut fe, syms) = prog.frontend_io(&argv, &io.build()?, false)?;
            simpipe_core::checkpoint::set_machine(fe.as_mut(), vlen, line_bytes)?;
            let mut meta = prog.meta();
            meta.name = file_name(&program);
            let plan = match (&simpoints, &weights, interval) {
                (Some(sp), Some(w), Some(n)) => {
                    let read = |p: &str| {
                        simpipe_core::hostpath::read_input_string(p, simpipe_core::hostpath::MAX_TEXT_BYTES)
                            .map_err(|e| SimError::Load(format!("{p}: {e}")))
                    };
                    let points = simpipe_core::simpoint::parse_simpoints(&read(sp)?, &read(w)?)?;
                    Some(simpipe_core::simpoint::SimpointPlan::new(&points, n, warmup)?)
                }
                _ => None,
            };
            let positions = match &plan {
                Some(p) => p.positions(),
                None => at.iter().map(|a| CkptAt::parse(a)).collect::<Result<Vec<_>, _>>()?,
            };
            if plan.is_none() && positions.len() > 1 && !output.contains("{at}") {
                return Err(SimError::Config(format!(
                    "{} positions given: --output must contain `{{at}}` (e.g. ckpt-{{at}}.ckpt)",
                    positions.len()
                )));
            }
            if plan.is_some() {
                outputs::check_dir("--output", &output)?;
            } else {
                for a in &positions {
                    outputs::check_file("--output", &output.replace("{at}", &ckpt_tag(a)))?;
                }
            }
            match &plan {
                Some(plan) => {
                    let dir = std::path::Path::new(&output);
                    simpipe_core::simpoint::save_plan(fe.as_mut(), &syms, &meta, &argv, plan, dir)?;
                    errln!(
                        "{} simulation points saved in {output} (run them with `simpipe simpoint {output} -p PRESET`)",
                        plan.points.len()
                    );
                }
                None => {
                    let ckpts = take_checkpoints(fe.as_mut(), &syms, &meta, &argv, &positions)?;
                    let mut w = outputs::Writes::default();
                    for (c, a) in ckpts.iter().zip(&positions) {
                        let path = output.replace("{at}", &ckpt_tag(a));
                        if w.keep(c.write(&path)).is_some() {
                            errln!("checkpoint at instruction {} written to {path}", c.meta.instret);
                        }
                    }
                    w.finish()?;
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Simpoint { dir, cfg, json, jobs } => {
            let to_stdout = one_stdout(&[("--json", &json)])?;
            outputs::check_opt("--json", &json)?;
            let c = cfg.build()?;
            if !delegate::cpu_python_units(&c)?.is_empty() {
                return Err(delegate::no_python_command("simpoint"));
            }
            let jobs = jobs.unwrap_or_else(simpipe_core::par::available_threads);
            let r = simpipe_core::simpoint::run_plan(std::path::Path::new(&dir), &c, jobs)?;
            say(to_stdout, &r.report());
            if let Some(path) = json {
                write_output(&path, &simpipe_core::stats::versioned_json(&r))?;
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Asm { file } => {
            let src = simpipe_core::hostpath::read_input_string(&file, simpipe_core::hostpath::MAX_PROGRAM_BYTES)
                .map_err(|e| SimError::Load(format!("{file}: {e}")))?;
            let p = simpipe_core::isa::riscv::asm::assemble(&src)?;
            for (addr, bytes, exec) in &p.sections {
                outln!("section @ {addr:#x} ({} bytes{})", bytes.len(), if *exec { ", code" } else { "" });
                if *exec {
                    for (i, w) in bytes.chunks(4).enumerate() {
                        let word = u32::from_le_bytes([w[0], w[1], *w.get(2).unwrap_or(&0), *w.get(3).unwrap_or(&0)]);
                        let pc = addr + 4 * i as u64;
                        let inst = simpipe_core::isa::riscv::decode::decode(word);
                        let label =
                            p.symbols.iter().find(|(_, &a)| a == pc).map(|(n, _)| format!("{n}:")).unwrap_or_default();
                        outln!(
                            "{label:<14}{pc:#010x}: {word:08x}  {}",
                            simpipe_core::isa::riscv::disasm::disasm(&inst, pc)
                        );
                    }
                }
            }
            outln!("entry: {:#x}", p.entry);
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Disasm { program, addr, n } => {
            let prog = load_program(&program)?;
            let mut sim = Simulation::new(config::preset("ooo-small").unwrap(), &prog, &[])?;
            let start = match addr {
                Some(a) => {
                    if let Some(h) = a.strip_prefix("0x") {
                        u64::from_str_radix(h, 16).map_err(|_| SimError::Config("bad --addr".into()))?
                    } else if let Some((&addr, _)) = sim.symbols.iter().find(|(_, name)| **name == a) {
                        addr
                    } else {
                        a.parse().map_err(|_| SimError::Config(format!("unknown address or symbol `{a}`")))?
                    }
                }
                None => sim.pc(0, 0),
            };
            // The listing stops at the end of the code section it starts in.
            let ranges = prog.text_ranges();
            let end = ranges.as_ref().and_then(|r| r.iter().find(|(lo, hi)| (*lo..*hi).contains(&start)).map(|r| r.1));
            if ranges.is_some_and(|r| !r.is_empty()) && end.is_none() {
                errln!("note: {start:#x} is outside the program's executable code");
            }
            let (mut listed, mut at_end) = (0usize, None);
            let symbols = std::mem::take(&mut sim.symbols);
            sim.disasm_each(start, n.min(DISASM_MAX), |pc, s| {
                if end.is_some_and(|e| pc >= e) {
                    at_end = Some(pc);
                    return false;
                }
                if let Some(name) = symbols.get(&pc) {
                    outln!("\n{name}:");
                }
                outln!("  {pc:#010x}:  {s}");
                listed += 1;
                // Nobody reads any more (`| head`): stop.
                !STDOUT_CLOSED.load(Ordering::Relaxed)
            });
            if let Some(pc) = at_end {
                errln!("note: the code ends at {pc:#x}, after {listed} instructions");
            } else if listed == DISASM_MAX && n > DISASM_MAX {
                errln!("note: the listing stops at {DISASM_MAX} instructions (the most -n lists)");
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Gpu {
            kernel,
            kernel_name,
            preset,
            config,
            set,
            grid,
            block,
            buffers,
            scalars,
            show,
            listing,
            json,
            threads,
            model,
            copy_timing,
            plan,
            profile,
            energy,
            cooperative,
            allow_python,
        } => {
            let to_err = is_stdout(&json);
            outputs::check_opt("--json", &json)?;
            let parse_model = |m: &str| -> Result<gpu::ExecModel, SimError> {
                serde_json::from_value(serde_json::Value::String(m.into()))
                    .map_err(|_| SimError::Config(format!("unknown execution model `{m}` (simt, its, mimd or all)")))
            };
            if let Some(path) = plan {
                let pf = gpu::plan::PlanFile::load(&path)?;
                let name = preset.or(pf.preset.clone()).unwrap_or_else(|| "edu-small".into());
                let all_set: Vec<String> = pf.set.iter().chain(&set).cloned().collect();
                let mut gcfg = gpu_config_from(&name, config.as_deref(), &all_set)?;
                if let Some(n) = threads {
                    gcfg.host_threads = n;
                }
                match model.as_deref() {
                    Some("all") => return Err(SimError::Config(
                        "--model all compares one kernel; run a plan under one execution model (-m simt, its or mimd)"
                            .into(),
                    )),
                    Some(m) => gcfg.exec_model = parse_model(m)?,
                    None => {}
                }
                if !delegate::gpu_python_units(&gcfg).is_empty() {
                    return Err(delegate::live_only("--plan"));
                }
                let mut dev = Gpu::new(gcfg)?;
                let (r, bufs) = pf.run(&mut dev)?;
                print_plan(to_err, &r, &bufs, show);
                if let Some(p) = json {
                    write_output(&p, &r.to_json())?;
                }
                return Ok(ExitCode::SUCCESS);
            }
            let kernel = kernel.expect("clap requires a kernel without --plan");
            let preset = preset.unwrap_or_else(|| "edu-small".into());
            let mut gcfg = gpu_config_from(&preset, config.as_deref(), &set)?;
            if let Some(n) = threads {
                gcfg.host_threads = n;
            }
            // A bundled kernel by name (`vector_add.simt`, `opencl/saxpy.cl`,
            // `gpu/saxpy.simt`) when no such file exists here.
            let kernel = simpipe_core::examples::resolve_gpu(&kernel)
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or(kernel);
            let (k, _) = gpu::Kernel::from_file(&kernel, kernel_name.as_deref())?;
            // Arguments that do not match the kernel's parameters: say so,
            // with the launch plan that holds its inputs when there is one.
            let hint_name = kernel_name.clone();
            let bind_hint = |e: SimError| -> SimError {
                match (&e, gpu::plan::PlanFile::kernel_hint(std::path::Path::new(&kernel), hint_name.as_deref())) {
                    (SimError::Config(m), Some(h)) => SimError::Config(format!("{m}\nhint: {h}")),
                    _ => e,
                }
            };
            if listing {
                say(to_err, &format!("{}\n", k.disasm()));
            }
            if model.as_deref() == Some("all") && !delegate::gpu_python_units(&gcfg).is_empty() {
                return Err(delegate::live_only("--model all"));
            }
            if model.as_deref() == Some("all") {
                if profile.is_some() || energy || copy_timing {
                    return Err(SimError::Config(
                        "--profile, --energy and --copy-timing report one launch; run one execution model (-m simt, its or mimd)"
                            .into(),
                    ));
                }
                let mut rows = vec![];
                for m in [gpu::ExecModel::Simt, gpu::ExecModel::Its, gpu::ExecModel::Mimd] {
                    let mut c = gcfg.clone();
                    c.exec_model = m;
                    let mut dev = Gpu::new(c)?;
                    let bufs = gpu_buffers(&mut dev, &buffers)?;
                    let addrs: Vec<u32> = bufs.iter().map(|b| b.1 as u32).collect();
                    let params = k.bind_args(&addrs, &parse_scalars(&scalars)?).map_err(bind_hint)?;
                    let st = gpu_launch(&mut dev, &k, &grid, &block, &params, cooperative)?;
                    let mem: Vec<Vec<u32>> = bufs.iter().map(|b| dev.read_u32s(b.1, b.2)).collect();
                    rows.push((st, mem));
                }
                say(to_err, &gpu_model_table(&rows));
                if let Some(p) = json {
                    let all: Vec<_> = rows.iter().map(|r| simpipe_core::stats::versioned(&r.0)).collect();
                    write_output(&p, &serde_json::to_string_pretty(&all).unwrap())?;
                }
                return Ok(ExitCode::SUCCESS);
            }
            let py_units = delegate::gpu_python_units(&gcfg);
            if !py_units.is_empty() {
                for (on, flag) in [(model.as_deref() == Some("all"), "--model all"), (copy_timing, "--copy-timing")] {
                    if on {
                        return Err(delegate::live_only(flag));
                    }
                }
            }
            if let Some(m) = &model {
                gcfg.exec_model = parse_model(m)?;
            }
            if !py_units.is_empty() {
                delegate::gate(&py_units, arch::arch_file(config.as_deref()).as_deref(), allow_python)?;
                return delegate::run_gpu(
                    gcfg,
                    delegate::GpuRun {
                        units: py_units,
                        kernel: &kernel,
                        kernel_name,
                        grid: parse_dims(&grid)?,
                        block: parse_dims(&block)?,
                        buffers: gpu_buffer_bytes(&buffers)?,
                        scalars: parse_scalars(&scalars)?,
                        args: k.bind(buffers.len(), scalars.len()).map_err(bind_hint)?,
                        show,
                        json,
                        profile,
                        energy,
                        cooperative,
                    },
                );
            }
            let mut dev = Gpu::new(gcfg)?;
            let bufs = gpu_buffers(&mut dev, &buffers)?;
            let addrs: Vec<u32> = bufs.iter().map(|b| b.1 as u32).collect();
            let params = k.bind_args(&addrs, &parse_scalars(&scalars)?).map_err(bind_hint)?;
            if copy_timing {
                // Upload, launch and download on one stream; the device copy of
                // each buffer starts zeroed and receives the host data.
                let mut plan = gpu::stream::Plan::new();
                let mut host = Vec::new();
                for b in &bufs {
                    let data: Vec<u8> = dev.read_u32s(b.1, b.2).iter().flat_map(|v| v.to_le_bytes()).collect();
                    dev.write(b.1, &vec![0u8; data.len()]);
                    host.push(data);
                }
                for (b, data) in bufs.iter().zip(&host) {
                    plan.upload(0, b.1, data);
                }
                plan.launch(0, &k, parse_dims(&grid)?, parse_dims(&block)?, &params);
                for b in &bufs {
                    plan.download(0, b.1, 4 * b.2 as u64);
                }
                let r = dev.run_plan(&plan)?;
                say(to_err, &format!("{}\n", r.kernels[0].summary()));
                say(to_err, &r.summary());
                let copy: u64 = r.commands.iter().filter(|c| c.kind != "launch").map(|c| c.end - c.start).sum();
                let total = format!(
                    "total {} cycles: copies {} ({:.1}%), kernel {}\n",
                    r.cycles,
                    copy,
                    100.0 * copy as f64 / r.cycles.max(1) as f64,
                    r.kernels[0].cycles
                );
                say(to_err, &total);
                if let Some(n) = profile {
                    say(to_err, &format!("{}\n", r.kernels[0].profile_report(n)));
                }
                if energy {
                    say(to_err, &r.kernels[0].energy.report());
                }
                if let Some(p) = json {
                    write_output(&p, &r.to_json())?;
                }
                return Ok(ExitCode::SUCCESS);
            }
            let st = gpu_launch(&mut dev, &k, &grid, &block, &params, cooperative)?;
            say(to_err, &format!("{}\n", st.summary()));
            if let Some(n) = profile {
                say(to_err, &format!("{}\n", st.profile_report(n)));
            }
            if energy {
                say(to_err, &st.energy.report());
            }
            for (i, (ty, addr, n)) in bufs.iter().enumerate() {
                let m = show.min(*n);
                if m == 0 {
                    continue;
                }
                let vals: Vec<String> = match ty.as_str() {
                    "f32" => dev.read_f32s(*addr, m).iter().map(|v| format!("{v}")).collect(),
                    "i32" => dev.read_i32s(*addr, m).iter().map(|v| v.to_string()).collect(),
                    _ => dev.read_u32s(*addr, m).iter().map(|v| v.to_string()).collect(),
                };
                say(
                    to_err,
                    &format!("buffer {i} ({ty}[{n}]): [{}{}]\n", vals.join(", "), if m < *n { ", ..." } else { "" }),
                );
            }
            if let Some(p) = json {
                write_output(&p, &st.to_json())?;
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Opencl { cmd: Some(cmd), .. } => opencl::run(cmd),
        Cmd::Opencl { cmd: None, file, kernel_name, output, listing } => {
            let file = file.unwrap_or_default();
            // The output is checked before the kernel is compiled.
            outputs::check_opt("--output", &output)?;
            let (k, text) = gpu::Kernel::from_file(&file, kernel_name.as_deref())?;
            let out = if listing { k.disasm() } else { text };
            match output.filter(|p| p != "-") {
                Some(p) => {
                    write_output(&p, &out)?;
                    errln!(
                        "wrote {p}: kernel `{}`, {} instructions, {} registers, {} B local memory",
                        k.name,
                        k.instrs.len(),
                        k.regs_used,
                        k.shared_bytes
                    );
                }
                None => out!("{out}"),
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Presets => {
            outln!("CPU presets:");
            for (n, d) in config::PRESETS {
                outln!("  {n:<16} {d}");
            }
            outln!("\nGPU presets:");
            for n in gpu::PRESETS {
                let c = gpu::preset(n).unwrap();
                let plural = |k: u32, one: &str| if k == 1 { format!("1 {one}") } else { format!("{k} {one}s") };
                // The policy as the configuration spells it (`scheduler = "gto"`).
                let policy = serde_json::to_value(c.scheduler).ok().and_then(|v| v.as_str().map(String::from));
                outln!(
                    "  {n:<16} {}, SG {}, {}/CU, {}/CU ({} scheduling)",
                    plural(c.num_sms, "CU"),
                    c.warp_size,
                    plural(c.max_warps_per_sm, "SG"),
                    plural(c.schedulers_per_sm, "scheduler"),
                    policy.unwrap_or_default()
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Config { preset, preset_opt, config, set, toml, gpu: is_gpu, energy_table } => {
            let preset = preset.or(preset_opt);
            if is_gpu {
                let name = preset.as_deref().unwrap_or("edu-small");
                let c = gpu_config_from(name, config.as_deref(), &set)?;
                if energy_table {
                    outln!("{}", energy_table_text(&simpipe_core::energy::gpu_table(&c)));
                    return Ok(ExitCode::SUCCESS);
                }
                if toml {
                    outln!("{}", toml::to_string_pretty(&c).map_err(|e| SimError::Other(e.to_string()))?);
                } else {
                    outln!("{}", serde_json::to_string_pretty(&c).unwrap());
                }
            } else {
                let c = CfgArgs {
                    preset,
                    config,
                    set,
                    max_insts: None,
                    max_cycles: None,
                    warmup: None,
                    fast_forward: None,
                    multithreaded: false,
                    gpu_preset: None,
                    gpu_set: Vec::new(),
                }
                .build()?;
                if energy_table {
                    outln!("{}", energy_table_text(&simpipe_core::energy::cpu_table(&c)));
                    return Ok(ExitCode::SUCCESS);
                }
                outln!("{}", if toml { c.to_toml() } else { c.to_json() });
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Arch { cmd } => arch::run(cmd),
        Cmd::Completions { shell } => {
            out!("{}", completions(shell));
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Python { cmd } => python::run(cmd),
        Cmd::Manpage => {
            out!("{}", manpage()?);
            Ok(ExitCode::SUCCESS)
        }
    }
}

/// The `{at}` of a checkpoint's output path: its instruction count or `roi`.
fn ckpt_tag(a: &simpipe_core::checkpoint::CkptAt) -> String {
    match a {
        simpipe_core::checkpoint::CkptAt::Insts(n) => n.to_string(),
        simpipe_core::checkpoint::CkptAt::Roi => "roi".into(),
    }
}

/// One run of a sweep as JSON: the program, the parameter values (parsed as
/// JSON where they are, else strings) and the statistics or the error.
fn sweep_entry(
    program: &str,
    point: &[(String, String)],
    result: &Result<simpipe_core::stats::SimStats, SimError>,
) -> serde_json::Value {
    let params: serde_json::Map<String, serde_json::Value> = point
        .iter()
        .map(|(k, v)| (k.clone(), serde_json::from_str(v).unwrap_or_else(|_| serde_json::Value::String(v.clone()))))
        .collect();
    let mut e = serde_json::json!({
        "schema_version": simpipe_core::stats::SCHEMA_VERSION,
        "program": program,
        "params": params,
    });
    match result {
        Ok(st) => e["stats"] = serde_json::to_value(st).unwrap_or(serde_json::Value::Null),
        Err(err) => e["error"] = serde_json::Value::String(err.to_string()),
    }
    e
}

/// Most instructions `simpipe disasm` lists (`-n`): far more than the code
/// of any program, so it only bounds a listing that starts outside the code
/// or in an image without section information (a checkpoint).
const DISASM_MAX: usize = 1 << 20;

/// The energy parameter table as aligned text.
fn energy_table_text(t: &[simpipe_core::energy::Param]) -> String {
    let mut s = format!("# energy parameters ({})\n", simpipe_core::energy::TECHNOLOGY);
    for p in t {
        s.push_str(&format!("{:<20} {:>12.3} {:<3} {}\n", p.name, p.value, p.unit, p.about));
    }
    s.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    /// The values of `--buffer` specs as the whole-buffer generator of
    /// simpipe 0.1.7 made them.
    fn reference_values(specs: &[&str]) -> Vec<Vec<u32>> {
        let mut rng = 0x1234_5678u32;
        let mut out = vec![];
        for spec in specs {
            let p: Vec<&str> = spec.split(':').collect();
            let n: usize = p[1].parse().unwrap();
            let mut vals = vec![0u32; n];
            for (i, v) in vals.iter_mut().enumerate() {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                *v = match (p[0], p[2]) {
                    ("f32", "iota") => (i as f32).to_bits(),
                    ("f32", "ones") => 1.0f32.to_bits(),
                    ("f32", "rand") => ((rng % 10000) as f32 / 10000.0).to_bits(),
                    (_, "iota") => i as u32,
                    (_, "ones") => 1,
                    (_, "rand") => rng % 1000,
                    (_, "zero") => 0,
                    ("f32", x) => x.parse::<f32>().unwrap().to_bits(),
                    (_, x) => x.parse::<i64>().unwrap() as u32,
                };
            }
            out.push(vals);
        }
        out
    }

    #[test]
    fn buffers_made_in_chunks_hold_the_values_of_whole_buffers() {
        let c = super::BUFFER_CHUNK;
        let specs = [
            format!("f32:{}:rand", 2 * c + 7),
            format!("u32:{}:zero", c + 1),
            "i32:5:-3".to_string(),
            format!("u32:{}:rand", c),
            format!("f32:{}:iota", c + 100),
            "f32:3:2.5".to_string(),
            "u32:0:ones".to_string(),
        ];
        let refs: Vec<&str> = specs.iter().map(String::as_str).collect();
        let want = reference_values(&refs);
        let mut dev = super::Gpu::from_preset("edu-tiny").unwrap();
        let bufs = super::gpu_buffers(&mut dev, &specs).unwrap();
        for ((_, addr, n), w) in bufs.iter().zip(&want) {
            assert_eq!(&dev.read_u32s(*addr, *n), w);
        }
        // A launch plan's buffer starts the same stream as the first one.
        let plan = simpipe_core::gpu::plan::PlanFile::parse(
            &format!(
                "preset = \"edu-tiny\"\n[buffers]\na = {{ type = \"f32\", count = {}, init = \"rand\" }}\n\
                 [kernels]\nk = {{ source = \".kernel k\\nexit\" }}\n[[command]]\nlaunch = \"k\"\ngrid = 1\nblock = 32\nargs = []\n",
                2 * c + 7
            ),
            None,
        )
        .unwrap();
        let (_, pbufs) = plan.build(&mut super::Gpu::from_preset("edu-tiny").unwrap()).unwrap();
        assert_eq!(pbufs[0].host, want[0]);
        let bytes = super::gpu_buffer_bytes(&specs).unwrap();
        for ((ty, n, b), (w, spec)) in bytes.iter().zip(want.iter().zip(&specs)) {
            assert_eq!(*n, w.len());
            assert!(spec.starts_with(ty.as_str()));
            if w.iter().all(|&v| v == 0) {
                assert!(b.is_empty(), "an all-zero buffer sends no contents: {spec}");
            } else {
                assert_eq!(b, &w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), "{spec}");
            }
        }
    }
    #[test]
    fn scalars_take_the_forms_the_app_takes() {
        let got =
            super::parse_scalars(&["1e-3".into(), "0x10".into(), "2.0f".into(), "-1".into(), "7".into()]).unwrap();
        assert_eq!(got, [1e-3f32.to_bits(), 16, 2.0f32.to_bits(), u32::MAX, 7]);
        assert!(super::parse_scalars(&["x".into()]).is_err());
    }

    #[test]
    fn only_a_broken_pipe_means_the_reader_has_gone() {
        use std::io::{Error, ErrorKind};
        assert!(super::reader_gone(&Error::from(ErrorKind::BrokenPipe)));
        for kind in [ErrorKind::StorageFull, ErrorKind::FileTooLarge, ErrorKind::Other, ErrorKind::InvalidInput] {
            assert!(!super::reader_gone(&Error::from(kind)), "{kind:?}");
        }
        // ENOSPC (Unix 28) is a failure of the output, not a closed pipe.
        #[cfg(unix)]
        assert!(!super::reader_gone(&Error::from_raw_os_error(28)));
        // ERROR_NO_DATA: the pipe is being closed.
        #[cfg(windows)]
        assert!(super::reader_gone(&Error::from_raw_os_error(232)));
    }

    use super::*;

    #[test]
    fn model_table_picks_stall_categories_by_name() {
        let mut s = gpu::LaunchStats::default();
        s.stalls.barrier = 3;
        s.stalls.mem_throttle = 1;
        assert_eq!(stall_fraction(&s, "barrier"), 0.75);
        assert_eq!(stall_fraction(&s, "mem_throttle"), 0.25);
        assert_eq!(stall_fraction(&s, "memory"), 0.0);
        let table = gpu_model_table(&[(s, vec![])]);
        let row = table.lines().find(|l| l.starts_with("barrier/sync stall slots")).unwrap();
        assert!(row.trim_end().ends_with("75.0%"), "{row}");
    }

    #[test]
    fn command_line_definition_is_consistent() {
        use clap::CommandFactory;
        Cli::command().debug_assert();
    }

    #[test]
    fn sweep_values_split_outside_json_only() {
        let v = split_values(r#"64, 128,{"kind":"stride","degree":4,"table":32},[1,2],"a,b","q\",x",none"#).unwrap();
        assert_eq!(
            v,
            ["64", "128", r#"{"kind":"stride","degree":4,"table":32}"#, "[1,2]", r#""a,b""#, r#""q\",x""#, "none"]
        );
        assert_eq!(split_values("gshare").unwrap(), ["gshare"]);
        assert!(split_values(r#"{"kind":"stride","#).is_err());
        assert!(split_values("1],2").is_err());
        assert!(split_values(r#""open"#).is_err());
    }

    #[test]
    fn csv_fields_are_quoted_when_needed() {
        assert_eq!(csv_field("plain"), "plain");
        assert_eq!(csv_field("a,b"), "\"a,b\"");
        assert_eq!(csv_field("say \"hi\""), "\"say \"\"hi\"\"\"");
    }

    #[test]
    fn exit_status_truncates_like_linux() {
        for (code, want) in [(Some(0), 0u8), (Some(3), 3), (Some(-1), 255), (Some(256), 0), (None, 0)] {
            assert_eq!(exit_code(code), ExitCode::from(want), "{code:?}");
        }
    }
}
