//! `simpipe` — command-line front end of the simpipe simulator.

use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand};
use simpipe_core::config::{self, SimConfig};
use simpipe_core::gpu::{self, Gpu};
use simpipe_core::isa::run_functional;
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::SimError;

#[derive(Parser)]
#[command(name = "simpipe", version, about = "simpipe — fast, flexible CPU/GPU micro-architecture simulator", long_about = None)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone)]
struct CfgArgs {
    /// Configuration preset (see `simpipe presets`).
    #[arg(short, long, default_value = "ooo-medium")]
    preset: String,
    /// JSON/TOML configuration file (may name a `preset` and override parts of it).
    #[arg(short, long)]
    config: Option<String>,
    /// Override a configuration value by dotted path, e.g. `ooo.rob_size=256`.
    #[arg(short = 's', long = "set", value_name = "KEY=VALUE")]
    set: Vec<String>,
    /// Stop after N committed instructions (per thread).
    #[arg(long)]
    max_insts: Option<u64>,
    /// Stop after N cycles.
    #[arg(long)]
    max_cycles: Option<u64>,
    /// Functionally warm caches and predictors for N instructions first.
    #[arg(long)]
    warmup: Option<u64>,
    /// Fast-forward N instructions functionally (no warming).
    #[arg(long)]
    fast_forward: Option<u64>,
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
    /// Host file the program can open read-only at GUEST path (repeatable);
    /// its contents are read once, before the run.
    #[arg(long = "file", value_name = "GUEST=HOST")]
    files: Vec<String>,
    /// Host directory whose files the program can open read-only under the
    /// GUEST directory (repeatable, recursive; read before the run).
    #[arg(long = "mount", value_name = "GUEST=HOST")]
    mounts: Vec<String>,
}

impl IoArgs {
    fn build(&self) -> Result<simpipe_core::sim::RunIo, SimError> {
        for kv in &self.env {
            if !kv.contains('=') {
                return Err(SimError::Config(format!("--env expects KEY=VALUE, got `{kv}`")));
            }
        }
        let stdin = match &self.stdin {
            Some(p) => std::fs::read(p).map_err(|e| SimError::Load(format!("{p}: {e}")))?,
            None => Vec::new(),
        };
        let split = |kv: &str, flag: &str| -> Result<(String, String), SimError> {
            kv.split_once('=')
                .map(|(g, h)| (g.to_string(), h.to_string()))
                .ok_or_else(|| SimError::Config(format!("--{flag} expects GUEST=HOST, got `{kv}`")))
        };
        let read = |p: &std::path::Path| std::fs::read(p).map_err(|e| SimError::Load(format!("{}: {e}", p.display())));
        let mut files = Vec::new();
        for kv in &self.files {
            let (guest, host) = split(kv, "file")?;
            files.push((guest, read(std::path::Path::new(&host))?));
        }
        for kv in &self.mounts {
            let (guest, host) = split(kv, "mount")?;
            let mut stack = vec![std::path::PathBuf::from(&host)];
            while let Some(dir) = stack.pop() {
                let rd = std::fs::read_dir(&dir).map_err(|e| SimError::Load(format!("{}: {e}", dir.display())))?;
                for entry in rd {
                    let path = entry.map_err(|e| SimError::Load(e.to_string()))?.path();
                    if path.is_dir() {
                        stack.push(path);
                    } else {
                        let rel = path.strip_prefix(&host).unwrap().to_string_lossy().replace('\\', "/");
                        files.push((format!("{}/{rel}", guest.trim_end_matches('/')), read(&path)?));
                    }
                }
            }
        }
        Ok(simpipe_core::sim::RunIo { env: self.env.clone(), stdin, files })
    }
}

impl CfgArgs {
    fn build(&self) -> Result<SimConfig, SimError> {
        let mut c = match &self.config {
            Some(path) => SimConfig::from_file(path)?,
            None => config::preset(&self.preset)
                .ok_or_else(|| SimError::Config(format!("unknown preset `{}` (see `simpipe presets`)", self.preset)))?,
        };
        for kv in &self.set {
            let (k, v) =
                kv.split_once('=').ok_or_else(|| SimError::Config(format!("--set expects KEY=VALUE, got `{kv}`")))?;
            c.set(k.trim(), v.trim())?;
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
        c.validate()?;
        Ok(c)
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Simulate a program (ELF, x86-64 .o, RISC-V assembly, or gem5 CSV trace) on a CPU model.
    Run {
        program: String,
        #[command(flatten)]
        cfg: CfgArgs,
        /// Write full statistics as JSON.
        #[arg(long)]
        json: Option<String>,
        /// Record the last N instructions and write a Kanata log (open with Konata).
        #[arg(long)]
        kanata: Option<String>,
        /// Pipeline window size for --kanata.
        #[arg(long, default_value_t = 20000)]
        pipeview: u32,
        /// Print the top-N hottest PCs (cycle attribution).
        #[arg(long)]
        profile: Option<usize>,
        /// Echo program output while simulating.
        #[arg(long)]
        echo: bool,
        /// Only print the summary line.
        #[arg(short, long)]
        quiet: bool,
        /// Statistical sampling (SMARTS): UNIT:INTERVAL instructions, e.g. 10000:1000000.
        /// Configure detailed warm-up with -s sim.sampling.detail_warmup_insts=N.
        #[arg(long, value_name = "UNIT:INTERVAL")]
        sample: Option<String>,
        #[command(flatten)]
        io: IoArgs,
        /// Program arguments.
        #[arg(last = true)]
        args: Vec<String>,
    },
    /// Replay legacy simpipe gem5 traces (a CSV file or a directory of histtab_tid_*.csv).
    Trace {
        path: String,
        #[command(flatten)]
        cfg: CfgArgs,
        #[arg(long)]
        json: Option<String>,
    },
    /// Run a program purely functionally (no timing) and report speed.
    Exec {
        program: String,
        #[arg(long, default_value_t = u64::MAX)]
        max_insts: u64,
        #[command(flatten)]
        io: IoArgs,
        #[arg(last = true)]
        args: Vec<String>,
    },
    /// Simulate several programs and/or configurations in parallel; writes CSV.
    /// Every program runs at every point of the cartesian product of the
    /// --param axes (with no --param, each program runs once: a batch run).
    Sweep {
        /// Programs to simulate.
        #[arg(required = true, num_args = 1..)]
        programs: Vec<String>,
        #[command(flatten)]
        cfg: CfgArgs,
        /// Parameter to sweep: KEY=V1,V2,... (repeatable).
        #[arg(long = "param", value_name = "KEY=V1,V2")]
        params: Vec<String>,
        /// Output CSV path (stdout if omitted).
        #[arg(long)]
        csv: Option<String>,
        /// Parallel jobs (default: number of CPUs). Results do not depend on it.
        #[arg(short, long)]
        jobs: Option<usize>,
    },
    /// Assemble RISC-V source and print a listing.
    Asm { file: String },
    /// Disassemble instructions of a program starting at its entry (or --addr).
    Disasm {
        program: String,
        #[arg(long)]
        addr: Option<String>,
        #[arg(short, long, default_value_t = 40)]
        n: usize,
    },
    /// Run a GPU kernel: SIMT assembly (.simt), OpenCL C (.cl) or SPIR-V (.spv).
    Gpu {
        kernel: String,
        /// Kernel to run when the file defines several (default: the first).
        #[arg(long = "kernel", value_name = "NAME")]
        kernel_name: Option<String>,
        #[arg(short, long, default_value = "edu-small")]
        preset: String,
        #[arg(short = 's', long = "set", value_name = "KEY=VALUE")]
        set: Vec<String>,
        /// Grid size X[,Y[,Z]].
        #[arg(long, default_value = "1")]
        grid: String,
        /// Block size X[,Y[,Z]].
        #[arg(long, default_value = "32")]
        block: String,
        /// Buffer parameter TYPE:COUNT:INIT, TYPE in f32|u32|i32, INIT in zero|iota|rand|ones|<value>.
        #[arg(long = "buffer")]
        buffers: Vec<String>,
        /// Scalar parameter (u32, or f32 with a decimal point), appended after buffers.
        #[arg(long = "scalar")]
        scalars: Vec<String>,
        /// Print the first N elements of each buffer after the launch.
        #[arg(long, default_value_t = 8)]
        show: usize,
        /// Print the kernel listing with reconvergence points.
        #[arg(long)]
        listing: bool,
        #[arg(long)]
        json: Option<String>,
        /// Host threads simulating the SMs (0 = automatic, 1 = sequential).
        /// Results do not depend on it.
        #[arg(short = 't', long)]
        threads: Option<u32>,
        /// Execution model: simt, its or mimd (default: the preset's, simt).
        /// `all` runs the kernel under each model and prints a comparison.
        #[arg(short, long, value_name = "MODEL")]
        model: Option<String>,
    },
    /// Compile an OpenCL C kernel (or translate SPIR-V) to SIMT assembly.
    Opencl {
        /// OpenCL C source (.cl) or SPIR-V binary (.spv).
        file: String,
        /// Kernel to translate (default: the first).
        #[arg(long = "kernel", value_name = "NAME")]
        kernel_name: Option<String>,
        /// Write the SIMT assembly to this file instead of stdout.
        #[arg(short, long)]
        output: Option<String>,
        /// Print the assembled listing with reconvergence points instead.
        #[arg(long)]
        listing: bool,
    },
    /// List CPU and GPU presets.
    Presets,
    /// Print a preset configuration (JSON by default).
    Config {
        #[arg(default_value = "ooo-medium")]
        preset: String,
        #[arg(long)]
        toml: bool,
        /// GPU preset instead of CPU.
        #[arg(long)]
        gpu: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match real_main(cli) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("simpipe: {e}");
            ExitCode::from(2)
        }
    }
}

fn load_program(path: &str) -> Result<Program, SimError> {
    Program::from_file(path)
}

fn parse_dims(s: &str) -> Result<[u32; 3], SimError> {
    let v: Result<Vec<u32>, _> = s.split([',', 'x']).map(|p| p.trim().parse::<u32>()).collect();
    let v = v.map_err(|_| SimError::Config(format!("bad dimensions `{s}`")))?;
    if v.is_empty() || v.len() > 3 {
        return Err(SimError::Config(format!("bad dimensions `{s}`")));
    }
    Ok([v[0], *v.get(1).unwrap_or(&1), *v.get(2).unwrap_or(&1)])
}

/// Allocate and initialize `--buffer TYPE:COUNT:INIT` buffers; returns
/// (type, address, count) of each.
fn gpu_buffers(dev: &mut Gpu, specs: &[String]) -> Result<Vec<(String, u64, usize)>, SimError> {
    let mut bufs = vec![];
    let mut rng = 0x1234_5678u32;
    for b in specs {
        let parts: Vec<&str> = b.split(':').collect();
        if parts.len() != 3 {
            return Err(SimError::Config(format!("--buffer expects TYPE:COUNT:INIT, got `{b}`")));
        }
        let n: usize = parts[1].parse().map_err(|_| SimError::Config("bad buffer count".into()))?;
        let addr = dev.alloc(4 * n as u64);
        let mut vals = vec![0u32; n];
        for (i, v) in vals.iter_mut().enumerate() {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            *v = match (parts[0], parts[2]) {
                ("f32", "iota") => (i as f32).to_bits(),
                ("f32", "ones") => 1.0f32.to_bits(),
                ("f32", "rand") => ((rng % 10000) as f32 / 10000.0).to_bits(),
                (_, "iota") => i as u32,
                (_, "ones") => 1,
                (_, "rand") => rng % 1000,
                (_, "zero") => 0,
                ("f32", x) => x.parse::<f32>().map_err(|_| SimError::Config(format!("bad init `{x}`")))?.to_bits(),
                (_, x) => x.parse::<i64>().map_err(|_| SimError::Config(format!("bad init `{x}`")))? as u32,
            };
        }
        dev.write_u32s(addr, &vals);
        bufs.push((parts[0].to_string(), addr, n));
    }
    Ok(bufs)
}

/// `--scalar` values: u32, or f32 with a decimal point.
fn parse_scalars(scalars: &[String]) -> Result<Vec<u32>, SimError> {
    scalars
        .iter()
        .map(|s| {
            Ok(if s.contains('.') {
                s.parse::<f32>().map_err(|_| SimError::Config(format!("bad scalar `{s}`")))?.to_bits()
            } else {
                s.parse::<i64>().map_err(|_| SimError::Config(format!("bad scalar `{s}`")))? as u32
            })
        })
        .collect()
}

/// A row of the model comparison: label and how to format it.
type StatRow = (&'static str, Box<dyn Fn(&gpu::LaunchStats) -> String>);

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
        ("issue units / SM", Box::new(|s| s.issue_units_per_sm.to_string())),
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
        ("memory stall slots", Box::new(move |s| pct(s.stalls.fractions()[2].1))),
        ("barrier/sync stall slots", Box::new(move |s| pct(s.stalls.fractions()[4].1))),
    ];
    let mut out = format!("kernel {}  grid {:?} block {:?}\n\n", rows[0].0.kernel, rows[0].0.grid, rows[0].0.block);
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

fn real_main(cli: Cli) -> Result<ExitCode, SimError> {
    match cli.cmd {
        Cmd::Run { program, cfg, json, kanata, pipeview, profile, echo, quiet, sample, io, args } => {
            let mut c = cfg.build()?;
            if kanata.is_some() {
                c.sim.pipeview_capacity = pipeview;
            }
            if profile.is_some() {
                c.sim.profile = true;
            }
            c.sim.echo_stdout = echo;
            let prog = load_program(&program)?;
            let mut argv = vec![program.clone()];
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
            if sample.is_some() {
                let st = sim.run_sampled()?;
                if !echo && !quiet {
                    print!("{}", sim.output());
                }
                eprint!("{}", st.report());
                if let Some(path) = json {
                    std::fs::write(&path, serde_json::to_string_pretty(&st).unwrap())
                        .map_err(|e| SimError::Other(format!("{path}: {e}")))?;
                }
                return Ok(ExitCode::from(st.detailed.exit_code.unwrap_or(0).clamp(0, 255) as u8));
            }
            let stats = sim.run()?;
            if !echo && !quiet {
                let out = sim.output();
                if !out.is_empty() {
                    print!("{out}");
                    if !out.ends_with('\n') {
                        println!();
                    }
                }
            }
            if quiet {
                println!(
                    "{}: cycles={} insts={} ipc={:.4} kips={:.0}",
                    stats.config_name, stats.cycles, stats.insts, stats.ipc, stats.kips
                );
            } else {
                eprint!("{}", stats.report());
            }
            if !stats.unknown_syscalls.is_empty() {
                let list: Vec<String> = stats.unknown_syscalls.iter().map(|(n, k)| format!("{n} (x{k})")).collect();
                eprintln!(
                    "warning: unimplemented syscalls returned -ENOSYS: {} (stop instead with -s sim.strict_syscalls=true)",
                    list.join(", ")
                );
            }
            if let Some(n) = profile {
                eprintln!("--- hottest PCs (commit count, head-stall cycles)");
                for p in stats.profile.iter().take(n) {
                    let name = sim
                        .symbols
                        .range(..=p.pc)
                        .next_back()
                        .map(|(a, s)| format!("{s}+0x{:x}", p.pc - a))
                        .unwrap_or_default();
                    let dis = sim.disasm(p.pc, 1).first().map(|d| d.1.clone()).unwrap_or_default();
                    eprintln!("  {:#10x} {:>10} {:>10}  {:<28} {}", p.pc, p.count, p.stall_cycles, name, dis);
                }
            }
            if let Some(path) = json {
                std::fs::write(&path, stats.to_json()).map_err(|e| SimError::Other(format!("{path}: {e}")))?;
            }
            if let Some(path) = kanata {
                std::fs::write(&path, sim.kanata(0)).map_err(|e| SimError::Other(format!("{path}: {e}")))?;
                eprintln!("pipeline log written to {path} (open with Konata)");
            }
            Ok(ExitCode::from(stats.exit_code.unwrap_or(0).clamp(0, 255) as u8))
        }
        Cmd::Trace { path, cfg, json } => {
            let mut c = if cfg.config.is_none() && cfg.preset == "ooo-medium" {
                config::preset("simpipe-mt").unwrap()
            } else {
                cfg.build()?
            };
            for kv in &cfg.set {
                if let Some((k, v)) = kv.split_once('=') {
                    c.set(k, v)?;
                }
            }
            let max = cfg.max_insts.unwrap_or(0) as usize;
            let mut sim = Simulation::from_trace_path(c, &path, max)?;
            let stats = sim.run()?;
            eprint!("{}", stats.report());
            if let Some(p) = json {
                std::fs::write(&p, stats.to_json()).map_err(|e| SimError::Other(e.to_string()))?;
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Exec { program, max_insts, io, args } => {
            let prog = load_program(&program)?;
            let mut argv = vec![program.clone()];
            argv.extend(args);
            let (mut fe, _) = prog.frontend_io(&argv, &io.build()?, true)?;
            let t = Instant::now();
            let n = run_functional(fe.as_mut(), max_insts)?;
            let dt = t.elapsed().as_secs_f64();
            std::io::stdout().flush().ok();
            eprintln!(
                "[simpipe exec] {} instructions in {:.3}s ({:.1} MIPS), exit code {:?}",
                n,
                dt,
                n as f64 / dt.max(1e-9) / 1e6,
                fe.exit_code()
            );
            Ok(ExitCode::from(fe.exit_code().unwrap_or(0).clamp(0, 255) as u8))
        }
        Cmd::Sweep { programs, cfg, params, csv, jobs } => {
            let base = cfg.build()?;
            let progs = programs.iter().map(|p| load_program(p)).collect::<Result<Vec<_>, _>>()?;
            let mut axes: Vec<(String, Vec<String>)> = vec![];
            for p in &params {
                let (k, vs) = p
                    .split_once('=')
                    .ok_or_else(|| SimError::Config(format!("--param expects KEY=V1,V2, got `{p}`")))?;
                axes.push((k.to_string(), vs.split(',').map(|s| s.trim().to_string()).collect()));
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
            let jobs = jobs.unwrap_or_else(simpipe_core::par::available_threads).max(1);
            eprintln!("simulating {} runs on {} threads", runs.len(), jobs.min(runs.len()));
            let results = simpipe_core::par::map_indexed(runs.len(), jobs, |r| {
                let (pi, i) = runs[r];
                let mut c = base.clone();
                for (k, v) in &points[i] {
                    c.set(k, v)?;
                }
                Simulation::new(c, &progs[pi], std::slice::from_ref(&programs[pi]))?.run()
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
            for (&(pi, i), r) in runs.iter().zip(results) {
                let mut vals: Vec<&str> = points[i].iter().map(|x| x.1.as_str()).collect();
                if multi {
                    vals.insert(0, programs[pi].as_str());
                }
                out.push_str(&vals.join(","));
                if !vals.is_empty() {
                    out.push(',');
                }
                match r {
                    Ok(st) => {
                        let mr = |n: &str| st.caches.iter().find(|c| c.name == n).map(|c| c.miss_rate).unwrap_or(0.0);
                        out.push_str(&format!(
                            "{},{},{:.5},{:.3},{:.5},{:.5},{:.0},\n",
                            st.cycles,
                            st.insts,
                            st.ipc,
                            st.cores.first().map(|c| c.branch_mpki).unwrap_or(0.0),
                            mr("l1d"),
                            mr("l2"),
                            st.kips
                        ));
                    }
                    Err(e) => out.push_str(&format!(",,,,,,,\"{e}\"\n")),
                }
            }
            match csv {
                Some(path) => {
                    std::fs::write(&path, out).map_err(|e| SimError::Other(e.to_string()))?;
                    eprintln!("results written to {path}");
                }
                None => print!("{out}"),
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Asm { file } => {
            let src = std::fs::read_to_string(&file).map_err(|e| SimError::Load(format!("{file}: {e}")))?;
            let p = simpipe_core::isa::riscv::asm::assemble(&src)?;
            for (addr, bytes, exec) in &p.sections {
                println!("section @ {addr:#x} ({} bytes{})", bytes.len(), if *exec { ", code" } else { "" });
                if *exec {
                    for (i, w) in bytes.chunks(4).enumerate() {
                        let word = u32::from_le_bytes([w[0], w[1], *w.get(2).unwrap_or(&0), *w.get(3).unwrap_or(&0)]);
                        let pc = addr + 4 * i as u64;
                        let inst = simpipe_core::isa::riscv::decode::decode(word);
                        let label =
                            p.symbols.iter().find(|(_, &a)| a == pc).map(|(n, _)| format!("{n}:")).unwrap_or_default();
                        println!(
                            "{label:<14}{pc:#010x}: {word:08x}  {}",
                            simpipe_core::isa::riscv::disasm::disasm(&inst, pc)
                        );
                    }
                }
            }
            println!("entry: {:#x}", p.entry);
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
            for (pc, s) in sim.disasm(start, n) {
                if let Some(name) = sim.symbols.get(&pc) {
                    println!("\n{name}:");
                }
                println!("  {pc:#010x}:  {s}");
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Gpu {
            kernel,
            kernel_name,
            preset,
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
        } => {
            let mut gcfg =
                gpu::preset(&preset).ok_or_else(|| SimError::Config(format!("unknown GPU preset `{preset}`")))?;
            if !set.is_empty() {
                let mut v = serde_json::to_value(&gcfg).unwrap();
                for kv in &set {
                    let (k, val) =
                        kv.split_once('=').ok_or_else(|| SimError::Config("--set expects KEY=VALUE".into()))?;
                    let parsed: serde_json::Value =
                        serde_json::from_str(val).unwrap_or(serde_json::Value::String(val.into()));
                    let mut node = &mut v;
                    for part in k.split('.') {
                        node = node
                            .get_mut(part)
                            .ok_or_else(|| SimError::Config(format!("unknown GPU config key `{k}`")))?;
                    }
                    *node = parsed;
                }
                gcfg = serde_json::from_value(v).map_err(|e| SimError::Config(e.to_string()))?;
            }
            if let Some(n) = threads {
                gcfg.host_threads = n;
            }
            let (k, _) = gpu::Kernel::from_file(&kernel, kernel_name.as_deref())?;
            if listing {
                println!("{}", k.disasm());
            }
            let parse_model = |m: &str| -> Result<gpu::ExecModel, SimError> {
                serde_json::from_value(serde_json::Value::String(m.into()))
                    .map_err(|_| SimError::Config(format!("unknown execution model `{m}` (simt, its, mimd or all)")))
            };
            if model.as_deref() == Some("all") {
                let mut rows = vec![];
                for m in [gpu::ExecModel::Simt, gpu::ExecModel::Its, gpu::ExecModel::Mimd] {
                    let mut c = gcfg.clone();
                    c.exec_model = m;
                    let mut dev = Gpu::new(c)?;
                    let bufs = gpu_buffers(&mut dev, &buffers)?;
                    let mut params: Vec<u32> = bufs.iter().map(|b| b.1 as u32).collect();
                    params.extend(parse_scalars(&scalars)?);
                    let st = dev.launch(&k, parse_dims(&grid)?, parse_dims(&block)?, &params)?;
                    let mem: Vec<Vec<u32>> = bufs.iter().map(|b| dev.read_u32s(b.1, b.2)).collect();
                    rows.push((st, mem));
                }
                print!("{}", gpu_model_table(&rows));
                if let Some(p) = json {
                    let all: Vec<&gpu::LaunchStats> = rows.iter().map(|r| &r.0).collect();
                    std::fs::write(&p, serde_json::to_string_pretty(&all).unwrap())
                        .map_err(|e| SimError::Other(e.to_string()))?;
                }
                return Ok(ExitCode::SUCCESS);
            }
            if let Some(m) = &model {
                gcfg.exec_model = parse_model(m)?;
            }
            let mut dev = Gpu::new(gcfg)?;
            let bufs = gpu_buffers(&mut dev, &buffers)?;
            let mut params: Vec<u32> = bufs.iter().map(|b| b.1 as u32).collect();
            params.extend(parse_scalars(&scalars)?);
            let st = dev.launch(&k, parse_dims(&grid)?, parse_dims(&block)?, &params)?;
            println!("{}", st.summary());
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
                println!("buffer {i} ({ty}[{n}]): [{}{}]", vals.join(", "), if m < *n { ", ..." } else { "" });
            }
            if let Some(p) = json {
                std::fs::write(&p, st.to_json()).map_err(|e| SimError::Other(e.to_string()))?;
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Opencl { file, kernel_name, output, listing } => {
            let (k, text) = gpu::Kernel::from_file(&file, kernel_name.as_deref())?;
            let out = if listing { k.disasm() } else { text };
            match output {
                Some(p) => {
                    std::fs::write(&p, out).map_err(|e| SimError::Other(format!("{p}: {e}")))?;
                    eprintln!(
                        "wrote {p}: kernel `{}`, {} instructions, {} registers, {} B shared memory",
                        k.name,
                        k.instrs.len(),
                        k.regs_used,
                        k.shared_bytes
                    );
                }
                None => print!("{out}"),
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Presets => {
            println!("CPU presets:");
            for (n, d) in config::PRESETS {
                println!("  {n:<16} {d}");
            }
            println!("\nGPU presets:");
            for n in gpu::PRESETS {
                let c = gpu::preset(n).unwrap();
                println!(
                    "  {n:<16} {} SMs, warp {}, {} warps/SM, {} schedulers/SM ({:?})",
                    c.num_sms, c.warp_size, c.max_warps_per_sm, c.schedulers_per_sm, c.scheduler
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Config { preset, toml, gpu: is_gpu } => {
            if is_gpu {
                let c =
                    gpu::preset(&preset).ok_or_else(|| SimError::Config(format!("unknown GPU preset `{preset}`")))?;
                println!("{}", serde_json::to_string_pretty(&c).unwrap());
            } else {
                let c =
                    config::preset(&preset).ok_or_else(|| SimError::Config(format!("unknown preset `{preset}`")))?;
                println!("{}", if toml { c.to_toml() } else { c.to_json() });
            }
            Ok(ExitCode::SUCCESS)
        }
    }
}
