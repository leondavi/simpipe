# Changelog

## v0.1.6 (2026-12-25)

### Windows
- **A setup program**, `simpipe-<version>-windows-x86_64-setup.exe`, built
  with Inno Setup:
  - installs for the current user with no administrator rights, into
    `%LOCALAPPDATA%\Programs\simpipe`, or for all users into
    `C:\Program Files\simpipe` (from the first page, or `/ALLUSERS`);
  - adds simpipe to PATH once and removes exactly that entry on uninstall,
    adds a Start menu shortcut and an optional desktop shortcut, and lists
    simpipe in Settings › Apps with its icon, publisher, version and links;
  - a newer setup program upgrades in place and keeps the folder, scope and
    choices; an older one refuses to replace a newer version;
  - installs silently with `/VERYSILENT /SUPPRESSMSGBOXES`, plus `/DIR`,
    `/TASKS` or `/MERGETASKS` (`addtopath`, `desktopicon`) and `/ALLUSERS`;
  - removes an earlier `install.ps1` install from `%LOCALAPPDATA%\simpipe`
    first;
  - the wizard has simpipe artwork at every display scale and follows the
    Windows dark mode.
- `install.ps1` installs through the setup program when
  `$env:SIMPIPE_USE_SETUP=1` is set, and updates an existing setup-program
  install through it automatically. The zip stays the default.
- The Packages workflow builds the setup program, tests it under Windows
  PowerShell 5.1 (silent install, PATH, shortcuts, the uninstall entry,
  `simpipe run coremark` through the new PATH, an upgrade into a folder with
  a space, a refused downgrade, an all-users install and a clean uninstall)
  and attaches it to the release. Programs and the setup program are signed
  when signing secrets are configured; today they are unsigned, and the
  docs explain SmartScreen.
- winget manifests (`InstallerType: inno`) and a script that fills them in
  are in `packaging/winget`.
- **Windows as a host:**
  - Bundled programs are found after every install: the setup program's
    folders, `install.ps1`'s folder, an unzipped archive and `SIMPIPE_HOME`.
    Names take either separator (`simpipe run x86\coremark`).
  - Bundled names with a `/` were not found under a canonical `\\?\C:\...`
    path; paths are now shown without the `\\?\` prefix.
  - Configuration, energy-table and trace-directory files are recognised
    in any case (`Machine.TOML`).
  - Python reads and writes every text file as UTF-8 with `\n` line
    endings (Windows used the legacy code page and CRLF), and program
    output with characters the console cannot encode no longer fails.
  - `simpipe completions --help` and `simpipe manpage --help` explain the
    PowerShell setup and the alternative to `man`.
- **Desktop app on Windows and elsewhere:**
  - falls back to its OpenGL renderer when wgpu cannot start, and on
    Windows explains in a message box when neither can;
  - `SIMPIPE_UI_RENDERER=wgpu|glow` and `SIMPIPE_UI_SOFTWARE=1` (a software
    device) choose the renderer, and screenshot mode writes `renderer.txt`;
  - `simpipe-ui.exe` carries its icon and version information, so
    Explorer, the taskbar and Task Manager show "simpipe";
  - recent files are stored without `\\?\` and matched case-insensitively
    on Windows.
- CI lints and checks the minimum Rust versions for the Windows target, and
  a new job builds the release app on Windows, runs screenshot mode on the
  software renderer, checks the executable's resources, and exercises the
  CLI in PowerShell and cmd.exe.

### Desktop app
- The speed menu has a 100 cycles/s entry, first under Watch. Saved
  sessions keep their speed.
- Reset is an orange button after the speed picker on the CPU top bar, and
  the GPU restart button uses the same style. The reset symbol's arrowhead
  follows its arc.
- The Pipeline toolbar no longer shifts as the cycle count grows: the
  micro-op count and the step readout have fixed-width slots.

### Performance
- **Faster functional execution** (`simpipe exec`, fast-forward,
  checkpoint creation and the untimed rest of a run after its region of
  interest): about 30% fewer host instructions on RISC-V and 17% fewer on
  x86-64, through a TLB fast path in guest memory and untimed steps that
  build no micro-ops. Results are unchanged.
- Multithreaded runs: about 1% less overhead per instruction.
- **Full MSHR sets** are resolved without rescanning every entry per step,
  and a cache with few entries in flight scans them directly. A 4M-element
  `vector_add` on `research-large` went from 688 s to 9.6 s.

### Caches and memory
- **Behaviour change: MSHR waits.** A miss now waits for a free MSHR
  however many misses are queued ahead of it. Before, a full MSHR set was
  resolved in at most 33 steps and the miss then allocated anyway, so bursts
  larger than about 33 x `mshrs` (GPU L1 and L2 under large grids,
  prefetch bursts) held more misses in flight than `mshrs` and undercounted
  MSHR stalls. Results change only where that happened: in a comparison of
  71 CPU and GPU configurations, 3 changed (for example `vector_add` with
  256K elements on 128 CUs of `research-large`: 2875 to 3212 cycles).
- New cache statistics `mshr_peak_live` (the most entries live at once) and
  `mshr_overruns` (misses that found more than `mshrs` entries booked
  ahead of their cycle, which can still happen when misses resolve out of
  order), for CPU caches and the GPU's `l1`, `l2` and `l2_slices`.
- Sliced L3: the MSHRs are split exactly over the slices (the first
  `mshrs % slices` slices get one more). A remainder used to be lost.
  With fewer MSHRs than slices, every slice still gets one. Divisible
  configurations, such as the defaults, are unchanged.
- Stride prefetcher: address arithmetic wraps (it overflowed with
  `mem.phys_alloc = random_4k`), and with `random_4k` prefetches stay in
  the 4 KiB page of the triggering access, as the configuration reference
  already said.
- Next-line and stream prefetch targets near the top of the address space
  wrap instead of overflowing.

### CPU engine
- **DRAM timing validation.** A configuration is valid only if a whole row
  cycle fits in the refresh interval:
  `t_refi > t_rfc + t_rcd + max(t_ras, max(t_ccd, burst) + max(t_rtp, t_cwl + burst + t_wr)) + t_rp`,
  checked in DRAM cycles and in core cycles, for the CPU and GPU DRAM.
  Timings such as `t_ccd = 30000` used to hang the controller and are now
  a configuration error. The refresh retry loop is also bounded. Every
  preset still validates.
- **Upper bounds on sizes that are allocated up front**, with messages
  naming the key: cache `size_kb` (1 GiB and 16,777,216 lines),
  `line_bytes` (4096), `assoc` (65,536), `mshrs` and `ports` (1,048,576),
  all caches together (67,108,864 lines); DRAM `channels` (64), `banks`
  (1024) and `write_queue` (65,536); physical registers (65,536 each);
  functional-unit `count` (1024); `sim.max_samples` (1,048,576); GPU
  `regs_per_sm` (1,048,576), `shared_mem_per_sm` (16 MiB) and all GPU
  caches together (67,108,864 lines). A 16 GiB L2 used to allocate 4 GB
  before the run started. The configuration guide lists the limits.
- **`riscv_hwprobe`** returns EFAULT for a pair array that overflows or
  leaves mapped memory (a count of 2^63 used to loop inside one
  instruction), cuts `cpusetsize` to the kernel's 64-byte CPU mask, and
  returns EINVAL for WHICH_CPUS with an empty set, as Linux does.
- **Multi-core per-PC profiles** have one entry per PC, with counters
  summed over the cores and `avg_load_latency` weighted by loads. Threads
  running the same code used to list each PC once per core. The CLI
  `--profile` table, the JSON, Python and the GUI all read the merged list.
- **Long sleeps** cost no host time: `run`, Python `Simulation.run` and GUI
  sweeps jump to the next timer while every core sleeps, with bit-identical
  results. A 95-year `nanosleep` no longer takes days. A sleep past
  `sim.max_cycles` stops there. The new `Simulation::run_step()` does one
  such step; `step(n)` is unchanged.
- A run stops at a horizon of 2^50 cycles (about 4.3 days at 3 GHz)
  whatever `sim.max_cycles`, with the reason "cycle limit reached". Only a
  jump over a very long sleep gets there; below it, cycle counters scaled
  by width cannot overflow.
- An odd `sim.max_samples` merges like the even number below it, so the
  time series stays evenly spaced.
- The energy table adds queue and register-file sizes without 32-bit
  overflow on oversized configurations.

### GPU and heterogeneous mode
- **Behaviour change: ITS reconvergence.** Under independent thread
  scheduling, waiting lanes are released only when the running lanes spin:
  back edges of loops that read memory (`ld.global`, `ld.shared`, atomics)
  whose lanes' registers and predicates are unchanged since the previous
  iteration. `its.yield_backedges` (default 2) such spins release them, or
  32 times as many back edges whose registers change. Loops with divergent
  trip counts now reconverge at their exit as under SIMT (a loop with trip
  count `lane * 3`: 518 SG instructions instead of 1905, 55% SIMD
  efficiency instead of 15%), and spin locks still hand over within two
  iterations.
- **Behaviour change: concurrent kernels.** A younger kernel fills the CUs
  older kernels leave free, up to the occupancy limit, once the older
  kernels have held the other CUs for longer than one of its WGs takes:
  16 WGs on one free CU took 21,509 cycles instead of 25,726. A kernel
  running alone is unaffected.
- **Behaviour change: heterogeneous energy.** The GPU's static and CU clock
  energy, and its seconds, are counted once over the cycles in which any
  kernel ran. Overlapping kernels on several streams used to pay for the
  device once each (64 launches on 8 streams: 1.0 µs and 0.17 µJ of static
  energy instead of 7.4 µs and 1.25 µJ). Activity energy stays additive,
  and one-stream results are bit-identical.
- **Launch errors in heterogeneous mode:**
  - a launch the GPU can never run (a `grid.sync` kernel, a WG that does
    not fit on a CU) returns `-EINVAL`, and a null parameter pointer with
    parameters returns `-EFAULT`; launch plans refuse such launches before
    anything runs;
  - a kernel that faults or deadlocks fails its stream instead of the whole
    run: the first query that finds the stream finished returns `-EIO`
    once, the stream goes on, and the failure is listed in the GPU report
    and in the new `gpu.failed` statistics;
  - `simpipe_gpu_sync` returns 0 or a negative errno;
  - if a GPU error still ends a run, the CLI prints the program's output
    and the CPU and GPU reports first.
- **OpenCL:**
  - `long` sums, differences and negations of `int` and `uint` values cast
    to 64 bits are exact where they need 33 bits (`(long)a + (long)b`,
    `(long)a + 1`, `-(long)a`). Only 64-bit loop counters keep the 32-bit
    assumption. A 64-bit division of such a sum is now rejected with an
    error instead of compiling to a 32-bit sum.
  - New built-ins: `add_sat`, `sub_sat`, `hadd`, `rhadd`, `mad_sat`,
    `upsample`, `select`, `bitselect`, `fdim`, `step`, `sign`, `ldexp`,
    `isinf`, `isfinite`, `isnormal`, `signbit` and `get_work_dim`.
  - Saturating integer conversions (`convert_T_sat`) between all integer
    types, scalar and vector.
  - Switch statements that clang turns into lookup tables (constant arrays
    of up to 64 elements) compile.
  - Errors name unsupported built-in variables.

### Command line, Python and output files
- `--out-dir` (and `write_files` / `out_dir=` in Python) writes guest files
  whose names Windows forbids under valid names (`a:b` becomes `a%3Ab`,
  `CON` becomes `CON_`) instead of failing. On a case-insensitive file
  system (Windows, and macOS by default), a name that differs only in case
  from one written before gets a `~2` suffix instead of overwriting it.
  Each renamed file is reported: a note in the CLI, a `UserWarning` in
  Python.
- New statistics fields load with defaults, so statistics JSON from 0.1.5
  still loads.

### Dependencies, CI and tests
- The TOML parser is `toml` 1.2.
- The Packages workflow uses current GitHub Actions (checkout, artifacts,
  setup-python and the Docker actions), and Dependabot leaves the pinned
  Rust toolchains alone.
- New regression tests cover every fix above, a long streaming GPU kernel
  whose DRAM bookkeeping must stay bounded, Windows paths and file names in
  the CLI and Python, and the Ctrl-C test raises SIGINT portably.

### Documentation
- Windows sections in the quick start and the FAQ (installing, the setup
  program, SmartScreen, PATH, completions, paths and line endings, graphics
  drivers, building with MSVC), graphics settings in the GUI guide, and
  "Building on Windows" in CONTRIBUTING.md.
- The configuration guide lists the new validation limits, the results
  guide the new MSHR statistics, and the GPU guides the ITS rule, the
  heterogeneous error and energy rules and the OpenCL subset.
- GPU sample outputs are regenerated from the current release.

### Compatibility
- Default results match v0.1.5, except:
  - MSHR waits: caches that saw bursts larger than about 33 x `mshrs`
    misses (large GPU grids, heavy prefetching) report more cycles and
    MSHR stalls;
  - ITS: divergent loops that read memory reconverge, so kernels under
    `exec_model = "its"` issue fewer SG instructions;
  - concurrent kernels on streams can finish sooner when older kernels hold
    most CUs;
  - heterogeneous runs with overlapping kernels report less GPU static
    energy and fewer GPU seconds;
  - a sliced L3 whose `mshrs` does not divide by the slice count, and
    stride prefetching with `mem.phys_alloc = random_4k`;
  - the time series of a run with an odd `sim.max_samples`.
- Multi-core per-PC profiles list each PC once.
- Some configurations that 0.1.5 accepted are now rejected: DRAM timings
  whose row cycle does not fit in `t_refi`, and sizes above the new limits.
- In heterogeneous mode, impossible launches return `-EINVAL` and faulting
  kernels `-EIO` instead of ending the run; `simpipe_gpu_sync` returns an
  `int`.
- Python text files are UTF-8 with `\n` line endings on Windows too, and
  `--out-dir` renames files instead of failing or overwriting them.
- Older statistics JSON still loads.

## v0.1.5 (2026-12-25)

### Cores tab
- **A Cores tab in CPU mode**, next to Pipeline:
  - Every core and hardware thread at a glance: its model and current stall,
    an IPC ring, a chip per hardware thread coloured by state (running,
    ready, blocked, idle, exited) with the PC and disassembly of its oldest
    instruction, ROB / issue queue / load-store queue occupancy, and cache
    and branch figures. Cards turn compact beyond 16 cores.
  - A detail panel per core shows:
    - its hardware threads, with PC, function, instructions, IPC and the
      futex a blocked thread waits on;
    - the oldest instructions in the window and why each one waits;
    - recent IPC and occupancy;
    - recently committed PCs;
    - its private caches;
    - buttons to open the core's pipeline, or its code at the PC.
  - A sortable, filterable table of a multithreaded process's software
    threads, with their placement over time.
  - SMT cores show one row per thread, with its share of the window.
- **A Cores tab in GPU mode**, after Architecture, live during stepped
  launches and as the final state afterwards:
  - a CU grid that scales from one CU to more than a hundred;
  - per CU:
    - its work-groups, each with a ring for the barrier, collective or grid
      barrier it is gathering at;
    - its schedulers;
    - a table of its SGs: PC and instruction, active-lane strip, state, what
      it waits on, recent PCs, and divergence state;
  - "Show in Kernel" opens the listing at an SG's PC.
- The Pipeline tab records any core, and the Registers and Code tabs show
  any hardware thread, chosen from the Cores tab or their own pickers.
- Engine and API:
  - `Simulation::cores_snapshot()` and `LaunchRun::cores_snapshot()` return
    serializable snapshots that cost nothing unless called.
  - Python: `Simulator.cores()` and `LaunchRun.cores()`.
  - CLI: `simpipe run --cores-report`.

### Multithreaded programs
- **OpenMP.** Statically linked OpenMP programs run on both ISAs with
  libgomp and libomp. An example (`omp-kernels`: worksharing loops,
  reductions, barriers, critical sections, atomics, locks, tasks) builds
  with `examples/multicore/build_openmp.sh`. It is not bundled, because the
  OpenMP runtimes are not MIT-licensed. The bundled `mt-pthreads` covers
  POSIX threads: mutexes, condition variables, rwlocks, barriers,
  semaphores, timed waits and TLS.
- **Timed waits and sleeps follow the simulated clock.**
  - Futex timeouts, `nanosleep` and `clock_nanosleep` block only the calling
    thread, until its deadline.
  - `pthread_cond_timedwait`, `sem_timedwait` and the rest wait as long as
    on a machine of that clock.
  - Idle cores skip ahead to the next deadline.
- **Affinity.** `sched_setaffinity` and `pthread_setaffinity_np` are
  honoured, `sched_getaffinity` and `getcpu` report the thread's mask and
  context, and `sim.thread_placement` is `spread` or `compact`.
- **CPU files.** `/sys/devices/system/cpu` and `/proc/cpuinfo` describe the
  hardware contexts.
- **Operating-system costs**, off by default: `sim.os.syscall_cycles`,
  `context_switch_cycles` and `futex_wake_cycles`.
- **Per-thread statistics:**
  - cycles by state, futex waits and timeouts, sleeps, contexts and
    migrations, history and affinity, and per-context statistics;
  - the report has a multicore section (per core and per thread; the top
    eight above eight cores) and `--cores-report` prints it in full;
  - Python: `Stats.threads()`, `threads_table()`, `cores_table()`,
    `coherence_summary()`, `noc_summary()` and `Simulator.thread_snapshot()`.
- **Simultaneous multithreading in the out-of-order core** (`ooo.threads` 1
  to 8):
  - Per-thread architectural state, rename map, return stack, fetch buffer,
    ROB and load/store queues. Shared issue queue, functional units, caches
    and branch tables.
  - Each structure is `shared` or `partitioned` (`ooo.smt.*`).
  - ICOUNT or round-robin fetch, and per-thread or shared branch history.
  - Per-thread squash and memory ordering, and per-thread wrong paths.
  - Each SMT thread is a hardware context for `--multithreaded` programs.
  - The vector register file sizes itself for the threads
    (`ooo.vec_phys_regs = 0`, automatic).
  - One thread gives exactly the earlier results.
- **Memory system for many cores:**
  - a bounded coherence directory (`mem.coherence.directory_entries`,
    `directory_assoc`) with back-invalidation;
  - memory controllers placed on the interconnect (`mem.noc.mc_placement`
    `corners` or `edges`);
  - a report summary that stays short at 64 cores;
  - up to 24% faster simulation at 64 cores, with identical results.
- **A parallel benchmark suite** for both ISAs:
  - `par-matmul`, `par-histogram`, `par-stencil`, `par-locks`,
    `par-rwlock`, `par-workqueue`, `par-stream` and `par-firsttouch`, each
    self-checking, with the same checksum for every thread count;
  - `examples/multicore/run_suite.py` prints speedup with an Amdahl fit,
    efficiency, coherence and interconnect tables;
  - Python `sp.sweep_cores(...)` with `.amdahl()`;
  - multithreaded runs report region-of-interest cycles.
- Fixes:
  - Exited threads release their memory, and the thread limit counts live
    threads: 4,000 sequential threads use 13 MB instead of 3.2 GB.
  - x86-64 `cpuid` reports the caches, which glibc's memcpy needs; copies
    of a few KiB hung glibc-linked x86-64 programs.

### GPU work-group synchronization
- **Scopes and orderings** on fences, barriers and atomics (`.sg .wg .dev
  .sys`; `.relaxed .acquire .release .acq_rel .sc`), with the right
  visibility under `memory_model = "relaxed"`. `bar.sync.wg/.dev/.sys` are
  barriers with a fence.
- **Work-group collectives:** `wgreduce`, `wgscan`, `wgbcast`, and all the
  OpenCL `work_group_*` functions, for any WG size under every execution
  model.
- **Grid-wide sync:** `grid.sync` with cooperative launches
  (`simpipe gpu --cooperative`, `Device.launch(..., cooperative=True)`).
- **A barrier timing model.** Each barrier tracks its arrivals, a fenced
  barrier waits for its SGs' memory operations, and
  `barrier.release_latency` is paid once per instance. The barrier
  statistics are:
  - instances, arrival skew, SG wait, release latency and fence drain;
  - the per-instruction barrier wait;
  - SGs waiting at barriers in the timeline;
  - a dashboard card;
  - `simpipe gpu --profile`.
- **OpenCL fences:**
  - `mem_fence`, `work_group_barrier(flags, scope)` and
    `atomic_work_item_fence` work;
  - `barrier(CLK_GLOBAL_MEM_FENCE)` now waits for outstanding global
    accesses;
  - atomic loads read the coherent value.
- **Clear deadlock diagnostics,** and errors for mismatched barrier counts.
- New examples `grid_reduce.simt` and `barrier_imbalance.simt`, and Lab 12
  "Barriers and load imbalance in a work-group".

### GPU accuracy and speed
- Fixes:
  - SIMT and ITS lanes reconverge after a guarded `exit` or an OpenCL early
    `return` inside a loop. Collectives, shuffles and barriers after such a
    loop used to see only some lanes.
  - Under ITS, SG collectives wait for all live lanes, and waiting lanes
    yield after two back edges without progress (`its.yield_backedges`
    default 2): a spin-lock kernel went from 899K to 63K cycles.
  - The relaxed memory model includes a CU's own in-flight stores in L1
    fills.
  - The L2 tracks which bytes of a partly written line are valid.
  - Atomics carry their operands across the crossbar.
  - Narrow units return results after all their passes.
  - Concurrent kernels on streams share the CUs fairly; they used to run
    twice as slowly as in series.
- OpenCL:
  - 64-bit integer add, subtract, multiply, shifts, logic, compares and
    conversions are exact, and the rest is rejected with a clear error;
    see the OpenCL guide for the one remaining limitation.
  - `exp`, `exp10` and `pow` are accurate to under 1 ulp.
  - `fmod` is exact.
  - `vloadn`/`vstoren` work.
  - Errors name the unsupported built-in.
- Heterogeneous mode:
  - copies stay within one allocation, and bad host pointers return EFAULT;
  - pending downloads are capped;
  - statistics keep the first 256 launches in full, with totals for all;
  - kernels and configurations are freed with the device.
- GPU simulation is 9 to 13% faster on one host thread, with identical
  statistics, and large kernels assemble in milliseconds instead of
  seconds.

### Legacy simpipe (v1) in Rust
- `simpipe legacy run|regression|config|params` reproduces the original
  simpipe's experiments on its gem5 traces, with no Python needed. It takes
  the v1 parameters and runs the original 324-point regression in parallel,
  with deterministic rows.
- `simpipe.legacy` in Python keeps its API on top of the same engine code.
- The original Python model moved, with its history, to
  https://github.com/leondavi/legacy_simpipe. It is cited in the README,
  the guide and CITATION.cff. The sample traces are in
  `examples/legacy/traces/` and ship with the installers.

### Installers
- `scripts/install.sh` and `scripts/install.ps1` ship with every release.
  Install the latest version with:
  - `curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | sh`
  - `irm https://github.com/leondavi/simpipe/releases/latest/download/install.ps1 | iex`

  Pin a version through `releases/download/vX.Y.Z/`.

### Desktop app
- Long runs stay small and fast:
  - snapshots are shared;
  - a minimized window queues nothing;
  - output arrives in increments;
  - plots are decimated;
  - the new `sim.max_samples` (default 65,536) merges time-series samples
    past the cap, so CLI and Python runs stay bounded too. A very long run
    went from 1.7 GB to 170 MB in the app, and from 387 MB to 28 MB in the
    CLI.
- Narrow windows and large interface scales:
  - the top bar tightens and extra tabs go into a **+N** menu;
  - the configuration panel folds;
  - banners never overlap;
  - pickers use ellipses;
  - the Architecture tab scales.
- **Step** steps on click, and its chevron offers larger steps.
- Fixes:
  - multi-core functional-unit utilization;
  - a stale GPU snapshot after a restart;
  - Reset leaving old values;
  - axis ranges, titles and units;
  - Sweep can be cancelled;
  - the session is restored field by field;
  - the Pipeline tab's diagram.

### Python and command line
- Python:
  - every size and index argument is checked, so bad values raise
    `ValueError` instead of aborting, hanging or exhausting memory;
  - locks are taken without the GIL;
  - Ctrl-C interrupts `run()`, which resumes with identical results.
- `simpipe sweep` validates every parameter first, and exits with code 2
  when runs fail.
- Guest files are sparse and share `sim.max_guest_mem_mb`: a 1 GiB file took
  1.08 GB of host memory, now 6 MB.
- Program output is bounded: the first 8 MiB and the last 8 MiB beyond
  24 MiB, while `--echo` still streams everything.

### CPU and ISA accuracy
- DRAM:
  - Write latency (`t_cwl`), write recovery (`t_wr`) and read-to-precharge
    (`t_rtp`) are modelled, with JEDEC values in every preset. A row
    conflict after a write now costs about 60 cycles more than after a
    read, so write-heavy, DRAM-bound runs take longer.
  - Bus utilization is exact and never exceeds 100%.
  - FR-FCFS row hits that extend an open row keep the younger activates'
    tRRD/tFAW bookings and respect refresh.
- A demand access that merges into an in-flight miss counts the levels that
  miss went to. Late prefetches no longer appear as next-level hits in
  top-down, the per-PC profile and the wrong-path statistics.
- In-order core:
  - write-after-write hazards are honoured;
  - the per-PC profile charges only the instruction that cannot issue, and
    fills the stall-cause and bad-speculation columns.
- `simpipe trace`:
  - runs on out-of-order presets; it used to panic there;
  - a trace directory gives each hardware thread its own file, in thread
    order.
- x86-64:
  - relative paths work: glibc's 32-bit `AT_FDCWD` is honoured;
  - the GPU device calls of heterogeneous mode are mapped;
  - `rep` string instructions follow the micro-op rules, with one branch
    per iteration;
  - the address-size prefix is honoured on string instructions and
    `jecxz`;
  - instructions over 15 bytes fault, and misaligned legacy-SSE operands
    raise #GP;
  - x87 NaN and denormal priority is right;
  - `bsf`/`bsr`, `popf` and the CPUID leaves above the maximum are
    corrected.
- RISC-V:
  - masked vector stores may store `v0`;
  - misaligned LR/SC/AMO fault;
  - `ebreak` ends the program as SIGTRAP;
  - machine-mode CSRs trap in user mode;
  - the assembler encodes `fcvt.d.w/wu/d.s` as GNU as does and accepts more
    standard pseudo-instructions.
- The guest file system has a `/tmp`, so `tmpfile()` and `mkstemp()` work.
- Branch-history and MSHR bookkeeping is faster: 2 to 5% fewer host
  instructions on detailed CPU runs, with identical results.
- Bundled executables link only MIT-licensed runtimes (musl and Zig's
  compiler runtime), and their notices are in `examples/third_party`.
- `examples/gpu/warp_shuffle_reduce.simt` is now `sg_shuffle_reduce.simt`.
- `simpipe_roi.h` marks regions of interest on x86-64 too.

### Documentation
- The README, website and guide are rewritten for clarity, with every
  command and output checked against this release.
- New sections cover:
  - OpenMP;
  - timed waits;
  - SMT;
  - the bounded directory;
  - barrier timing and scopes;
  - the Cores tabs;
  - the parallel suite;
  - legacy v1.
- Two new teaching labs: "Scaling a parallel program" and "Barriers and
  load imbalance in a work-group".
- The wiki has new pages and architecture diagrams.

### Compatibility
- Default results match v0.1.4, except:
  - the deliberate timing fixes: DRAM write latency and recovery, in-order WAW hazards, x86 `rep` instructions, the
    ITS yield default, concurrent kernels, and the L2's partial-line
    tracking;
  - OpenCL `barrier(CLK_GLOBAL_MEM_FENCE)` now waits for memory;
  - the issue-slot attribution of kernels with barriers changed; their
    cycle counts did not.
- Older statistics JSON still loads.

## v0.1.4 (2026-12-24)

### Multithreaded programs, coherence and the interconnect
- `--multithreaded` (`sim.multithreaded`) runs one statically linked pthreads
  program as a single Linux process whose threads share its memory, files
  and mappings and run on every hardware context: each core, and each
  hardware thread of a multithreaded in-order core. RISC-V and x86-64, glibc
  and musl. `clone`/`clone3` with the flags `pthread_create` uses, `exit` vs
  `exit_group`, `set_tid_address`, `gettid`, `sched_yield`,
  `sched_getaffinity`, `tkill`/`tgkill` to any thread, and `futex` wait,
  wake, requeue, compare-and-requeue, wake-op and the bitset variants.
- Deterministic scheduling: threads spread over the cores, then a FIFO ready
  queue with round-robin preemption after `sim.thread_quantum` instructions.
  When every live thread is blocked the run stops with a deadlock error. AMOs
  and x86 `lock` instructions are atomic; another thread's store (never a
  failed `sc`) breaks an LR reservation. Threads read one simulated clock and
  share one guest file system.
- A directory at the L3 keeps the private caches coherent: MESI by default,
  MOESI or `none` (`mem.coherence.protocol`), with cache-to-cache transfers,
  invalidations with per-sharer probes, upgrades and downgrades. Coherence
  misses are split into true and false sharing, per core, with the lines
  that false-share most. Statistics under `coherence` and `threading`.
- `mem.noc.topology = crossbar | ring | mesh` adds an on-chip network with hop
  latency, link bandwidth and contention, and splits the L3 into
  address-interleaved slices (`mem.noc.l3_slices`); prefetches are routed to
  their home slice. Statistics under `noc`. The default `none` keeps the
  monolithic L3, and runs of independent program copies are unchanged.
- Six pthreads examples (`mt-psum`, `mt-counter`, `mt-stencil`,
  `mt-prodcons`, `mt-falseshare`, `mt-pingpong`) for both ISAs, a
  "Multithreaded programs" guide page and Lab 10 (coherence and false
  sharing).

### Programs see simulated time
- In timing runs RISC-V `cycle`/`mcycle` and x86-64 `rdtsc` count core
  cycles; the `time` CSR, `clock_gettime`, `gettimeofday`, `time`, `times`
  and `sysinfo` count simulated nanoseconds (cycles / `freq_ghz`). An
  instruction reads the cycle at which the fetch stage first asks for it.
  Functional runs keep 1 instruction = 1 ns. Before, all of them counted
  retired instructions, so self-timed benchmarks reported the same speed on
  every machine.
- The bundled CoreMark and Dhrystone are rebuilt to time themselves with the
  simulated clock: their scores now match the simulated cycles of the
  configuration (Dhrystone prints microseconds per run, Dhrystones per
  second and DMIPS).

### DRAM
- DRAM timings count cycles of `mem.dram.clock_ghz` (GPU `dram.clock_ghz`)
  and are converted to core cycles with the core clock, so a frequency sweep
  shows the memory wall. The default 3 GHz reference keeps the presets'
  results unchanged; `clock_ghz = 0` keeps timings in core cycles.
- Presets `mem.dram.preset = ddr4-3200 | ddr5-4800 | ddr5-6400 |
  lpddr5-6400 | hbm2e` with JEDEC-style timings, and bank groups
  (`bank_groups`, `t_ccd_l`, `t_rrd_l`, `t_wtr_l`) in the controller and the
  reference controller.

### Checkpoints, SimPoint and writable files
- `simpipe checkpoint PROG --at N|roi -o FILE` saves the architectural state
  (registers including x87, XMM and vector state, memory, the Linux
  environment and guest files) in a versioned file with a SHA-256 trailer;
  `simpipe run FILE` continues it under any configuration with identical
  results. A restore under a different VLEN or L1D line size is refused.
- SimPoint: `simpipe exec --bbv FILE --bbv-interval N` writes basic-block
  vectors, `simpipe checkpoint --simpoints F --weights W` saves one checkpoint
  per point, and `simpipe simpoint DIR` combines the weighted CPI. Python:
  `sp.checkpoint`, `sp.bbv`, `sp.checkpoint_simpoints`, `sp.run_simpoints`.
- Programs can create, write, rename and delete files in a deterministic
  in-memory file system; `--out-dir DIR` writes them to DIR after the run.
  The host is never written.

### RISC-V
- The vector extension 1.0: VLEN 128 to 1024 (`vector.vlen`), every SEW and
  LMUL, all load/store forms (strided, indexed, segment, fault-only-first,
  whole-register), integer, fixed-point and floating-point arithmetic with
  exact rounding and flags (including Zvfh), reductions, permutations and
  mask operations; every RVV 1.0 instruction except `vfrec7.v` and
  `vfrsqrt7.v`. Checked against a reference emulator with differential
  tests and clang-vectorized programs.
- A beat-based vector unit in both core models (`vector.datapath_bits`, the
  `vec` and `vecdiv` pools, `ooo.vec_phys_regs`); vector memory accesses go
  through the LSQ and caches per cache line and register pair.
- Zbs, Zbc, Zfh/Zfhmin, Zicbom/Zicboz/Zicbop, Zihintpause and Zcb;
  `riscv_hwprobe`, and `misa`/`AT_HWCAP` report the implemented extensions.
  The assembler emits every new 32-bit instruction and the standard vector
  pseudo-instructions.

### Out-of-order core and branch prediction
- Wrong-path execution (`ooo.wrong_path = true`, off by default): after a
  misprediction the core fetches and executes the predicted path. Wrong-path
  micro-ops occupy the window and functional units and their loads and
  fetches use the caches; their stores go to a private store overlay that no
  other thread sees, and everything is squashed exactly when the branch
  resolves.
- New predictors: `perceptron`, `tage_sc_l` (TAGE with a loop predictor and
  a statistical corrector) and `bpred.indirect_kind = ittage`.
- Per-PC profiles gain cache misses at every level, mispredictions, load
  latency and stall cycles by cause (`--profile-sort COLUMN`), and the
  top-down breakdown goes to level 2 (memory bound by level, front end
  latency and bandwidth).

### Caches
- Replacement policies `drrip` and `ship`, prefetchers `stream` and
  `best_offset`, and `inclusive` / `exclusive` / `non_inclusive` (default)
  L2 and L3. Prefetchers and learning policies also work at exclusive
  levels.
- Extension points: branch predictors, replacement policies and prefetchers
  are plug-ins behind traits; a new one is one file plus one registry line.
  New guide page "Extending simpipe" with worked examples.

### Energy and power
- A first-order energy model for every CPU run and GPU launch: energy,
  average power, energy per instruction, EDP and a per-structure breakdown,
  from activity counts and simpipe's own per-event table (a generic 16
  nm-class process, scaled by structure size). `simpipe run --energy`,
  `simpipe gpu --energy`, `simpipe config --energy-table`, the `energy.*`
  keys, Python `energy_breakdown()`, and a Power mode in the Architecture tab.

### GPU
- f16 and bf16 storage and packed arithmetic, correctly rounded; an original
  matrix unit (`tmac`, f16/bf16 with f32 accumulation and 8-bit with s32
  accumulation) and `dot4`. `matmul_matrix_unit.simt` is about 10 times
  faster than the tiled f32 kernel.
- Vector loads and stores (`.v2`, `.v4`), `popc`, `clz`, `brev`, `bfe`, `bfi`,
  `perm`, shuffle segments, `red`, named barriers, and SG-wide `sgreduce` /
  `sgscan`. OpenCL kernels can use the sub-group functions.
- A kernel profile: per-instruction executions and stalls, operations by
  precision, bytes per level and a roofline (`simpipe gpu --profile`, the GPU
  dashboard, Python). One GPU clock, `clock_ghz`, drives rates, energy and
  DRAM conversion.
- `l2_slices` and a crossbar (`xbar.*`); timed host-device copies, streams,
  events and concurrent kernels through launch plans (`simpipe gpu --plan`,
  Python `gpu.Plan`).
- A CPU program can drive the GPU in the same simulation through device
  system calls (`examples/hetero/simpipe_gpu.h`, `simpipe run PROG
  --gpu-preset X`); CPU and GPU share the DRAM and one clock.
- `memory_model = "relaxed"` (default `coherent`) shows stale L1 data
  without fences.
- Dirty L2 lines, atomics and `red` results included, are written back to
  DRAM when a launch ends, so DRAM write traffic counts a kernel's output
  (`l2_flush_lines`, `l2_flush_cycles`).
- Nine original OpenCL benchmark kernels in `examples/gpu/opencl/suite`,
  each verified against a CPU reference.

### Benchmarks
- Eight new self-checking CPU programs for both ISAs: `mem-stream`,
  `mem-chase`, `mem-spmv`, `mem-bfs`, `loop-matmul`, `loop-stencil2d`,
  `loop-lu`, `loop-trisolv`.

### Desktop app
- A Compare tab for two runs side by side with deltas and overlaid time
  series; JSON statistics export and PNG/SVG plot export; a remembered
  session with recent files; a Settings window with interface scale and the
  keyboard reference; keyboard navigation.
- The Architecture tab draws L3 slices and the interconnect, GPU L2 slices,
  the crossbar and matrix units, per-channel memory controllers, and counts
  only the traffic each wire really carries; its Power mode counts every
  energy component exactly once.

### Python and command line
- Python: stepped GPU launches (`Device.begin`), guest memory access
  (`read_mem`, `read_array`, symbols), periodic callbacks (`run_with`),
  notebook rendering of statistics, a complete typed `_core.pyi`, docstrings
  everywhere, and an example notebook.
- CLI: `simpipe completions <shell>` and a full manual page (`simpipe
  manpage`); `-` writes any output file to standard output; `gpu -c FILE`;
  `sweep --json`.

### Installers, CI and documentation
- Windows: a zip with the CLI, the desktop app and the examples, wheels, and
  `irm https://leondavi.github.io/simpipe/install.ps1 | iex`.
- Linux beyond Debian: portable tarballs; `install.sh` installs them on
  Fedora, Arch and others, or without root into `~/.local`.
- Every package ships the manual page, shell completions and the license
  notices of the Rust crates it contains.
- Prepared but off until enabled: PyPI publishing (trusted publishing), a
  container image on GHCR, a Homebrew formula and cask, and crates.io
  metadata.
- CI adds Windows, Python 3.9 to 3.15, minimum Rust version checks, a docs
  build with link checks, shellcheck, cargo-deny and coverage.
- New guide pages: multithreaded programs, CPU + GPU simulation, energy and
  power, extending simpipe, the code architecture, and Python and Rust API
  references. CONTRIBUTING, CODE_OF_CONDUCT and SECURITY files and issue
  templates.
- Preset descriptions and documentation no longer name commercial
  processors.

### Compatibility
- Default results are unchanged from v0.1.3 for every preset, except for
  programs that read the clock (CoreMark, Dhrystone), which now see
  simulated time. Older statistics JSON still loads.

## v0.1.3 (2026-12-24)

### One-command install
- `curl -fsSL https://leondavi.github.io/simpipe/install.sh | sh` installs
  the latest release on macOS (the app into Applications, the `simpipe`
  command into `/usr/local/bin`, with no Gatekeeper prompt) and on Debian,
  Ubuntu and other Debian-based Linux (the `.deb` through apt).
  `SIMPIPE_VERSION` pins a version.
- Bundled programs by name: `simpipe run coremark`, `simpipe run
  x86/coremark`, `simpipe run dep_chain.s`, `simpipe gpu vector_add.simt`
  and `sp.run("coremark", ...)` in Python find the bundled benchmarks,
  assembly programs and kernels when no such file exists in the current
  directory, and so do paths written from a checkout's root
  (`examples/bin/riscv/coremark`), so commands from the documentation work
  from any directory once simpipe is installed. An unknown name lists the
  bundled benchmarks.
  `simpipe_core::examples` finds the examples in a checkout, an installed copy
  or `SIMPIPE_HOME`.
- Python wheels for Linux (x86-64, ARM64) and macOS (universal2) are attached
  to the release: `pip install simpipe -f
  https://github.com/leondavi/simpipe/releases/expanded_assets/v0.1.3`.
- The README and the website lead with the one-line install; building from
  source comes last.

### Installers
- macOS: `simpipe-<version>-macos-universal.dmg` (drag `simpipe.app` into
  Applications) and `simpipe-<version>-macos-universal.pkg` (installs the app
  and links the CLI as `/usr/local/bin/simpipe`). One universal build for
  Apple silicon and Intel, macOS 11 or newer, with the CLI and the examples
  inside the app bundle. Signed ad hoc, not notarized: macOS asks to approve
  the app and the installer once (System Settings › Privacy & Security ›
  Open Anyway).
- Debian and Ubuntu: `simpipe_<version>-1_amd64.deb` and `_arm64.deb` install
  `simpipe` and `simpipe-ui` into `/usr/bin`, the examples into
  `/usr/share/simpipe/examples`, and a desktop entry with icons. Built on
  Ubuntu 22.04; they install on Ubuntu 22.04 and newer and Debian 12 and newer.
- `packaging/` holds the scripts (`macos/build.sh`, `linux/build-deb.sh`,
  `linux/docker-build.sh`), and a Packages workflow builds and attaches the
  installers to every version tag's release.
- The GUI finds the examples in installed locations too (the app bundle's
  `Contents/Resources` and `<prefix>/share/simpipe`). It now searches from its
  own executable before the current directory and only accepts a folder with
  `examples/bin`, so an unrelated `examples` folder where it was started is
  ignored. `SIMPIPE_HOME` points it at any folder that contains the examples.

### OpenCL
- Kernels compiled by clang 21 and newer (for example the system clang of
  Ubuntu 26.04) failed to load with "value %N used before its definition":
  these compilers emit `OpSpecConstantOp` for constant expressions they leave
  unfolded. The SPIR-V translator now evaluates spec constants at load time
  (bitcasts, integer arithmetic, shifts and conversions; an operation on
  undef stays undef).

### Build
- The crates now declare the Rust versions they need (`rust-version`):
  1.87 for the engine, the CLI and the Python package, 1.96 for the desktop
  app (egui 0.38). The documentation said 1.82, which recent dependencies
  and standard-library calls had already raised.
- Clean under clippy 1.101 (the CI toolchain), which flags a few new lints.

## v0.1.2 (2026-12-24)

### Architecture view (GUI)
- New **Architecture** tab in CPU and GPU mode: a top view of the simulated
  chip in which every block is coloured by how busy it is, live while the
  simulation runs. Blocks are placed like a floorplan and follow the
  configuration: decoder, rename and issue lanes, one column per functional
  unit, ROB and queue sizes, cores, hardware threads, L3, DRAM channels,
  compute units, SG schedulers or MIMD cores, pipelines and local-memory
  banks.
- CPU views: one core (out-of-order or in-order) with its caches and memory
  controller, and a chip view of all cores around the shared L3. GPU views:
  the device (compute-unit clusters around the L2, memory controllers on the
  edges) and one compute unit.
- Utilization is a fraction in [0, 1] for every block: occupancy over
  capacity for queues and windows, busy cycles over cycles for units,
  accesses over ports for caches, data-bus busy cycles for DRAM, issue-slot
  use for schedulers. *Live* shows the last 0.3 s, *Whole run* the averages.
  The heat palette goes from steel blue through teal, amber, orange and red
  to a dark red-brown, with luminance falling monotonically. Wires carry
  traffic-dependent flow; hover for exact numbers, click to pin a card.
- `SIMPIPE_UI_VIDEO_ARCH=tour.mp4` records a deterministic one-minute tour
  of the tab; screenshot mode captures it, and `SIMPIPE_UI_SHOTS_ONLY`,
  `SIMPIPE_UI_ARCH_VIEW`, `SIMPIPE_UI_PRESET`, `SIMPIPE_UI_GPU_PRESET` and
  `SIMPIPE_UI_SPEED` help with layout checks.

### Stepped GPU launches
- A GPU launch can be stepped: **Launch** is a split button (Launch, Pause,
  Resume) whose menu sets the **cycles per step** (1 to 100K), the speed,
  **Step one chunk** and **Restart with fresh buffers**; Space, S and R work
  in GPU mode. The GPU dashboard, the Architecture tab and the buffers update
  between steps.
- Core API: `Gpu::begin_launch` returns a `LaunchRun` with `step(cycles)`,
  `cycle()`, `stats()` (live statistics), `read_u32s` and `finish()`;
  `Gpu::launch` is a thin wrapper. A launch run in steps of any size gives
  exactly the statistics and buffers of one launch.

### Statistics
- New cumulative activity counters, exact under idle skipping: per core
  (`activity`): fetch, rename, issue and commit lane histograms, micro-ops
  fetched, renamed and issued, occupancy sums of the fetch buffer, ROB, IQ,
  load and store queues, store buffer and renamed registers, and the busy
  cycles of every functional unit; per cache `mshr_busy_cycles`; per GPU
  compute unit (`sm_activity`): busy cycles of every pipeline unit,
  local-memory bank busy cycles, memory requests and L1 activity; per
  timeline window the pipeline, local-memory and request activity, and a
  `mem_timeline` of L2 and DRAM counters. Existing statistics are unchanged
  and older JSON still loads; `flat()` (sweep CSV) leaves `activity` out.
- The GUI says CU, SG, WG and local memory throughout.

### Vendor-neutral GPU terminology
- Displayed text uses vendor-neutral, OpenCL-style names: Compute Unit (CU)
  for the streaming multiprocessor, Sub-Group (SG) for the warp, Work-Group
  (WG) for the thread block, and local memory for shared memory. Threads,
  lanes, grids, registers and the L1/L2 keep their names.
- The CLI launch summary, the `--model all` table, `simpipe presets`, error
  messages, Python docstrings, the guides and the website use the new terms;
  for example `SG-insts`, `limited by SGs, 4 WGs/CU` and `local bank conflicts`.
- The `occupancy_limiter` statistic reports `SGs`, `WGs`, `registers` or
  `local memory` (was `warps`, `blocks`, `registers`, `shared_memory`).
- `simpipe gpu` accepts `--wg` as an alias of `--block` (the WG size), and
  `simpipe-py gpu` does the same.
- Unchanged for compatibility: configuration keys (`num_sms`, `warp_size`,
  `max_warps_per_sm`, `max_blocks_per_sm`, `shared_mem_per_sm`, ...), JSON
  statistic field names (`warp_insts`, `blocks_per_sm`, `shared_bank_conflicts`,
  ...), Python attribute names, the `--grid`/`--block` flags and the `.simt`
  syntax (`%warpid`, `%warpsize`, `%ctaid`, `%ntid`, `.shared`, `ld.shared`, ...).

### Fixes
- `sim.roi_only`: after the region of interest the program now runs to its
  end, untimed, so the output printed after `simpipe_roi(0)` appears and the
  exit code is the program's (the run used to stop at the marker, report exit
  code 0 and drop the rest of the output). The statistics still cover only the
  region, and the host speed only its simulation.
- Python `Config.save()` writes TOML for a `.toml` path (JSON otherwise), so
  `save("x.toml")` and `Config.from_file("x.toml")` round-trip. New
  `Config.to_toml()`.
- TOML configurations keep removed cache levels: `simpipe config --toml` writes
  `l2 = false` / `l3 = false` (TOML has no null) and every TOML reader takes
  them as removed. A removed level used to vanish from the file and come back
  from the preset it was merged over.
- `simpipe sweep --param` no longer splits values at commas inside JSON, so
  objects such as prefetchers can be swept:
  `--param 'mem.l1d.prefetcher={"kind":"none"},{"kind":"stride","degree":4,"table":64}'`.
- `simpipe sweep` accepts program arguments after `--` and `--stdin`, `--env`,
  `--file` and `--mount`, as `run` does; Python `sp.sweep` takes `stdin=`,
  `env=` and `files=`.
- `maturin develop --release` produces an extension that imports on macOS:
  the Python extension is never stripped, which corrupted it ("mis-aligned
  LINKEDIT string pool"). The docs now use plain `maturin develop`, which was
  already optimized.
- Piping output into a command that stops reading early (`| head`) no longer
  panics with "failed printing to stdout: Broken pipe", for every subcommand;
  the run finishes and still writes its files.
- Program output is flushed before simpipe's messages, so it comes first also
  through a pipe; `simpipe-py run` printed the report first when stdout was
  piped.
- `simpipe exec` prints `exit code 0` instead of `exit code Some(0)` (and
  `none` when the program did not exit).
- Errors that name their instruction (unsupported or illegal instructions,
  memory faults) no longer repeat its pc.

### Guest memory protection
- New `sim.strict_memory` (default off): stop with an error naming the pc and
  address at a load or store to a page the program never mapped (outside its
  ELF segments, stack, heap and mmaps), such as a null pointer. Off, such
  loads read zero as before. Every bundled benchmark runs with it on; bundled
  assembly examples that use fixed addresses (`pointer_chase.s`, `mlp.s`) need
  it off, hence the default.
- New `sim.max_guest_mem_mb` (default 8192, 0 = no limit): a program whose
  written memory exceeds the limit stops with an error instead of exhausting
  the host's memory. `simpipe exec` and Python's `execute` apply the default.

### Version
- `simpipe --version` adds the short source revision, and `-dirty` for
  uncommitted changes, when built from a git checkout that is not exactly the
  release tag: `simpipe 0.1.1 (414d517)`. A release build prints
  `simpipe 0.1.1`. `simpipe.__version__` stays the package version.

## v0.1.1 (2026-12-24)

### Results and statistics
- JSON statistics end with a `meta` block: simulator version, source revision,
  command line, program file names and SHA-256 digests, and the complete
  configuration with its SHA-256. It holds nothing host-dependent.
- A guest program sees its file name, without directories, as `argv[0]` in the
  CLI and Python API (as in the GUI), so results no longer depend on the
  directory a program is run from.
- Multi-core runs:
  - the MPKI of a private cache is per instruction of its own core;
  - `sweep` miss-rate and branch-MPKI columns cover every core (CLI, Python, GUI);
  - the GUI dashboard and status bar combine all cores consistently.
- Top-down `retiring` no longer counts micro-ops still in flight when a run
  stops at `--max-cycles` or is inspected live.
- SMARTS sampling: the default detailed warm-up per unit rises from 2000 to 5000
  instructions; a warm-up below 2000 prints a bias warning. The sampled JSON
  records `detail_warmup_insts`.
- `sim.roi_only` stops with an error when the program never reaches a
  region-of-interest marker.

### Command line
- `simpipe config` resolves a `-c` file and `-s` overrides; `-p` is accepted.
- A `-c` file without a `preset` applies over `--preset`.
- `trace` honours every configuration option.
- Guest exit statuses are truncated like Linux (`exit(-1)` gives 255, not 0).
- Sweep CSV fields with commas or quotes are quoted.
- The `gpu --model all` table reads barrier stalls correctly and adds memory
  back-pressure.
- Clearer errors for text files that are not assembly and for bad buffer
  counts.
- Window, queue and buffer sizes are limited to 65536 entries, the BTB to
  2^20 entries, the level-0 BTB to 4096 and the TAGE history to 65536 bits: a
  mistyped size fails validation instead of exhausting host memory.

### Python
- Type stubs for `simpipe._core`.
- `Stats.level_miss_rate()` and `Stats.branch_mpki()`.

### Memory system
- DRAM controller (`mem.dram`, also the GPU's):
  - FR-FCFS-Cap scheduling (`scheduler`, `frfcfs_cap`): row hits are served
    ahead of an older request to another row of the bank. GPU streaming
    bandwidth no longer depends on the problem size (four streams 256 KiB
    apart: 17.6 B/cycle at N = 2^19 before, 38.6 now; 37 to 42 at 2^21).
  - Activates meet tRRD and tFAW exactly whatever the booking order. The
    previous model could exceed the tFAW limit under heavy random load
    (8 B/cycle against a 2.8 B/cycle bound for `mlp.s` on four cores).
  - All-bank refresh (`t_refi`, `t_rfc`) and read/write turnarounds
    (`t_wtr`, `t_rtw`), with DDR4-3200 defaults for the CPU and GDDR-class
    defaults for the GPU.
  - Page policies `open`, `closed` and `timeout` (`page_policy`,
    `page_timeout`; default `timeout`, 160 ns on the CPU).
  - Address mappings `linear`, `bank_hash` and `wide` (`mapping`, default
    `wide`): power-of-two strides spread over every channel.
  - Write mode as in Ramulator: entered at the high watermark or when no read
    waits.
  - New statistics: `reordered_hits`, `turnarounds`, `refresh_delays`.
  - Validated against a cycle-by-cycle reference controller.
- Caches:
  - The next-line prefetcher is throttled by its accuracy
    (`prefetch_throttle`, default on): useless prefetches such as the L2's
    on `pointer_chase.s` drop by 90%.
  - New statistics: `writeback_misses`, `upper_prefetch_hits` (a lower
    level's prefetch first used by an upper level's prefetch).
- `mem.phys_alloc = "random_4k"` places each 4 KiB page on a pseudo-random
  frame (default `identity`).
- Result changes: memory-bound programs change by up to about +/-30% on the
  CPU (STREAM-like kernels faster on `ooo-large`, slower on in-order cores
  because of refresh and turnarounds) and up to 2x on GPU streaming kernels.

### Calibration
- `ooo-medium` and `ooo-large` now have a 4- and 5-cycle load-to-use latency
  (L1D hit 3 and 4 cycles, store-to-load forwarding no slower than an L1D hit),
  matching their Cortex-A76 and modern big-core classes. CoreMark IPC rises by
  about 6-8% on `ooo-medium` and 8-10% on `ooo-large`.
- Branch misprediction cost per core class: a mispredicted branch's successor
  is fetched 10 cycles after it on `ooo-small` (Silvermont), 11 on
  `ooo-medium` (Cortex-A76) and 17 on `ooo-large` (Golden Cove; 10-cycle
  frontend). In-order cores lose 2 fetch cycles on `inorder-scalar` (classic
  5-stage) and 6 on `inorder-dual` (Cortex-A55 / SiFive U74).
- Two-level BTB timing (`bpred.btb_l0_entries`, `bpred.btb_bubble`): taken
  branches outside a small zero-bubble level-0 BTB cost a fetch bubble.
  Presets follow published measurements (`ooo-small` 32/2, `ooo-medium` 16/1,
  `ooo-large` 128/1, `inorder-dual` 48/2); `inorder-scalar` and `ideal` stay
  bubble-free.
- One integer and one FP divider per core, in their own pools: a divide no
  longer blocks the multiplier or an FP unit, and wide cores no longer get a
  divider per multiplier. Functional-unit operations take an optional issue
  `interval` (partially pipelined units); `ooo-large` uses Golden Cove divider
  timings.
- Branch predictors train at commit by default (`bpred.update_at`), with the
  table indices of their prediction.
- Combined effect on the bundled CoreMark, Dhrystone and Embench binaries
  (geometric-mean IPC, RISC-V / x86): `ooo-small` -3.2% / -2.8%, `ooo-medium`
  -4.1% / -4.2%, `ooo-large` -3.1% / -1.7%, `inorder-dual` -2.1% / -1.7%,
  `inorder-scalar` +0.9% / +0.8%, `ideal` 0% / +0.5% (macro-fusion),
  `simpipe-mt` +0.1% / 0%. Committed instructions and exit codes are
  unchanged.

### GPU
- Execution models: `exec_model = simt | its | mimd` (lockstep SIMT, Volta-style
  independent thread scheduling, or one scalar context per thread), with CLI
  (`simpipe gpu --model all`), Python and GUI support.
- Timing:
  - memory back-pressure (`mem_throttle` stall reason);
  - per-SM shared-memory banks;
  - per-address atomic serialization within a sector;
  - exact event skipping;
  - the two-level scheduler no longer deadlocks at barriers.
- New options: `atomic_unit`, `warm_caches`. Faster memory-bound and lightly loaded launches.
- Functional fixes:
  - OpenCL integer index products, unordered comparisons, `round`, `pow`, `fmod`, saturating and rounding conversions, narrow integer built-ins, `clz`/`ctz`/`popcount`;
  - portable SFU results and canonical NaNs;
  - stricter assembler;
  - Python buffer and argument checks;
  - buffers are separated by 256 unmapped guard bytes, so an access just past
    the end of a buffer is reported as out of bounds instead of landing in the
    next buffer (buffer addresses after the first one change, and with them
    the timing of multi-buffer launches);
  - running out of device memory is an error (`Gpu::try_alloc`) instead of a
    panic, which from Python also left the device unusable;
  - configurations with huge fields are rejected instead of overflowing, and
    `occupancy` rejects invalid block sizes;
  - `atomic_insts` no longer counts atomics with no active lane.

### CPU and ISA
- x86-64:
  - load/store micro-ops now carry the address read before the destination register is written;
  - complete micro-op dependencies (partial registers, cmpxchg, syscall, cpuid);
  - decoder edge cases;
  - GOT relocations in relocatable objects;
  - the x87 FPU, exact (80-bit soft-float with rounding and precision
    control, every exception flag, C1, x87 NaN rules), with `fxsave`/`fxrstor`:
    musl's `printf("%f")`, `strtod`/`strtold`, C++ stream formatting and
    `long double` code now run; ST(i) operands are renamed at decode and
    `fxch` is eliminated. The transcendentals (`fsin`, `fyl2x`, `f2xm1`...)
    are not modelled;
  - SSE floating point honours every MXCSR mode (rounding control, FTZ, DAZ,
    exception flags and masks), so `fenv.h` works; unmasked exceptions stop
    with `#XM`/`#MF`;
  - `comiss`/`comisd` signal invalid on quiet NaNs, `ucomis*` do not;
  - `sqrtsd`/`sqrtss` of a negative denormal raise only invalid;
  - `fxsave` leaves bytes 464..511 of its area alone, and the register stores
    of `fxsave` and `fnsave` depend on the registers they save.
- RISC-V:
  - exact directed-rounding FP addition near the top of the range;
  - assembler fixes (expression precedence, numeric local labels, `.align` padding, operand range checks);
  - `.equ`/`.set` of a label gives its address; `li` of a label is an error
    (use `la`) instead of silently dropping the following instructions;
  - `getcwd`;
  - `ecall` writes `a0`.
- Out-of-order core: x86 macro-fusion of a flag-setting ALU instruction with
  the following conditional branch (`ooo.macro_fusion`).
- Branch prediction: per-thread return address stacks; direct-mapped tables
  fold the upper PC bits into their index, so 4-byte aligned code uses every
  entry.
- In-order cores:
  - `coarse` thread policy: `switch_quantum` and `switch_penalty`;
  - decode-time branch redirects count as frontend-bound, not bad speculation;
  - loads forward from the store buffer, and fences and atomics drain it;
  - `--max-insts` is exact per thread;
  - hardware threads have private address spaces in the shared caches.
- At most 256 cores and 256 hardware threads.

### Linux emulation
- A read-only guest file system: `--file GUEST=HOST` and `--mount GUEST=HOST`
  (Python `files=`), snapshotted before the run, plus `/dev/null`,
  `/dev/zero` and a deterministic `/dev/urandom`.
- A descriptor table: `dup`, `dup2`/`dup3`, `fcntl(F_DUPFD)`, and `EBADF` for
  descriptors that are not open.
- Signal actions and the signal mask are kept and reported. A signal whose
  default action terminates ends the program with exit code 128 + signal
  (`abort()` exits with 134); delivery to a handler stops the simulation.
- Sleeping advances the wall clocks; `clock_getres`, `sched_getaffinity`,
  `MADV_DONTNEED` zero-fill; invalid clock ids are rejected.
- Every path has its own inode number (`stat`, `statx`, `getdents64` agree),
  so `nftw` walks mounted directories; `ENOTDIR` and `EEXIST` (`O_EXCL`) as on
  Linux.
- `rt_sigpending`; per-resource limits (`RLIMIT_NOFILE` 1024, `RLIMIT_STACK`
  8 MiB, the others unlimited); `mmap` fails with `ENOMEM` before reaching the
  stack; very long sleeps saturate the clocks.
- The auxiliary vector adds `AT_HWCAP`, `AT_CLKTCK`, `AT_SECURE` and
  `AT_EXECFN`. Every program's startup runs 32 more instructions, which moves
  the bundled benchmarks' cycle counts by at most 0.25%.

### Pipeline view
- Truthful records for squashed micro-ops, cycle-0 fetches and branch resolve cycles.
- Kanata export in fetch order.
- An instruction filter with Hide and Dim modes.
- The memory hierarchy is drawn per core.
- Fixed-width numbers in the status banner.

## v0.1.0 (2026-12-23)

First public release of simpipe as a Rust engine with a Python API and a
native GUI. It succeeds the original Python pipeline model (kept in
`src_py/legacy`).

### Simulation
- Execution-driven CPU simulation of static Linux binaries:
  - RISC-V RV64GC with Zba, Zbb and Zicond; exact floating-point rounding and flags.
  - x86-64 with micro-op cracking, SSE2, atomic `lock` operations and fences.
  - A built-in RISC-V assembler and disassembler.
- Out-of-order cores (presets `ooo-small`, `ooo-medium`, `ooo-large`, `ideal`):
  - event-driven wakeup and a ring ROB;
  - an LSQ with store-to-load forwarding (from the store queue and the store buffer);
  - store-set memory dependence prediction;
  - configurable store-buffer drain width;
  - top-down accounting.
- In-order and multithreaded cores (`inorder-scalar`, `inorder-dual`, `simpipe-mt`):
  - RR, EVENT, COARSE and ICOUNT thread policies;
  - a store buffer;
  - calibrated load-to-use latency.
- Branch prediction: TAGE, gshare, tournament and bimodal, with BTB, RAS and indirect predictor.
- Memory hierarchy:
  - L1I/L1D/L2/L3 caches with MSHRs and replacement policies;
  - next-line and stride prefetchers behind a prefetch queue;
  - a banked DRAM model with time-ordered activates (tRRD/tFAW) and per-channel write batching.
- An open SIMT GPU model:
  - a warp-based ISA with automatic reconvergence and LRR/GTO/two-level schedulers;
  - sectored caches, shared-memory bank conflicts and atomics;
  - occupancy limits, a CTA dispatch rate and kernel launch overhead.
- OpenCL C kernels run on the GPU through an SPIR-V front end (open-source clang, no vendor tools).
- SMARTS sampling, warm-up and fast-forward, Kanata pipeline traces, and gem5 trace replay of the original model.

### Performance
- Reservation calendars with a moving floor and interval bookings: memory-bound runs are about 15x faster.
- Per-core idle skipping and allocation-free hot paths.
- GPU SMs simulate on several host threads (`simpipe gpu -t N`).
- `simpipe sweep -j N` runs programs and configurations in parallel; the Python API releases the GIL.
- Results are bit-identical for any host thread count.

### Interfaces
- CLI: `run`, `exec`, `trace`, `sweep`, `asm`, `disasm`, `gpu`, `opencl`, `presets`, `config`.
- Python: `import simpipe` (presets, overrides, stepping, statistics, sweeps, GPU and OpenCL kernels).
- Native GUI:
  - a live pipeline diagram with an instruction filter, cycle or instruction stepping, and a top-down dashboard;
  - per-core memory hierarchy, code hot spots, registers and parameter sweeps;
  - an import wizard and GPU views.
- Strict configuration validation with clear errors (unknown keys, impossible values).

### Validation
- Analytic timing tests for widths, latencies, window limits, branch costs, memory ordering and DRAM behavior.
- Self-checks of all 38 bundled benchmarks (CoreMark, Dhrystone, Embench-IoT) on both ISAs.
- Determinism tests across host thread counts and idle skipping.

### Known limitations
See "Limitations" in the README and "Known simplifications" in the GPU README. Notable ones:
- correct-path-only execution;
- zero-bubble taken branches on BTB hits;
- no x87, pthreads or file I/O in the Linux emulation;
- a single unsliced GPU L2 without an interconnect model.
