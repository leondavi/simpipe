# Changelog

## v0.1.9 (2026-12-27)

This release makes the GPU views follow launch plans, sets up OpenCL
support on demand, and corrects the memory system. The Cores tab now shows
the compute units of every launch of a plan, live, and a launch shorter
than a step shows its work instead of empty CUs. Opening an OpenCL C kernel
without a compiler offers to install one, from the app, the command line or
the installers. Stores that merged into a replaced line are written back,
DRAM write recovery and column timing follow the device rules (checked by a
new DRAM timing checker in the tests), and GPU CUs take turns at the memory
system. The command line checks its outputs before a run, sampling measures
every unit exactly, and conservative memory dependence runs up to 15%
faster. Some results change on purpose: see "Results that change".

### New
- **The GPU Cores tab during launch plans.** A program that runs a launch
  plan (such as Reduction, Prefix sum or LU decomposition from the catalog)
  showed "No launch yet", or waited for ever on "Starting the launch", in
  the Cores tab, because the plan's live snapshots carried no compute
  units. The tab now shows the CUs, WGs and SGs of the launch running, live
  and with the same detail as a single launch, under a plan bar that names
  it ("Launch 4 of 10: lud_diagonal"), shows a strip of the plan's launches
  (done, running, queued) and offers a picker to inspect a finished
  launch's final state. Between launches it says what the plan is doing
  ("Copying buffers (stream 0)", the copies in flight and the next launch);
  Step advances the plan and the view follows; at the end it shows the last
  launch's final state, with the last live view as for a single launch. The
  final states of the last 64 launches of a plan are kept.
- **The other GPU views follow the plan.** The GPU Dashboard, the top bar,
  the status bar and the Architecture tab's live activity follow the launch
  running instead of staying on the launch of the kernel the Kernel tab
  shows (the Dashboard's "Follow the plan" chip returns to following after
  a launch is picked); the Launch tab shows where each command stands; the
  Kernel tab marks the live SGs only on a launch of the kernel it lists and
  names the launch running; the status bar's progress counts the plan's
  cycles; and the "first issue" step no longer appears for plans, whose
  launches start when their streams reach them.
- **OpenCL support, set up on demand.** OpenCL C kernels need a clang with
  the SPIR-V backend. Opening a `.cl` kernel without one (the PROGRAM menu,
  Home, File > Open, Your programs, the import wizard) now shows a sheet
  instead of an error: **Install OpenCL support** sets up the open-source
  `ziglang` package (0.17.1; about 100 MB to download, 400 MB on disk) in a
  private Python environment in the simpipe home, with the same guided
  steps, progress, cancel and failure help as Python components, then opens
  and launches the kernel; **I'll install it myself** shows the commands to
  copy and how to point simpipe at the result. A new **Settings > OpenCL
  support** section has the switch (it asks first; declining leaves it off
  with a notice), the compiler's status with Repair and Remove, and **Use a
  compiler you have**. When `SIMPIPE_CLANG` is set or simpipe finds ziglang
  or a SPIR-V capable clang by itself, the switch reads on, marked *Found*.
- **`simpipe opencl enable|status|disable`.** The command line sets up,
  shows and removes the same environment (`enable --use PATH` records a
  compiler you already have). The compiler search uses it after
  `SIMPIPE_CLANG` and before the compilers found on `PATH`, from the
  command line, Python and the app, and notices a compiler set up while a
  process runs.
- **`--with-opencl` for the installers** (`-WithOpenCL`, or
  `SIMPIPE_WITH_OPENCL=1`): off by default, so the default install is
  unchanged. The uninstallers remove the environment too.
- **Plan engine API.** `PlanRun` gains `cores_snapshots` (the compute units
  of every launch running, with each launch's own L1 counters),
  `keep_final_cores` / `take_final_cores` (the final compute units of each
  launch as it finishes; off by default), `stop_at_first_issue` and
  `command_states`. None of them changes a plan's results.

### Results that change
Results differ from v0.1.8 where these models changed:
- **A store merging into a miss whose line was already replaced is
  written back.** A miss installs its line at once, so a later fill of the
  set can replace it while its data is still in flight. A store that then
  merged into the miss found no line to mark dirty, and its data was never
  written back. The line, as the fill brings it and the merged stores
  write it, is now written back to the next level when the data arrives,
  once per miss while that level keeps it dirty. A GPU atomic whose L2 line
  is gone writes its sector to DRAM the same way. Write-backs, writes at
  the next levels and DRAM write traffic and energy rise where this
  happens; cycles move only where the extra write-backs meet contention.
  RISC-V loop-stencil2d on `ooo-medium` (5M instructions) writes back
  13,458 L1D lines instead of 13,021, in the same cycles. x86 par-stream on
  `ooo-small` with 4 cores writes back 30,709 L1D lines instead of 24,655
  and takes 2.5% more cycles.
- **DRAM: write recovery counts from the end of the data on the bus.** A
  busy bus can deliver write data later than CWL plus the burst after its
  column. The precharge after a write (tWR), the precharge before a
  refresh and reads booked after the write now count from the actual end
  of the data. A read booked before such a write keeps its slot, as it was
  already answered; the DRAM timing checker in the tests reports these
  reads separately.
- **DRAM: column slots always settle.** The search for a column slot
  (bank and bank-group spacing, read/write turnaround) gave up after 64
  rounds and could return a slot it had not checked: two columns in one
  bank in one cycle, and tCCD_L, tRTW and tWTR violations on `ddr4-3200`
  and `ddr5-6400` under heavy load. It now runs until no constraint moves
  the slot, which always ends.
- **DRAM: row hits stay hits while their bank is booked far ahead.** Since
  v0.1.8, a request to a bank booked more than 4,096 cycles ahead is served
  in an idle stretch before those bookings. That service ran first and
  turned a request whose row was open on arrival into a conflict: a
  precharge and an activate of the same row, 164 cycles of latency instead
  of 80. Such a request now joins the open row.
- **DRAM: requests no longer queue behind a bank's far bookings.** The
  idle-stretch service looked only between two remembered row activations
  of the bank. When the only one left was the far booking, earlier
  requests waited behind it. With few MSHRs, those waits pushed bookings
  further ahead, and the delays fed on themselves: `par-stream` on
  `ooo-large` with 8 cores of 8 threads, `mem.l2.mshrs = 1` and
  `mem.l3.mshrs = 2` (with 600 physical registers of each kind and a
  2-entry issue queue) stopped with "deadlock: no instruction committed for
  1000000 cycles" (in v0.1.7 too). The stretch before the oldest
  remembered activation is now used as well. That run now completes
  200,000 instructions in 1,462,882 cycles; its average DRAM read latency
  is 615 cycles instead of about 17,000.
- **GPU: the CU whose memory requests go first rotates every cycle.** The
  CUs' memory requests of each cycle were made in CU order, so CU 0 always
  won a contended crossbar port, L2 port or MSHR. With 4 CUs, 4 L2 slices
  and 8-byte ports, a streaming kernel's CUs finished at 64,492, 65,020,
  65,932 and 66,124 cycles, in CU order. The first CU is now `cycle % CUs`
  (deterministic, independent of host threads): the same run finishes at
  66,088, 66,073, 65,129 and 66,505 cycles (66,706 in all instead of
  66,325).
- **How much the memory changes move results.** Each bundled program was
  run on every CPU preset on both ISAs (400,000 instructions; the
  multithreaded ones on 4 cores), and each GPU plan and kernel on every GPU
  preset. 616 of the 777 runs give the same statistics as in v0.1.8.
  - 111 CPU runs write back more lines. 13 of them also change cycles, by
    -1.0% to +2.5%.
  - 10 more multithreaded CPU runs change cycles through DRAM timing, by
    -4.7% (x86 par-workqueue on `ooo-small`) to +0.5%.
  - 15 CPU runs change only cache or coherence counters.
  - 18 GPU runs change cycles, by -1.6% to +2.0%, and 7 change only DRAM or
    occupancy statistics.
- **In-order line buffer under `--multithreaded`.** The fetch line buffer
  is shared by a core's hardware threads, and threads of one process share
  an address space, so a thread could read a line another thread's L1I
  miss was still bringing in, at the hit latency. It now waits for that
  miss, as it would merging into the L1I's MSHR. Only multithreaded runs on
  in-order cores with more than one hardware thread change: RISC-V
  mt-pthreads on `inorder-dual` with 2 threads takes 3,773,835 cycles
  instead of 3,771,258, as in v0.1.7. Other such runs move by up to 2.4%
  either way, as the threads interleave differently (x86 par-firsttouch on
  `inorder-scalar` with 2 threads takes 2.4% fewer cycles). Single-threaded
  and multi-program runs are unchanged.
- **Sampling measures every unit whole, and only the unit.** The detailed
  warm-up before each sampled unit ended at the next 64-cycle step after
  its last instruction committed, so each unit lost the instructions
  committed in between, and units shorter than a step's commits were
  dropped: `--sample 100:5100 --max-insts 200000` on `ooo-medium` CoreMark
  kept 7 of 39 units, averaging 83 instructions each. A unit also ran
  until the pipeline had drained, which on in-order cores (which count
  instructions at issue) added the pipeline depth to every unit: CPI came
  out 3% high with 100-instruction units. The warm-up and the unit now end
  at the exact cycle their last instruction is counted: every planned unit
  is kept and measures its instructions, and over 2 million instructions of
  CoreMark the estimate holds the full run's CPI within its confidence
  interval on `ooo-medium`, `ooo-large` and `inorder-scalar` for units of
  100 to 10,000 instructions. With the default 10,000-instruction units
  estimates change slightly: the kernel suite with `--sample 10000:200000`
  gives IPC 1.2908 instead of 1.2900 (1.2911 in full detail). The guide's
  sampling figures are updated, and it now explains how units are counted.
- **Sampling reports a raised unit or interval.** A unit below 100
  instructions, or an interval shorter than the unit plus the detailed
  warm-up, was raised to that minimum without a word (`--sample 100:1000`
  ran as `100:5100`). The report and `-q` now warn, Python raises a
  `RuntimeWarning`, and the JSON keeps the values asked for as
  `requested_unit_insts` and `requested_interval_insts` next to the
  `unit_insts` and `interval_insts` used.
- **Correction to v0.1.8's in-order line buffer entry.** "Cycles and misses
  are unchanged" holds only while the L1I keeps the code. Reads from the
  line buffer don't refresh the line's place in the L1I's LRU order (as on
  the out-of-order core and in hardware line buffers), and next-line
  prefetch fills then reorder it, so configurations whose code doesn't fit
  in a small L1I can change slightly: x86 embench-slre on `inorder-scalar`
  with `mem.l1i.size_kb = 1` takes 1.5% more cycles than in v0.1.7. The
  presets with the bundled programs are unaffected.

### Desktop app
- **Launches shorter than a step show their WGs and SGs.** The first
  snapshot of a launch came before its first WG was dispatched and none was
  taken when a step ended the launch, so a launch shorter than one step
  (vector_add on one WG takes 709 cycles; a step is 1,000) only ever showed
  empty CUs. The worker now takes a view where a launch first issues
  whenever a step crosses that cycle (for every launch of a plan too, which
  `PlanRun::stop_at_first_issue` makes a step end at), and a launch that
  ended opens on its last live view instead of the drained final state
  (the Final state / Last live view switch is still there).
- **SG states in Cores snapshots with shared pipelines.** With fewer units
  of a pipeline than schedulers, the snapshot's issue checks took the free
  units for the SGs checked first, so only as many SGs as free units showed
  Ready and the others showed a pipeline stall with no end. Each SG is now
  judged on the units as the cycle starts. Display only: results and timing
  are unchanged (a test steps a launch with a snapshot every cycle and
  compares it with a straight run).
- **A clearer message without an OpenCL compiler.** The error explains why
  a compiler is needed and gives both ways to get one (`simpipe opencl
  enable`, or the commands to install ziglang yourself); the command line,
  Python's `simpipe.gpu` and the app show the same text.

### Command line and Python
- **Output paths are checked before anything runs.** Every file and
  directory a command writes (`--json`, `--csv`, `--kanata`, `--out-dir`,
  `--bbv`, `checkpoint -o`, `arch figure -o`, for `run`, `sweep`, `trace`,
  `exec`, `checkpoint`, `simpoint`, `gpu`, `arch figure` and `legacy`) is
  checked first: a folder that does not exist, a folder that cannot be
  written or a directory given as a file stops the command at once with
  exit code 2, instead of failing after a long run or sweep. A write that
  still fails after the run no longer loses the other outputs: they are all
  written, then the error names each output that failed.
- **`simpipe disasm` streams its listing and stops at the end of the
  code.** `-n` no longer buffers every line, nor lists past the code
  section it starts in (a large `-n` filled gigabytes of memory with
  `.half 0x0000` lines); a note on standard error says where the code ends,
  and `-n` lists at most 1048576 instructions.
- **`simpipe-py` reads configurations as `simpipe` does.** `-c` takes every
  JSON or TOML file the Rust command line takes, including TOML that
  removes a cache level (`l2 = false`), and architecture names from the
  library and your architectures folder; a GPU configuration is refused
  with the command that runs it. `sweep --param` splits values at the
  commas outside JSON objects, arrays and strings, so a prefetcher sweep
  with JSON values runs one point per value, and an empty value, a missing
  name, a parameter given twice or an unknown parameter is refused before
  anything runs. `run --json -` writes the statistics to standard output
  (program output moves to standard error) instead of a file named `-`.
  Error messages drop Python's quotes, `-s KEY` without `=` says so, and
  the error column of a sweep is empty for runs that worked.
- **Clearer refusals.** `sweep`, `trace` and `simpoint` on an architecture
  with Python components say that these commands do not run Python
  components and point to `simpipe run` or the Python API (the advice to
  turn on Python mode could not help). A GPU configuration file given to
  `run -c` (or a CPU file to `gpu -c`) is named as such, with the command
  that runs it, instead of a 2 KB list of unknown keys. A GPU preset given
  to `-p` or `config`, a CPU preset given to `gpu -p` or `config --gpu`,
  and an architecture name given to `-p` get a hint that names the right
  option; an unknown preset lists the presets of its kind.
- **Options that were silently ignored are refused:** `gpu --plan` with
  `KERNEL`, `--kernel`, `--grid`, `--block` or `--listing`; `arch figure`
  of a GPU architecture with `-p`; `config --energy-table --toml`; and
  `-j 0` for `sweep`, `simpoint` and `legacy regression`.
- **Launch plans take their kernels from their own examples tree.** A
  bundled plan names kernels of `examples/gpu` (`vector_add.simt`,
  `saxpy.simt`) that are not next to the plan, so they were looked up in
  the current directory and the examples root first. Run from another
  simpipe checkout, `overlap.toml` and `serial.toml` took that version's
  `saxpy.simt`, whose parameters come in another order, and stopped with an
  out-of-bounds access (in v0.1.8 too). A plan's kernels now come from the
  examples tree that holds the plan before those places, on the command
  line, in Python and in the app.
- `arch figure -o -` writes the SVG to standard output instead of a file
  named `-`.
- `run --profile 0` lists every PC, as `gpu --profile 0` does (it printed
  an empty table).
- `legacy regression --json` rows carry `schema_version`, like every other
  JSON result.
- The manual page no longer has 18 empty `COMMAND: help` sections. Help
  texts name their values (`<N>`, `<FILE>`, `<PRESET>`, `<X[,Y[,Z]]>`)
  instead of generic names such as `<MAX_INSTS>`, `--scalar` describes the
  forms it takes and how it binds, and two outputs on standard output are
  reported as "cannot both write". A heterogeneous configuration's GPU
  error no longer repeats `config error:`.

### Memory system
- **The LRU clock no longer wraps into wrong victims.** The LRU recency
  clock ticks once per touch of any line of the cache. After 2^32 touches
  it wrapped, and a line left untouched that long looked like the newest.
  The stamps are now rebased before the clock wraps. Runs that never reach
  2^32 touches are unchanged.
- **128-byte stores keep their byte mask.** A store of exactly 128 bytes
  was treated as a whole-line store. That is wrong for longer lines and
  for unaligned stores.
- **`write_miss = "validate"` needs `line_bytes` of at most 128.** A
  write-validate level tracks the valid bytes of each line in a 128-bit
  mask, and longer lines lost theirs on eviction. Such configurations are
  now rejected with a message that names the limit and the other
  policies.

### Tests and CI
- **A DRAM timing checker.** It rebuilds every command of a bank and
  channel and checks them against the device rules: tRCD, tRC, tRRD and
  tRRD_L, tFAW, tCCD and tCCD_L, tRTW, tWTR and tWTR_L, tWR, tRTP,
  refreshes and open rows. It finds no violation over every DRAM and GPU
  preset under random, streaming and row-conflict traffic, in simulated
  CPU programs and GPU kernels. Two effects of answering requests when
  they are booked are reported separately.
- App tests step launch plans through the Cores tab (each launch shows its
  CUs, the views fit and never overlap, a step stops where each launch
  first issues), and start the catalog's OpenCL entries without a compiler
  to check that they offer the setup sheet.

### Docs
- The OpenCL chapter, the desktop app guide, the command-line reference,
  the quick start and the FAQ describe OpenCL support and its setup; the
  desktop app guide describes the Cores tab during launch plans.
- `--allow-python` is listed for `run` and `gpu`, the only commands that
  take it (not for `exec` or the shared configuration options).
- Output samples and measured tables are updated to this release, and
  the website and the guide have screenshots of the Cores tab during a
  plan and of OpenCL support.

### Performance
Host instructions, results unchanged unless listed above:
- **Conservative memory dependence:** with `ooo.mem_dep = "conservative"`
  a waiting load only needs the oldest unissued store of its thread, so the
  out-of-order core gathers that one store instead of every unissued store
  in the store queue, with identical results. RISC-V mach-radix on
  `ooo-large` takes 14.6% fewer host instructions than in v0.1.8 (21% with
  a 1024-entry store queue), server-16c-mesh par-matmul 8.5% fewer.
- **Cost of the corrections.** Host instructions against v0.1.8 (median
  of 3 runs; the GPU runs use one host thread): +0.2% to +0.4% on CPU runs
  (CoreMark on `ooo-medium`, `ooo-large` and `inorder-scalar`, mt-psum on
  4 cores, par-stream on 8 cores, server-16c-mesh), from the cache
  corrections (the LRU clock, merged-store write-backs); +0.7% and +0.5% on a
  4M-element vector_add on `research-medium` and `edu-small` and +0.2% on
  matmul_tiled on `research-large`, mostly because the corrected DRAM
  timing and CU order change the simulated schedule (vector_add on
  `research-medium` simulates 0.5% more cycles). Peak memory is unchanged.

## v0.1.8 (2026-12-26)

This release is about stability, accuracy and speed. Every program the
desktop app lists now starts with one click, launch plans run whole in the
app, and the GPU assembly language speaks simpipe's own vendor-neutral
terms (the older spellings still work). The app gains a full-height
Console, an Events tab and a Settings window that sets up Python
components step by step. Several CPU, GPU and memory models were corrected
(see "Results that change"), and simulation got faster across the board:
GPU kernels under ITS and MIMD take 13 to 41% fewer host instructions,
CPU runs 1 to 21% fewer, and release packages are built with
profile-guided optimization.

### New
- **Vendor-neutral GPU assembly names (old spellings still accepted).** The
  `.simt` language now spells its names in simpipe's own terms: special
  registers `%lid %wgsize %wgid %nwg %lane %sgid %sgsize %cuid` (and the new
  `%gid`, the global index `%wgid * %wgsize + %lid`, read with one `mov`),
  and instructions `cmp`, `sel`, `mad`, `ld.arg`, `.local` (state space and
  directive), `barrier.wait`, `barrier.arrive`, `fence`, `atom.noret`,
  `sgvote`, `sgshuffle`, `exp2`, `log2`, `popcount` and `bitrev`. Every older
  spelling (`%tid`, `%ctaid`, `setp`, `selp`, `mad.lo`, `ld.param`,
  `.shared`, `bar.sync`, `membar`, `red`, `vote`, `shfl`, `ex2`, ...) is
  still accepted, with no warning, and assembles to exactly the same
  program. Listings, the profile, the app's Kernel tab, error messages and
  the OpenCL/SPIR-V translator show the new names. Semantics, timing and
  results are unchanged. The mapping is in the guide's
  [legacy spellings table](https://leondavi.github.io/simpipe/guide/gpu-simt.html#legacy-spellings)
  and `examples/gpu/README.md`; the examples, the translated third-party
  kernels and the docs use the new names.
- **Desktop app: a full-height Console.** The program's output fills the
  tab: standard error is marked in the gutter, lines are numbered, long
  lines can wrap, and a multithreaded program's lines name the thread that
  wrote them. The view follows new output until you scroll up, then keeps
  still and offers *Jump to latest* (End follows again). Search highlights,
  counts and steps through matches; lines can be selected, copied and
  saved; the footer names the program's standard input. The Console keeps
  the latest 200,000 lines (it kept 1 MiB) and lays out only the rows on
  screen, so a program that prints a million lines stays smooth. What
  Python components print appears in place among the program's lines. The
  engine records where standard error and other threads' output start
  (`Simulation::output_segs_between`), at no cost for programs that write
  only standard output from the main thread.
- **Desktop app: an Events tab.** Every message of the app and the
  simulator (programs loaded, runs and launches, files, configuration,
  Python mode, warnings and errors) is listed in CPU and GPU mode with its
  wall time, simulated cycle, severity and source. Severity chips with
  counts, a source menu and a search filter the list; events with details
  (a Python traceback, a long error) expand; the events shown can be copied
  or saved. New warnings and errors put a count on the tab's label, and
  clicking a notification or the status bar's error opens the tab at that
  event.
- **Desktop app: a Settings button and a Settings window.** A gear at the
  right of the top bar, next to More, opens Settings (also Cmd/Ctrl+,),
  with sections (Appearance, Simulation, Console and Events, Files, Python
  components, Keyboard, Data and privacy, About) and a search box that
  filters every setting. Each setting has a one-line description and says
  when it applies if not at once. Sections, and the whole set, reset to
  their defaults after a confirmation. New settings: reduce motion, the
  Console and Events text size, digit grouping, the CPU and GPU machines at
  start, the CPU speed and step, the GPU cycles per step, launch speed and
  host threads, whether picked programs run at once, the import wizard's
  instruction limit, the Console and Events history sizes, switching to
  Events on errors, the folders file dialogs use, the number of recent
  files, the folders simpipe uses (with Open), forgetting the session
  history, and the citation. Settings are versioned: sessions of earlier
  versions load with their settings, unknown keys are ignored, and a bad
  value falls back to its default alone.
- **Desktop app: Python components set up step by step.** A switch in
  Settings turns Python mode on. A sheet shows what will be set up (the
  Python found, the private environment, simpipe's components with NumPy
  and their size, PyTorch as an option with its size), then each step of
  the install with its state, a progress bar with the elapsed time and the
  size downloaded, and pip's output under Show details (also sent to the
  Events tab). Cancel is always available and leaves nothing behind. A
  failure names its likely cause (no suitable Python, no network, a proxy
  or certificate, a full disk, no wheel for this Python) with what to do,
  Retry and Copy details; installing from a local wheel file is offered.
  Try an example then loads `mac-soc-py`. While Python mode is on, Settings
  shows the Python, NumPy, PyTorch and simpipe versions, the size and the
  folder, with Update, Add PyTorch, Repair and Remove; turning it off asks
  first and can remove the environment.
- **Whole launch plans in the desktop app.** A plan opened from the PROGRAM
  menu, Home, File > Open or Your programs runs every copy, launch and
  event on its streams, not only its first kernel, with Launch, Step, Pause
  and Reset as for single launches. Its buffers are read by the engine's
  plan parser, so plans with inline values (SHOC MD and the other
  third-party plans) no longer fail with `bad f32 initializer`. The GPU
  Dashboard shows the plan's total cycles, commands, launches, copy time
  and host-link traffic, a timeline of its commands on their streams, and
  the statistics of any of its launches; the Launch tab lists the plan's
  buffers, commands, grids and arguments, and the Buffers tab names them.
  In Rust, `Gpu::begin_plan` and `PlanRun` advance a plan step by step with
  live progress, and `PlanFile` gains `buffers`, `kernels`, `launches`,
  `steps`, `set_kernel_source` and `bundled_for_kernel`.
- **Profile-guided release builds.** Release packages for Linux x86-64 and
  ARM64, Windows x86-64 and the Apple silicon half of the macOS universal
  binaries are built with profile-guided optimization (`scripts/pgo.sh`,
  with the fixed training set `scripts/pgo-train.sh`), and fall back to a
  normal build if any step fails. Results are identical; see Performance.
- **The GPU guide in sub-tabs.** The GPU programming guide is split into
  nine tabs (Getting started, Indexing and memory, Synchronization,
  Divergence and atomics, Performance, Matrix and custom units, Profiling
  and L2, Streams and plans, Reference), with previous and next links,
  keyboard navigation, and search results and links that open the right
  tab. Any long guide page can opt in (`tabs: true` and `<!-- tab: Label
  -->` markers); without JavaScript and in print every section shows in
  order.
- **Python in simpipe, in figures.** A section of the website, and figures
  in the guide and the README, light and dark, show how Python fits into
  the simulator (custom-unit slots, built-in Rust units and Python
  components, the Rust/Python boundary, in-process and delegated runs),
  Python mode off and on, one component call with its stability checks,
  and the builder's path from Python to the command line and the app. They
  say where NumPy and the optional PyTorch come in. The figures are made by
  `docs/tools/python_figures.py`, which checks the contrast and fit of
  every text; CI checks that they are current.
- **Bundled kernels and plans by name, from any folder.** `simpipe gpu
  --plan gpu/plans/tp-md.toml`, `--plan overlap.toml`, `simpipe gpu
  gpu/saxpy.simt`, and in Python `Kernel.from_file("gpu/vector_add.simt")`
  and `Device.run_plan_file("gpu/plans/tp-md.toml")` find the installed
  examples, as `simpipe run coremark` does. Arguments that do not match a
  kernel whose inputs a bundled plan holds get a hint naming the plan.
- **Configurations by architecture name in Python.** `Simulator`, `run`,
  `sweep` and `compare` take the name of a library architecture
  (`"server-16c-mesh"`) wherever they take a preset name, as `simpipe run
  -c` does, and `gpu.Device` takes GPU architecture names; an unknown name
  lists the presets and points to `simpipe.arch.library`.
- **`schema_version` in JSON results.** Every JSON result (`run`, `gpu`,
  `sweep` rows, sampled runs, plans, `simpoint run`; `Stats`, `GpuStats`
  and `PlanResult.raw` in Python) starts with `schema_version` (1). The
  guide documents it and how `simpipe sweep --json` rows differ from
  Python `sweep()` rows.
- **Warm-up warnings.** A warm-up or fast-forward that runs the program to
  its exit (also after a checkpoint restore) is reported instead of giving
  a silent result of zero instructions: a `warning:` line on stderr, an
  entry in the JSON's new `meta.warnings`, a line in the report (which no
  longer shows a top-down breakdown of zero instructions), and a
  `RuntimeWarning` in Python.

### Results that change
Results differ from v0.1.7 where these models changed:
- **Store sets converge.** When a load and the store it violated against
  belong to different store sets, both now join the smaller set (the
  Chrysos and Emer merge rule). Two loads that conflict with one store used
  to take it from each other's set, one memory-order violation per
  iteration. Such programs run faster with `ooo.mem_dep = "store_sets"`:
  RISC-V mach-radix on `ooo-large` goes from 634 to 17 violations (IPC 3.09
  to 3.90), x86 bg-fannkuch on `ooo-large` from 1,221 to 30 (IPC 1.62 to
  1.82); CoreMark is unchanged.
- **In-order fetch line buffer.** A fetch group in the 64-byte line the
  core fetched last reads the line buffer instead of the L1I, as on the
  out-of-order core. Cycles and misses are unchanged; L1I accesses, and
  their energy, drop to one per line change (8.9x fewer on
  `inorder-scalar` CoreMark, 9.6% less total energy).
- **In-order top-down after a misprediction.** The refill until the first
  instruction fetched after the redirect can issue is bad speculation (and
  `mispredict_recovery` cycles, and the branch's `bad_spec_cycles`), as on
  the out-of-order core, instead of front-end latency.
- **Macro-fused branches in the activity counters and the energy model.**
  `activity.renamed` counts rename slots (a fused compare-and-branch pair
  takes one), and the new `activity.fused` counts the fused branches, which
  keep their own ROB and issue-queue entries. ROB and issue-queue energy
  include them: about 7% more of each on x86 CoreMark (out-of-order
  presets), about 1% more total energy.
- **GPU, MIMD: shared scalar units go round robin.** When a CU has fewer
  units of a kind than cores (the scalar SFU and LD/ST units of most
  presets), the first cores won them every cycle and the starved cores
  finished in a slow tail. Cores are now visited starting after the last
  one granted a shared unit: 8 threads of independent divides on edu-tiny
  take 4.0 cycles per divide (4.96 before). MIMD cycle counts change where
  cores contend for shared units (example kernels and plans: -10% to
  +2.5%, such as hotspot on research-medium, 20,502 to 18,384 cycles); SIMT
  and ITS are unchanged.
- **Prefetches no longer book the memory system far ahead.** A level
  applies its 8-entry prefetch queue to the prefetch requests of the levels
  above as well as to its own, and drops a prefetch that would wait more
  than 2048 cycles for an MSHR (or a directory transaction); a prefetch
  dropped below installs nothing and holds no MSHR above, and counts in
  `dropped_prefetches` of the level that issued it. Before, a deep L2
  prefetcher in front of an L3 with one or two MSHRs per slice booked the
  slices millions of cycles ahead and the run stopped with a deadlock
  error. No bundled example on any CPU preset, and no GPU example or plan,
  changes.
- **DRAM banks serve an access in the idle time before bookings far
  ahead.** An access that arrives while its bank is booked more than 4096
  cycles ahead, for accesses that arrived after it, opens its row in an
  idle stretch between those bookings (as a controller that saw it first
  would) instead of after all of them. Only runs with backlogs that large
  change.
- **Partial writes keep their bytes on the way down.** A store forwarded by
  a `no_allocate` cache, and a partly valid line written back by a
  `validate` cache, carry the bytes they write, and the next level applies
  its own `write_miss` (a `fetch` level reads the rest of the line, a
  `validate` level keeps it partly valid, a `no_allocate` level forwards
  it). CPU stores tell the L1 how many bytes they write, so a `validate` or
  `no_allocate` L1 no longer treats an 8-byte store as a whole line. Before,
  reads of bytes never written hit one level down without the line ever
  being read (a write-then-read microbenchmark read 2 lines from DRAM
  instead of 2050). Configurations whose caches all use `fetch` (every
  preset) are unchanged.
- **The app's `rand` buffers match the command line.** `rand` buffers come
  from one generator in the engine, used by `simpipe gpu --buffer`, the
  app's GPU launches and launch plans. The app used a per-buffer seed of
  its own, so the same launch gave different inputs, and results, in the
  app and on the command line; it now draws the command line's values,
  which are unchanged.
- **No estimate from too few sample units.** A sampled run that measured
  fewer than two units reports its estimates (`ipc_estimate`, `cpi_mean`,
  `cpi_ci95`, `rel_error_95`, ...) as `null` (`None` in Python) with a
  warning, instead of `IPC 0.0000 ±0.00%`; `sim.sampling.interval_insts =
  0` is refused.
- **`--sample` honours `--max-insts`** (each thread's detailed and warmed
  instructions together), and reports `max_insts reached` when it stops
  there.
- Stricter GPU checks: under SIMT, WG collectives in divergent code stop
  the launch ("every SG of the WG must reach the same collective") as under
  ITS and MIMD, instead of completing one collective per path; MIMD barrier
  thread counts must be a multiple of the (logical) SG size, as under SIMT
  and ITS, instead of deadlocking; `host_link.bandwidth_gbs` below 10^-6
  bytes per GPU cycle is refused (copy times wrapped).

### CPU model
- **x86 `int3`** ends the program with exit status 133 (128 + SIGTRAP), as
  Linux does and as RISC-V `ebreak` already did, instead of stopping the
  simulator as an unsupported instruction.
- **Strict memory holds the stack to its limit.** With
  `sim.strict_memory=true`, a stack that grows past the 8 MiB that
  `getrlimit(RLIMIT_STACK)` reports stops with a `stack overflow` memory
  fault naming the address and the instruction, as Linux raises `SIGSEGV`;
  before, it could grow 4 GiB. Without strict memory nothing changes. Every
  bundled program runs with strict memory on both ISAs. The guide also
  states that signal handlers are not supported.
- **The x86-64 benchmarks carry their region-of-interest markers.** The
  bundled x86-64 builds of Dhrystone, the 17 Embench programs and the
  `mem-*` and `loop-*` kernels predated the x86-64 marker of
  `simpipe_roi.h`, so `-s sim.roi_only=true` stopped with an error on them.
  They are rebuilt from the current sources (same output and self-checks, 5
  to 7 more instructions each), and every bundled program with markers is
  tested with `sim.roi_only` on both ISAs. The build scripts check for zig
  0.17.1, pinned in `examples/requirements-build.txt`, so a rebuild
  reproduces every committed executable byte for byte.
- RVV fault-only-first segment loads (`vlseg<nf>e<eew>ff`) are documented
  and tested: the fields of the trimmed element before the faulting field
  are written, as RVV 1.0 allows.

### GPU model
- **A barrier or WG collective could release SGs of another WG.** An SG
  (or a MIMD thread) that exits early frees its slot while its WG goes on,
  and a WG dispatched later may take the slot. Completing the first WG's
  barrier released the new WG's SG early (a stale local-memory read), and
  a WG collective wrote the first WG's result into it, under every
  execution model, whenever more WGs ran than fit at once. Barriers, WG
  collectives, the grid barrier and the deadlock report now only touch the
  SGs that still belong to the WG.
- The serialization points of global atomics are dropped once free, so a
  launch with millions of distinct atomic addresses no longer keeps one
  entry per address (318 MB for 4M addresses with `atomic_unit =
  "address"`).
- OpenCL: `get_global_id(0) + 1` and similar size_t sums with a small
  constant are known to fit 32 bits, so `%` and `/` on them compile;
  half-precision loads and stores (`vload_half`, `vstore_half`, ...) are
  refused by name with a workaround instead of a message about 64-bit
  integers.
- `examples/gpu/sg_shuffle_reduce.simt` gave wrong sums when the SG size is
  not a power of two or the last SG of a WG is partial, and
  `reduce_shared.simt` for WG sizes that are not a power of two. Both are
  exact for any SG size and any WG size up to 256, tested over SG sizes 8,
  24, 32, 48 and 64, odd WG sizes and the three execution models.
  `message_passing.simt` notes that the stale read needs two CUs.

### Memory system
- Reservation calendars never move their window past the floor: a booking
  far ahead no longer delays every reservation at the current cycle on that
  port, link, bank or bus (an interconnect showed 20 million cycles of
  contention over 76 messages). Runs that never booked 4 million cycles
  ahead are unchanged.
- Memory no longer grows with the number of misses: the completions kept
  for MSHR waits are freed once behind the floor, and kept at all only
  while a cache's MSHRs may fill. Results are unchanged.

### Desktop app
- **Every program the app lists starts with one click.** The third-party
  GPU kernels whose inputs are structured data (Rodinia BFS, SHOC MD,
  Parboil SPMV and TPACF, and the other kernels with a launch plan) failed
  with a raw `config error` about their parameters: they now run from
  their launch plan. The OpenCL suite's BFS, SpMV and Needleman-Wunsch get
  launch plans of their own (`examples/gpu/plans/suite-*.toml`, written by
  `examples/gpu/opencl/suite/make_plans.py`), and `grid_reduce.simt` a
  cooperative launch. A regression test starts every listed program
  through the app's own start path and checks its results against the
  engine; the full matrix is `cargo test --release -p simpipe-ui --
  --ignored program_matrix`.
- **Clear launch problems.** A launch that cannot run says what is wrong
  and how to fix it, with the engine's message as the details: arguments
  that do not match the kernel's parameters name them and offer the
  kernel's launch plan, arguments of the right kinds, or the Launch tab; a
  kernel opened without a launch gets arguments of the kinds it declares.
- **Compare runs can be stopped.** A Stop button replaces *Run A and B*
  while they run, and they also stop when another program is loaded and
  when the app closes, so a program that never ends no longer keeps two
  threads busy until the app quits.
- **No text runs under another.** The Cores tab shortens "context N ·
  hardware thread M", and the Code tab the operands, to the room left of
  their counts. Screenshot mode and the layout tests now report texts
  painted over each other (`overlap: ...`), alongside the overflow checks.
- The Memory tab's caches table has one row per cache level, summing the
  cores' private caches, with a disclosure chevron that opens a row per
  cache in core order.
- **The pointer-chase demo is bound by memory latency.** Its ring fit in
  the L2 and was caught by the stride prefetcher (about 6 cycles per load).
  It now links 2048 nodes, one every 16 KiB over 32 MiB, in a scrambled
  order: every load misses every cache, about 150 cycles per load on
  `inorder-scalar` and 200 on `ooo-medium`.
- The catalog's sizes of `mt-counter`, `mt-pingpong` and `mt-pthreads` were
  14 to 20% off; they are now measured on `ooo-medium`, with the range over
  the other presets (their threads spin while they wait).
- An outlined eight-tooth gear for Settings, and the profile table starts a
  fresh grid when its layout changes instead of drawing one frame 2 points
  past its card.
- Screenshot mode finds the bundled examples as the app does, so it works
  in an installed app.

### Python and CLI
- **Ctrl-C stops long Python calls within half a second.** `Simulator.run`,
  `Simulator.step(n)`, `Device.launch`, `Device.run_plan`,
  `Device.run_plan_file`, `LaunchRun.step` and `LaunchRun.finish` simulate
  in steps of about 50 ms of host time and check for Ctrl-C between them
  (`run()` used to check every 2^20 cycles, about 9 s on
  `server-16c-mesh`; the others never did). The results do not depend on
  the steps. An interrupted run or step can go on; an interrupted launch or
  plan is abandoned and frees the device.
- **Other threads can read a running simulation.** `Simulator.run` holds
  the simulation's lock for one step at a time, so `sim.cycle` or
  `sim.stats` from a monitor thread answers at once.
- **Ctrl-C during a delegated run** (an architecture with Python
  components, run by `simpipe run` or `simpipe gpu`) sends the protocol's
  cancel to the Python environment, which stops at its next step, and
  stops it after a 2-second grace period otherwise; the status is 130.
- **The command line reports failed writes.** A write to standard output
  that fails for another reason than a closed pipe (a full disk, a file
  size limit) is reported once (`simpipe: error writing standard output`)
  and makes the exit status 2.
- **OpenCL from Python finds the environment's ziglang.** The compiler
  search tries the running interpreter's `-m ziglang` before `python3` on
  PATH, so a virtual environment with ziglang works without being
  activated.
- `simpipe gpu --scalar` takes `1e-3`, `0x10` and `2.0f`, as the app does
  (one parser for both); out-of-range integers are refused.
- `compare()` runs at most one configuration per CPU at once (or `jobs`),
  as `sweep()` does. `simpipe-py exec` passes program arguments (after
  `--`), and `simpipe-py sweep` exits with status 2 when a run fails.
- `Stats.from_json` parses straight into records; the Python guide spells
  out that `args=` is the complete `argv`, program name first.

### Robustness
- **Bad inputs are refused instead of converted.** `args` given as a
  string, `stdin` other than bytes or text, `env` entries without `=`,
  grids or WG sizes with more than three dimensions, sweep values given as
  a string and `run_until(chunk=0)` (which looped for ever) raise
  `TypeError` or `ValueError`; `execute()` of a checkpoint says to use
  `Simulator`.
- The examples folder is searched once per process, and an architecture
  name (`-c server-16c-mesh`) is resolved by parsing only the entries that
  can carry it, keeping a library entry once found.

### Tests and CI
- `SIMPIPE_REQUIRE_CLANG=1` turns a missing OpenCL compiler into a test
  failure instead of a silent skip; CI installs the compiler and sets it on
  Linux, macOS and Windows and in the pytest jobs. Skipped tests print a
  visible `skipped` line locally.
- New tests: every CPU preset on both ISAs against the functional run
  (output, exit code, instruction count), sampling against full detail on
  the kernel suite, every listed program through the app and the command
  line, the warm-up warning, the Settings window and every setting's
  effect. The `hello` and `bench_mix` ELF tests run by default from
  committed, reproducible builds (`tests/data/build_elf.sh`). One pytest
  job installs pandas, so the DataFrame tests run, and the Linux job runs
  the fast determinism suites a second time.
- Frame-time benchmarks of the app's heavier views (ignored tests that
  report the median, 95th percentile and maximum of a frame).
- Screenshot mode's overlap check no longer counts texts hidden under a
  window, a menu or a sheet: the full screenshot plan reports no overflow
  and no overlap at 1600x900 and 1280x800.

### Docs
- Accuracy claims agree with their tests: the load-to-use latency is
  checked exactly, GPU streaming copies within 1.8 times the DRAM bound
  plus 2,000 cycles, sampling on the kernel suite within 0.2% (measured
  0.08%, now tested), bank-group streams at 75% of the bus within 15%, and
  the sampling bias with the default detailed warm-up is given as measured
  (mean 2.1% on CoreMark and three short programs, not 0.5%).
- Friendlier, clearer prose in the README, the website and every guide
  chapter; the guide's front-matter values are parsed as YAML scalars (the
  custom architectures page showed its lede in quotes), and the link check
  fails on titles and ledes that start or end with a quote.
- The guide describes the Console, the Events tab, the Settings window and
  the Python components setup, with new screenshots; registers are
  `r0`..`r254` on every preset (the launch error names the range and the
  setting); OpenCL arguments bind by kind on the command line; the GPU DRAM
  model's bank groups and booking are described.

### Performance
Host instructions, results unchanged unless listed above:
- **GPU:** ITS issue checks (converged fast path, no allocation per check),
  cached scans of units shared by schedulers or MIMD cores, cheaper SIMT
  scheduler cycles, MIMD collective polls and held-unit wakeups, a
  conflict-free fast path for local-memory bank conflicts, and ALU and
  compare lanes with the operation resolved once per instruction. On
  research-medium (matmul_tiled, reduce_shared, histogram_atomic,
  divergence_demo and the hotspot, lud and tpacf plans): SIMT -2% to -14%,
  ITS -9% to -40%, MIMD -13% to -41%.
- **GPU host threads:** with `host_threads = 0`, a launch measures parallel
  and serial cycles from time to time and uses the host threads only while
  they are at least 1.2x faster in wall time, so memory-bound kernels no
  longer spend twice the CPU time for nothing; idle threads park instead of
  spinning.
- **CPU:** the out-of-order core keeps wake-ups and completions in timing
  wheels, reads its ready micro-ops a bitmap word at a time, checks waiting
  loads against the few unissued stores of the cycle instead of walking
  the store queue, skips the load-ordering checks of micro-ops whose
  functional units are all taken for the cycle, finds level-0 BTB entries
  through an index, and merges the ready lists of SMT threads. The
  in-order core reads the L1I once per line and checks the readiness of
  hardware threads only as far as its thread policy needs. Against v0.1.7:
  CoreMark -5.4% on `ooo-medium`, -9.5% on `ooo-large`, -21% on
  `inorder-scalar`; mt-psum on 4 cores -4.5%, par-stream on 8 cores -5%,
  server-16c-mesh par-matmul -1.5% (-6% with `ooo.mem_dep =
  "conservative"`); loops bound by load ports up to -33%; `simpipe-mt`
  with 64 threads -66% and with 256 threads -72%.
- **Functional runs:** `exec --multithreaded` runs plain instructions in
  bursts under one lock: -65% on bg-binarytrees.
- **Memory system:** MSHR bookkeeping with identical results (hits skip the
  in-flight lookup when nothing is in flight, prefetch misses find their
  slot once, the occupancy tree finds suffix maxima in one descent).
- **Memory footprint:** par-stream on 8 cores at 400 million instructions
  peaks at 35 MB instead of 186 MB; mem-chase, matmul_tiled on
  research-large and a 4M-element vector add on edu-small use 10 to 40 MB
  less; `simpipe gpu --buffer` fills buffers a chunk at a time straight into
  device memory and skips all-zero chunks (69 MB instead of 117 MB for
  three 4M-element buffers).
- **Python:** `Simulator(path)` on an existing file opens it without
  searching for the examples (56 ms to 0.5 ms per call). `Buffer.write`,
  `Device.array` and `Plan.upload` copy NumPy arrays and other
  buffer-protocol objects whole, and `Buffer.read` and `LaunchRun.read`
  decode device memory in one step: a million f32 values write in 0.44 ms
  (33.4 ms before) and read in 0.31 ms (29.3 ms). Lists work as before.
- **Desktop app:** heavier views lay out only what is in view: the Buffers
  tab at 4096 elements (11.8 ms to 1.4 ms a frame, median), the Memory tab
  of a 64-core machine (5.7 ms to 2.2 ms), GPU Dashboard cards and
  configuration rows scrolled out of view, and the Timeline, Dashboard
  series and profile hover texts, now built once per snapshot or on hover.
- **Profile-guided optimization** of the release CLI and app, measured on
  Apple silicon against a normal release build: CoreMark -9.5% to -12.2%,
  mt-psum on 4 cores -2.6%, par-stream on 8 cores -2.3%, server-16c-mesh
  par-matmul -3.9%, GPU vector add 4M -4.5%, tiled matmul -7.7%, `exec`
  bg-binarytrees -32% and mem-chase -27%, with identical results.

## v0.1.7 (2026-12-26)

This release lets you design your own CPUs and GPUs in Python and put
hardware of your own inside them. Architectures are typed Python objects
that save to ordinary configuration files, run from Python, the command
line and the desktop app, and draw their own figures. Custom units, written
in Rust or in Python with NumPy (and optionally PyTorch), are reached by new
CPU and GPU instructions. Python stays optional: the command line and the
app run Python components only after you turn Python mode on. The release
also bundles 22 new benchmarks, six notebooks and four guide chapters, and
makes several timing models stricter (see "Results that change").

### New
- **Custom architectures in Python (`simpipe.arch`).** Typed, frozen classes
  for CPUs (`CpuArch`, `OooCore`, `InOrderCore`, `FuPool`,
  `BranchPredictor`, `Cache`, `Prefetcher`, `Memory`, `Dram`, `Coherence`,
  `Noc`, `Vector`, `Energy`) and GPUs (`GpuArch`, `Pipe`, `MatrixUnit`,
  `Xbar`, `HostLink`, `Barrier`, `Its`, `Mimd`), whose fields are the
  engine's configuration keys under vendor-neutral names (`cus`, `sg_size`,
  `local_mem_per_cu`, ...). Units in strings (`"512KiB"`, `"2GHz"`),
  validation that names the field, `evolve()`, `diff()`, `validate()`, TOML
  and JSON round trips that `simpipe -c` reads, `run()`, `sweep()` over
  field paths, `simulator()`, `device()`, `figure()`, `install()` and a
  summary card in notebooks. `simpipe.sweep`, `compare` and `sweep_cores`
  take architectures too.
- **An architecture library and `simpipe arch`.** Eleven ready-made
  architectures (`teaching-5stage`, `edge-dual`, `smt4-barrel`,
  `mobile-octa`, `server-16c-mesh`, `mac-soc`, `mac-soc-py`,
  `edu-matrix-gpu`, `wide-cu-gpu`, `tile-mma-gpu`, `tile-mma-gpu-py`) and a
  folder of your own (`<simpipe home>/architectures`, plus
  `$SIMPIPE_ARCH_PATH`) shared by the command line, Python and the desktop
  app's machine picker. `simpipe arch list | show | install | path |
  figure`, and `-c NAME` takes an architecture name in `run`, `exec`,
  `sweep`, `config` and `gpu`. Architecture files are configuration files
  with an `[arch]` table (name, description, kind, author, version, tags).
- **Custom hardware units.** CPU `custom.units`: up to four units per core,
  reached by the RISC-V custom-0 instruction `cx` (`cx.SLOT.FUNC`,
  `cx.setarg`, `cx.fence`, `.insn r CUSTOM_0`) or, on x86-64, the
  `SIMPIPE_CX` system call (with a C header). GPU `custom_units`, reached by
  the SIMT instruction `xop.<name>[.<func>]` on register fragments. Units
  have static or per-call timing and a functional-unit pool of their own;
  their memory traffic goes through the L1D by default (`mem = "cached"`).
  Rust built-ins `builtin:mac_array`, `builtin:dot`, `builtin:tile_mma` and
  `builtin:sg_dot`; statistics in `stats.custom_units`, a "custom units"
  report table and `op.customN_pj` energy parameters. Examples in
  `examples/accel`.
- **Hardware components written in Python (`simpipe.hw`).** `Accelerator`
  (CPU `cx`) and `GpuUnit` (GPU `xop`) base classes, typed `Port`s gathered
  into persistent NumPy buffers, queued (batched) operations, and stability
  checks (exceptions, return types and shapes, escaped references, slow
  calls, memory growth, non-finite outputs, determinism re-runs) that warn
  with `PythonComponentWarning` and `PythonComponentPerformanceWarning`.
  Examples `MacArray`, `DotUnit`, `TileMma` and `SgDot`; optional PyTorch
  with deterministic settings. In Python they are off by default
  (`python_components=True`, `hw.enable()` or `with hw.enabled()`). New
  extras `simpipe[components]` (NumPy) and `simpipe[torch]`; the base
  package gains no dependency.
- **Python mode, on demand only.** `simpipe python enable | status |
  disable` installs a private, versioned Python environment from the
  release's wheels, only when asked and after consent; the desktop app does
  the same from Settings > Python components, with a warning about the
  slower simulation. `simpipe run`, `simpipe gpu` and the app then run
  architectures with Python components there. Python code from an
  architecture file runs only when it is trusted: `--allow-python`, an
  installed architecture, or the app's confirmation. The install scripts set
  it up only with `install.sh --with-python [--torch]` or `install.ps1
  -WithPython [-Torch]`; default installs, the Windows setup program and the
  packages are unchanged, and a failed Python setup never fails the base
  install. Without Python mode, an architecture that needs it is refused
  with a message that says how to turn it on.
- **Architecture figures.** An SVG drawn from a configuration's
  connectivity and compute amounts (deterministic, light and dark, chip or
  core detail), from `arch.figure()`, `Config.figure()`, `simpipe arch
  figure` and the app's Export figure. Custom and Python units are drawn
  and badged.
- **22 new benchmarks.** Eleven CPU programs for both ISAs: six from the
  Computer Language Benchmarks Game (`bg-nbody`, `bg-spectralnorm`,
  `bg-fannkuch`, `bg-binarytrees`, `bg-fasta`, and the multithreaded
  `bg-mandelbrot`) and five MachSuite kernels (`mach-nw`, `mach-kmp`,
  `mach-viterbi`, `mach-radix`, `mach-knn`). Each takes `small` or
  `medium`, checks its own result and marks its kernel as the region of
  interest. Eleven GPU kernels: Rodinia (hotspot, bfs, pathfinder, lud),
  SHOC (reduction, scan, md), Parboil (spmv, tpacf, mri_q) and the Khronos
  OpenCL SDK (convolution), with SIMT translations, launch plans
  (`examples/gpu/plans/tp-*.toml`) and result checks. Every suite keeps its
  license and origin (`examples/third_party`, `examples/gpu/thirdparty`).
- **`simpipe gpu --plan -m simt|its|mimd`** runs every launch of a plan
  under the given execution model.
- **Desktop app.**
  - An import wizard for every program kind (ELF, assembly, x86-64
    objects, gem5 traces, checkpoints, OpenCL C, SPIR-V, launch plans),
    with standard input, environment, files and a dry run.
  - Your programs: imported programs saved with a description and their
    settings, opened again in one click.
  - Hover cards for every program (what it stresses, size, inputs,
    origin), and a PROGRAM menu and Home tab that list the current mode's
    programs.
  - A GPU transport laid out like the CPU's (Launch, Step with a cycles
    menu, a speed picker, Reset), and an IPC per CU card scaled to each
    CU's peak, with mean, min, max and imbalance.
  - Settings, with Python components; a machine picker with the library
    and your architectures; Import architecture file; Export figure.
  - A reorganised configuration panel (cards, units, only the parameters
    in use, L2/L3 switches, a pinned search), validated configuration load
    and save (TOML or JSON, also for the GPU), statistics bars that keep
    still, and an Architecture tab that draws rings and meshes as placed,
    with every link's traffic.
- **Notebooks and guide.** Six notebooks in `docs/notebooks` (custom CPU
  architectures, multicore memory hierarchies, a custom GPU, a NumPy MAC
  accelerator, a GPU matrix unit in Python, PyTorch components), stored
  with outputs and run in CI. New guide chapters: Custom architectures in
  Python, Python hardware components, Python mode, Architecture figures.
- **Website:** a 90-second intro film, a 0.1.7 section with architecture
  figures, and a gallery of the current app.

### Results that change
Results differ from v0.1.6 where these models changed:
- **Exact MSHR cap.** A miss simulated after misses booked ahead of its
  cycle could overlap those bookings (up to 1.56 x `mshrs` live on x86
  streaming with `ooo-large`). It now waits for a stretch with a free MSHR
  as long as its latency, so `mshr_peak_live <= mshrs` everywhere and
  `mshr_overruns` is always 0. Only runs whose MSHRs were oversubscribed
  change, such as x86 streaming on `ooo-large` (about 2% more cycles) and
  large GPU grids. GPU LD/ST units wait for the L1's own MSHRs, so
  `l1.mshrs` holds whatever the number of units.
- **DRAM write backpressure.** Write-backs wait for room in the channel's
  write queue (`write_queue`), and the miss or store that caused a
  write-back completes no earlier than its acceptance. Store streams with
  write-validate or no-write-allocate caches ran at 4 cycles per line on an
  8 B/cycle bus; they now take more than 7.5.
- **TAGE.** Tags widen with the history length (`bpred.tage_tag_spread`,
  new), the index hashes the path history, histories fold by polynomial
  division, and `bpred.tage_max_history` defaults to 256 (was 200). Branch
  MPKI over the bundled programs on `ooo-medium` drops from 2.67 to 2.52.
- **Fetch buffer.** It never holds more than `ooo.fetch_buffer` micro-ops,
  so front-end-bound runs and `activity.fetch_queue_occ` change.
- **ITS.** A spin that also counts its attempts is detected as a spin, and
  loops whose exit does not depend on memory reconverge exactly as under
  SIMT (new `its.drift_backedges`, default 64, bounds the others).
- **Host link in GB/s.** `host_link.bandwidth_gbs` (default 15.96)
  replaces `host_link.bytes_per_cycle`, so a copy takes the same time at
  any GPU clock. Presets keep their timing at 1.4 GHz; files that give
  `bytes_per_cycle` are converted at their clock.
- **saxpy takes its buffers first.** `opencl/saxpy.cl` and `saxpy.simt`
  bind `--buffer` and `--scalar` by kind, like every other example; a plan
  that passes saxpy's arguments in the v0.1.6 order (`n, a, x, y`) fails
  with "parameter 0 is a buffer, got the scalar ..." instead of faulting.
- **Prefetcher kind first.** In a list of overrides, the ones that set a
  prefetcher's `kind` apply first, so a sweep that set a parameter before
  the kind now gets that parameter on the new kind.
- Smaller changes: `builtin:mac_array` and `builtin:dot` are busy for their
  passes, a non-pipelined custom unit is occupied while it waits for
  inputs, and `builtin:tile_mma` with `macs_per_cycle` is timed like
  `tmac`; the GPU roofline fp32 peak is bounded by what the schedulers
  issue; local-memory energy charges every bank round (new
  `local_bank_rounds`); squashed micro-ops that issued cost functional-unit
  energy (new `activity.squashed_issued`); SMT dispatch-stall counters
  count each cause once per cycle; sampled runs keep their DRAM rows open
  at the right cycle; in-order cores without prediction count returns and
  indirect jumps in their categories; plan kernels report their own MSHR
  peaks.

### CPU model
- **TAGE learns every loop trip count and period up to 128.** The default
  predictor (`ooo-medium`, also the TAGE inside `tage_sc_l`) folded every
  table's history to the same widths, so histories of a loop at different
  iterations often shared index and tag in every table: inner loops of 44
  or 49 iterations, and branches repeating every 25, 30, 40, 45 or 95
  iterations, mispredicted once per period for ever. Now:
  - tags widen with the history length (`bpred.tage_tag_bits` is the mean
    width, new `bpred.tage_tag_spread` sets the range: 7 to 13 bits by
    default, the same 15.1 KiB as before);
  - the index hashes the path history;
  - histories are compressed by polynomial division instead of XOR folding;
  - no allocation when a newly allocated provider was right and the
    alternate prediction missed; when two tables have a free entry the
    longer one is taken a third of the time, and a free entry is no longer
    skipped;
  - `bpred.tage_max_history` defaults to 256 (was 200).
  Branch MPKI over the bundled programs on `ooo-medium` drops from 2.67 to
  2.52 on average.
- The fetch buffer never holds more than `ooo.fetch_buffer` micro-ops:
  fetch stops when the buffer and the front-end latches are full, and
  `activity.fetch_queue_occ` (and its energy and heat map) counts at most
  the buffer's capacity. With `ooo.frontend_latency = 0` fetch no longer
  overfills the buffer within a cycle.
- With simultaneous threads, the core's dispatch-stall counters count each
  cause once per cycle, as documented, instead of once per stalled thread
  (`int_regs_full` could exceed the run's cycles); per-thread counters are
  unchanged. Overlapping I-cache stalls of several threads count once.
- Per-unit busy statistics (`fu_unit_busy`, `fu_unit_ahead`) of a custom
  unit with dynamic timing go to the unit the operation took; another unit
  of the pool busy until the same cycle could be charged instead. Timing is
  unchanged.
- Custom units: a non-pipelined unit stays occupied while an operation
  waits for its inputs; `builtin:mac_array` and `builtin:dot` are busy for
  their passes (`ceil(m*n*k/macs_per_cycle)`, `ceil(len/lanes)`), so
  pipelined units no longer exceed their declared rate (the Python
  `MacArray` and `DotUnit` examples match).
- Functional-unit energy of squashed work counts the micro-ops that issued
  and were then squashed (new `activity.squashed_issued`); committed no-ops
  used to hide as many of them.
- In-order cores without branch prediction count returns and indirect
  jumps in their mispredict categories.
- Docs: macro-fusion saves a rename slot and a commit slot only (the branch
  keeps its own ROB entry, issue-queue entry and issue slot); a custom
  unit's `cached` memory traffic bypasses the load and store queues, so its
  timing is optimistic around overlapping loads and stores.

### GPU model
- **ITS spin detection:** the no-progress test of a spinning loop now
  compares only what can end the loop: the predicates of its branches and
  exits, the registers they are computed from within the loop, and the
  results of its memory reads and atomics. A spin lock that also counts its
  attempts is therefore still a spin and hands the lock over within
  `its.yield_backedges` iterations (four WGs on edu-tiny took over 10M
  cycles, now 0.98M, as without the count).
- **ITS loops whose exit does not depend on memory never yield.** A loop
  over a counter whose body loads data has its trip count set when it
  starts, so it cannot wait for other lanes: its lanes now reconverge at its
  exit exactly as under SIMT however far apart they leave. Before, once one
  lane ran 64 iterations past the last lane that left, the waiting lanes
  were released and the code after the loop ran twice (one lane looping 65
  times: 1,009 SG instructions and 27% more cycles than SIMT's 705). Loops
  whose exit depends on memory keep the bound for a changing watched state
  (a poll with a timeout counter, a walk down a list), now set by the new
  `its.drift_backedges` (default 64; it was 32 x `its.yield_backedges`).
  No bundled kernel or plan changes cycles.
- **`builtin:tile_mma` timing:** with `macs_per_cycle`, D is ready `latency`
  cycles after the unit's busy time, as for `tmac` (it was ready
  `max(latency, busy)` cycles after issue, so a dependent chain ran twice as
  fast as with `tmac`). The guide's example unit now has edu-small's matrix
  unit count and rate (`units = 2`, `macs_per_cycle = 128`) and takes
  exactly `tmac`'s cycles.
- **OpenCL parameters bind by kind:** `simpipe gpu` (with or without
  Python units) and the app bind `--buffer` and `--scalar` values to the
  kernel's `__global` pointer and scalar parameters, whatever order the
  kernel declares them in, so `opencl/saxpy.cl` (`int n, float a, x, y`) runs with
  its buffers first like every other example. Translated kernels carry a
  `.params buffer, scalar, ...` directive, which SIMT kernels may use too.
  In Python, `Kernel.param_kinds` lists the kinds, `Kernel.bind(buffers,
  scalars)` builds the argument list, and `launch` rejects a buffer passed to
  a scalar parameter (or the reverse) and a wrong argument count. Launch
  plans (`simpipe gpu --plan`) check their `args` the same way. `saxpy.simt`
  and the translated third-party kernels declare their kinds, so a plan that
  passes saxpy's arguments in the v0.1.6 order (`n, a, x, y`) fails with
  "parameter 0 is a buffer, got the scalar ..." instead of an out-of-bounds
  fault. A kernel may give `.params` a count or the kinds, not both.
- **Host link in GB/s:** `host_link.bandwidth_gbs` (default 15.96 GB/s)
  replaces `host_link.bytes_per_cycle` and is converted at `clock_ghz`, so a
  transfer takes the same time at any GPU clock (the presets keep their
  timing at 1.4 GHz). Files that give `bytes_per_cycle` are converted at
  their clock.
- **Roofline fp32 peak** is bounded by what the schedulers issue
  (`schedulers_per_sm x issue_width x warp_size` lanes per CU and cycle);
  with one scheduler and four ALUs edu-small's peak was 512 op/cycle where
  256 is reachable. The architecture figure's lane operations follow.
- **Local-memory energy** charges every round of bank accesses: a
  `ld.shared.v4` costs four bank accesses, not one. New statistic
  `local_bank_rounds`.
- **GPU LD/ST units wait for the L1's own MSHRs.** The per-CU miss queue
  dropped entries by each instruction's own send cycle, so with several
  LD/ST units the cap depended on the unit count. A load that misses now
  holds its LD/ST unit for the L1's MSHR wait, so `l1.mshrs` holds whatever
  the number of units.
- Plan and heterogeneous runs report each kernel's own MSHR peaks (the
  second of two identical kernels reported 0) and the DRAM's booked-ahead
  level at the kernel's end.
- Under MIMD the occupancy limiter and the "does not fit" error say
  `thread contexts` instead of `SGs`.

### Memory system
- **The MSHR cap is exact.** A miss is not always simulated in time order:
  one requested early but simulated after misses booked ahead of its cycle
  could find its MSHR free and overlap those bookings. Once its latency is
  known, the entry now moves to the earliest cycle from which a stretch with
  a free MSHR is as long as that latency, and its data arrives as much
  later; entries are freed only up to the memory floor, so the statistics
  see every live entry. `mshr_peak_live` is at most `mshrs` and
  `mshr_overruns` is always 0. The check costs nothing unless every MSHR is
  held.
- **DRAM write backpressure.** `Dram::write` booked every posted write
  with no limit, so the miss that evicted a dirty line never waited for it.
  A write is now accepted at once while fewer than `write_queue` writes of
  its channel are pending, else when the earliest of them has crossed the
  bus; the cycle travels back through the write-back chain, and the fill,
  MSHR or store that caused the write-back completes no earlier.
- **A prefetcher's kind in a list of overrides applies first.** A kind
  change resets that prefetcher to the new kind's defaults, so `-s
  mem.l1d.prefetcher.degree=8 --param mem.l1d.prefetcher.kind=next_line,stride`
  ran the next-line points at degree 1 without a word. In a list of
  overrides (`run -s`; a sweep point's `-s` and `--param` values, applied
  together; `simpipe arch figure -s`; the app's overrides; Python's
  `Config.update`, keyword overrides and sweep points) the overrides that
  set a prefetcher's `kind` or a whole prefetcher now apply first, then the
  others in order; a parameter the new kind lacks is an error naming the
  kind's parameters. Python's `Config.set` of another kind resets the
  prefetcher to that kind's defaults, as the engine does.
- **A configuration file may change a prefetcher's kind.** `[mem.l1d.prefetcher]
  kind = "stream"` over a preset with a stride prefetcher failed with
  "unknown field `table`"; a prefetcher table of another kind now replaces
  the preset's, its missing parameters taking the new kind's defaults (CPU
  and GPU files, and GPU `-s` and plan `set` lists).
- Sampled (SMARTS) runs: the DRAM rows a functional warm-up leaves open
  are open, with their refresh limits, at the cycle the next detailed window
  starts (they were taken as opened at cycle 0 and closed long ago).
- The L2-slice documentation no longer claims that each slice feeds one
  DRAM channel under the default `wide` mapping.

### Desktop app
- **Every start of a simulation asks before running Python code.** Picking
  a program from the menu or the Home tab, opening a saved program and the
  import wizard's Run started a machine with Python components without the
  "Run Python code?" sheet. Every start (the transport buttons and their
  shortcuts, the menus, saved programs, the wizard) now goes through one
  path that checks Python mode and trust first, and the sheet's Run carries
  out the start it held back. S and Shift+S do nothing on such a machine,
  like the disabled Step button.
- **Desktop app: closing the window stops background work.** A run in the Python environment (its child process killed after the grace period), a Python-mode install (pip stopped, the half-made environment removed), sweeps and the import wizard's dry run stop before the app exits, in at most a few seconds; "Show in folder" no longer leaves a zombie process.
- **Desktop app: a simulator panic is an error, not a frozen view.** A panic in a CPU run, a GPU launch, a run in the Python environment, a sweep point, the dry run or the Python-mode setup is reported in the log (and the sweep point's row); the app stays usable.
- The app says when a launch is still starting ("the first WGs issue at
  cycle 210") in the Step tooltip and the GPU dashboard, and the Step menu
  can skip to the first issue.
- A saved GPU kernel opened from "Your programs" launches with its saved
  grid, WG, buffers and scalars, not the ones the app had before.
- "Import again..." on a saved program whose stored copy changed takes the
  file again, with a new size and hash, so the "Program file changed" sheet
  does not come back.
- A multithreaded program's machine overrides (cores, multithreading) apply
  to that program only: the next program picked gets the machine back,
  unless it was edited meanwhile.
- A saved program's card lists its arguments as they are after an edit.
- The paused banner reads as one sentence (no wide gaps between the
  numbers); only a running banner keeps fixed-width slots.
- Program descriptions in the PROGRAM menu open beside the menu (on the
  left near the screen edge) instead of over the rows below.
- The Kernel tab fits the narrowest window: two equal panes, captions
  shortened to fit and lined up. The editor numbers a wrapped line once and
  marks the right line on an error.
- The CU tiles of the GPU Device view show the custom units (framed and
  badged RS or PY), and the Architecture legend explains the RS and PY
  badges.
- The GPU profile's count columns fit values in the millions and billions.
- One vector-add entry in the GPU kernels list (with its ready launch), and
  no card repeats its ISA as a tag.
- The import wizard's environment hint says the entries are set alongside
  PATH, HOME and LANG.
- **No view runs past its right edge** at 1100x700, 1280x800 or 1600x900,
  at interface scales 0.9, 1.0 and 1.25. The Pipeline toolbar, filter row
  and legend wrap in groups (a label stays with its control, Export Kanata
  keeps to the right), so the Zoom slider and the legend are no longer cut
  off. The Home tab's file-format hint wraps instead of widening the
  example cards past the edge; the Memory tab's cache table scrolls
  sideways on a narrow window; the Compare controls and the "Over time"
  chart's header wrap; the Code tab's hot spots end in an ellipsis.
  Screenshot mode reports any widget cut at the right edge of its panel
  (`overflow: ...`), and a test checks every CPU and GPU tab and Settings
  at those sizes and scales.
- The GPU Dashboard's two columns end at about the same height: each card
  goes, in reading order, into the column that ends higher (by the heights
  of the last frame, kept through a live launch so cards never jump).
- The paused GPU Cores view no longer runs 6 points past the right edge:
  the SG table leaves room for its own scroll bar.
- Desktop app: saving or opening a program whose file is larger than 64 MiB (a large trace) no longer reads the whole file on the UI thread to hash it: the SHA-256 is computed in chunks on a background thread, with its progress in the status bar.

### Python
- **One scan finds every Python unit of an architecture.** The units a heterogeneous GPU's overrides declare (`gpu.set = ['custom_units=[...]']`, however its JSON is written) now count everywhere `custom.units` does: the trust check of `simpipe run` (a packaged CPU unit no longer lets an untrusted GPU unit run without `--allow-python`), the desktop app's gate, the consent list and component copies of `simpipe arch install` (the installed overrides point at the copies; relative paths in a file's `gpu.set` are relative to the file), and Python's opt-in check (`simpipe._core.python_units`). A delegated run sends the units its gate checked, and the `python -m simpipe delegate` child refuses to import any other.
- **Reinstalling an installed architecture keeps its components.** `Arch.install(overwrite=True)` on a loaded user architecture, or `simpipe arch install <installed file> --force`, deleted the component folders it was about to copy from. Components are now copied into a staging folder and swapped in at the end; a failed install leaves the installed version as it was.
- **`simpipe.arch` names follow the `arch install` rules** (a letter or digit, then letters, digits, `.`, `_` or `-`; at most 64), checked when an architecture is built or loaded and by `install`, which no longer writes a file named after the architecture before checking it (`CpuArch(name="../x")` is refused).
- A CPU architecture's attached GPU (`gpu.set`, read by `CpuArch.from_config` and `GpuArch.from_hetero`) applies its overrides as the engine does: prefetcher kinds first, a kind change resetting that prefetcher to the new kind's defaults, and a parameter the kind lacks named in the error.
- `hw.examples.DotUnit` with `f32`/`f64` sums in element order in its dtype and gives the same bits as `builtin:dot` (it used `np.dot`, whose order can differ in the last bits).
- `simpipe.compare` runs a `simpipe.arch` architecture as is, so component classes defined in memory (a notebook, a function) are used, as in `sweep` and `Arch.run`.
- A simulation error of a delegated run (an illegal instruction, a memory fault) is reported as in a local run, no longer as a "load error"; the exit status is unchanged.
- **Delegated runs never abort or hang at exit.** The `python -m simpipe delegate` child writes user output without an `io` lock and leaves with `os._exit`, so a component thread that prints or reads stdin at exit no longer makes CPython abort ("could not acquire lock ... at interpreter shutdown"); closing stdin right after `done` keeps status 0, and a cancelled run that does not stop within 10 s ends itself.
- **The client stops a delegated child that does not exit.** A child that sent `done` but stays alive (a user `atexit` handler or thread that never returns) is killed after 10 s; its results stand.
- **Ctrl-C during `simpipe python enable` leaves nothing behind.** The first Ctrl-C (or SIGTERM, SIGHUP; Ctrl-C, Ctrl-Break or closing the console on Windows) stops pip or `venv` together with the processes they started, removes the half-made environment and the lock, and exits with status 130 (143, 129); a second one ends the process at once. Before, the installer children went on running and the environment folder stayed.
- **Installer children never outlive their step.** Python-mode installs run each child in a process group of its own (a process tree on Windows) and stop the whole group on cancel or timeout; a child that exits while its own children keep the output pipes open no longer holds the install up until the step's timeout (up to an hour).
- **Ctrl-C stops parallel sweeps.** `sweep`, `compare` and `sweep_cores` with several jobs stop the runs in progress, drop the queued ones and raise `KeyboardInterrupt` within moments (in a terminal and in a Jupyter kernel); before, they ran every point to the end first. New `Simulator.interrupt()` stops a `run()` from any thread.
- **Ctrl-C stops `simpipe.execute`** (functional runs check for it every 50 million instructions; the results do not change).
- **`simpipe-py` ends quietly** on a closed pipe (`simpipe-py presets | head -1`: status 0, no "Exception ignored ... BrokenPipeError") and on Ctrl-C (status 130, no traceback).

### Robustness, packaging and CI
- **A corrupt ELF is a load error, not an abort.** The loader checks every segment (and x86 object section) against the guest memory limit, the address space and the file before mapping it; a fuzzed file whose segment claimed 270 TB made the process abort on the allocation. Zero-filled segments (`.bss`) no longer allocate a buffer or pages of their size: they read as zero until written, as the rest of guest memory does.
- **Input files are checked before they are read.** Programs, traces, checkpoints, kernels, launch plans, configurations, architectures, energy tables, saved programs, statistics files and the files a program reads (`--stdin`, `--file`, `--mount`, and `files=` in Python) must be regular files or pipes: `simpipe run /dev/zero` read without end and now stops at once with "not a regular file". Reads stop at 4 GiB for programs and their inputs, 256 MiB for text inputs, with an error naming the limit.
- **`simpipe gpu --buffer` checks the size first.** Counts that do not fit the device's 3.5 GiB of global memory (alone or with the buffers before them) are refused before any host memory is filled; before, `f32:1000000000000:zero` filled host memory until the process was killed. Device allocations are zeroed in place instead of through a buffer as large as the allocation, which halves the peak memory of large buffers.
- **`--mount` refuses symbolic link loops** (a link to a parent folder) instead of walking without end; the desktop app's import does the same.
- **`simpipe python status | head -1` no longer panics** ("failed printing to stdout"): every `simpipe` command now drops output to a closed pipe quietly.
- **Installer scripts stop on Ctrl-C.** `install.sh` went on with the next step after an interrupt (its trap only cleaned up); it now exits with status 130. `install.ps1` replaces an install with `simpipe.exe` removed last and copied first, so an interrupted update can be run again.
- The OpenCL compiler (`clang`, `zig`) no longer inherits standard input.
- **`install.sh --uninstall` works for .deb installs and folders that need root.** It stopped with "as_root: not found" (status 127) because the helper was defined after the uninstaller ran. Under `sudo`, Python mode is now set up and removed with `SIMPIPE_HOME` kept. `scripts/test-install.sh` checks these cases offline with stub commands (CI runs it).
- **`SIMPIPE_EXAMPLES` names the folder that holds the examples** (a checkout, for `cargo install` builds). `SIMPIPE_HOME` is the user data folder (Python environments and state, saved architectures and programs) and should not point at a checkout; a folder with the examples in `SIMPIPE_HOME` is still found, as before. The repository's `.gitignore` lists the data folder's entries.
- Architecture names that Windows reserves for devices (`CON`, `PRN`, `AUX`, `NUL`, `COM1`-`COM9`, `LPT1`-`LPT9`, any case) are refused. `CpuArch.load` and `GpuArch.load` raise `ArchError` (not `RecursionError`) for deeply nested files.
- `install.ps1` takes `SIMPIPE_WITH_PYTHON` and `SIMPIPE_WITH_TORCH` as 1, yes or true, as `install.sh` does.
- **CI checks that every copy of the version agrees** (`scripts/check_versions.py`): the workspace and Python package versions, the command line's pin of `simpipe-core`, the simpipe crates in `Cargo.lock`, `CITATION.cff`, and the citation texts in the desktop app, README and guide. A wheel and a command line of different versions would make every `simpipe python enable` fail.
- CI: a release waits for the install-script tests; the Python-mode end-to-end tests also run on Python 3.9, the oldest supported version; the minimum-Rust-version job checks every target with `--locked`.

### Docs
- The output samples of the guide, the website and the GPU benchmarks'
  README were regenerated with this release; the Python API reference, the
  configuration reference and the notebooks too.
- The README and the website credit the GPU benchmark suites (Rodinia,
  SHOC, Parboil, the Khronos OpenCL SDK), and the Windows
  THIRD-PARTY-LICENSES.txt points to the benchmarks' license folders, as the
  Debian copyright file does.
- Docs: `@hw.op` is `@hw.op(func, ports=None, *, queue=0)` (the guide showed `queue=None`, which raises `ValueError`).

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
