# Changelog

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
