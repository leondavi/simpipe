---
title: Multithreaded programs
description: Run pthreads and OpenMP programs on several cores with shared memory, coherent caches and an on-chip interconnect, and measure speedup, parallel efficiency, coherence traffic and false sharing with a bundled parallel benchmark suite.
lede: Add one switch and simpipe runs a statically linked pthreads or OpenMP program as a single process whose threads share memory and spread over every core, with a coherence directory and an interconnect between the cores and the L3. This page shows you how to run one, what the model covers, and how to read and measure the results.
---

## Running a multithreaded program

Add `--multithreaded` (the configuration key `sim.multithreaded`) and pick a core count. The threads the program creates with `pthread_create` (the `clone` system call) share its memory, and simpipe schedules them onto the cores:

```shell
simpipe run mt-psum -s cores=4 --multithreaded -- 4 65536
```

```output
threads 4 elements 65536 sum 32610880 ok
==================== simpipe report ====================
config        : ooo-medium (riscv)
stop reason   : program exited
exit code     : 0
cycles        : 212856
instructions  : 1058666
...
--- multicore: 4 cores x 1 hardware thread, 5 software threads (4 created) on 4 contexts
  scheduling: switches 7  preemptions 0  migrations 1  futex waits 3  wakeups 3
  core     IPC         insts   share  L1D miss  coh. misses
     0   1.252        266240   25.1%    52.85%            6
     1   1.234        262519   24.8%    54.45%            9
     2   1.256        267388   25.3%    53.31%           20
     3   1.234        262519   24.8%    54.01%            5
  4 busy cores: IPC min 1.234 mean 1.244 max 1.256  load imbalance (max/mean insts) 1.01
  thread         insts   share     IPC  cores         disp   migr   waits     run   ready   preem   futex    join   sleep      os
    1000          8588    0.8%   0.338  0,2              4      1       3   12.0%    0.0%    0.0%   88.0%    0.0%    0.0%    0.0%
    1001        262519   24.8%   1.746  1                1      0       0  100.0%    0.0%    0.0%    0.0%    0.0%    0.0%    0.0%
    1002        262519   24.8%   1.949  2                1      0       0  100.0%    0.0%    0.0%    0.0%    0.0%    0.0%    0.0%
    1003        262519   24.8%   1.499  3                1      0       0  100.0%    0.0%    0.0%    0.0%    0.0%    0.0%    0.0%
    1004        262521   24.8%   1.384  0                1      0       0   99.3%    0.7%    0.0%    0.0%    0.0%    0.0%    0.0%
coherence (mesi): c2c 192  invalidations 97  upgrades 69  downgrades 182  coherence misses 40 (true sharing 14, false sharing 26)
  false sharing: line 0x7fffeffff780 7 misses
...
```

The **multicore section** of the report answers the first questions you have about a parallel run: did the work spread evenly, and where did the time go? It has one line per core (IPC, instructions and their share, L1D miss rate, coherence misses) and one line per software thread (instructions, IPC while it was on a core, the cores it ran on, and how it spent its life). [Per-thread statistics](#per-thread-statistics) explains the columns.

Here the main thread (1000) creates four workers and waits for them in a futex (the Linux wait primitive behind locks, condition variables and joins) for 88% of its life, while the four workers each run on a core of their own from start to finish. A program that marks a region of interest also gets a `region of interest` line with its cycles (see [Measuring parallel programs](#measuring-parallel-programs)).

On more than eight cores the section stays readable: it shows the eight cores with the most coherence misses and the eight threads with the most instructions, then a summary line (IPC range, load imbalance, instruction range), and it sums the private caches per level (`l1d x16`).

### Every core and every thread

`--cores-report` prints everything about every core and thread. In a multithreaded run the multicore section lists every core and every thread, however many there are.

After the report comes a compact table of the state at the end of the run: per core its instructions, IPC, branch MPKI, L1D miss rate, energy and last stall, and per thread its state, last core, instructions and PC. The table is the data the GUI's [Cores tab](gui.html#cores-and-threads) shows live, and it works for single-process runs too. With `-q`, simpipe prints only the summary line, the section and the table, which is handy in scripts. (`--threads-report` is another name for the option.)

```shell
simpipe run mt-psum -s cores=4 --multithreaded --cores-report -q -- 4 65536
```

```output
ooo-medium: cycles=212856 insts=1058666 ipc=4.9736 kips=7253
--- multicore: 4 cores x 1 hardware thread, 5 software threads (4 created) on 4 contexts
  scheduling: switches 7  preemptions 0  migrations 1  futex waits 3  wakeups 3
  core     IPC         insts   share  L1D miss  coh. misses
     0   1.252        266240   25.1%    52.85%            6
     1   1.234        262519   24.8%    54.45%            9
     2   1.256        267388   25.3%    53.31%           20
     3   1.234        262519   24.8%    54.01%            5
  4 busy cores: IPC min 1.234 mean 1.244 max 1.256  load imbalance (max/mean insts) 1.01
  thread         insts   share     IPC  cores         disp   migr   waits     run   ready   preem   futex    join   sleep      os
    1000          8588    0.8%   0.338  0,2              4      1       3   12.0%    0.0%    0.0%   88.0%    0.0%    0.0%    0.0%
    1001        262519   24.8%   1.746  1                1      0       0  100.0%    0.0%    0.0%    0.0%    0.0%    0.0%    0.0%
    1002        262519   24.8%   1.949  2                1      0       0  100.0%    0.0%    0.0%    0.0%    0.0%    0.0%    0.0%
    1003        262519   24.8%   1.499  3                1      0       0  100.0%    0.0%    0.0%    0.0%    0.0%    0.0%    0.0%
    1004        262521   24.8%   1.384  0                1      0       0   99.3%    0.7%    0.0%    0.0%    0.0%    0.0%    0.0%
Cores at cycle 212856 (riscv ooo, 4 cores, multithreaded)
  core         insts     ipc   br mpki   l1d mr     energy  stall            hardware threads
     0        266240   1.252      0.63   52.85%   0.045 mJ  Done             exited
     1        262519   1.234      0.17   54.45%   0.044 mJ  Done             exited
     2        267388   1.256      0.83   53.31%   0.045 mJ  Done             exited
     3        262519   1.234      0.19   54.01%   0.044 mJ  Done             exited
Threads: 5 (0 running, 0 ready, 0 blocked, 5 exited); 7 context switches, 1 migrations, 3 futex waits
  tid   1000  exited    last core 2           8588 insts  pc 0x1004376
  tid   1001  exited    last core 1         262519 insts  pc 0x0
  tid   1002  exited    last core 2         262519 insts  pc 0x0
  tid   1003  exited    last core 3         262519 insts  pc 0x0
  tid   1004  exited    last core 0         262521 insts  pc 0x0
```

In Python, `Stats.cores_table()` and `Stats.threads_table()` give the same tables, and `Simulator.cores()` and `Simulator.thread_snapshot()` look at the cores and threads while a simulation is running (see [Python](python.html)).

### Without `--multithreaded`

Without the switch, `-s cores=N` keeps its usual meaning: every core runs its own copy of the program, and the copies share nothing. A program that tries to create a thread in that mode gets an error from `pthread_create`, and simpipe prints a note suggesting `--multithreaded`.

Both RISC-V and x86-64 programs work, linked with glibc or musl. The in-order core's hardware threads are hardware contexts too: `-p simpipe-mt --multithreaded` runs four threads on one barrel core, and `-p inorder-dual -s cores=2 -s inorder.threads=2 --multithreaded` runs them on two dual-threaded cores. The out-of-order core's simultaneous threads are hardware contexts as well: `-s ooo.threads=2 --multithreaded` runs two threads on one core (see [simultaneous multithreading](#simultaneous-multithreading)). To check that a threaded binary works at all, `simpipe exec --multithreaded` runs it functionally, without timing, with its threads taking turns.

## Bundled examples

Three sets of example programs come with simpipe:

- small pthreads examples (`mt-*`), each showing one mechanism, prebuilt for both ISAs,
- a parallel benchmark suite (`par-*`, [below](#the-parallel-benchmark-suite)) for measuring scaling, also prebuilt for both ISAs,
- OpenMP kernels (`omp-*`), which you build yourself (see [OpenMP](#openmp)).

For the prebuilt ones, `mt-psum` is the RISC-V build and `x86/mt-psum` the x86-64 one.

Each one checks its own result and prints `ok`. The thread count defaults to the number of hardware contexts the machine offers.

| Program | Arguments | What it shows |
|---|---|---|
| `mt-psum` | `[threads] [elements]` | Parallel sum: each thread fills and sums its slice of an array, then adds its partial sum under a mutex. Scaling with cores |
| `mt-counter` | `[threads] [increments]` | A shared counter behind a `pthread_mutex`: the lock and the counter move between the cores on every critical section |
| `mt-stencil` | `[threads] [points] [steps]` | A 1-D Jacobi stencil with a `pthread_barrier` after every step, checked against a serial run |
| `mt-prodcons` | `[producers] [consumers] [items]` | A bounded queue with a mutex and two condition variables |
| `mt-falseshare` | `[packed\|padded] [threads] [increments]` | Per-thread counters in one cache line (false sharing) or one line each |
| `mt-pingpong` | `[round trips]` | Two threads hand a token back and forth through memory: cache-to-cache transfer latency |
| `mt-pthreads` | `[threads]` | One check per POSIX threads primitive: mutexes (normal, recursive, error-checking, timed), condition variables (signal, broadcast, timed waits on both clocks), read-write locks, barriers, semaphores (with timed waits), thread-local storage, `pthread_once`, detached threads, `pthread_join` return values, sleeping threads and CPU affinity. Linked with musl |

The sources and build scripts are in [`examples/multicore`](https://github.com/leondavi/simpipe/tree/master/examples/multicore): `build.sh` builds the musl programs with zig. The OpenMP kernels and a glibc build of `mt-pthreads` are not bundled (see [OpenMP](#openmp)); `build_openmp.sh` builds them on your machine. Your own programs need only `-static -pthread`, for example `zig cc -target riscv64-linux-musl -static -O2 -pthread prog.c` (see [Running programs](running-programs.html#compiling-c-with-zig)).

### The parallel benchmark suite

When you want to know how well parallel code scales, and why it stops scaling, these eight programs give you a starting point: each one has a different bottleneck. They all take the thread count first and a problem size after it, check their own result, and print a line ending in `checksum <16 hex digits> ok`. The checksum depends only on the problem size, so it is the same for every thread count and on both ISAs. Each program marks its parallel phase with region-of-interest markers (on RISC-V and on x86-64), so the report gives the cycles of that phase alone.

| Program | Arguments (defaults) | What limits it |
|---|---|---|
| `par-matmul` | `[threads] [n=64]` | Row-partitioned 32-bit integer matrix multiply; B is read by every core. Scales almost linearly |
| `par-histogram` | `[threads] [items=40000] [atomic\|private]` | 256 shared bins updated with atomic adds, whose lines move between the cores, against per-thread histograms merged once under a mutex |
| `par-stencil` | `[threads] [n=64] [steps=16]` | A 2-D Jacobi stencil with a `pthread_barrier` after every step: barriers and the rows shared at block edges |
| `par-locks` | `[threads] [increments=20000] [mutex\|spin\|atomic]` | One shared counter behind a mutex, a spinlock, or no lock (an atomic add) |
| `par-rwlock` | `[threads] [operations=4000] [read percent=90]` | A table of accounts behind a `pthread_rwlock`: concurrent readers, exclusive writers |
| `par-workqueue` | `[workers] [tasks=600]` | Uneven tasks handed out by the main thread through a bounded queue with a mutex and two condition variables: one producer feeds every worker |
| `par-stream` | `[threads] [elements=262144] [passes=2]` | A triad stream per thread over 6 MiB: memory bandwidth, until the private L2s together hold the data |
| `par-firsttouch` | `[threads] [elements=32768] [serial\|parallel] [passes=1]` | Data initialized by one thread or by each thread for its own block, then summed by every thread: where the data sits in the caches |

The sources are `examples/multicore/par_*.c`. `examples/multicore/run_suite.py` runs them all on 1, 2, 4, 8 and 16 cores and prints the tables of [Measuring parallel programs](#measuring-parallel-programs).

## How threads run

This section describes what simpipe models, so you know which effects you can study and which ones you cannot.

**One process.** The program's memory and its Linux state (open files, heap, mappings, output) belong to the process. Each thread has its own registers, including the RISC-V vector state (`vl`, `vtype` and `v0` to `v31`), and every thread runs with the configured `vector.vlen`.

Functional execution still happens one instruction at a time, in the order the timing models fetch instructions, cycle by cycle and core by core. Every run is therefore one sequentially consistent interleaving of the threads, decided only by the simulated timing. The same binary and configuration always produce the same output, interleaving and cycle count. Atomic instructions (RISC-V AMOs, x86-64 `lock` instructions and `xchg`) are atomic by construction, and a store by one thread to the 8 bytes another thread has reserved with `lr` makes that thread's `sc` fail.

**System calls.** `clone` and `clone3` create threads with the flags glibc and musl use (shared memory, files and signal handlers, a new thread pointer, parent and child thread-id words). `exit` ends one thread, writing 0 to its child-tid word and waking a waiter (this is how glibc's `pthread_join` waits); `exit_group` ends the process. `futex` supports wait (with relative timeouts), wake, requeue, compare-and-requeue, wake-op and the bitset variants (with absolute timeouts on `CLOCK_MONOTONIC` or `CLOCK_REALTIME`). The rest of the set is `set_tid_address`, `gettid`, `sched_yield`, `nanosleep`, `clock_nanosleep`, `sched_getaffinity`, `sched_setaffinity`, `getcpu`, the scheduling queries (`sched_getscheduler`, `sched_getparam`, `sched_get_priority_max` and `_min`; `sched_setscheduler` and `sched_setparam` accept only the default policy) and `membarrier` (query); `rseq` reports that it is not available, as C libraries expect.

The process also sees its hardware contexts as CPUs in `/sys/devices/system/cpu` (`online`, `possible`, `present` and each CPU's `topology`) and in `/proc/cpuinfo`. That is where glibc's `sysconf(_SC_NPROCESSORS_ONLN)` and the OpenMP runtimes look, so they size their thread pools to the simulated machine. Creating processes (`fork`, `vfork`, `posix_spawn`) is not supported. An exited thread keeps only its statistics, so a program can create and join any number of threads one after another; at most 4,096 can be alive at once.

**Scheduling.** Hardware contexts are numbered so that threads spread over the cores first: context *k* is hardware thread *k* / `cores` of core *k* mod `cores`, and that number is the CPU the program sees. The main thread starts on context 0. A thread that becomes runnable goes to the context it last ran on if that one is idle and its affinity allows it, else to the first idle context it may use, else to the tail of a ready queue. A context whose thread blocks, exits or yields takes the first queued thread allowed on it.

Which idle context counts as "first" is set by `sim.thread_placement`:

| `sim.thread_placement` | Order | Use it to |
|---|---|---|
| `spread` (default) | Lowest-numbered context first, so threads spread over the cores before two share one | Give each thread a core of its own |
| `compact` | Every hardware thread of a core before the next core | Pack threads onto multithreaded cores (with `inorder.threads` above 1) and leave whole cores idle |

With more runnable threads than contexts, a thread is preempted after `sim.thread_quantum` instructions (100,000 by default) when another one is ready for its context: round robin. A context with no thread commits nothing until it gets one. Switching threads costs no extra cycles unless you charge [operating-system costs](#operating-system-costs).

**Affinity.** `sched_setaffinity` and `pthread_setaffinity_np` restrict a thread to some contexts, and take effect at once: a running thread whose new mask excludes its context moves to one it allows (or waits for one), a queued thread waits only for allowed contexts, and new threads inherit their creator's mask. `sched_getaffinity` reports the mask, and `sched_getcpu` the context a thread runs on. Placement stays deterministic: it depends only on the simulated timing.

**Wrong-path execution.** With `ooo.wrong_path = true`, a thread's wrong path runs on its own registers and a store overlay of its own. Its stores never reach the shared memory, so no other thread reads them and none breaks another thread's `lr` reservation, and the thread stays on its context until the branch resolves. Wrong-path loads and fetches do go through the caches and the coherence protocol, which changes only timing. Like any timing change, that changes the interleaving on several cores, and with it how long spin loops run. On one hardware context the threads interleave by instruction counts and commit exactly the same instructions with and without the wrong path.

**Blocking, timeouts and sleeping.** A futex wait blocks its thread right after the system call. Timeouts and sleeps run on the simulated clock (the time programs read, see [Time](running-programs.html#time)). A timed wait returns `-ETIMEDOUT` when the simulation reaches its deadline, whatever the other threads do, and `nanosleep` or `clock_nanosleep` blocks only the calling thread for the time asked. So `pthread_cond_timedwait`, `pthread_mutex_timedlock`, `sem_timedwait` and `pthread_timedjoin_np` wait as long as they would on a real machine: at 3 GHz a 1 ms timeout is exactly 3,000,000 cycles.

When every live thread waits and some wait has a deadline, the cores sit idle until it. Idle cycles cost no host time: the run goes straight to the deadline, however far away. A wait that ends after `sim.max_cycles` stops the run at `sim.max_cycles` (`max_cycles reached`). Whatever `sim.max_cycles` is, a run stops at 2^50 cycles (about 4.3 days at 3 GHz) with `cycle limit reached`: only a sleep gets there, and the statistics stay exact below it. If every live thread is blocked without a deadline, the run stops at once with an error that lists each thread and the futex it waits on (or the thread it joins). `simpipe exec --multithreaded`, which runs without timing, counts one cycle per instruction and moves the clock forward when every thread waits.

**Limits.** `sim.max_insts` counts the instructions of all threads together. Warm-up, fast-forward, simulating only the region of interest (`sim.roi_only`) and sampled simulation are not available in this mode, and a configuration that asks for them is rejected. The region-of-interest markers still work as a measurement: the whole program is simulated, and the results give the cycles between the first `simpipe_roi(1)` and the next `simpipe_roi(0)`, as `roi` in the JSON.

## OpenMP

Statically linked OpenMP programs run with either runtime: GCC's libgomp (`gcc -fopenmp -static`) and LLVM's libomp (`clang -fopenmp=libomp -static` against a static `libomp.a`). Nothing in the program needs to change. The team size defaults to the number of hardware contexts, which both runtimes read from the affinity mask, and `OMP_NUM_THREADS`, `OMP_PROC_BIND` and `OMP_PLACES` (`threads`, `cores`) work as usual when you pass them with `--env`.

simpipe does not bundle OpenMP programs. A static OpenMP program contains its runtime and C library (libgomp and the GCC runtime: GPL with the runtime library exception; libomp: Apache-2.0; glibc: LGPL), and the bundled programs link only MIT-licensed runtimes (musl).

So you build the example kernels yourself: [`examples/multicore/build_openmp.sh`](https://github.com/leondavi/simpipe/blob/master/examples/multicore/build_openmp.sh) needs Docker, builds them with the GCC cross compilers in a Debian container (and libomp from the LLVM sources) and writes `examples/multicore/build/{riscv,x86}/`: `omp-kernels` (libgomp), `omp-kernels-llvm` (libomp) and `mt-pthreads-glibc` (`mt-pthreads` against glibc).

`omp-kernels` takes `[kernel] [threads] [size]`, where the kernel is `parfor` (static, dynamic and guided loops), `reduction`, `barrier` (single, master, barriers), `critical` (critical sections, atomics, locks), `tasks` (recursive tasks with `taskwait`), or `all` (the default):

```shell
examples/multicore/build_openmp.sh
simpipe run examples/multicore/build/riscv/omp-kernels -s cores=4 --multithreaded
simpipe run examples/multicore/build/riscv/omp-kernels-llvm -s cores=8 --multithreaded -- tasks
simpipe run examples/multicore/build/x86/omp-kernels -s cores=4 --multithreaded --env OMP_PROC_BIND=close --env OMP_PLACES=cores -- barrier
```

The first command runs every kernel and prints:

```output
parfor     threads 4 elements 32768 team 4 workers 4 ok
reduction  threads 4 elements 65536 sum 2147450880 min 0 max 65535 sign 1 ok
barrier    threads 4 points 1024 steps 16 checksum 69008622 ok
critical   threads 4 iterations 2000 critical 8000 atomic 8000 lock 8000 ok
tasks      threads 4 fib(18) 2584 squares 2646700 ok
```

Both runtimes spin for a while before they block a waiting thread in a futex (libgomp's `GOMP_SPINCOUNT`, libomp's `KMP_BLOCKTIME`), as on a real machine, and those spins are simulated instructions. Keep that in mind when you read the instruction counts of an OpenMP run. With more threads than hardware contexts, `OMP_WAIT_POLICY=passive` makes waiting threads block at once and leave their contexts to the others.

## Operating-system costs

By default the kernel takes no time: system calls, context switches and wake-ups are free, as in a simulator without an operating system. That is the right baseline for studying the hardware, but it flatters programs that synchronize often. The `sim.os` keys let you charge cycles to the hardware contexts of a multithreaded timing run, so you can see how sensitive a program is to kernel overhead:

| Key | Charged to | For |
|---|---|---|
| `sim.os.syscall_cycles` | the calling thread's context | every system call |
| `sim.os.context_switch_cycles` | the context that gets the thread | every thread put on a context (the main thread's start excepted) |
| `sim.os.futex_wake_cycles` | the waking thread's context | every thread a futex wake or a thread exit wakes |

All three are 0 by default. A context that pays such cycles fetches nothing until they have passed: the thread is in the kernel. The costs add up, so a system call that wakes two threads costs `syscall_cycles + 2 * futex_wake_cycles`. simpipe reports them as `os_cycles` for the run, for each context (`context_stats`) and for each thread (`time.os`, part of its running time). For example:

```shell
simpipe run mt-prodcons -s cores=2 --multithreaded -s sim.os.syscall_cycles=200 -s sim.os.context_switch_cycles=2000 -s sim.os.futex_wake_cycles=100 -- 2 2 300
```

```output
cycles        : 316801
...
--- multicore: 2 cores x 1 hardware thread, 5 software threads (4 created) on 2 contexts
  scheduling: switches 125  preemptions 0  migrations 60  futex waits 121  wakeups 121  os cycles 427500
  thread         insts   share     IPC  cores         disp   migr   waits     run   ready   preem   futex    join   sleep      os
    1000          8598    5.2%   0.315  0                2      0       1    8.6%    0.8%    0.0%   90.6%    0.0%    0.0%    2.5%
    1001         40061   24.1%   0.272  1,0             31     16      30   50.3%   35.3%    0.0%   14.4%    0.0%    0.0%   36.6%
    1002         37454   22.6%   0.257  0,1             32     18      31   50.2%   36.3%    0.0%   13.6%    0.0%    0.0%   36.4%
    1003         39380   23.7%   0.273  1,0             31     13      30   49.3%   36.9%    0.0%   13.8%    0.0%    0.0%   35.8%
    1004         40514   24.4%   0.272  0,1             30     13      29   51.0%   34.7%    0.0%   14.3%    0.0%    0.0%   35.1%
```

The producers and consumers hand items over constantly, so every thread spends more than a third of its life in the kernel, and the run takes 316,801 cycles against 264,943 with the kernel free.

## Per-thread statistics

The thread lines of the multicore section tell you, for each thread, how much work it did and what it was doing the rest of the time. That is usually where a scaling problem shows first: a thread that spends half its life in `futex` is waiting for a lock or a barrier, and one with a large `ready` share is waiting for a core.

| Column | Meaning |
|---|---|
| `insts`, `share` | Instructions it committed and their share of the run |
| `IPC` | Its instructions per cycle while it was on a context |
| `cores` | The cores it ran on, in first-use order |
| `disp`, `migr` | How often it was put on a context, and how often it moved to another one |
| `waits` | Futex waits |
| `run` | Share of its life spent running |
| `ready` | Waiting for a context after being created, woken or yielding |
| `preem` | Waiting for a context after its quantum expired or its affinity moved it |
| `futex` | Blocked on a futex |
| `join` | Joining another thread |
| `sleep` | Asleep |
| `os` | Paying operating-system cycles (part of `run`) |

The scheduling line above the table adds the timed waits that expired, the sleeps and the operating-system cycles when there are any. A wait on the child-tid word of exactly one other thread counts as a join. glibc's `pthread_join` waits that way; musl's waits on a futex of its own, which counts as a futex wait.

The JSON results (`threading`) hold the same data and more, per thread (`threads`): `insts`, `dispatches`, `migrations`, `preemptions`, `yields`, `futex_waits`, `futex_timeouts`, `futex_wait_cycles`, `sleeps`, `time` (cycles `running`, `ready`, `preempted`, `futex`, `join`, `sleep` and `os`), `created_cycle`, `exit_cycle`, `context_cycles` (cycles on each context), `history` (the last 64 stays on a context, with their start and end cycles), `affinity` and `exit_code`. Per hardware context (`context_stats`) they hold `core`, `hw_thread`, `insts`, `busy_cycles`, `os_cycles` and `dispatches`, and the run totals include `futex_timeouts`, `sleeps` and `os_cycles`.

In Python, `Stats.threads()`, `Stats.thread(tid)` and `Stats.thread_time_shares(tid)` read them; `Stats.threads_table()` adds per-state columns (`running_cycles`, `blocked_cycles`, ...), the cores each thread ran on and its IPC; and `Simulator.thread_snapshot()` shows every context and thread (state, PC, futex word, wake-up cycle, affinity) while a simulation runs (see [Python](python.html)).

## Simultaneous multithreading

A wide out-of-order core rarely fills all of its issue slots from one thread: a cache miss or a chain of dependent instructions leaves units idle. Simultaneous multithreading (SMT) fills them from other threads. `ooo.threads` (1 to 8) gives each out-of-order core that many hardware threads, which issue in the same cycles and share most of the core, and lets you measure how much throughput the sharing buys and what it costs each thread.

Each thread is a hardware context: with `--multithreaded` the scheduler places the program's threads on them like on separate cores, and without it every thread runs its own copy of the program, as the in-order core's threads do.

```shell
simpipe run mt-psum --multithreaded -s ooo.threads=2 -- 2 65536
```

```output
threads 2 elements 65536 sum 32610880 ok
...
--- core 0 [ooo]
  IPC 2.3468  CPI 0.4261  uops 1056184  squashed 192
  ...
  thread 0: IPC 1.1810  insts 531519  fetch 50.2%  ROB 51.5%  IQ 49.0%  retiring 56.5%  bad-spec 1.2%  frontend 16.6%  backend 25.7%
  thread 1: IPC 1.1662  insts 524665  fetch 49.8%  ROB 48.5%  IQ 51.0%  retiring 61.0%  bad-spec 0.1%  frontend 11.8%  backend 27.1%
```

**What each thread owns.** Its architectural registers, rename map, return-address stack, fetch buffer (`ooo.fetch_buffer` entries), its ring of reorder-buffer entries, its load and store queues and its store buffer.

Every thread's architectural registers are reserved out of the physical register files, so the integer and FP files must hold `ooo.threads` x 32 registers plus at least two to rename (the configuration check says how many are needed). The integer and FP files don't grow with the thread count by themselves: a preset sized for one thread may be too small for several, as `ooo-small` (64 FP registers) is for two, and the check then suggests a size that keeps the single-thread rename pool, such as `-s ooo.fp_phys_regs=96`. RISC-V reserves 32 vector registers per thread too: the vector file sizes itself for the thread count (`ooo.vec_phys_regs = 0`, the default, means 32 x `ooo.threads` + 32, which is the 64 of a single-threaded core).

A misprediction or a memory-order violation squashes only its own thread, loads are disambiguated against and forward from their own thread's stores only, a fence or system call waits only for its own thread's window to drain, and with `ooo.wrong_path` each thread follows its own wrong path with its own store overlay.

**What the threads share.** The issue queue, the functional units, the caches and the memory ports, the branch-prediction tables (direction, BTB, indirect), the store-set predictor and the physical registers. The capacity of the reorder buffer, the issue queue, the load and store queues, the renaming registers and the store buffer is either one pool (`shared`) or split into equal shares (`partitioned`), one key each under `ooo.smt`. The defaults split the structures that hold instructions in program order (ROB, load and store queues, store buffer) and pool the issue queue and the registers. `ooo.smt.bpred_history` gives each thread its own global, path and predictor histories over the shared tables (`per_thread`, the default) or one interleaved history (`shared`).

**Each cycle.** Fetch serves one thread: with `ooo.smt.fetch_policy = icount` (the default) the one with the fewest micro-ops in its fetch buffer and the issue queue, which keeps a thread that is waiting from filling the shared window; with `rr` the next thread in turn. Rename and commit fill their width from one thread after another, each in its own program order, starting with a different thread every cycle; select issues the oldest ready micro-ops of any thread.

**Statistics.** The core's totals cover every thread, and its dispatch-stall counters count thread-cycles. `cores[i].smt_threads` has one record per thread: instructions, IPC over the cycles until the thread finished, the fetch cycles it got and their share (the fetch-slot split), its mean ROB and issue-queue occupancy and share, its mispredictions and squashed micro-ops, and its own top-down breakdown and dispatch stalls. A thread's top-down slots are the micro-ops it renamed plus an equal share of the slots nobody used, so the threads' slots add up to the core's. `cores[i].threads` lists each thread's instructions and exit code, as for in-order threads.

**Throughput.** The parallel sum (`mt-psum`, 65,536 elements) on `ooo-medium` cores:

| Machine | Threads | Cycles | Speedup |
|---|---|---|---|
| 1 core | 1 | 548,101 | 1.00 |
| 1 core, 2 SMT threads | 2 | 450,053 | 1.22 |
| 1 core, 4 SMT threads | 4 | 384,168 | 1.43 |
| 2 cores | 2 | 286,199 | 1.92 |
| 2 cores, 2 SMT threads each | 4 | 294,383 | 1.86 |

The second thread of a core uses the issue slots and the miss parallelism the first leaves idle; a second core adds its own caches and window, so it does more. Two dependency chains on an `ooo-large` core run at twice the throughput of one, and a compute-bound thread next to a memory-bound one keeps its full speed while the pair finishes about 1.5 times sooner than the two one after the other (`tests/smt.rs` checks these). One thread, `ooo.threads = 1`, is exactly the single-threaded core.

## Cache coherence

When the threads run on two or more cores, the cores' private caches (L1I, L1D and L2) are kept coherent by a directory at the shared L3, with the MESI protocol, or MOESI with `-s mem.coherence.protocol=moesi`. Coherence is a timing model: the values a program reads always come from the one functional memory, and the directory decides what each access costs and which copies it invalidates.

By default the directory is unbounded: every line a core may hold has an entry, and it never evicts lines from the caches (a bounded directory is described [below](#bounded-directory)). A miss in a core's private caches is a request to the line's home, the L3 slice it maps to. The directory lookup takes the slice's hit latency (without an L3, `mem.coherence.dir_latency` cycles). Then:

| Request | What happens | Latency (no interconnect) |
|---|---|---|
| Read, no other core owns the line | Data from the L3 (or memory); the line is Exclusive if no one else shares it | L1 + L2 + L3 hit, as without coherence |
| Read, another core owns the line | The home forwards the request; the owner looks the line up and sends it (a cache-to-cache transfer). The owner keeps a Shared copy: MESI writes a dirty line back to the L3, MOESI keeps it as Owned | L1 + L2 + L3 + owner's L2 |
| Write or atomic | As a read, and every other copy is invalidated: each sharer probes its caches and acknowledges | the data path, or the slowest acknowledgement |
| Write that hits a Shared line | An upgrade: request, grant and invalidations, without moving data | L1 + L3 + a sharer's L2 probe |
| Write that hits an Exclusive line | Becomes Modified silently | L1 hit |

The directory handles one ownership transaction per line at a time, as the transient states of a real protocol do: a request for a line whose previous transfer has not completed waits for it. A line that several cores keep writing therefore moves at most once per transaction latency, which is what makes contended lines slow.

Each core counts **coherence misses**: misses on lines it lost to another core's write. They are split, at 8-byte granularity, into **true sharing** (the core now uses a word that another core wrote) and **false sharing** (it does not: the line moved only because unrelated data shares it). The report names the lines with the most false-sharing misses; look the addresses up in the program's symbol table to find the variables.

| Statistic (`coherence` in the JSON) | Meaning |
|---|---|
| `c2c_transfers` | Misses served by another core's cache |
| `invalidations` | Copies invalidated in other cores' caches |
| `upgrades` | Writes that hit a Shared (or Owned) line and requested ownership without a cache miss |
| `downgrades`, `downgrade_writebacks` | Owners that kept only a shared copy after another core read the line, and the dirty lines MESI wrote back doing so |
| `coherence_misses`, `true_sharing_misses`, `false_sharing_misses` | As above; also per core in `core_coherence_misses` |
| `false_sharing_lines` | Up to eight `(line address, misses)` pairs, most first |
| `core_invalidations` | Copies invalidated in each core's caches, by other cores' writes and by directory evictions |
| `dir_entries`, `dir_peak_entries` | Directory entries in use at the end of the run, and at most at once |
| `dir_capacity`, `dir_evictions`, `dir_back_invalidations`, `dir_eviction_writebacks` | A bounded directory's size, the entries it evicted, the cached copies those evictions invalidated and the dirty ones among them (0 when unbounded) |

With many cores the text report stays short. After the totals and the false-sharing lines it names the four cores with the most coherence misses and the four that received the most invalidations, with the mean over all cores, and gives one line for the directory:

```output
coherence (mesi): c2c 2184  invalidations 2724  upgrades 457  downgrades 857  coherence misses 1897 (true sharing 66, false sharing 1831)
  false sharing: line 0x100c280 921 misses
  false sharing: line 0x100c240 833 misses
  false sharing: line 0x100ca80 49 misses
  directory: unbounded, 445 entries in use (peak 445)
  most coherence misses: core 4 200, core 11 172, core 10 148, core 9 139 (mean of 16 cores 118.6)
  most invalidations received: core 4 371, core 0 212, core 2 186, core 8 184 (mean of 16 cores 170.2)
noc (mesh): messages 14362  avg hops 2.24  avg latency 5.5  contention cycles 6053
  links: 48, mean utilization 1.65%, busiest (2,2)W 4.6%, (0,2)N 3.7%, (1,2)W 3.4%, (1,1)S 2.7%
```

This is `simpipe run mt-falseshare -s cores=16 --multithreaded -s mem.noc.topology=mesh -- packed 16 300`; the network lines are described [below](#interconnect-and-l3-slices).

Runs of independent program copies (without `--multithreaded`) share no data and get no directory.

### Bounded directory

A real directory, or snoop filter, has a fixed number of entries, and when it runs out it has to evict lines from the cores' caches. `mem.coherence.directory_entries` lets you study that cost. It bounds the directory, split into sets of `mem.coherence.directory_assoc` ways (8 by default; the entries must be a multiple of it), indexed by line address. With a sliced L3 this is the same as giving each home slice an equal share.

A line that needs an entry in a full set takes the entry of the least recently used line of the set, preferring an entry that tracks no copy and avoiding one whose line has a transaction in progress. The home then invalidates every copy the evicted entry tracked: each core probes its caches and acknowledges, and a dirty copy goes back to the L3 with its acknowledgement. This *back-invalidation* happens off the critical path of the request that needed the entry, and the next access of the core that lost the line misses (a capacity miss of the directory, not a coherence miss).

```shell
simpipe run mt-stencil -s cores=4 --multithreaded -s mem.coherence.directory_entries=4096 -- 4 16384 10
```

The stencil's two arrays take 256 KiB, about 4,100 lines, spread over four cores. With fewer entries than that, the cores lose lines they still use:

| `directory_entries` | Cycles | Directory evictions | Back-invalidations | Dirty |
|---|---|---|---|---|
| 0 (unbounded) | 2,569,385 | 0 | 0 | 0 |
| 8,192 | 2,570,024 | 1,573 | 1,666 | 1,359 |
| 4,096 | 2,587,648 | 20,535 | 21,025 | 19,233 |
| 2,048 | 2,606,774 | 97,414 | 98,145 | 53,439 |

The L3 still holds the lines, so here each back-invalidation costs an L3 hit later rather than a memory access. With a directory much smaller than the L3, or a larger footprint, it costs more.

The unbounded directory frees the entry of a line once no core can hold it (its last copy left with a write-back), so its host memory follows the cores' caches. Copies evicted clean leave silently, as in a real protocol, so the entry of such a line stays until another request finds it unused.

The directory works with every inclusion policy of the L2 and the L3 (`mem.l2.inclusion`, `mem.l3.inclusion`). An inclusive L3 that replaces a line removes it from every core's caches (a back-invalidation, not a coherence miss); an exclusive L3 hands a line up to the core that misses on it and takes back the lines the cores' L2s replace, each into its home slice over the interconnect.

## Interconnect and L3 slices

By default the L3 is one cache whose hit latency includes getting there, as in earlier versions. That is fine for a few cores, but on a larger chip the distance between a core and the slice that holds a line matters. `mem.noc.topology` adds an on-chip network and splits the L3 into address-interleaved slices, one per core (or `mem.noc.l3_slices`), each with its share of the capacity and MSHRs (the remainder of `mem.l3.mshrs` goes to the first slices, and every slice has at least one) and its own ports:

```shell
simpipe run mt-stencil -s cores=8 --multithreaded -s mem.noc.topology=mesh
```

| Topology | Model |
|---|---|
| `crossbar` | Every core and every slice has a port; each message makes one traversal of `hop_latency` cycles and contends for its destination port |
| `ring` | A bidirectional ring of tiles (core *i* and slice *i* share a tile); messages take the shorter direction |
| `mesh` | A 2-D grid of tiles (`mesh_columns` wide, or near-square), routed X first, then Y |

Every request, data response, write-back, forward, invalidation and acknowledgement crosses the network. Each hop costs `hop_latency` cycles, and each link carries `link_bytes` per cycle, so a cache line (64 bytes plus an 8-byte header) occupies a 32-byte link for three cycles and a control message for one. Links are reserved cycle by cycle, so messages that share a link queue behind each other. The `noc` statistics report messages, hops, latency, contention cycles and the flits each link carried. With a topology, `mem.l3.hit_latency` is the latency of the slice itself, and the network adds the trip. One core with a ring has its slice on its own tile and runs exactly as without a network.

With many cores the report adds two lines under the network summary: the number of links, their mean utilization and the four busiest links with the share of cycles each carried a flit (`3>4` is the ring link from tile 3 to tile 4, `(1,2)E` the east link of the mesh router in column 1, row 2, `c3` the crossbar port of core 3), and the memory controllers' traffic when they sit on the network. The full per-link counts are in `noc.link_flits` in the JSON, with `tiles`, `columns`, `core_tiles`, `slice_tiles` and `mc_tiles` to place them.

### Memory controllers on the network

By default the memory controllers sit behind the L3 slices, and a request to memory takes no network hops. On a real chip they sit at the edge of the die, so a slice far from its controller pays extra hops on every miss. `mem.noc.mc_placement` models that: it puts one controller per DRAM channel (`mem.dram.channels`) on the network, at routers chosen by the placement. A slice's miss then crosses the network to the controller of the line's channel, the data comes back the same way, and write-backs to memory travel to the controller.

| Placement | Mesh | Ring | Crossbar |
|---|---|---|---|
| `corners` | The four corners, the first two diagonally opposite | Spread evenly from tile 0 | A port each |
| `edges` | The middles of the top, bottom, left and right edges (more than four spread along the perimeter) | Spread evenly, half a spacing from tile 0 | A port each |

A cold miss on a line whose home slice is *h* hops from its controller costs 2 *h* `hop_latency` cycles more than with `none`, plus the serialization of the data reply, so the latency of memory grows with the distance to the controller. The parallel sum on 16 cores of a 4x4 mesh (`-- 16 262144`):

| `mem.dram.channels` | Placement | Routers | Avg hops to a controller | Cycles |
|---|---|---|---|---|
| 1 | `none` | | 0 | 359,607 |
| 1 | `corners` | 0 | 3.00 | 363,790 |
| 1 | `edges` | 1 | 2.50 | 358,474 |
| 4 | `none` | | 0 | 269,538 |
| 4 | `corners` | 0, 15, 3, 12 | 2.95 | 279,925 |
| 4 | `edges` | 1, 14, 8, 7 | 2.45 | 278,456 |

With one channel the controller is the bottleneck, and the network in front of it smooths the requests' arrival about as much as it delays them; with four channels the hops cost about 4% of the run. The Architecture tab's chip view draws the controllers at the die edge next to the core tile of their router.

## Examples

**Scaling.** The parallel sum on 1 to 8 cores (`ooo-medium`, 65,536 elements). Filling the array is limited by memory bandwidth, so the speedup stays below linear:

| Cores | Cycles | Speedup |
|---|---|---|
| 1 | 548,101 | 1.00 |
| 2 | 286,199 | 1.92 |
| 4 | 212,856 | 2.57 |
| 8 | 121,270 | 4.52 |

```shell
for n in 1 2 4 8; do simpipe run mt-psum -s cores=$n --multithreaded -q -- $n 65536; done
```

**False sharing.** Four threads incrementing their own counters, 5,000 times each, on four cores:

```shell
simpipe run mt-falseshare -s cores=4 --multithreaded -- packed 4 5000
simpipe run mt-falseshare -s cores=4 --multithreaded -- padded 4 5000
```

| Layout | Cycles | Invalidations | False-sharing misses |
|---|---|---|---|
| `packed` (one line) | 169,311 | 10,589 | 10,529 |
| `padded` (a line each) | 48,282 | 79 | 13 |

Padding makes the same work 3.5 times faster, and with eight threads on eight cores the gap grows to 6.9 times. A core that gets the line writes every increment waiting in its store buffer before the line moves on, so the line moves about every two increments.

**Ping-pong.** Each round trip of `mt-pingpong` moves the token's line twice: each hand-off is one coherence miss served by the other core (a cache-to-cache transfer) and one upgrade that invalidates the other copy. Between 1,000 and 2,000 round trips on two `ooo-medium` cores, the transfers, invalidations and coherence misses grow by two per round trip, and a round trip costs 274 cycles, against a floor of 2 x (71 + 57) = 256 cycles from the configuration's latencies (L1D 3, L2 14, L3 40). A crossbar adds one traversal per message: about 30 cycles per round trip with the default 2-cycle hops.

## Measuring parallel programs

**Speedup and efficiency.** The speedup on *n* cores is *S*(*n*) = *T*(1) / *T*(*n*), the cycles on one core over the cycles on *n*; the parallel efficiency *E*(*n*) = *S*(*n*) / *n* is the fraction of the *n* cores doing useful work. Measure *T* over the part you care about. A whole run includes the serial set-up and checking, which do not speed up; the region of interest (`roi.cycles` in the JSON, the `region of interest` line of the report) is the parallel phase alone. `par-matmul` with *n* = 64 on `ooo-medium` with a mesh:

| Cores | Whole run | Speedup | Region of interest | Speedup | Efficiency |
|---|---|---|---|---|---|
| 1 | 953,797 | 1.00 | 810,051 | 1.00 | 100% |
| 2 | 556,538 | 1.71 | 409,426 | 1.98 | 99% |
| 4 | 359,801 | 2.65 | 210,323 | 3.85 | 96% |
| 8 | 264,250 | 3.61 | 113,753 | 7.12 | 89% |
| 16 | 220,154 | 4.33 | 68,112 | 11.89 | 74% |

**Amdahl's law.** If a fraction *f* of the one-core time is serial, *S*(*n*) = 1 / (*f* + (1 - *f*) / *n*), and no core count goes beyond 1 / *f*. Fitted to the whole runs above, *f* = 0.174: the serial set-up and checking take 15% of the one-core run, and the fit predicts every speedup within 0.05 (root-mean-square). Fitted to the region of interest, *f* = 0.018, with a larger error (0.33): the region loses efficiency faster than a fixed serial part explains, because creating the threads and the shared reads of B grow with the core count.

The **Karp-Flatt metric** *e* = (1 / *S* - 1 / *n*) / (1 - 1 / *n*) gives the serial fraction each measurement implies. A constant *e* points to a fixed serial part; a growing *e* to overhead that grows with *n* (here 0.011, 0.013, 0.018 and 0.023).

**The suite.** `python3 examples/multicore/run_suite.py` sweeps every program over 1 to 16 cores (`ooo-medium`, mesh, region-of-interest cycles; about half a minute on a 10-core laptop). `--size test` runs small inputs in a few seconds, `--programs` and `--cores` pick a subset, `--isa x86` runs the x86-64 builds, `--noc` changes the topology, `--region program` uses whole runs, and `--markdown` or `--json` change the output format:

| Program | 2 | 4 | 8 | 16 | Amdahl *f* |
|---|---|---|---|---|---|
| `par-matmul` | 1.98 | 3.85 | 7.12 | 11.89 | 0.018 |
| `par-histogram` atomic | 0.31 | 0.48 | 0.78 | 1.31 | - |
| `par-histogram` private | 1.91 | 3.42 | 5.08 | 5.08 | 0.094 |
| `par-stencil` | 1.90 | 3.43 | 5.19 | 4.75 | 0.099 |
| `par-locks` mutex | 0.26 | 0.20 | 0.18 | 0.17 | - |
| `par-locks` spin | 0.21 | 0.21 | 0.23 | 0.16 | - |
| `par-locks` atomic | 0.18 | 0.31 | 0.29 | 0.25 | - |
| `par-rwlock` | 0.65 | 0.66 | 0.54 | 0.35 | - |
| `par-workqueue` | 1.75 | 2.45 | 2.48 | 2.33 | 0.302 |
| `par-stream` | 1.51 | 2.25 | 3.44 | 6.53 | 0.186 |
| `par-firsttouch` serial | 1.94 | 3.51 | 5.03 | 4.85 | 0.095 |
| `par-firsttouch` parallel | 1.95 | 3.72 | 6.34 | 10.13 | 0.034 |

A dash marks programs that run slower on more cores than on one: no serial fraction explains that, contention does.

- Every shared update in `par-histogram` atomic and `par-locks` moves a cache line from the core that wrote it last, so two cores already take 3 to 6 times longer than one core, which keeps the line in its L1. Merging private histograms once removes almost all of that traffic (134 coherence misses on 16 cores instead of 37,271).
- `par-stencil` runs slower on 16 cores than on 8: each thread owns four rows, and the barrier and the edge rows cost more than the work.
- `par-workqueue` is limited by its single producer.
- `par-stream` gains slowly while the data comes from memory; on 16 cores the private L2s (8 MiB together) hold its 6 MiB and the speedup jumps.
- `par-firsttouch` serial differs from parallel only from 8 cores on: the out-of-order cores overlap the transfers from the one core that initialized the data, until many cores pull from that core at once.

**Coherence.** Divide the counts by the instructions (`coherence_mpki` in Python) and compare core counts. Coherence misses that grow with the core count mean shared data that is written. Mostly *true sharing* means the program communicates (a lock, a counter, a queue); mostly *false sharing* means unrelated data shares lines, which padding fixes (see [False sharing](#examples)). Cache-to-cache transfers count misses that another core served, including reads of data another core wrote first (`par-firsttouch` serial: 4,454 on 16 cores against 621 when each thread initializes its own block).

**Interconnect.** The `noc` statistics count messages, the flits they carried, hops and the cycles messages waited for busy links (`contention_cycles`). Flits per instruction measure how much a program communicates; an average latency above the hop count times `hop_latency` means queuing; and `link_flits` shows hot links, often the ones next to a slice that holds a contended line. The NoC traffic of `par-locks` spin grows from 98,875 flits on 2 cores to 579,051 on 16 for the same 8,000 increments.

**From Python.** `Stats.cores_table()`, `Stats.threads_table()`, `Stats.coherence_summary()` and `Stats.noc_summary()` tabulate one run (the tables print as text, render as HTML in notebooks and convert to pandas with `.to_pandas()`). `simpipe.sweep_cores` runs a program on several core counts in parallel and computes speedup, efficiency, the Karp-Flatt metric and an Amdahl fit:

```python
import simpipe as sp

res = sp.sweep_cores("par-matmul", cores=[1, 2, 4, 8, 16], args=["{n}", "64"], mem__noc__topology="mesh")
print(res)                        # cores, cycles, roi_cycles, speedup, efficiency, karp_flatt, ...
print(res.amdahl())               # serial_fraction, max_speedup, predicted, rms_error
st = sp.run("par-histogram", args=["par-histogram", "4", "40000", "atomic"], cores=4, sim__multithreaded=True)
print(st.cores_table())
print(st.coherence_summary())
```

In `args`, `"{n}"` stands for the core count; `region="program"` bases the speedup on whole runs instead of the region of interest. The notebook [`examples/python/multicore_scaling.ipynb`](https://github.com/leondavi/simpipe/blob/master/examples/python/multicore_scaling.ipynb) plots the suite's scaling curves. The numbers on this page come from the release build. A change to the timing models changes them, so regenerate them with `run_suite.py --markdown`.

## Protocol timing

This section explains one simplification of the coherence model, and why it was kept, so you can judge results that depend on hop latency.

The directory serializes the transactions on each line: a request for a line whose previous transfer, upgrade or invalidation has not completed waits for it, so a contended line moves at most once per transaction latency. The directory's state, and the copies a transaction invalidates or downgrades, change when the request is simulated rather than when each message arrives. A core that loses a line therefore misses on its next access at once, and its new request can be on its way, with its directory lookup overlapping the transaction in progress, before the invalidation would have reached it. That hides part of the hop latency: with a crossbar, raising `hop_latency` from 2 to 8 cycles adds 39 cycles to a ping-pong round trip, where its 12 network traversals (6 per hand-off) would add 72.

An alternative was evaluated: copies change only when the invalidation or the forwarded request reaches the core, a write by a core whose writable copy is still on its way completes silently, and a read of a word another core wrote waits for the invalidation and then misses. The round trip then follows the hop arithmetic closely (69 of the 72 cycles), but the model loses false sharing. Stores are timed when they commit, and a core keeps writing a line it has already given away until the forward arrives, so its store buffer absorbs the waiting and the packed counters of `mt-falseshare` run exactly as fast as the padded ones with 2 and 4 threads, which no machine does. Making the waiting requests repeat their directory lookup instead (a replay) moves the round trip further from the arithmetic (295 cycles). The default model is therefore unchanged, and so are the numbers on this page. A transient-state protocol with message-level timing would remove this limitation.

## Simulation speed with many cores

A cycle costs host time only for the cores it ticks: a core that waits for memory or has no thread sleeps until its next event, and the per-cycle bookkeeping (finished cores, committed instructions, deadlock detection, thread errors) is incremental. The host time of a run is then close to proportional to the core-cycles actually simulated. Those grow with the core count, while each core's instructions per cycle fall when the cores contend for the L3 and memory.

Host speed in million simulated instructions per second (MIPS), v0.1.4 against v0.1.5, measured on one shared 10-core laptop (best of three interleaved runs; absolute numbers depend on the host, the ratios less so):

| Run (`ooo-medium`), host MIPS | v0.1.4 | v0.1.5 | Change |
|---|---|---|---|
| `coremark`, 1 core | 9.24 | 9.17 | none (host instructions -0.4%) |
| `mt-psum`, 4 cores | 7.45 | 7.17 | within noise |
| `mt-psum`, 16 cores | 6.43 | 6.76 | +5% |
| `mt-psum`, 64 cores | 4.95 | 5.70 | +15% |
| `mt-stencil`, 4 cores | 7.63 | 7.63 | none |
| `mt-stencil`, 16 cores | 6.54 | 7.02 | +7% |
| `mt-stencil`, 64 cores | 4.82 | 5.99 | +24% |
| independent copies of `embench-crc32`, 4 cores | 10.06 | 10.14 | none |
| independent copies, 16 cores | 8.31 | 8.27 | none |
| independent copies, 64 cores | 6.07 | 6.49 | +7% |

The thread count grows with the cores (`mt-psum N 4096N`, `mt-stencil N 256N 10`). The speed per simulated instruction still falls with the core count, because each core's IPC falls as the cores contend for the shared L3 and memory, so more core-cycles are simulated per instruction. The results are bit-identical between the two versions.

## Limitations

- A store is visible to the other threads when it is executed functionally, at fetch, and a load sees the memory of that moment; there is no weaker memory model, and the coherence model decides only timing. A thread spinning on a flag sees the new value as soon as the writer fetches its store, while the cost of moving the line appears in the timing of the loads.
- Context switches and system calls cost no operating-system time unless `sim.os` charges it, and then a fixed number of cycles each. There are no TLBs, so no shootdowns, and no interrupts.
- The directory, and the copies a request invalidates or downgrades, change state when the request is simulated, not when its messages arrive (see [Protocol timing](#protocol-timing)). The directory is unbounded unless `mem.coherence.directory_entries` is set.
- The fetch port of an SMT core serves one thread per cycle, and each thread has a fetch buffer of its own (`ooo.fetch_buffer` entries).
- The memory controllers sit behind the L3 slices without network hops unless `mem.noc.mc_placement` is set, and the energy model does not count the interconnect.
- Signals are not delivered to individual threads, and there are no real-time scheduling policies or priorities (`sched_setscheduler` accepts only the default policy).
