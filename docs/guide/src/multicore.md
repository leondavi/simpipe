---
title: Multithreaded programs
description: Run pthreads programs on several cores with shared memory, coherent caches and an on-chip interconnect, and measure scaling, coherence traffic and false sharing.
lede: With one switch, simpipe runs a statically linked pthreads program as a single process whose threads share memory and run on every core, with a coherence directory and an interconnect between the cores and the L3. This page shows how to run one, what is modelled, and how to read the results.
---

## Running a multithreaded program

Add `--multithreaded` (the configuration key `sim.multithreaded`) and choose the number of cores. The program's threads, created with `pthread_create` (the `clone` system call), share its memory and are scheduled onto the cores:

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
threads: 4 created on 4 contexts  switches 7  preemptions 0  migrations 1  futex waits 3
  instructions per thread (tid:insts) 1000:8588 1001:262519 1002:262519 1003:262519 1004:262521
coherence (mesi): c2c 191  invalidations 96  upgrades 69  downgrades 182  coherence misses 40 (true sharing 14, false sharing 26)
```

Without `--multithreaded`, `-s cores=N` keeps its usual meaning: every core runs its own copy of the program, and the copies share nothing. A program that tries to create a thread in that mode gets an error from `pthread_create`, and simpipe prints a note suggesting `--multithreaded`.

Both RISC-V and x86-64 programs work, linked with glibc or musl. The in-order core's hardware threads are hardware contexts too: `-p simpipe-mt --multithreaded` runs four threads on one barrel core, and `-p inorder-dual -s cores=2 -s inorder.threads=2 --multithreaded` runs them on two dual-threaded cores. `simpipe exec --multithreaded` runs a threaded program functionally, without timing, its threads taking turns.

## Bundled examples

Six small pthreads programs come prebuilt for both ISAs (`mt-psum` is the RISC-V build, `x86/mt-psum` the x86-64 one). Each checks its own result and prints `ok`. The thread count defaults to the number of hardware contexts the machine offers.

| Program | Arguments | What it shows |
|---|---|---|
| `mt-psum` | `[threads] [elements]` | Parallel sum: each thread fills and sums its slice of an array, then adds its partial sum under a mutex. Scaling with cores |
| `mt-counter` | `[threads] [increments]` | A shared counter behind a `pthread_mutex`: the lock and the counter move between the cores on every critical section |
| `mt-stencil` | `[threads] [points] [steps]` | A 1-D Jacobi stencil with a `pthread_barrier` after every step, checked against a serial run |
| `mt-prodcons` | `[producers] [consumers] [items]` | A bounded queue with a mutex and two condition variables |
| `mt-falseshare` | `[packed\|padded] [threads] [increments]` | Per-thread counters in one cache line (false sharing) or one line each |
| `mt-pingpong` | `[round trips]` | Two threads hand a token back and forth through memory: cache-to-cache transfer latency |

The sources and the build script are in [`examples/multicore`](https://github.com/leondavi/simpipe/tree/master/examples/multicore). Your own programs need only `-static -pthread`, for example `zig cc -target riscv64-linux-musl -static -O2 -pthread prog.c` (see [Running programs](running-programs.html#compiling-c-with-zig)).

## How threads run

**One process.** The program's memory and its Linux state (open files, heap, mappings, output) belong to the process; each thread has its own registers, including the RISC-V vector state (`vl`, `vtype` and `v0` to `v31`), and every thread runs with the configured `vector.vlen`. Functional execution remains one instruction at a time, in the order the timing models fetch instructions, cycle by cycle and core by core. Every run is therefore one sequentially consistent interleaving of the threads, decided only by the simulated timing: the same binary and configuration always produce the same output, interleaving and cycle count. Atomic instructions (RISC-V AMOs, x86-64 `lock` instructions and `xchg`) are atomic by construction, and a store by one thread to the 8 bytes another thread has reserved with `lr` makes that thread's `sc` fail.

**System calls.** `clone` and `clone3` create threads with the flags glibc and musl use (shared memory, files and signal handlers, a new thread pointer, parent and child thread-id words). `exit` ends one thread, writing 0 to its child-tid word and waking a waiter (this is how `pthread_join` waits); `exit_group` ends the process. `futex` supports wait, wake, requeue, compare-and-requeue, wake-op and the bitset variants; `set_tid_address`, `gettid`, `sched_yield` and `sched_getaffinity` (which reports one CPU per hardware context) complete the set. Creating processes (`fork`, `vfork`, `posix_spawn`) is not supported.

**Scheduling.** Hardware contexts are numbered so that threads spread over the cores first: context *k* is hardware thread *k* / `cores` of core *k* mod `cores`. The main thread starts on context 0. A thread that becomes runnable goes to the context it last ran on if that one is idle, else to the lowest-numbered idle context, else to the tail of a ready queue; a context whose thread blocks, exits or yields takes the head of the queue. With more runnable threads than contexts, a thread is preempted after `sim.thread_quantum` instructions (100,000 by default) when another one is ready: round robin. A context with no thread commits nothing until it gets one. Switching threads costs no extra cycles.

**Wrong-path execution.** With `ooo.wrong_path = true`, a thread's wrong path runs on its own registers and a store overlay of its own: its stores never enter the shared memory, so no other thread reads them and none breaks another thread's `lr` reservation, and the thread stays on its context until the branch resolves. Wrong-path loads and fetches do go through the caches and the coherence protocol, which changes only timing. As any timing change can, this changes the interleaving on several cores, and with it how long spin loops run; on one hardware context the threads interleave by instruction counts and commit exactly the same instructions with and without the wrong path.

**Blocking and deadlock.** A futex wait blocks its thread right after the system call. If every live thread is blocked, the run stops at once with an error that lists each thread and the futex it waits on. Timeouts do not measure time: a timed wait returns `-ETIMEDOUT` only when every other thread is blocked too.

**Limits.** `sim.max_insts` counts the instructions of all threads together. Warm-up, fast-forward, region-of-interest timing and sampled simulation are not available in this mode, and a configuration that asks for them is rejected.

## Cache coherence

When the threads run on two or more cores, the cores' private caches (L1I, L1D and L2) are kept coherent by a directory at the shared L3, with the MESI protocol, or MOESI with `-s mem.coherence.protocol=moesi`. Coherence is a timing model: the values a program reads always come from the one functional memory, and the directory decides what each access costs and which copies it invalidates.

The directory has an entry for every line any core has cached (it is unbounded, so it never evicts lines from the caches). A miss of a core's private caches is a request to the line's home, the L3 slice it maps to. The directory lookup takes the slice's hit latency. Then:

| Request | What happens | Latency (no interconnect) |
|---|---|---|
| Read, no other core owns the line | Data from the L3 (or memory); the line is Exclusive if no one else shares it | L1 + L2 + L3 hit, as without coherence |
| Read, another core owns the line | The home forwards the request; the owner looks the line up and sends it (a cache-to-cache transfer). The owner keeps a Shared copy: MESI writes a dirty line back to the L3, MOESI keeps it as Owned | L1 + L2 + L3 + owner's L2 |
| Write or atomic | As a read, and every other copy is invalidated: each sharer probes its caches and acknowledges | the data path, or the slowest acknowledgement |
| Write that hits a Shared line | An upgrade: request, grant and invalidations, without moving data | L1 + L3 + a sharer's L2 probe |
| Write that hits an Exclusive line | Becomes Modified silently | L1 hit |

The directory handles one ownership transaction per line at a time, as the transient states of a real protocol do: a request for a line whose previous transfer has not completed waits for it. A line that several cores keep writing therefore moves at most once per transaction latency, which is what makes contended lines slow.

Each core counts **coherence misses**: misses on lines it lost to another core's write. They are split, at 8-byte granularity, into **true sharing** (the core now uses a word that another core wrote) and **false sharing** (it does not: the line moved only because unrelated data shares it). The report names the lines with the most false-sharing misses; the addresses can be looked up in the program's symbol table.

| Statistic (`coherence` in the JSON) | Meaning |
|---|---|
| `c2c_transfers` | Misses served by another core's cache |
| `invalidations` | Copies invalidated in other cores' caches |
| `upgrades` | Writes that hit a Shared (or Owned) line and requested ownership without a cache miss |
| `downgrades`, `downgrade_writebacks` | Owners that kept only a shared copy after another core read the line, and the dirty lines MESI wrote back doing so |
| `coherence_misses`, `true_sharing_misses`, `false_sharing_misses` | As above; also per core in `core_coherence_misses` |
| `false_sharing_lines` | Up to eight `(line address, misses)` pairs, most first |

Runs of independent program copies (without `--multithreaded`) share no data and get no directory.

The directory works with every inclusion policy of the L2 and the L3 (`mem.l2.inclusion`, `mem.l3.inclusion`). An inclusive L3 that replaces a line removes it from every core's caches (a back-invalidation, not a coherence miss); an exclusive L3 hands a line up to the core that misses on it and takes back the lines the cores' L2s replace, each into its home slice over the interconnect.

## Interconnect and L3 slices

By default the L3 is one cache whose hit latency includes getting there, as in earlier versions. `mem.noc.topology` adds an on-chip network and splits the L3 into address-interleaved slices, one per core (or `mem.noc.l3_slices`), each with its share of the capacity and MSHRs and its own ports:

```shell
simpipe run mt-stencil -s cores=8 --multithreaded -s mem.noc.topology=mesh
```

| Topology | Model |
|---|---|
| `crossbar` | Every core and every slice has a port; each message makes one traversal of `hop_latency` cycles and contends for its destination port |
| `ring` | A bidirectional ring of tiles (core *i* and slice *i* share a tile); messages take the shorter direction |
| `mesh` | A 2-D grid of tiles (`mesh_columns` wide, or near-square), routed X first, then Y |

Every request, data response, write-back, forward, invalidation and acknowledgement crosses the network. Each hop costs `hop_latency` cycles; each link carries `link_bytes` per cycle, so a cache line (64 bytes plus an 8-byte header) occupies a 32-byte link for three cycles and a control message for one. Links are reserved cycle by cycle, so messages that share a link queue behind each other; the `noc` statistics report messages, hops, latency, contention cycles and the flits each link carried. With a topology, `mem.l3.hit_latency` is the latency of the slice itself, and the network adds the trip. One core with a ring has its slice on its own tile and runs exactly as without a network.

## Examples

**Scaling.** The parallel sum on 1 to 8 cores (`ooo-medium`, 65,536 elements). Filling the array is limited by memory bandwidth, so the speedup is below linear:

| Cores | Cycles | Speedup |
|---|---|---|
| 1 | 548,062 | 1.00 |
| 2 | 286,230 | 1.91 |
| 4 | 212,856 | 2.57 |
| 8 | 119,812 | 4.57 |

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
| `packed` (one line) | 159,208 | 9,954 | 9,890 |
| `padded` (a line each) | 48,282 | 79 | 13 |

Padding makes the same work 3.3 times faster; with eight threads on eight cores the gap grows to 6.3 times. A core that gets the line writes every increment waiting in its store buffer before the line moves on, so the line moves about every two increments.

**Ping-pong.** Each round trip of `mt-pingpong` moves the token's line twice: each hand-off is one coherence miss served by the other core (a cache-to-cache transfer) and one upgrade that invalidates the other copy. Between 1,000 and 2,000 round trips on two `ooo-medium` cores, the counters grow by exactly two of each per round trip, and a round trip costs 266 cycles, against a floor of 2 x (71 + 57) = 256 cycles from the configuration's latencies (L1D 3, L2 14, L3 40). A crossbar adds one traversal per message: about 30 cycles per round trip with the default 2-cycle hops.

## Limitations

- A store is visible to the other threads when it is executed functionally, at fetch, and a load sees the memory of that moment; there is no weaker memory model, and the coherence model decides only timing. A thread spinning on a flag sees the new value as soon as the writer fetches its store, while the cost of moving the line appears in the timing of the loads.
- Context switches and system calls cost no operating-system time; there are no TLBs, so no shootdowns.
- The directory is unbounded and changes state when a request is simulated.
- The memory controllers sit behind the L3 slices without network hops, and the energy model does not count the interconnect.
- Timed futex waits do not measure time (see above). Signals are not delivered to individual threads.
