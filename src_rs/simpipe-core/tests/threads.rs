//! Multithreaded processes beyond the basics (`sim.multithreaded`): timed
//! waits and sleeps on the simulated clock, affinity, operating-system
//! costs, per-thread statistics and snapshots, OpenMP runtimes and the
//! POSIX threads primitives on glibc and musl.

use simpipe_core::config::{preset, SimConfig};
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;
use simpipe_core::threads::{BlockReason, ThreadState, ThreadTime, ThreadingStats};

fn bin(isa: &str, name: &str) -> Program {
    let p = format!("{}/../../examples/bin/{isa}/{name}", env!("CARGO_MANIFEST_DIR"));
    Program::from_file(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

/// A program built locally by `examples/multicore/build_openmp.sh` (the
/// OpenMP kernels and the glibc build of mt-pthreads, which are not bundled:
/// their runtimes are not MIT-licensed). `SIMPIPE_OMP_BINS` names the
/// directory holding its `riscv/` and `x86/` outputs
/// (`examples/multicore/build`); without it, or without the program, the
/// caller skips with a message.
fn local_bin(isa: &str, name: &str) -> Option<Program> {
    let Some(dir) = std::env::var_os("SIMPIPE_OMP_BINS") else {
        eprintln!(
            "skipping {isa}/{name}: set SIMPIPE_OMP_BINS to the output directory of \
             examples/multicore/build_openmp.sh (examples/multicore/build) to run it"
        );
        return None;
    };
    let p = std::path::Path::new(&dir).join(isa).join(name);
    if !p.is_file() {
        eprintln!(
            "skipping {isa}/{name}: {} not found (build it with examples/multicore/build_openmp.sh)",
            p.display()
        );
        return None;
    }
    let s = p.to_str().expect("UTF-8 path");
    Some(Program::from_file(s).unwrap_or_else(|e| panic!("{s}: {e}")))
}

fn mt(name: &str, cores: u32) -> SimConfig {
    let mut c = preset(name).unwrap();
    c.cores = cores;
    c.sim.multithreaded = true;
    c
}

fn argv(args: &[&str]) -> Vec<String> {
    let mut v = vec!["prog".to_string()];
    v.extend(args.iter().map(|s| s.to_string()));
    v
}

fn run(cfg: SimConfig, prog: &Program, args: &[&str]) -> (SimStats, String) {
    let mut sim = Simulation::new(cfg, prog, &argv(args)).unwrap();
    let st = sim.run().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(st.stop_reason, "program exited");
    (st, sim.output())
}

/// Everything but host time and speed.
fn timing(st: &SimStats) -> String {
    let mut st = st.clone();
    st.host_seconds = 0.0;
    st.kips = 0.0;
    st.to_json()
}

fn threading(st: &SimStats) -> &ThreadingStats {
    st.threading.as_ref().expect("threading statistics")
}

/// RISC-V assembly: the main thread starts a child that spins for
/// `spin` loop iterations, waits 1 ms on a futex nobody wakes (`FUTEX_WAIT`
/// with a relative timeout) or sleeps 1 ms (`nanosleep`), then joins the
/// child. Exit code 0 if the wait returned what it should.
fn timed_program(sleep: bool, spin: u64) -> Program {
    let wait = if sleep {
        "    la   a0, ts\n    li   a1, 0\n    li   a7, 101            # nanosleep\n    ecall\n    mv   s0, a0\n    li   t1, 0\n"
    } else {
        "    la   a0, word\n    li   a1, 128            # FUTEX_WAIT_PRIVATE\n    li   a2, 0\n    la   a3, ts\n    li   a7, 98             # futex\n    ecall\n    mv   s0, a0\n    li   t1, -110           # -ETIMEDOUT\n"
    };
    Program::RiscvAsm(format!(
        "
    .text
_start:
    li   a0, 0x1210900      # CLONE_VM|SIGHAND|THREAD|CHILD_CLEARTID|CHILD_SETTID
    li   a1, 0
    li   a2, 0
    li   a3, 0
    la   a4, ctid
    li   a7, 220            # clone
    ecall
    beqz a0, child
{wait}
join:
    la   a0, ctid
    lw   a2, 0(a0)
    beqz a2, joined
    li   a1, 0
    li   a3, 0
    li   a7, 98
    ecall
    j    join
joined:
    li   a0, 0
    beq  s0, t1, done
    li   a0, 1
done:
    li   a7, 94             # exit_group
    ecall
child:
    li   t0, {spin}
spin:
    addi t0, t0, -1
    bnez t0, spin
    li   a0, 0
    li   a7, 93             # exit
    ecall
    .data
    .align 3
ts:
    .dword 0, 1000000       # 1 ms
word:
    .word 0
ctid:
    .word 0
"
    ))
}

/// A timed futex wait expires when the simulated clock reaches its
/// deadline, while another thread keeps running: 1 ms at 3 GHz is exactly
/// 3,000,000 cycles blocked. A sleep blocks only the sleeping thread for
/// the same time. Skipping idle cycles changes nothing.
#[test]
fn timed_waits_and_sleeps_end_on_the_simulated_clock() {
    for sleep in [false, true] {
        let label = if sleep { "nanosleep" } else { "futex wait" };
        // The child spins much longer than 1 ms: under the old rule (a
        // timeout expires only when every thread is blocked) the wait would
        // last until the child exits.
        let prog = timed_program(sleep, 4_000_000);
        let (st, _) = run(mt("ooo-medium", 2), &prog, &[]);
        assert_eq!(st.exit_code, Some(0), "{label}: wrong return value");
        let t = threading(&st);
        let main = &t.threads[0];
        let blocked = if sleep { main.time.sleep } else { main.time.futex };
        assert_eq!(blocked, 3_000_000, "{label}: {:?}", main.time);
        assert_eq!((main.futex_timeouts, main.sleeps), if sleep { (0, 1) } else { (1, 0) }, "{label}");
        assert!(main.time.join > 0, "{label}: the child outlived the wait: {:?}", main.time);
        assert_eq!(main.lifetime(), st.cycles, "{label}: states cover the run");
        // One context: the wait still ends on time; the child runs meanwhile.
        let (one, _) = run(mt("ooo-medium", 1), &timed_program(sleep, 200_000), &[]);
        assert_eq!(one.exit_code, Some(0));
        let m = &threading(&one).threads[0];
        assert_eq!(if sleep { m.time.sleep } else { m.time.futex }, 3_000_000, "{label} on one context");
        // Idle skipping is exact.
        let prog = timed_program(sleep, 1_000);
        let mut out = vec![];
        for skip in [true, false] {
            let mut sim = Simulation::new(mt("ooo-small", 2), &prog, &argv(&[])).unwrap();
            sim.set_idle_skip(skip);
            out.push(timing(&sim.run().unwrap()));
        }
        assert_eq!(out[0], out[1], "{label}");
    }
}

/// Every thread blocked forever is still a clean deadlock error, which
/// names the threads and what they wait for.
#[test]
fn a_deadlock_without_timeouts_is_reported() {
    let prog = Program::RiscvAsm(
        "la a0, w\nli a1, 0\nli a2, 0\nli a3, 0\nli a7, 98\necall\nli a7, 93\necall\n.data\nw: .word 0\n".into(),
    );
    let mut sim = Simulation::new(mt("ooo-small", 2), &prog, &argv(&[])).unwrap();
    let err = sim.run().unwrap_err().to_string();
    assert!(err.contains("deadlock") && err.contains("thread 1000 on futex"), "{err}");
}

/// The POSIX threads primitives (mutex kinds, condition variables and
/// their timed waits, rwlocks, barriers, semaphores, TLS, once, detached
/// threads, join values, sleeps, affinity) on musl (bundled) and glibc
/// (built locally, see `local_bin`), both ISAs.
#[test]
fn pthread_primitives_work_on_glibc_and_musl() {
    for isa in ["riscv", "x86"] {
        let progs = [
            Some(("mt-pthreads", bin(isa, "mt-pthreads"))),
            local_bin(isa, "mt-pthreads-glibc").map(|p| ("mt-pthreads-glibc", p)),
        ];
        for (prog, p) in progs.into_iter().flatten() {
            for cfg in [mt("ooo-medium", 4), mt("ooo-small", 1), mt("simpipe-mt", 1)] {
                let label = format!("{isa}/{prog} on {} x{}", cfg.name, cfg.cores);
                let (st, out) = run(cfg, &p, &["3"]);
                assert!(out.ends_with("threads 3: all ok\n"), "{label}:\n{out}");
                assert_eq!(st.exit_code, Some(0), "{label}");
                let t = threading(&st);
                assert!(t.futex_timeouts >= 4 && t.sleeps >= 3, "{label}: {} {}", t.futex_timeouts, t.sleeps);
            }
        }
    }
    // Deterministic.
    let (a, _) = run(mt("ooo-medium", 4), &bin("riscv", "mt-pthreads"), &["4"]);
    let (b, _) = run(mt("ooo-medium", 4), &bin("riscv", "mt-pthreads"), &["4"]);
    assert_eq!(timing(&a), timing(&b));
}

/// OpenMP programs with GCC's runtime (libgomp) and LLVM's (libomp), on
/// both ISAs: worksharing loops, reductions, barriers, critical sections,
/// atomics, locks and tasks. The team size defaults to the hardware
/// contexts (from the affinity mask the runtimes read). The programs are
/// built locally (see `local_bin`); the test skips without them.
#[test]
fn openmp_programs_run_with_libgomp_and_libomp() {
    let progs: Vec<_> = ["riscv", "x86"]
        .iter()
        .flat_map(|&isa| ["omp-kernels", "omp-kernels-llvm"].map(|n| (isa, n)))
        .map(|(isa, n)| (isa, n, local_bin(isa, n)))
        .collect();
    if progs.iter().any(|p| p.2.is_none()) {
        return;
    }
    let get = |isa: &str, n: &str| progs.iter().find(|p| p.0 == isa && p.1 == n).and_then(|p| p.2.clone()).unwrap();
    for isa in ["riscv", "x86"] {
        for prog in ["omp-kernels", "omp-kernels-llvm"] {
            let label = format!("{isa}/{prog}");
            let (st, out) = run(mt("ooo-medium", 4), &get(isa, prog), &[]);
            assert_eq!(st.exit_code, Some(0), "{label}:\n{out}");
            let lines: Vec<&str> = out.lines().collect();
            assert_eq!(lines.len(), 5, "{label}:\n{out}");
            assert!(lines.iter().all(|l| l.contains("threads 4 ") && l.ends_with(" ok")), "{label}:\n{out}");
            assert_eq!(threading(&st).threads_created, 3, "{label}");
            assert!(st.unknown_syscalls.is_empty(), "{label}: {:?}", st.unknown_syscalls);
        }
    }
    // More threads than contexts, with time slices, and an in-order core.
    let mut cfg = mt("ooo-small", 2);
    cfg.sim.thread_quantum = 20_000;
    let (st, out) = run(cfg, &get("riscv", "omp-kernels"), &["critical", "4", "300"]);
    assert_eq!(out, "critical   threads 4 iterations 300 critical 1200 atomic 1200 lock 1200 ok\n");
    assert!(threading(&st).preemptions > 0);
    let (_, out) = run(mt("simpipe-mt", 1), &get("x86", "omp-kernels-llvm"), &["tasks", "4", "14"]);
    assert_eq!(out, "tasks      threads 4 fib(14) 377 squares 2646700 ok\n");
}

/// Operating-system costs are charged exactly: every context switch costs
/// `context_switch_cycles` and every woken thread `futex_wake_cycles`, and
/// with all costs zero (the default) nothing changes.
#[test]
fn operating_system_costs_are_charged_exactly() {
    let prog = bin("riscv", "mt-prodcons");
    let args = ["2", "2", "200"];
    let base = run(mt("ooo-small", 2), &prog, &args).0;
    assert_eq!(threading(&base).os_cycles, 0);
    let mut cfg = mt("ooo-small", 2);
    cfg.sim.os.context_switch_cycles = 500;
    let (cs, out) = run(cfg, &prog, &args);
    assert_eq!(out, "producers 2 consumers 2 items 200 total 20100 ok\n");
    let t = threading(&cs);
    assert_eq!(t.os_cycles, 500 * t.context_switches);
    assert_eq!(t.os_cycles, t.context_stats.iter().map(|c| c.os_cycles).sum::<u64>());
    assert_eq!(t.os_cycles, t.threads.iter().map(|th| th.time.os).sum::<u64>());
    assert!(cs.cycles > base.cycles);
    let mut cfg = mt("ooo-small", 2);
    cfg.sim.os.futex_wake_cycles = 300;
    let (fw, _) = run(cfg, &prog, &args);
    let t = threading(&fw);
    assert_eq!(t.os_cycles, 300 * t.futex_wakeups);
    let mut cfg = mt("ooo-small", 2);
    cfg.sim.os.syscall_cycles = 1000;
    let (sc, _) = run(cfg, &prog, &args);
    let t = threading(&sc);
    assert!(t.os_cycles >= 1000 * t.futex_waits && t.os_cycles.is_multiple_of(1000), "{}", t.os_cycles);
    // Out-of-range costs are rejected.
    let mut bad = mt("ooo-small", 2);
    bad.sim.os.syscall_cycles = u64::MAX;
    assert!(bad.validate().unwrap_err().to_string().contains("sim.os.syscall_cycles"));
}

/// Affinity: threads pinned with pthread_setaffinity_np run only on their
/// context (their cycles are all there), and compact placement fills a
/// core's hardware threads first.
#[test]
fn affinity_and_placement_steer_threads() {
    let (st, out) = run(mt("ooo-medium", 4), &bin("riscv", "mt-pthreads"), &["4"]);
    assert!(out.contains("affinity               ok"), "{out}");
    let t = threading(&st);
    // The last four threads are the pinned ones: thread i on context 3 - i.
    let pinned = &t.threads[t.threads.len() - 4..];
    for (i, th) in pinned.iter().enumerate() {
        let used: Vec<usize> = th.context_cycles.iter().enumerate().filter(|(_, &c)| c > 0).map(|(k, _)| k).collect();
        assert_eq!(used.last(), Some(&(3 - i)), "thread {}: {:?}", th.tid, th.context_cycles);
        assert_eq!(th.affinity, [(3 - i) as u32], "thread {}", th.tid);
    }
    // Two dual-threaded in-order cores, two threads: spread puts the second
    // on core 1 (context 1), compact on core 0 (context 2).
    for (placement, ctx) in [("spread", 1), ("compact", 2)] {
        let mut cfg = mt("inorder-dual", 2);
        cfg.inorder.threads = 2;
        cfg.set("sim.thread_placement", placement).unwrap();
        let (st, _) = run(cfg, &bin("riscv", "mt-psum"), &["2", "4000"]);
        let t = threading(&st);
        assert_eq!(t.placement, placement);
        assert!(t.threads[1].context_cycles.get(ctx).is_some_and(|&c| c > 0), "{placement}: {:?}", t.threads[1]);
    }
}

/// Per-thread statistics: the states partition each thread's lifetime, the
/// running cycles on each context add up, and a thread blocked in
/// pthread_join (glibc waits on the child-tid word) is told apart.
#[test]
fn per_thread_statistics_are_consistent() {
    // musl (bundled), and glibc when built locally (see `local_bin`): glibc's
    // pthread_join waits on the child-tid word, which is told apart as a join.
    let progs =
        [Some((false, bin("riscv", "mt-pthreads"))), local_bin("riscv", "mt-pthreads-glibc").map(|p| (true, p))];
    for (glibc, prog) in progs.into_iter().flatten() {
        let (st, _) = run(mt("ooo-medium", 2), &prog, &["2"]);
        let t = threading(&st);
        assert_eq!(t.cycles, st.cycles);
        for th in &t.threads {
            let ThreadTime { running, .. } = th.time;
            assert_eq!(th.context_cycles.iter().sum::<u64>(), running, "thread {}", th.tid);
            let end = th.exit_cycle.unwrap_or(st.cycles);
            assert_eq!(th.lifetime(), end - th.created_cycle, "thread {}", th.tid);
            assert_eq!(th.futex_wait_cycles, th.time.futex + th.time.join);
            assert!(th.history.len() <= simpipe_core::threads::HISTORY_RUNS);
            assert!(th.history.windows(2).all(|w| w[0].end <= w[1].start), "thread {}", th.tid);
        }
        if glibc {
            assert!(t.threads[0].time.join > 0, "the main thread joins: {:?}", t.threads[0].time);
        }
        let busy: u64 = t.context_stats.iter().map(|c| c.busy_cycles).sum();
        assert_eq!(busy, t.threads.iter().map(|th| th.time.running).sum::<u64>());
        assert_eq!(t.context_insts, t.context_stats.iter().map(|c| c.insts).collect::<Vec<_>>());
        let report = st.report();
        let head = report.lines().find(|l| l.trim_start().starts_with("thread ")).expect("thread table");
        assert!(head.contains("join") && head.contains("cores") && head.contains("sleep"), "{report}");
    }
}

/// The live snapshot agrees with itself at every step: a running thread is
/// on the context that names it, and blocked threads say why.
#[test]
fn thread_snapshots_are_consistent_while_running() {
    let mut sim = Simulation::new(mt("ooo-medium", 2), &timed_program(false, 300_000), &argv(&[])).unwrap();
    let mut saw_blocked = false;
    while sim.step(20_000).unwrap() {
        let s = sim.thread_snapshot();
        assert!(s.multithreaded);
        assert_eq!(s.contexts.len(), 2);
        for c in &s.contexts {
            assert_eq!((c.core, c.hw_thread), (c.ctx % 2, c.ctx / 2));
            if let Some(tid) = c.tid {
                let t = s.threads.iter().find(|t| t.tid == tid).unwrap();
                assert_eq!((t.state, t.ctx), (ThreadState::Running, Some(c.ctx)));
                assert!(c.pc.is_some_and(|pc| pc != 0));
            }
        }
        for t in &s.threads {
            if t.state == ThreadState::Blocked {
                saw_blocked = true;
                assert!(t.blocked.is_some());
                if t.blocked == Some(BlockReason::Futex) && t.tid == 1000 {
                    assert!(t.wake_at.is_some_and(|w| w > s.cycle), "a timed wait ends later");
                }
            }
        }
    }
    assert!(saw_blocked);
    // Without sim.multithreaded: one entry per hardware context.
    let mut cfg = preset("inorder-dual").unwrap();
    cfg.cores = 2;
    cfg.inorder.threads = 2;
    let mut sim = Simulation::new(cfg, &bin("riscv", "dhrystone"), &argv(&[])).unwrap();
    sim.step(1_000).unwrap();
    let s = sim.thread_snapshot();
    assert!(!s.multithreaded);
    assert_eq!(
        s.contexts.iter().map(|c| (c.ctx, c.core, c.hw_thread)).collect::<Vec<_>>(),
        [(0, 0, 0), (1, 1, 0), (2, 0, 1), (3, 1, 1)]
    );
    assert!(s.threads.iter().all(|t| t.state == ThreadState::Running && t.pc != 0));
}

/// A RISC-V program that creates `n` threads one after another with raw
/// `clone` calls; each thread exits at once and the parent waits for its
/// child-tid word to clear (as `pthread_join` does) before the next.
fn create_join_loop(n: u32) -> Program {
    Program::RiscvAsm(format!(
        "
    .text
_start:
    li   s0, {n}
    la   s1, ctid
loop:
    beqz s0, done
    li   a0, 0x1210900      # CLONE_VM|SIGHAND|THREAD|CHILD_CLEARTID|CHILD_SETTID
    li   a1, 0
    li   a2, 0
    li   a3, 0
    mv   a4, s1
    li   a7, 220            # clone
    ecall
    beqz a0, child
wait:
    lw   a2, 0(s1)
    beqz a2, joined
    mv   a0, s1
    li   a1, 0              # FUTEX_WAIT
    li   a3, 0
    li   a7, 98             # futex
    ecall
    j    wait
joined:
    addi s0, s0, -1
    j    loop
child:
    li   a0, 0
    li   a7, 93             # exit (this thread)
    ecall
done:
    li   a0, 0
    li   a7, 94             # exit_group
    ecall
    .data
ctid:
    .word 0
"
    ))
}

/// Exited threads free their architectural state and do not count against
/// the thread limit: more than `MAX_THREADS` threads created and joined one
/// after another all run, and only the live ones keep a frontend.
#[test]
fn threads_created_and_joined_in_sequence_have_no_limit_and_free_their_state() {
    use simpipe_core::threads::{locked, run_functional, MAX_THREADS};
    let n = MAX_THREADS as u32 + 100;
    let (fe, _) = create_join_loop(n).frontend_io(&["loop".into()], &Default::default(), false).unwrap();
    let (_, p) = run_functional(fe, u64::MAX, 1_000).unwrap();
    let mut p = locked(&p);
    assert_eq!(p.exit_code(), Some(0));
    let st = p.stats();
    assert_eq!(st.threads_created, n as u64);
    assert!(st.threads.iter().skip(1).all(|t| t.exit_code == Some(0)), "every thread ran and exited");
    assert_eq!(st.threads.last().unwrap().tid, 1000 + n, "thread ids stay unique");
    assert_eq!(p.live_frontends(), 1, "only the main thread keeps its registers");
    // The same with timing, on two cores: identical every time.
    let mut cfg = mt("ooo-small", 2);
    cfg.sim.max_insts = 0;
    let prog = create_join_loop(300);
    let (a, _) = run(cfg.clone(), &prog, &[]);
    let (b, _) = run(cfg, &prog, &[]);
    assert_eq!(a.threading.as_ref().unwrap().threads_created, 300);
    assert_eq!(timing(&a), timing(&b));
}

/// Timed waits and sleeps on simultaneously multithreaded out-of-order
/// cores: every SMT thread is a hardware context, a context that waits
/// lets its core sleep until the timer wakes the thread, and the wait still
/// lasts exactly 1 ms (3,000,000 cycles at 3 GHz) while the other thread
/// runs on the same core. The POSIX primitives with their timed waits work
/// too, and skipping idle cycles changes nothing.
#[test]
fn timed_waits_work_on_smt_cores() {
    let smt = |cores: u32, threads: u32| {
        let mut c = mt("ooo-medium", cores);
        c.ooo.threads = threads;
        c
    };
    for sleep in [false, true] {
        let label = if sleep { "nanosleep" } else { "futex wait" };
        for (cores, threads) in [(1, 2), (2, 2)] {
            let (st, _) = run(smt(cores, threads), &timed_program(sleep, 4_000_000), &[]);
            assert_eq!(st.exit_code, Some(0), "{label} on {cores} x {threads}");
            let t = threading(&st);
            assert_eq!(t.contexts, cores * threads, "{label}");
            let main = &t.threads[0];
            assert_eq!(if sleep { main.time.sleep } else { main.time.futex }, 3_000_000, "{label}: {:?}", main.time);
            assert!(main.time.join > 0, "{label}: the child outlived the wait");
        }
        let prog = timed_program(sleep, 1_000);
        let mut out = vec![];
        for skip in [true, false] {
            let mut sim = Simulation::new(smt(1, 2), &prog, &argv(&[])).unwrap();
            sim.set_idle_skip(skip);
            out.push(timing(&sim.run().unwrap()));
        }
        assert_eq!(out[0], out[1], "{label}: idle skipping on an SMT core");
    }
    for isa in ["riscv", "x86"] {
        let (st, out) = run(smt(1, 4), &bin(isa, "mt-pthreads"), &["3"]);
        assert!(out.ends_with("threads 3: all ok\n"), "{isa}:\n{out}");
        let t = threading(&st);
        assert!(t.futex_timeouts >= 4 && t.sleeps >= 3, "{isa}: {} {}", t.futex_timeouts, t.sleeps);
    }
}
