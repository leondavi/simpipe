//! Simultaneous multithreading in the out-of-order core (`ooo.threads`):
//! throughput of independent threads, shared and partitioned structures,
//! fetch policies, determinism and exact execution of multithreaded
//! programs on SMT cores.

use simpipe_core::config::{preset, SimConfig, SmtBpredHistory, SmtFetchPolicy, SmtSharing};
use simpipe_core::cpu::HwThreadRun;
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;

fn bin(isa: &str, name: &str) -> Program {
    let p = format!("{}/../../examples/bin/{isa}/{name}", env!("CARGO_MANIFEST_DIR"));
    Program::from_file(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

/// `name` with `threads` SMT threads (the vector register file sizes
/// itself for them).
fn smt(name: &str, threads: u32) -> SimConfig {
    let mut c = preset(name).unwrap();
    c.ooo.threads = threads;
    c
}

/// Every structure shared or every structure partitioned.
fn sharing(c: &mut SimConfig, s: SmtSharing) {
    let m = &mut c.ooo.smt;
    (m.rob, m.iq, m.lq, m.sq, m.regs, m.store_buffer) = (s, s, s, s, s, s);
}

fn run_multi(cfg: SimConfig, progs: &[Program]) -> SimStats {
    let mut sim = Simulation::new_multi(cfg, progs, &[]).unwrap();
    let st = sim.run().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(st.stop_reason, "program exited");
    st
}

/// Everything but host time and speed.
fn timing(st: &SimStats) -> String {
    let mut st = st.clone();
    st.host_seconds = 0.0;
    st.kips = 0.0;
    st.to_json()
}

/// A dependency chain: `iters` iterations of 16 dependent adds.
fn chain(iters: u32) -> Program {
    let body: String = (0..16).map(|_| "  addi a0, a0, 1\n").collect();
    Program::RiscvAsm(format!(
        ".text\n_start:\n  li t6, {iters}\nloop:\n{body}  addi t6, t6, -1\n  bnez t6, loop\n  li a0, 0\n  li a7, 93\n  ecall\n"
    ))
}

/// A memory-bound thread: builds a ring of `nodes` pointers 4160 bytes
/// apart (a new line and page each), then follows it `laps` times with
/// dependent loads that miss in every cache.
fn chase(nodes: u32, laps: u32) -> Program {
    Program::RiscvAsm(format!(
        ".text\n_start:\n  li s0, 0x10000000\n  li s1, 4160\n  li t0, {nodes}\n  mv t1, s0\nbuild:\n  add t2, t1, s1\n  \
         sd t2, 0(t1)\n  mv t1, t2\n  addi t0, t0, -1\n  bnez t0, build\n  sub t1, t1, s1\n  sd s0, 0(t1)\n  \
         li t0, {laps}\n  mv a0, s0\nlap:\n  li t3, {nodes}\nwalk:\n  ld a0, 0(a0)\n  addi t3, t3, -1\n  bnez t3, walk\n  \
         addi t0, t0, -1\n  bnez t0, lap\n  li a0, 0\n  li a7, 93\n  ecall\n"
    ))
}

/// A compute thread with plenty of parallelism: 16 independent adds per
/// iteration.
fn wide(iters: u32) -> Program {
    let regs = ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"];
    let body: String = regs.iter().map(|r| format!("  addi {r}, {r}, 1\n")).collect();
    Program::RiscvAsm(format!(
        ".text\n_start:\n  li t6, {iters}\nloop:\n{body}  addi t6, t6, -1\n  bnez t6, loop\n  li a0, 0\n  li a7, 93\n  ecall\n"
    ))
}

/// A thread whose micro-ops wait long in the issue queue: a chain of
/// dependent divisions (one non-pipelined divider).
fn divs(iters: u32) -> Program {
    let body: String = (0..8).map(|_| "  div a0, a0, a1\n").collect();
    Program::RiscvAsm(format!(
        ".text\n_start:\n  li a0, 12345\n  li a1, 1\n  li t6, {iters}\nloop:\n{body}  addi t6, t6, -1\n  bnez t6, loop\n  \
         li a0, 0\n  li a7, 93\n  ecall\n"
    ))
}

/// One thread alone on a single-threaded core of the same preset.
fn alone(name: &str, p: &Program) -> SimStats {
    run_multi(preset(name).unwrap(), std::slice::from_ref(p))
}

/// Two independent dependency chains on a wide core approach twice the
/// throughput of one: each is latency-bound at one add per cycle, and the
/// core has the width for both.
#[test]
fn two_dependency_chains_double_the_throughput() {
    let mut one = preset("ooo-large").unwrap();
    one.mem.perfect = true;
    let p = chain(3000);
    let single = run_multi(one.clone(), std::slice::from_ref(&p));
    let mut two = smt("ooo-large", 2);
    two.mem.perfect = true;
    let both = run_multi(two, &[p.clone(), p]);
    assert_eq!(both.insts, 2 * single.insts);
    let gain = both.ipc / single.ipc;
    assert!(gain > 1.9 && gain <= 2.0 + 1e-9, "throughput gain {gain:.3} (IPC {} vs {})", both.ipc, single.ipc);
    let t = &both.cores[0].smt_threads;
    assert_eq!(t.len(), 2);
    for s in t {
        // 18 instructions per 16-cycle chain, as alone.
        assert!((s.ipc - single.ipc).abs() / single.ipc < 0.05, "thread {} IPC {}", s.thread, s.ipc);
        assert_eq!(s.insts, single.insts);
    }
    // The per-thread top-down slots add up to the core's.
    let c = &both.cores[0];
    assert_eq!(t.iter().map(|s| s.topdown.slots).sum::<u64>(), c.topdown.slots);
    assert_eq!(t.iter().map(|s| s.insts).sum::<u64>(), c.insts);
}

/// A memory-bound thread and a compute-bound thread overlap: the compute
/// thread fills the cycles in which the other waits for memory, so the
/// pair finishes far sooner than the two one after the other.
#[test]
fn memory_and_compute_threads_overlap() {
    let mem = chase(4096, 1);
    let m = alone("ooo-medium", &mem);
    // A compute thread that runs about as long as the memory thread alone.
    let iters = (m.cycles / 16).max(100) as u32;
    let cpu = chain(iters);
    let c = alone("ooo-medium", &cpu);
    let both = run_multi(smt("ooo-medium", 2), &[mem, cpu]);
    let t = &both.cores[0].smt_threads;
    let (sm, sc) = (&t[0], &t[1]);
    assert_eq!((sm.insts, sc.insts), (m.insts, c.insts));
    // The compute thread keeps its speed, the memory thread loses some of
    // its own to the sharing...
    assert!(sc.cycles as f64 <= 1.05 * c.cycles as f64, "compute thread {} vs {} alone", sc.cycles, c.cycles);
    assert!(sm.cycles as f64 <= 1.4 * m.cycles as f64, "memory thread {} vs {} alone", sm.cycles, m.cycles);
    // ...and the pair takes much less than the sum.
    let gain = (m.cycles + c.cycles) as f64 / both.cycles as f64;
    assert!(gain > 1.45, "throughput gain {gain:.2} ({} + {} vs {})", m.cycles, c.cycles, both.cycles);
    // The memory thread is back-end memory bound, the compute one is not.
    assert!(sm.topdown.backend_memory > sm.topdown.slots / 2, "{:?}", sm.topdown);
    assert!(sc.topdown.backend_memory < sc.topdown.slots / 10, "{:?}", sc.topdown);
}

/// The largest number of reorder-buffer entries each thread holds over a run.
fn max_rob(cfg: SimConfig, progs: &[Program]) -> Vec<u32> {
    let mut sim = Simulation::new_multi(cfg, progs, &[]).unwrap();
    let mut max = vec![0u32; 2];
    while sim.step(1).unwrap() {
        for s in sim.hw_threads() {
            max[s.thread as usize] = max[s.thread as usize].max(s.rob);
        }
    }
    max
}

/// A partitioned ROB caps each thread at its share; a shared one lets the
/// memory-bound thread take far more.
#[test]
fn static_partitioning_limits_each_thread_to_its_share() {
    let progs = [chase(600, 1), chain(400)];
    let mut part = smt("ooo-medium", 2);
    sharing(&mut part, SmtSharing::Shared);
    part.ooo.smt.rob = SmtSharing::Partitioned;
    let share = part.ooo.rob_size / 2;
    let m = max_rob(part, &progs);
    assert_eq!(m[0], share, "the memory thread fills exactly its half");
    assert!(m[1] <= share);
    let mut shared = smt("ooo-medium", 2);
    sharing(&mut shared, SmtSharing::Shared);
    let rob = shared.ooo.rob_size;
    let m = max_rob(shared, &progs);
    assert!(m[0] > share + share / 2 && m[0] <= rob, "shared ROB: memory thread holds {}", m[0]);
}

/// Round-robin fetch gives two identical threads the same number of fetch
/// cycles (to within one).
#[test]
fn round_robin_splits_fetch_evenly() {
    let mut cfg = smt("ooo-medium", 2);
    cfg.mem.perfect = true;
    cfg.ooo.smt.fetch_policy = SmtFetchPolicy::Rr;
    let p = chain(1000);
    let st = run_multi(cfg, &[p.clone(), p]);
    let t = &st.cores[0].smt_threads;
    let (a, b) = (t[0].fetch_cycles as i64, t[1].fetch_cycles as i64);
    assert!((a - b).abs() <= 2, "fetch cycles {a} vs {b}");
    assert!((t[0].fetch_share - 0.5).abs() < 0.01);
}

/// ICOUNT steers fetch away from the thread whose instructions wait in the
/// issue queue (here a chain of divisions), so a thread with parallelism
/// sharing the window keeps more of its speed than under round robin,
/// which lets the slow thread fill the shared issue queue.
#[test]
fn icount_favours_the_thread_that_moves() {
    let progs = [divs(400), wide(3000)];
    let mut res = vec![];
    for policy in [SmtFetchPolicy::Rr, SmtFetchPolicy::Icount] {
        let mut cfg = smt("ooo-medium", 2);
        sharing(&mut cfg, SmtSharing::Shared);
        cfg.ooo.smt.fetch_policy = policy;
        cfg.mem.perfect = true;
        let st = run_multi(cfg, &progs);
        res.push(st.cores[0].smt_threads.clone());
    }
    let (rr, ic) = (&res[0], &res[1]);
    assert!(ic[1].ipc > 2.0 * rr[1].ipc, "parallel thread IPC: ICOUNT {} vs RR {}", ic[1].ipc, rr[1].ipc);
    // Round robin lets the divisions fill the issue queue, which then
    // stalls the other thread at dispatch; ICOUNT does not.
    assert!(rr[1].stalls.iq_full > 10_000, "{:?}", rr[1].stalls);
    assert_eq!(ic[1].stalls.iq_full, 0, "{:?}", ic[1].stalls);
    // The divider bounds the slow thread either way (to within the few
    // cycles its last iterations wait for fetch).
    assert!(ic[0].cycles.abs_diff(rr[0].cycles) * 1000 <= rr[0].cycles, "{} vs {}", ic[0].cycles, rr[0].cycles);
}

/// The same configuration gives the same results twice, and skipping idle
/// cycles gives exactly the results of ticking every cycle, in every SMT
/// mode (shared and per-thread histories, wrong-path fetch, both fetch
/// policies, shared and partitioned structures).
#[test]
fn smt_is_deterministic_and_idle_skipping_is_exact() {
    let progs = [bin("riscv", "embench-crc32"), bin("riscv", "dhrystone")];
    for (k, (hist, wp, policy, s)) in [
        (SmtBpredHistory::PerThread, false, SmtFetchPolicy::Icount, SmtSharing::Partitioned),
        (SmtBpredHistory::Shared, true, SmtFetchPolicy::Rr, SmtSharing::Shared),
        (SmtBpredHistory::PerThread, true, SmtFetchPolicy::Icount, SmtSharing::Shared),
    ]
    .into_iter()
    .enumerate()
    {
        let mut cfg = smt("ooo-medium", 2);
        cfg.sim.max_insts = 150_000;
        cfg.ooo.smt.bpred_history = hist;
        cfg.ooo.smt.fetch_policy = policy;
        cfg.ooo.wrong_path = wp;
        sharing(&mut cfg, s);
        let mut runs = vec![];
        for skip in [true, true, false] {
            let mut sim = Simulation::new_multi(cfg.clone(), &progs, &[]).unwrap();
            sim.set_idle_skip(skip);
            runs.push(timing(&sim.run().unwrap()));
        }
        assert_eq!(runs[0], runs[1], "case {k}: a second run differs");
        assert_eq!(runs[0], runs[2], "case {k}: idle skipping changes the results");
    }
}

/// Any SMT setting is irrelevant to a single-threaded core.
#[test]
fn one_thread_ignores_the_smt_settings() {
    let p = bin("riscv", "embench-edn");
    let mut base = preset("ooo-medium").unwrap();
    base.sim.max_insts = 100_000;
    let mut other = base.clone();
    other.ooo.smt.fetch_policy = SmtFetchPolicy::Rr;
    other.ooo.smt.bpred_history = SmtBpredHistory::Shared;
    sharing(&mut other, SmtSharing::Partitioned);
    let run = |c: SimConfig| Simulation::new(c, &p, &[]).unwrap().run().unwrap();
    let a = run(base);
    let mut b = run(other);
    b.meta = a.meta.clone();
    assert_eq!(timing(&a), timing(&b));
    assert!(a.cores[0].smt_threads.is_empty());
    assert!(!a.to_json().contains("smt_threads"), "single-threaded results have no SMT section");
}

const PROGRAMS: [(&str, &[&str], &str); 6] = [
    ("mt-psum", &["4", "20000"], "threads 4 elements 20000 sum 9990000 ok\n"),
    ("mt-counter", &["4", "200"], "threads 4 counter 800 ok\n"),
    ("mt-stencil", &["4", "512", "10"], "threads 4 points 512 steps 10 checksum 25429587 ok\n"),
    ("mt-prodcons", &["2", "2", "300"], "producers 2 consumers 2 items 300 total 45150 ok\n"),
    ("mt-falseshare", &["packed", "4", "1000"], "packed threads 4 total 4000 ok\n"),
    ("mt-pingpong", &["100"], "round trips 100 token 200 ok\n"),
];

/// Multithreaded programs run exactly on SMT cores: each SMT thread is a
/// hardware context the scheduler places threads on. The output equals
/// that of single-threaded cores, with and without wrong-path fetch, on
/// one or two cores and for both ISAs.
#[test]
fn multithreaded_programs_are_exact_on_smt_cores() {
    for (name, args, want) in PROGRAMS {
        for isa in ["riscv", "x86"] {
            let prog = bin(isa, name);
            let mut argv = vec!["prog".to_string()];
            argv.extend(args.iter().map(|s| s.to_string()));
            for (cores, threads, wp) in [(1, 4, false), (2, 2, true), (1, 2, false)] {
                let mut cfg = smt("ooo-medium", threads);
                cfg.cores = cores;
                cfg.sim.multithreaded = true;
                cfg.ooo.wrong_path = wp;
                let label = format!("{isa} {name} on {cores} x {threads} threads, wrong path {wp}");
                let mut sim = Simulation::new(cfg, &prog, &argv).unwrap();
                let st = sim.run().unwrap_or_else(|e| panic!("{label}: {e}"));
                assert_eq!(sim.output(), want, "{label}");
                assert_eq!(st.exit_code, Some(0), "{label}");
                let t = st.threading.as_ref().expect("threading stats");
                assert_eq!(t.contexts as u32, cores * threads, "{label}");
                assert_eq!(t.context_insts.iter().sum::<u64>(), st.insts, "{label}");
                let per_core: u64 = st.cores.iter().flat_map(|c| &c.smt_threads).map(|s| s.insts).sum();
                assert_eq!(per_core, st.insts, "{label}");
            }
        }
    }
}

/// Independent programs, one per SMT thread, produce their own outputs and
/// exit codes, exactly as on separate cores.
#[test]
fn independent_programs_run_one_per_thread() {
    let progs = [bin("riscv", "embench-crc32"), bin("riscv", "embench-md5sum")];
    let st = run_multi(smt("ooo-medium", 2), &progs);
    let sep = {
        let mut c = preset("ooo-medium").unwrap();
        c.cores = 2;
        run_multi(c, &progs)
    };
    let t = &st.cores[0].threads;
    assert_eq!(t.len(), 2);
    for (i, th) in t.iter().enumerate() {
        assert_eq!(th.insts, sep.cores[i].insts, "thread {i} executes the same instructions");
        assert_eq!(th.exit_code, sep.cores[i].threads[0].exit_code);
    }
}

/// The hardware-thread query reports every thread of every core.
#[test]
fn hardware_thread_states_cover_every_thread() {
    let mut cfg = smt("ooo-medium", 2);
    cfg.cores = 2;
    let progs = [chain(200), chase(64, 1)];
    let mut sim = Simulation::new_multi(cfg, &progs, &[]).unwrap();
    sim.step(50).unwrap();
    let s = sim.hw_threads();
    assert_eq!(s.len(), 4);
    assert_eq!(
        s.iter().map(|t| (t.core, t.thread, t.tid)).collect::<Vec<_>>(),
        [(0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3)]
    );
    assert!(s.iter().all(|t| t.state != HwThreadRun::Done && t.pc != 0));
    sim.run().unwrap();
    let s = sim.hw_threads();
    assert!(s.iter().all(|t| t.state == HwThreadRun::Done && t.rob == 0 && t.insts > 0));
}

/// Invalid SMT configurations are refused with the parameter's name.
#[test]
fn bad_smt_configurations_are_reported() {
    let err = |c: SimConfig| Simulation::new(c, &chain(1), &[]).err().map(|e| e.to_string()).unwrap_or_default();
    let mut c = preset("ooo-medium").unwrap();
    c.ooo.threads = 9;
    assert!(err(c).contains("ooo.threads must be in 1..=8"));
    let mut c = smt("ooo-small", 4);
    c.ooo.store_buffer = 2;
    c.ooo.smt.store_buffer = SmtSharing::Partitioned;
    assert!(err(c).contains("ooo.store_buffer must be >= ooo.threads"));
    // An explicit vector file must hold every thread's architectural
    // registers; the automatic one (0, the default) does.
    let mut c = preset("ooo-medium").unwrap();
    c.ooo.threads = 2;
    c.ooo.vec_phys_regs = 64;
    let e = err(c);
    assert!(e.contains("ooo.vec_phys_regs must be >= 66"), "{e}");
    let mut c = smt("ooo-small", 4);
    c.ooo.int_phys_regs = 96;
    assert!(err(c).contains("ooo.int_phys_regs must be >= 130"));
    // A preset sized for one thread: the error suggests a file that keeps
    // the single-thread rename pool, and that size works.
    let mut c = preset("ooo-small").unwrap();
    c.ooo.threads = 2;
    let e = err(c.clone());
    assert!(e.contains("ooo.fp_phys_regs must be >= 66") && e.contains("-s ooo.fp_phys_regs=96"), "{e}");
    c.ooo.fp_phys_regs = 96;
    c.validate().unwrap();
}

/// The completion times kept for idle skipping stay bounded by the window
/// on a long loop that never idles (they once grew by one per micro-op),
/// with one thread and with several.
#[test]
fn completion_heap_stays_bounded_on_busy_loops() {
    for threads in [1, 2] {
        let mut cfg = smt("ooo-medium", threads);
        cfg.mem.perfect = true;
        let bound = 2 * cfg.ooo.rob_size as usize;
        let progs: Vec<Program> = (0..threads).map(|_| wide(40_000)).collect();
        let mut sim = Simulation::new_multi(cfg, &progs, &[]).unwrap();
        let mut peak = 0;
        while sim.step(997).unwrap() {
            peak = peak.max(sim.pending_completions()[0]);
        }
        assert!(sim.stats().insts > 700_000 * threads as u64);
        assert!(peak > 0 && peak <= bound, "{threads} threads: {peak} pending completions (bound {bound})");
    }
}

/// The automatic vector register file (`ooo.vec_phys_regs = 0`, the
/// default) is 64 registers with one thread, exactly the earlier default, and
/// grows by 32 per thread, so any thread count runs with no setting.
#[test]
fn the_vector_file_sizes_itself_for_the_threads() {
    let base = preset("ooo-medium").unwrap();
    assert_eq!(base.ooo.vec_phys_regs, 0);
    assert_eq!(base.ooo.vec_regs(), 64);
    let p = bin("riscv", "embench-crc32");
    let run = |c: SimConfig| {
        let mut sim = Simulation::new(c, &p, &[]).unwrap();
        let mut st = sim.run().unwrap();
        st.host_seconds = 0.0;
        st.kips = 0.0;
        st.meta = Default::default();
        st
    };
    let mut explicit = base.clone();
    explicit.ooo.vec_phys_regs = 64;
    assert_eq!(run(base.clone()).to_json(), run(explicit).to_json(), "automatic = 64 with one thread");
    for threads in 2..=8 {
        let mut c = base.clone();
        c.ooo.threads = threads;
        c.ooo.int_phys_regs = 32 * threads + 64;
        c.ooo.fp_phys_regs = 32 * threads + 64;
        assert_eq!(c.ooo.vec_regs(), 32 * threads + 32);
        c.sim.max_insts = 20_000;
        assert!(Simulation::new(c, &p, &[]).is_ok(), "{threads} threads");
    }
}

/// The multicore report lists the SMT threads of every core, and the Cores
/// snapshot has one context per SMT thread, numbered machine-wide, with the
/// entries it holds against its partition share.
#[test]
fn reports_and_snapshots_show_every_smt_thread() {
    let mut cfg = smt("ooo-medium", 2);
    cfg.cores = 2;
    cfg.sim.multithreaded = true;
    cfg.sim.pipeview_capacity = 2000;
    let prog = bin("riscv", "mt-psum");
    let argv: Vec<String> = ["prog", "4", "20000"].iter().map(|s| s.to_string()).collect();
    let mut sim = Simulation::new(cfg.clone(), &prog, &argv).unwrap();
    sim.step(30_000).unwrap();
    let snap = sim.cores_snapshot();
    assert_eq!(snap.cores.len(), 2);
    for c in &snap.cores {
        assert_eq!(c.contexts.len(), 2, "core {}", c.core);
        for h in &c.contexts {
            assert_eq!(h.context, h.hw_thread * 2 + c.core);
            let rob = h.occ("rob").expect("per-thread ROB occupancy");
            assert_eq!(rob.capacity, cfg.ooo.rob_size / 2, "a partitioned share");
            assert!(rob.used <= rob.capacity);
            assert!(h.partitioned.iter().any(|p| p == "rob"));
        }
        let iq = c.contexts[0].occ("iq").unwrap();
        assert_eq!(iq.capacity, cfg.ooo.iq_size, "the shared pool");
        for w in &c.window {
            assert!((w.context as usize) < c.contexts.len());
            // An instruction in the window belongs to a thread holding ROB
            // entries.
            let rob = c.contexts[w.context as usize].occ("rob").unwrap();
            assert!(rob.used > 0, "core {} thread {}: {w:?}", c.core, w.context);
        }
    }
    let st = sim.run().unwrap();
    assert_eq!(sim.output(), "threads 4 elements 20000 sum 9990000 ok\n");
    let r = simpipe_core::multicore::report_section(&st, true);
    assert!(r.contains("2 cores x 2 hardware threads"), "{r}");
    assert_eq!(r.lines().filter(|l| l.trim_start().starts_with("T0 ")).count(), 2, "{r}");
    assert_eq!(r.lines().filter(|l| l.trim_start().starts_with("T1 ")).count(), 2, "{r}");
}

/// The core's dispatch-stall counters are cycles: a cause that holds
/// several threads in the same cycle counts once there, while each
/// thread's own counters count it for that thread. Four threads blocked on
/// the shared integer registers behind divisions used to count each
/// blocked cycle up to four times at the core.
#[test]
fn core_stall_counters_count_cycles_not_threads() {
    let body: String = std::iter::once("  div a0, a0, a1\n".to_string())
        .chain((0..12).map(|i| format!("  add x{r}, a0, x{r}\n", r = 12 + i % 4)))
        .collect();
    let p = Program::RiscvAsm(format!(
        ".text\n_start:\n  li a0, 1000000\n  li a1, 1\n  li t6, 300\nloop:\n{body}  addi t6, t6, -1\n  bnez t6, loop\n  \
         li a0, 0\n  li a7, 93\n  ecall\n"
    ));
    let mut cfg = smt("ooo-medium", 4);
    cfg.ooo.smt.rob = SmtSharing::Shared;
    cfg.ooo.smt.fetch_policy = SmtFetchPolicy::Rr;
    let st = run_multi(cfg, &[p.clone(), p.clone(), p.clone(), p]);
    let c = &st.cores[0];
    let s = &c.stalls;
    let per_thread = |f: fn(&simpipe_core::stats::DispatchStalls) -> u64| -> u64 {
        c.smt_threads.iter().map(|t| f(&t.stalls)).sum()
    };
    for (name, core, threads) in [
        ("int_regs_full", s.int_regs_full, per_thread(|d| d.int_regs_full)),
        ("rob_full", s.rob_full, per_thread(|d| d.rob_full)),
        ("iq_full", s.iq_full, per_thread(|d| d.iq_full)),
        ("serialize", s.serialize, per_thread(|d| d.serialize)),
        ("fetch_empty", s.fetch_empty, per_thread(|d| d.fetch_empty)),
        ("mispredict_recovery", s.mispredict_recovery, per_thread(|d| d.mispredict_recovery)),
        ("icache_stall", s.icache_stall, per_thread(|d| d.icache_stall)),
        ("store_buffer_full", s.store_buffer_full, per_thread(|d| d.store_buffer_full)),
    ] {
        assert!(core <= c.cycles, "{name}: {core} stall cycles in a {}-cycle run", c.cycles);
        assert!(core <= threads, "{name}: core {core} > threads' sum {threads}");
        // A cause seen by some thread is seen by the core.
        assert_eq!(core == 0, threads == 0, "{name}: core {core}, threads {threads}");
    }
    // The registers are the bottleneck: most cycles stall on them, and
    // the threads together count more than the core.
    assert!(s.int_regs_full * 2 > c.cycles, "{} of {}", s.int_regs_full, c.cycles);
    assert!(per_thread(|d| d.int_regs_full) > s.int_regs_full);
}
