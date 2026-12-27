//! Multithreaded programs on several cores (`sim.multithreaded`): threads
//! and their scheduling, atomics, cache coherence and the interconnect.

use simpipe_core::config::{preset, SimConfig};
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;

fn bin(isa: &str, name: &str) -> Program {
    let p = format!("{}/../../examples/bin/{isa}/{name}", env!("CARGO_MANIFEST_DIR"));
    Program::from_file(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

/// A preset running one multithreaded process on `cores` cores.
fn mt(name: &str, cores: u32) -> SimConfig {
    let mut c = preset(name).unwrap();
    c.cores = cores;
    c.sim.multithreaded = true;
    c
}

fn run(cfg: SimConfig, prog: &Program, args: &[&str]) -> (SimStats, String) {
    let mut argv = vec!["prog".to_string()];
    argv.extend(args.iter().map(|s| s.to_string()));
    let mut sim = Simulation::new(cfg, prog, &argv).unwrap();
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

const PROGRAMS: [(&str, &[&str], &str); 6] = [
    ("mt-psum", &["4", "20000"], "threads 4 elements 20000 sum 9990000 ok\n"),
    ("mt-counter", &["4", "200"], "threads 4 counter 800 ok\n"),
    ("mt-stencil", &["4", "512", "10"], "threads 4 points 512 steps 10 checksum 25429587 ok\n"),
    ("mt-prodcons", &["2", "2", "300"], "producers 2 consumers 2 items 300 total 45150 ok\n"),
    ("mt-falseshare", &["packed", "4", "1000"], "packed threads 4 total 4000 ok\n"),
    ("mt-pingpong", &["100"], "round trips 100 token 200 ok\n"),
];

/// The bundled pthreads programs print exactly the expected result on
/// out-of-order cores, dual-issue in-order cores and one 4-thread barrel
/// core, and a second run repeats every cycle and instruction count.
#[test]
fn pthreads_programs_are_exact_and_deterministic() {
    for (name, args, want) in PROGRAMS {
        let prog = bin("riscv", name);
        for cfg in [mt("ooo-medium", 4), mt("inorder-dual", 2), mt("simpipe-mt", 1)] {
            let label = format!("{name} on {} x{}", cfg.name, cfg.cores);
            let (a, out) = run(cfg.clone(), &prog, args);
            assert_eq!(out, want, "{label}");
            assert_eq!(a.exit_code, Some(0), "{label}");
            let t = a.threading.as_ref().expect("threading stats");
            assert!(t.threads_created >= 1, "{label}");
            assert_eq!(t.context_insts.iter().sum::<u64>(), a.insts, "{label}");
            let (b, out2) = run(cfg, &prog, args);
            assert_eq!(out2, want, "{label}");
            assert_eq!(timing(&a), timing(&b), "{label}: a second run differs");
        }
    }
}

/// x86-64 threads: CLONE_SETTLS sets the FS base, LOCK-prefixed atomics.
#[test]
fn x86_pthreads_programs_are_exact() {
    for (name, args, want) in PROGRAMS {
        let (st, out) = run(mt("ooo-medium", 4), &bin("x86", name), args);
        assert_eq!(out, want, "x86 {name}");
        assert_eq!(st.exit_code, Some(0));
        assert_eq!(st.isa, "x86");
    }
}

/// Skipping idle cycles (contexts waiting for a thread poll every cycle)
/// gives exactly the results of ticking every core every cycle.
#[test]
fn idle_skipping_matches_ticking_every_cycle() {
    let cases: [(&str, &[&str], SimConfig); 6] = [
        ("mt-prodcons", &["2", "3", "200"], mt("ooo-small", 3)),
        ("mt-stencil", &["5", "256", "6"], mt("simpipe-mt", 1)),
        ("mt-psum", &["3", "9000"], mt("inorder-dual", 2)),
        ("mt-counter", &["3", "100"], mt("ooo-medium", 2)),
        // Cores that stay idle for the whole run, or most of it.
        ("mt-psum", &["2", "9000"], mt("ooo-small", 4)),
        ("mt-counter", &["1", "50"], mt("inorder-dual", 3)),
    ];
    for (name, args, cfg) in cases {
        let prog = bin("riscv", name);
        let mut argv = vec!["prog".to_string()];
        argv.extend(args.iter().map(|s| s.to_string()));
        let mut stats = vec![];
        for skip in [true, false] {
            let mut sim = Simulation::new(cfg.clone(), &prog, &argv).unwrap();
            sim.set_idle_skip(skip);
            stats.push(timing(&sim.run().unwrap()));
        }
        assert_eq!(stats[0], stats[1], "{name} on {}", cfg.name);
    }
}

/// More threads than hardware contexts: round-robin time slices.
#[test]
fn threads_time_slice_on_fewer_contexts() {
    let prog = bin("riscv", "mt-psum");
    let mut cfg = mt("ooo-small", 1);
    cfg.sim.thread_quantum = 5_000;
    let (st, out) = run(cfg, &prog, &["6", "30000"]);
    assert_eq!(out, "threads 6 elements 30000 sum 14985000 ok\n");
    let t = st.threading.unwrap();
    assert_eq!((t.contexts, t.threads_created), (1, 6));
    assert!(t.preemptions >= 6, "{t:?}");
    // Every worker ran (the per-thread instruction counts add up).
    assert!(t.threads.iter().skip(1).all(|th| th.insts > 10_000), "{:?}", t.threads);
    assert_eq!(t.threads.iter().map(|th| th.insts).sum::<u64>(), st.insts);
    // With no preemption the threads run one after the other.
    let mut cfg = mt("ooo-small", 1);
    cfg.sim.thread_quantum = 0;
    let (st, out) = run(cfg, &prog, &["6", "30000"]);
    assert_eq!(out, "threads 6 elements 30000 sum 14985000 ok\n");
    assert_eq!(st.threading.unwrap().preemptions, 0);
}

/// The parallel sum speeds up with more cores (filling the array is bound
/// by memory bandwidth, so less than linearly).
#[test]
fn parallel_sum_scales_with_cores() {
    let prog = bin("riscv", "mt-psum");
    let cycles: Vec<u64> =
        [1u32, 2, 4, 8].iter().map(|&n| run(mt("ooo-medium", n), &prog, &[&n.to_string(), "65536"]).0.cycles).collect();
    let s: Vec<f64> = cycles.iter().map(|&c| cycles[0] as f64 / c as f64).collect();
    assert!(s[1] > 1.6 && s[2] > 2.2 && s[3] > 3.5, "speedups {s:.2?} on 1, 2, 4, 8 cores: {cycles:?}");
}

/// Four threads incrementing their own counters: in one cache line the
/// line moves on every increment (false sharing); padded to a line each,
/// the counters stay in their cores' caches.
#[test]
fn false_sharing_is_much_slower_than_padding() {
    let prog = bin("riscv", "mt-falseshare");
    for cfg in [mt("ooo-medium", 4), mt("inorder-dual", 4)] {
        let (packed, out) = run(cfg.clone(), &prog, &["packed", "4", "3000"]);
        assert_eq!(out, "packed threads 4 total 12000 ok\n");
        let (padded, _) = run(cfg.clone(), &prog, &["padded", "4", "3000"]);
        let ratio = packed.cycles as f64 / padded.cycles as f64;
        assert!(ratio > 2.5, "{}: packed {} vs padded {} cycles", cfg.name, packed.cycles, padded.cycles);
        let (cp, cd) = (packed.coherence.unwrap(), padded.coherence.unwrap());
        // The line moves every few increments (a core that gets the line
        // writes all the increments its store buffer holds).
        assert!(cp.invalidations > 4000, "{cp:?}");
        // Each lost line comes back by a transfer from the core that took it.
        assert!(cp.c2c_transfers * 10 > cp.coherence_misses * 9, "{cp:?}");
        assert!(cp.false_sharing_misses > 10 * cp.true_sharing_misses.max(1), "{cp:?}");
        assert!(cd.invalidations < 300 && cd.false_sharing_misses < 100, "{cd:?}");
        // The culprit is reported: the packed counters' line.
        assert!(cp.false_sharing_lines[0].1 * 2 > cp.false_sharing_misses, "{:?}", cp.false_sharing_lines);
    }
}

/// Ping-pong: every hand-off of the token is one coherence miss served by
/// the other core's cache (a true-sharing miss) and one ownership upgrade
/// that invalidates the other copy, so a round trip costs at least two
/// cache-to-cache transfers plus two upgrades, closed form from the
/// configuration's latencies.
#[test]
fn ping_pong_moves_the_line_twice_per_round_trip() {
    let prog = bin("riscv", "mt-pingpong");
    let cfg = mt("ooo-medium", 2);
    let (a, _) = run(cfg.clone(), &prog, &["300"]);
    let (b, out) = run(cfg.clone(), &prog, &["600"]);
    assert_eq!(out, "round trips 600 token 1200 ok\n");
    let (ca, cb) = (a.coherence.unwrap(), b.coherence.unwrap());
    let per = |x: u64, y: u64| (y - x) as f64 / 300.0;
    for (what, v) in [
        ("c2c", per(ca.c2c_transfers, cb.c2c_transfers)),
        ("true-sharing misses", per(ca.true_sharing_misses, cb.true_sharing_misses)),
        ("invalidations", per(ca.invalidations, cb.invalidations)),
    ] {
        assert!((1.95..=2.05).contains(&v), "{what}: {v:.3} per round trip");
    }
    let m = &cfg.mem;
    let (l1, l2, l3) = (m.l1d.hit_latency, m.l2.as_ref().unwrap().hit_latency, m.l3.as_ref().unwrap().hit_latency);
    // Read miss: L1 + L2, the directory at the L3, the owner's L2 lookup.
    let c2c = (l1 + l2 + l3 + l2) as f64;
    // Upgrade: L1 hit, directory, the other core's probe of its L2.
    let upgrade = (l1 + l3 + l2) as f64;
    let rt = per(a.cycles, b.cycles);
    let floor = 2.0 * (c2c + upgrade);
    assert!(rt >= floor && rt <= floor + 200.0, "{rt:.1} cycles per round trip (floor {floor})");
}

/// Interconnect hops add to every coherence transfer: a slower crossbar
/// makes each ping-pong round trip longer by about 12 traversals.
#[test]
fn interconnect_latency_adds_to_coherence_transfers() {
    let prog = bin("riscv", "mt-pingpong");
    let rt = |hop: u32| {
        let mut cfg = mt("ooo-medium", 2);
        cfg.mem.noc.topology = simpipe_core::mem::noc::Topology::Crossbar;
        cfg.mem.noc.hop_latency = hop;
        let (st, _) = run(cfg, &prog, &["400"]);
        let n = st.noc.unwrap();
        assert!(n.messages > 4 * 400, "{n:?}");
        st.cycles as f64 / 400.0
    };
    let (fast, slow) = (rt(1), rt(21));
    let per_hop = (slow - fast) / 20.0;
    assert!((6.0..=18.0).contains(&per_hop), "{per_hop:.2} cycles per round trip per cycle of hop latency");
}

/// Ring and mesh topologies run the same programs with the same results,
/// and the L3 is split into one slice per core.
#[test]
fn ring_and_mesh_slice_the_l3() {
    use simpipe_core::mem::noc::Topology;
    let prog = bin("riscv", "mt-stencil");
    for topo in [Topology::Ring, Topology::Mesh, Topology::Crossbar] {
        let mut cfg = mt("ooo-medium", 4);
        cfg.mem.noc.topology = topo;
        let (st, out) = run(cfg, &prog, &["4", "512", "10"]);
        assert_eq!(out, "threads 4 points 512 steps 10 checksum 25429587 ok\n", "{topo:?}");
        let slices: Vec<&str> = st.caches.iter().map(|c| c.name.as_str()).filter(|n| n.starts_with("l3")).collect();
        assert_eq!(slices, ["l3.0", "l3.1", "l3.2", "l3.3"], "{topo:?}");
        let n = st.noc.unwrap();
        assert!(n.hops > 0 && n.messages > 0, "{topo:?}: {n:?}");
    }
    // Three slices of a 4 MiB L3: 1365 KiB each (whole KiB, rounded down).
    let mut cfg = mt("ooo-medium", 3);
    cfg.mem.noc.topology = Topology::Ring;
    let (st, out) = run(cfg, &bin("riscv", "mt-counter"), &["3", "50"]);
    assert_eq!(out, "threads 3 counter 150 ok\n");
    assert_eq!(st.caches.iter().filter(|c| c.name.starts_with("l3.")).count(), 3);
}

/// The new keys leave existing runs alone: a single core with a ring (one
/// slice on its own tile) and copies of a program on several cores (no
/// shared data, so no coherence) give the results of before.
#[test]
fn defaults_and_independent_copies_are_unchanged() {
    let prog = bin("riscv", "embench-crc32");
    let base = preset("ooo-medium").unwrap();
    let (a, _) = run(base.clone(), &prog, &[]);
    let mut ring = base.clone();
    ring.mem.noc.topology = simpipe_core::mem::noc::Topology::Ring;
    let (b, _) = run(ring, &prog, &[]);
    assert_eq!(a.cycles, b.cycles);
    let mut copies = base.clone();
    copies.cores = 2;
    let (c, _) = run(copies.clone(), &prog, &[]);
    copies.mem.coherence.protocol = simpipe_core::mem::coherence::Protocol::None;
    let (d, _) = run(copies, &prog, &[]);
    assert_eq!((c.cycles, c.insts), (d.cycles, d.insts));
    assert_eq!(c.caches, d.caches);
    assert!(c.coherence.is_none() && c.threading.is_none() && c.noc.is_none());
}

fn asm(src: &str, cores: u32) -> Result<SimStats, String> {
    let mut cfg = mt("ooo-small", cores);
    cfg.sim.deadlock_cycles = 100_000;
    let mut sim = Simulation::new(cfg, &Program::RiscvAsm(src.into()), &[]).map_err(|e| e.to_string())?;
    sim.run().map_err(|e| e.to_string())
}

/// Two threads made with a raw `clone` increment one counter with LR/SC
/// (or an AMO); the parent waits for the child through CLONE_CHILD_CLEARTID
/// and its futex wake. Exit code 0: no increment was lost.
const ATOMIC_COUNTER: &str = r#"
    .data
    .align 3
counter: .dword 0
ctid:    .word 0
    .align 4
stack:   .zero 512
stack_top:
    .text
_start:
    li   a0, 0x350f00           # VM|FS|FILES|SIGHAND|THREAD|SYSVSEM|PARENT_SETTID|CHILD_CLEARTID
    la   a1, stack_top
    la   a2, ctid
    li   a3, 0
    la   a4, ctid
    li   a7, 220                # clone
    ecall
    mv   s0, a0                 # 0 in the child, its tid in the parent
    li   s1, 1500
    la   t0, counter
loop:
    INCREMENT
    addi s1, s1, -1
    bnez s1, loop
    beqz s0, child
wait:
    la   a0, ctid
    lw   a2, 0(a0)
    beqz a2, done
    li   a1, 0                  # FUTEX_WAIT while ctid holds the tid
    li   a3, 0
    li   a7, 98
    ecall
    j    wait
done:
    ld   a0, 0(t0)
    li   t1, 3000
    sub  a0, a0, t1
    li   a7, 94                 # exit_group
    ecall
child:
    li   a0, 0
    li   a7, 93                 # exit: this thread only
    ecall
"#;

#[test]
fn lr_sc_and_amo_are_atomic_across_cores() {
    let lrsc = "retry:\n    lr.d t1, (t0)\n    addi t1, t1, 1\n    sc.d t2, t1, (t0)\n    bnez t2, retry";
    let amo = "li t3, 1\n    amoadd.d zero, t3, (t0)";
    for (what, inc) in [("lr/sc", lrsc), ("amo", amo)] {
        let src = ATOMIC_COUNTER.replace("INCREMENT", inc);
        for cores in [1, 2] {
            let st = asm(&src, cores).unwrap();
            assert_eq!(st.exit_code, Some(0), "{what} on {cores} cores");
            let t = st.threading.unwrap();
            assert_eq!(t.threads_created, 1);
            assert_eq!(t.threads[1].exit_code, Some(0));
        }
    }
}

/// A store by another thread to the reserved bytes makes SC fail; a store
/// elsewhere does not. Thread A takes a reservation and signals B; B
/// stores and signals back; A's SC result is the exit code.
const SC_AFTER_REMOTE_STORE: &str = r#"
    .data
    .align 6
word:   .dword 0
    .align 6
other:  .dword 0
    .align 6
flag1:  .dword 0
    .align 6
flag2:  .dword 0
    .align 4
stack:  .zero 512
stack_top:
    .text
_start:
    li   a0, 0x50f00            # VM|FS|FILES|SIGHAND|THREAD|SYSVSEM
    la   a1, stack_top
    li   a7, 220
    ecall
    beqz a0, thread_b
    la   t0, word
    lr.d t1, (t0)
    la   t2, flag1
    li   t3, 1
    sd   t3, 0(t2)              # reservation taken
    la   t2, flag2
spin_a:
    ld   t3, 0(t2)
    beqz t3, spin_a
    sc.d a0, t1, (t0)           # 1 if the reservation was broken
    li   a7, 94
    ecall
thread_b:
    la   t2, flag1
spin_b:
    ld   t3, 0(t2)
    beqz t3, spin_b
    la   t0, TARGET
    li   t3, 7
    STORE
    la   t2, flag2
    li   t3, 1
    sd   t3, 0(t2)
    li   a0, 0
    li   a7, 93
    ecall
"#;

#[test]
fn a_remote_store_breaks_the_reservation() {
    for (target, want) in [("word", 1), ("other", 0)] {
        let src = SC_AFTER_REMOTE_STORE.replace("TARGET", target).replace("STORE", "sd   t3, 0(t0)");
        let st = asm(&src, 2).unwrap();
        assert_eq!(st.exit_code, Some(want), "store to {target}");
        assert_eq!(st.threading.unwrap().reservation_breaks, want as u64);
    }
}

/// A store-conditional that fails writes nothing, so it does not break
/// another thread's reservation on the same bytes.
#[test]
fn a_failed_store_conditional_breaks_no_reservation() {
    let src = SC_AFTER_REMOTE_STORE.replace("TARGET", "word").replace("STORE", "sc.d t4, t3, (t0)");
    let st = asm(&src, 2).unwrap();
    assert_eq!(st.exit_code, Some(0));
    assert_eq!(st.threading.unwrap().reservation_breaks, 0);
}

/// A GPU in the same simulation is reached from every thread of a
/// multithreaded process (its device system calls go through the shared
/// environment), with the results of a single-threaded run.
#[test]
fn the_gpu_works_with_multithreaded_processes() {
    let prog = bin("riscv", "hetero_demo");
    for cores in [1, 2] {
        let mut cfg = mt("ooo-small", cores);
        cfg.gpu.preset = "edu-tiny".into();
        let (st, out) = run(cfg.clone(), &prog, &[]);
        assert!(out.contains("all results correct"), "{out}");
        assert!(st.gpu.is_some() && st.unknown_syscalls.is_empty(), "{:?}", st.unknown_syscalls);
        if cores == 1 {
            cfg.sim.multithreaded = false;
            assert_eq!(st.cycles, run(cfg, &prog, &[]).0.cycles);
        }
    }
}

/// A futex wait that nothing can end is a deadlock, reported at once; a
/// timed one expires instead and returns -ETIMEDOUT (-110).
#[test]
fn deadlocks_are_reported_and_timed_waits_expire() {
    let wait = |timeout: &str| {
        format!(
            "    .data\nw: .word 5\nts: .dword 1, 0\n    .text\n_start:\n    la a0, w\n    li a1, 128\n    li a2, 5\n    \
             {timeout}\n    li a7, 98\n    ecall\n    li a7, 94\n    ecall\n"
        )
    };
    let err = asm(&wait("li a3, 0"), 2).unwrap_err();
    assert!(err.contains("deadlock") && err.contains("thread 1000 on futex"), "{err}");
    let st = asm(&wait("la a3, ts"), 2).unwrap();
    assert_eq!(st.exit_code, Some(-110));
}

/// Configuration errors: one program only, no sampling or warm-up.
#[test]
fn multithreaded_mode_rejects_what_it_cannot_do() {
    let prog = bin("riscv", "mt-counter");
    let two = [prog.clone(), prog.clone()];
    let e = Simulation::new_multi(mt("ooo-small", 2), &two, &[]).err().unwrap().to_string();
    assert!(e.contains("one program"), "{e}");
    let mut cfg = mt("ooo-small", 2);
    cfg.sim.warmup_insts = 1000;
    let e = Simulation::new(cfg, &prog, &[]).err().unwrap().to_string();
    assert!(e.contains("sim.warmup_insts is not supported with sim.multithreaded"), "{e}");
    let mut sim = Simulation::new(mt("ooo-small", 2), &prog, &[]).unwrap();
    assert!(sim.run_sampled().is_err());
    let mut cfg = mt("ooo-small", 2);
    cfg.mem.noc.topology = simpipe_core::mem::noc::Topology::Mesh;
    cfg.mem.l3 = None;
    assert!(cfg.validate().unwrap_err().to_string().contains("needs an L3"));
}

/// Coherence and the L3 slices work with every inclusion policy of the
/// L2 and the L3: inclusive levels back-invalidate the cores' copies,
/// exclusive slices take the cores' victims and hand lines up. Results are
/// exact and repeatable, and idle skipping stays exact.
#[test]
fn coherence_works_with_every_inclusion_policy() {
    use simpipe_core::mem::cache::Inclusion;
    use simpipe_core::mem::noc::Topology;
    let prog = bin("riscv", "mt-stencil");
    let argv: Vec<String> = ["prog", "4", "2048", "4"].iter().map(|s| s.to_string()).collect();
    for l3 in [Inclusion::NonInclusive, Inclusion::Inclusive, Inclusion::Exclusive] {
        for l2 in [Inclusion::NonInclusive, Inclusion::Inclusive, Inclusion::Exclusive] {
            for topo in [Topology::None, Topology::Ring] {
                let mut cfg = mt("ooo-medium", 4);
                // Small caches, so that every level replaces lines.
                let c3 = cfg.mem.l3.as_mut().unwrap();
                c3.inclusion = l3;
                c3.size_kb = 64;
                let c2 = cfg.mem.l2.as_mut().unwrap();
                c2.inclusion = l2;
                c2.size_kb = 8;
                cfg.mem.l1d.size_kb = 4;
                cfg.mem.noc.topology = topo;
                let label = format!("L3 {l3:?}, L2 {l2:?}, {topo:?}");
                let mut runs = vec![];
                for skip in [true, false] {
                    let mut sim = Simulation::new(cfg.clone(), &prog, &argv).unwrap();
                    sim.set_idle_skip(skip);
                    let st = sim.run().unwrap_or_else(|e| panic!("{label}: {e}"));
                    assert_eq!(sim.output(), "threads 4 points 2048 steps 4 checksum 102214559 ok\n", "{label}");
                    assert!(st.coherence.as_ref().unwrap().c2c_transfers > 0, "{label}");
                    // With slices, every slice gets its share of the cores'
                    // victims (exclusive) and of back-invalidations (inclusive).
                    let slices: Vec<_> = st.caches.iter().filter(|c| c.name.starts_with("l3.")).collect();
                    for c in &slices {
                        match l3 {
                            Inclusion::Exclusive => assert!(c.stats.victim_fills > 0, "{label}: {}", c.name),
                            Inclusion::Inclusive => assert!(c.stats.back_invalidations > 0, "{label}: {}", c.name),
                            Inclusion::NonInclusive => {}
                        }
                    }
                    assert_eq!(slices.len(), if topo == Topology::Ring { 4 } else { 0 }, "{label}");
                    runs.push(timing(&st));
                }
                assert_eq!(runs[0], runs[1], "{label}: idle skipping changed the results");
            }
        }
    }
}

/// Vector threads: each thread has its own vector state (vl, vtype,
/// registers) and every thread gets the configured VLEN, also when
/// threads are switched out between `vsetvl` and their vector instructions
/// (a 7-instruction quantum on one context).
#[test]
fn vector_state_is_per_thread() {
    let p = format!("{}/tests/data/mt_vector.riscv64", env!("CARGO_MANIFEST_DIR"));
    let prog = Program::from_file(&p).unwrap();
    let sums = "sums 523264 367426 2620416 355712 ok\n";
    for (vlen, cores, quantum) in [(256u32, 4u32, 100_000u64), (128, 1, 7), (512, 2, 50)] {
        let mut cfg = mt("ooo-medium", cores);
        cfg.vector.vlen = vlen;
        cfg.sim.thread_quantum = quantum;
        let (st, out) = run(cfg, &prog, &[]);
        assert_eq!(out, format!("vlmax {} {sums}", vlen / 32), "VLEN {vlen} on {cores} cores");
        if quantum == 7 {
            assert!(st.threading.unwrap().preemptions > 100);
        }
    }
}

/// A deep L2 prefetcher in front of one MSHR per L3 slice: bookings ran
/// away ahead of time (each far booking delayed the requests simulated after
/// it, which booked further still) until the run reported a deadlock. The
/// run must finish close to the same machine with two MSHRs per slice, with
/// no MSHR cap exceeded.
#[test]
fn deep_prefetches_into_single_mshr_slices_do_not_run_away() {
    let prog = bin("riscv", "mt-psum");
    let run = |l3_mshrs: &str| {
        let mut c = mt("ooo-medium", 4);
        for (k, v) in [
            ("mem.l2.mshrs", "8"),
            ("mem.l2.prefetcher", r#"{"kind":"best_offset","degree":8}"#),
            ("mem.l3.mshrs", l3_mshrs),
            ("mem.noc.topology", "mesh"),
        ] {
            c.set(k, v).unwrap();
        }
        c.sim.max_insts = 3_000_000;
        let argv: Vec<String> = ["prog", "4", "400000"].iter().map(|s| s.to_string()).collect();
        let st = Simulation::new(c, &prog, &argv).unwrap().run().unwrap_or_else(|e| panic!("{l3_mshrs} L3 MSHRs: {e}"));
        assert_eq!(st.stop_reason, "max_insts reached", "{l3_mshrs} L3 MSHRs");
        for cs in &st.caches {
            assert_eq!(cs.stats.mshr_overruns, 0, "{}", cs.name);
        }
        st.cycles
    };
    let (one, two) = (run("3"), run("8"));
    assert!(one < 2 * two, "one MSHR per slice: {one} cycles, two: {two}");
}
