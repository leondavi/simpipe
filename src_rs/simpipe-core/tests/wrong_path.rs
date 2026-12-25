//! Wrong-path execution in the out-of-order core (`ooo.wrong_path`): the
//! wrong path changes timing only, never what the program computes.

use simpipe_core::config::{preset, SimConfig};
use simpipe_core::par::{available_threads, map_indexed};
use simpipe_core::sim::{Program, Simulation};
use simpipe_core::stats::SimStats;

fn run_cfg(cfg: SimConfig, prog: &Program) -> (SimStats, String) {
    let mut sim = Simulation::new(cfg, prog, &["bench".to_string()]).unwrap();
    let mut st = sim.run().unwrap();
    st.host_seconds = 0.0;
    st.kips = 0.0;
    st.meta = Default::default();
    (st, sim.output())
}

fn run(prog: &Program, wrong_path: bool) -> (SimStats, String) {
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.ooo.wrong_path = wrong_path;
    run_cfg(cfg, prog)
}

fn asm(src: &str) -> Program {
    Program::RiscvAsm(src.to_string())
}

/// Every bundled benchmark of both ISAs computes the same output and exit
/// code and commits the same instructions and micro-ops with and without
/// wrong-path execution (except the simulated time CoreMark and Dhrystone
/// report), while the wrong path is really fetched and run.
#[test]
fn bundled_benchmarks_are_exact_with_wrong_path_execution() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/bin");
    let mut paths = Vec::new();
    for isa in ["riscv", "x86"] {
        let mut v: Vec<_> = std::fs::read_dir(format!("{root}/{isa}"))
            .unwrap()
            .map(|e| e.unwrap().path())
            // The pthreads and OpenMP programs (mt-*, par-*, omp-*) need
            // `sim.multithreaded`; see below.
            .filter(|p| {
                let name = p.file_name().unwrap().to_string_lossy();
                p.is_file() && !["mt-", "par-", "omp-"].iter().any(|k| name.starts_with(k))
            })
            .collect();
        v.sort();
        paths.extend(v);
    }
    assert!(paths.len() >= 38, "only {} bundled programs found", paths.len());
    let results = map_indexed(paths.len() * 2, available_threads().min(8), |i| {
        let p = paths[i / 2].to_str().unwrap();
        let mut cfg = preset("ooo-medium").unwrap();
        // With strict memory a wrong-path access to an unmapped page would
        // stop the program if its fault leaked out of the wrong path.
        cfg.ooo.wrong_path = i % 2 == 1;
        cfg.sim.strict_memory = cfg.ooo.wrong_path;
        run_cfg(cfg, &Program::from_file(p).unwrap())
    });
    for (k, path) in paths.iter().enumerate() {
        let p = path.display();
        let ((off, out_off), (on, out_on)) = (&results[2 * k], &results[2 * k + 1]);
        // CoreMark and Dhrystone print the simulated time they measured,
        // which the wrong path changes (and so the instructions printing it
        // take): compare the rest of their output.
        let name = path.file_name().unwrap().to_string_lossy();
        let reads_clock = name == "coremark" || name == "dhrystone";
        let timeless = |o: &str| -> String {
            let clock = ["ticks", "time", "/Sec", "Microseconds", "per Second", "DMIPS"];
            o.lines().filter(|l| !clock.iter().any(|c| l.contains(c))).collect::<Vec<_>>().join("\n")
        };
        if reads_clock {
            assert_eq!(timeless(out_off), timeless(out_on), "{p}: output");
        } else {
            assert_eq!(out_off, out_on, "{p}: output");
        }
        assert_eq!(off.exit_code, Some(0), "{p}: self-check");
        assert_eq!(on.exit_code, off.exit_code, "{p}: exit code");
        if !reads_clock {
            assert_eq!((on.insts, on.cores[0].uops), (off.insts, off.cores[0].uops), "{p}: committed work");
        }
        let (w_off, w_on) = (&off.cores[0].wrong_path, &on.cores[0].wrong_path);
        assert_eq!(w_off, &Default::default(), "{p}: no wrong path when off");
        let mp = on.cores[0].bpred.mispredicts;
        assert!(w_on.episodes > 0 && w_on.episodes <= mp, "{p}: {} episodes, {mp} mispredicts", w_on.episodes);
        assert!(w_on.fetched >= w_on.renamed && w_on.renamed >= w_on.executed, "{p}: {w_on:?}");
        assert!(w_on.executed > 0, "{p}: the wrong path executed nothing");
        // Wrong-path micro-ops are squashed as bad speculation.
        assert!(on.cores[0].topdown.bad_speculation >= w_on.renamed, "{p}");
    }
}

/// A loop whose branch follows a pseudo-random bit; the fall-through side
/// loads the next line of an array no other code touches. Without stores,
/// every extra L1D access with the wrong path on is a wrong-path load.
const RANDOM_LOADS: &str = "
    .text
_start:
    li   a0, 88172645463325252
    li   s1, 0x200000
    li   t6, 4000
loop:
    slli t0, a0, 13
    xor  a0, a0, t0
    srli t0, a0, 7
    xor  a0, a0, t0
    slli t0, a0, 17
    xor  a0, a0, t0
    andi t1, a0, 1
    beqz t1, skip
    ld   t2, 0(s1)
    addi s1, s1, 64
skip:
    addi t6, t6, -1
    bnez t6, loop
    li   a0, 0
    li   a7, 93
    ecall
";

#[test]
fn wrong_path_loads_are_visible_in_cache_stats() {
    let prog = asm(RANDOM_LOADS);
    let ((off, _), (on, _)) = (run(&prog, false), run(&prog, true));
    let l1d = |s: &SimStats| s.caches.iter().find(|c| c.name == "l1d").unwrap().stats.clone();
    let (a, b) = (l1d(&off), l1d(&on));
    let w = &on.cores[0].wrong_path;
    assert_eq!(off.cores[0].loads, on.cores[0].loads, "committed loads");
    assert!(w.loads > 500, "{w:?}");
    assert_eq!(b.accesses, a.accesses + w.loads, "every wrong-path load accesses the L1D");
    // The wrong path runs ahead into lines the correct path needs next: its
    // misses are lines the correct path then finds in the cache.
    assert!(w.l1d_misses > 100, "{w:?}");
    assert!(b.misses <= a.misses + w.l1d_misses, "{a:?} {b:?}");
    assert!(on.cores[0].wrong_path.icache_accesses > 0);
}

/// The wrong path writes memory and reaches system calls (a `write` that
/// would print, and the final `exit`); none of it may take effect.
const STORES_AND_SYSCALLS: &str = "
    .text
_start:
    addi sp, sp, -64
    sd   zero, 0(sp)
    li   t0, 65
    sb   t0, 8(sp)
    li   a0, 88172645463325252
    li   t6, 600
loop:
    slli t0, a0, 13
    xor  a0, a0, t0
    srli t0, a0, 7
    xor  a0, a0, t0
    slli t0, a0, 17
    xor  a0, a0, t0
    andi t1, a0, 3
    bnez t1, skip
    ld   t2, 0(sp)
    addi t2, t2, 1
    sd   t2, 0(sp)
    mv   s2, a0
    li   a0, 1
    addi a1, sp, 8
    li   a2, 1
    li   a7, 64
    ecall
    mv   a0, s2
skip:
    addi t6, t6, -1
    bnez t6, loop
    ld   a0, 0(sp)
    andi a0, a0, 255
    li   a7, 93
    ecall
";

#[test]
fn wrong_path_stores_and_syscalls_never_take_effect() {
    let prog = asm(STORES_AND_SYSCALLS);
    let ((off, out_off), (on, out_on)) = (run(&prog, false), run(&prog, true));
    let printed = out_off.len() as i64;
    assert!(printed > 100, "{printed}");
    assert_eq!(out_on, out_off);
    assert!(out_on.bytes().all(|b| b == b'A'));
    assert_eq!(off.exit_code, Some(printed & 255));
    assert_eq!(on.exit_code, off.exit_code);
    assert_eq!(on.insts, off.insts);
    let w = &on.cores[0].wrong_path;
    assert!(w.episodes > 50 && w.stopped > 0, "{w:?}");
}

/// Same binary and configuration, same cycles: across runs (also run
/// side by side on host threads) and step sizes, on a multi-core chip.
#[test]
fn wrong_path_execution_is_deterministic() {
    let mk = || {
        let mut cfg = preset("ooo-medium").unwrap();
        cfg.ooo.wrong_path = true;
        cfg.cores = 3;
        cfg
    };
    let prog = asm(RANDOM_LOADS);
    let (a, _) = run_cfg(mk(), &prog);
    let (b, _) = run_cfg(mk(), &prog);
    assert_eq!(a, b);
    // Batches of runs on several host threads give the same results.
    let par = map_indexed(4, 4, |_| run_cfg(mk(), &prog).0);
    assert!(par.iter().all(|p| *p == a), "parallel runs");
    let mut sim = Simulation::new(mk(), &prog, &["bench".to_string()]).unwrap();
    let mut k = 1;
    while sim.step(k).unwrap() {
        k = k % 89 + 7;
    }
    let mut chunked = sim.stats();
    chunked.host_seconds = 0.0;
    chunked.kips = 0.0;
    chunked.meta = Default::default();
    assert_eq!(chunked, a, "step size");
    assert!(a.cores.iter().all(|c| c.wrong_path.episodes > 0));
}

/// Vector loads, stores and arithmetic, cache-block zeroing and software
/// prefetches on both sides of an unpredictable branch: the wrong path
/// executes them (vector beats included) and nothing of it survives.
const VECTOR_LOOP: &str = "
    .text
_start:
    addi sp, sp, -256
    li   a0, 88172645463325252
    li   t6, 800
    vsetivli zero, 4, e32, m1, ta, ma
    vmv.v.i v3, 1
    vse32.v v3, (sp)
loop:
    slli t0, a0, 13
    xor  a0, a0, t0
    srli t0, a0, 7
    xor  a0, a0, t0
    slli t0, a0, 17
    xor  a0, a0, t0
    andi t1, a0, 1
    beqz t1, other
    vle32.v v1, (sp)
    vadd.vv v1, v1, v3
    vse32.v v1, (sp)
    prefetch.r 64(sp)
    j    next
other:
    addi a1, sp, 128
    cbo.zero (a1)
    vle32.v v2, (sp)
    vadd.vv v2, v2, v2
    addi a2, sp, 64
    vse32.v v2, (a2)
next:
    addi t6, t6, -1
    bnez t6, loop
    lw   a0, 0(sp)
    lw   t0, 64(sp)
    add  a0, a0, t0
    andi a0, a0, 255
    li   a7, 93
    ecall
";

#[test]
fn wrong_path_vector_and_cache_block_instructions_are_exact() {
    let prog = asm(VECTOR_LOOP);
    let ((off, _), (on, _)) = (run(&prog, false), run(&prog, true));
    let mut reference = Simulation::new(preset("inorder-scalar").unwrap(), &prog, &["bench".to_string()]).unwrap();
    let r = reference.run().unwrap();
    assert!(r.exit_code.is_some());
    assert_eq!((on.exit_code, on.insts, on.cores[0].uops), (off.exit_code, off.insts, off.cores[0].uops));
    assert_eq!(on.exit_code, r.exit_code);
    let w = &on.cores[0].wrong_path;
    assert!(w.episodes > 100 && w.executed > 0 && w.loads > 0, "{w:?}");
}

fn mt_run(isa: &str, name: &str, args: &[&str], cores: u32, quantum: u64, wrong_path: bool) -> (SimStats, String) {
    let p = format!("{}/../../examples/bin/{isa}/{name}", env!("CARGO_MANIFEST_DIR"));
    let mut cfg = preset("ooo-medium").unwrap();
    cfg.cores = cores;
    cfg.sim.multithreaded = true;
    cfg.sim.thread_quantum = quantum;
    cfg.ooo.wrong_path = wrong_path;
    let mut argv = vec![name.to_string()];
    argv.extend(args.iter().map(|s| s.to_string()));
    let mut sim = Simulation::new(cfg, &Program::from_file(&p).unwrap(), &argv).unwrap();
    let mut st = sim.run().unwrap_or_else(|e| panic!("{isa}/{name}: {e}"));
    st.host_seconds = 0.0;
    st.kips = 0.0;
    st.meta = Default::default();
    (st, sim.output())
}

const MT_PROGRAMS: [(&str, &[&str], &str); 4] = [
    ("mt-counter", &["4", "200"], "threads 4 counter 800 ok\n"),
    ("mt-prodcons", &["2", "2", "300"], "producers 2 consumers 2 items 300 total 45150 ok\n"),
    ("mt-pingpong", &["100"], "round trips 100 token 200 ok\n"),
    ("mt-psum", &["4", "20000"], "threads 4 elements 20000 sum 9990000 ok\n"),
];

/// pthreads programs share one memory. Wrong-path stores stay in their
/// thread's overlay, so the output is exact. On one hardware context the
/// threads interleave by instruction counts (quantum preemption, blocking
/// system calls), so the committed instructions are the same as without
/// the wrong path. On several cores the interleaving follows fetch timing
/// (spin loops run as long as the other core takes), and any timing change
/// alters it: there the check is exact output and determinism.
#[test]
fn multithreaded_programs_are_exact_with_wrong_path_execution() {
    let mut cases = Vec::new();
    for isa in ["riscv", "x86"] {
        for (k, _) in MT_PROGRAMS.iter().enumerate() {
            for quantum in [500u64, 3000] {
                cases.push((isa, k, 1u32, quantum));
            }
            for cores in [2u32, 4] {
                cases.push((isa, k, cores, if cores == 2 { 2000 } else { 0 }));
            }
        }
    }
    let results = map_indexed(cases.len(), available_threads().min(8), |i| {
        let (isa, k, cores, q) = cases[i];
        let (name, args, _) = MT_PROGRAMS[k];
        let on = mt_run(isa, name, args, cores, q, true);
        let other =
            if cores == 1 { mt_run(isa, name, args, cores, q, false) } else { mt_run(isa, name, args, cores, q, true) };
        (on, other)
    });
    for (&(isa, k, cores, q), ((on, out_on), (other, out_other))) in cases.iter().zip(&results) {
        let (name, _, want) = MT_PROGRAMS[k];
        let what = format!("{isa}/{name} on {cores} cores, quantum {q}");
        assert_eq!(out_on, want, "{what}");
        assert_eq!(out_other, want, "{what}");
        assert_eq!(on.exit_code, Some(0), "{what}");
        let wp: u64 = on.cores.iter().map(|c| c.wrong_path.episodes).sum();
        assert!(wp > 0, "{what}: no wrong path");
        if cores == 1 {
            let t = |s: &SimStats| s.threading.as_ref().unwrap().threads.iter().map(|t| t.insts).collect::<Vec<_>>();
            assert_eq!(on.insts, other.insts, "{what}: committed instructions");
            assert_eq!(t(on), t(other), "{what}: per-thread instructions");
        } else {
            assert_eq!(on, other, "{what}: not deterministic");
        }
    }
}

/// Thread A takes an LR reservation on `word` and keeps reading `word`
/// while thread B runs a loop whose fall-through stores to `word` only on
/// the wrong path (the correct path stores to `other`, 64 bytes on). B's
/// wrong-path stores must neither be seen by A nor break its reservation:
/// exit code 0 = SC succeeded and A never read a non-zero `word`.
const WRONG_PATH_STORE_ISOLATION: &str = r#"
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
    li   s7, 0
    lr.d t1, (t0)
    la   t2, flag1
    li   t3, 1
    sd   t3, 0(t2)
    la   t2, flag2
spin_a:
    ld   t4, 0(t0)
    or   s7, s7, t4
    ld   t3, 0(t2)
    beqz t3, spin_a
    sc.d a0, t1, (t0)           # 1 if the reservation was broken
    snez s7, s7
    slli s7, s7, 1
    or   a0, a0, s7             # +2 if a wrong-path value was seen
    li   a7, 94
    ecall
thread_b:
    la   t2, flag1
spin_b:
    ld   t3, 0(t2)
    beqz t3, spin_b
    li   a0, 88172645463325252
    la   s1, word
    li   t3, 7
    li   t6, 3000
loop:
    slli t0, a0, 13
    xor  a0, a0, t0
    srli t0, a0, 7
    xor  a0, a0, t0
    slli t0, a0, 17
    xor  a0, a0, t0
    andi t1, a0, 1
    slli t4, t1, 6
    add  t5, s1, t4             # other if the bit is set, word if not
    beqz t1, skip
    sd   t3, 0(t5)              # only ever `other` on the correct path
skip:
    addi t6, t6, -1
    bnez t6, loop
    la   t2, flag2
    li   t3, 1
    sd   t3, 0(t2)
    li   a0, 0
    li   a7, 93
    ecall
"#;

#[test]
fn wrong_path_stores_are_invisible_to_other_threads() {
    for cores in [1u32, 2] {
        for wrong_path in [false, true] {
            let mut cfg = preset("ooo-medium").unwrap();
            cfg.cores = cores;
            cfg.sim.multithreaded = true;
            cfg.sim.thread_quantum = 700;
            cfg.ooo.wrong_path = wrong_path;
            let prog = asm(WRONG_PATH_STORE_ISOLATION);
            let st = Simulation::new(cfg, &prog, &[]).unwrap().run().unwrap();
            let what = format!("{cores} cores, wrong path {wrong_path}");
            let code = st.exit_code.unwrap();
            assert_eq!(code & 2, 0, "{what}: A saw a wrong-path store");
            assert_eq!(st.threading.as_ref().unwrap().reservation_breaks, 0, "{what}");
            if cores == 2 {
                // On one context A is switched out meanwhile, which drops
                // its reservation; on two it keeps it.
                assert_eq!(code, 0, "{what}: the reservation was broken");
            }
            let wp: u64 = st.cores.iter().map(|c| c.wrong_path.episodes).sum();
            assert_eq!(wp > 0, wrong_path, "{what}");
        }
    }
}

/// Top-down attribution does not depend on whether fetch stalls at a
/// misprediction or follows the wrong path when the timing is the same:
/// here every loop branch is mispredicted (static not-taken) and the wrong
/// path stops at once at a system call, so both modes take the same
/// cycles, and the slots lost while the mispredicted branch waits in the
/// front end are bad speculation in both.
#[test]
fn top_down_is_the_same_with_and_without_wrong_path_at_equal_timing() {
    let src = ".text\n_start:\n  li t6, 3000\nloop:\n  addi a0, a0, 1\n  addi a1, a1, 1\n  addi a2, a2, 1\n  \
               addi a3, a3, 1\n  addi a4, a4, 1\n  addi t6, t6, -1\n  bnez t6, loop\n  li a7, 93\n  ecall\n";
    let prog = asm(src);
    let mut res = vec![];
    for wp in [false, true] {
        let mut cfg = preset("ooo-medium").unwrap();
        cfg.mem.perfect = true;
        cfg.bpred.kind = simpipe_core::bpred::DirKind::StaticNotTaken;
        cfg.ooo.wrong_path = wp;
        res.push(run_cfg(cfg, &prog).0);
    }
    let (off, on) = (&res[0].cores[0], &res[1].cores[0]);
    assert!(on.wrong_path.episodes >= 2999, "the wrong path is entered: {:?}", on.wrong_path);
    assert_eq!(off.cycles, on.cycles, "same timing");
    assert_eq!(off.topdown, on.topdown);
    assert!(off.topdown.bad_speculation > off.topdown.slots / 4, "{:?}", off.topdown);
}
