//! Validation of the execution models (SIMT, ITS, MIMD) against analytic
//! expectations. The cross-model equivalence of every example kernel is in
//! `tests/exec_models.rs`.

use super::*;

fn cfg(preset: &str, model: ExecModel) -> GpuConfig {
    let mut c = config::preset(preset).unwrap();
    c.exec_model = model;
    c
}

const MODELS: [ExecModel; 3] = [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd];

/// `k`-way divergence: lane `l` runs only the body of path `l % k`, a run of
/// `body` independent adds (eight rotating registers, so a thread can issue
/// one per cycle). Every lane still evaluates all `k` conditions.
fn divergence_kernel(k: u32, body: u32) -> Kernel {
    let mut s = String::from(".kernel kway\nld.arg r0, [0]\nmov r1, %lane\n");
    s.push_str(&format!("rem.u32 r2, r1, {k}\n"));
    for p in 0..k {
        s.push_str(&format!("cmp.ne.u32 p0, r2, {p}\n@p0 bra SKIP{p}\n"));
        for i in 0..body {
            let r = 10 + i % 8;
            s.push_str(&format!("add r{r}, r{r}, {}\n", p + 1));
        }
        s.push_str(&format!("SKIP{p}:\n"));
    }
    // r10..r17 hold (p + 1) * (adds per register); store their sum.
    s.push_str("mov r3, 0\n");
    for r in 10..18 {
        s.push_str(&format!("add r3, r3, r{r}\n"));
    }
    s.push_str("mov r4, %lid.x\nshl r4, r4, 2\nadd r4, r4, r0\nst.global.u32 [r4], r3\n");
    assemble(&s).unwrap()
}

fn run_divergence(model: ExecModel, k: u32, body: u32) -> LaunchStats {
    let mut c = cfg("edu-small", model);
    c.num_sms = 1;
    c.kernel_launch_latency = 0;
    let mut g = Gpu::new(c).unwrap();
    let out = g.alloc(4 * 32);
    let st = g.launch(&divergence_kernel(k, body), [1, 1, 1], [32, 1, 1], &[out as u32]).unwrap();
    let got = g.read_u32s(out, 32);
    for (l, v) in got.iter().enumerate() {
        assert_eq!(*v, (l as u32 % k + 1) * body, "{model:?} k={k} lane {l}");
    }
    st
}

#[test]
fn divergence_costs_the_sum_of_paths_in_simt_and_the_longest_path_in_mimd() {
    // One warp on one SM (edu-small: each scheduler owns one 16-lane ALU, so a
    // warp instruction occupies it for 32 / 16 = 2 cycles; under MIMD each of
    // the 32 cores owns one scalar ALU and issues one add per cycle).
    let body = 96;
    for k in [1u32, 2, 4, 8] {
        let mut path = [0f64; 3];
        for (i, m) in MODELS.into_iter().enumerate() {
            let with = run_divergence(m, k, body);
            let without = run_divergence(m, k, 0);
            // Issue slots of the bodies: SIMT/ITS issue every path once
            // (k * body warp instructions), MIMD only the thread's own path.
            let extra = with.warp_insts - without.warp_insts;
            match m {
                ExecModel::Mimd => assert_eq!(extra, 32 * body as u64, "{m:?} k={k}"),
                _ => assert_eq!(extra, (k * body) as u64, "{m:?} k={k}"),
            }
            path[i] = (with.cycles - without.cycles) as f64;
            assert_eq!(with.divergent_branches > 0, m != ExecModel::Mimd && k > 1, "{m:?} k={k}");
        }
        // Cycles of the bodies: simt ~= its ~= 2 * k * body, mimd ~= body.
        let sum = 2.0 * (k * body) as f64;
        let max = body as f64;
        eprintln!(
            "k={k}: body cycles simt {} its {} mimd {} (sum-of-paths {sum}, max-path {max})",
            path[0], path[1], path[2]
        );
        assert!((path[0] / sum - 1.0).abs() < 0.05, "simt k={k}: {} vs {sum}", path[0]);
        assert!((path[1] / sum - 1.0).abs() < 0.05, "its k={k}: {} vs {sum}", path[1]);
        assert!((path[2] / max - 1.0).abs() < 0.05, "mimd k={k}: {} vs {max}", path[2]);
    }
}

#[test]
fn simd_efficiency_and_lane_activity() {
    let k = 4;
    let st = run_divergence(ExecModel::Simt, k, 64);
    let its = run_divergence(ExecModel::Its, k, 64);
    let mimd = run_divergence(ExecModel::Mimd, k, 64);
    // Bodies run with 32 / k = 8 lanes, everything else with all 32: the
    // 8-lane bucket holds exactly the k * 64 body instructions.
    assert_eq!(st.lane_activity.len(), 33);
    assert_eq!(st.lane_activity[8], (k * 64) as u64);
    assert_eq!(st.lane_activity.iter().sum::<u64>(), st.warp_insts);
    assert_eq!(its.lane_activity, st.lane_activity);
    assert_eq!(its.simd_efficiency, st.simd_efficiency);
    // One convergence barrier per path, each released once.
    assert_eq!(its.reconvergences, k as u64);
    // MIMD issues single threads: SIMD efficiency is 1 by construction.
    assert_eq!(mimd.lane_activity, vec![0, mimd.warp_insts]);
    assert_eq!(mimd.simd_efficiency, 1.0);
    assert_eq!(mimd.thread_insts, st.thread_insts);
    assert_eq!(mimd.exec_model, "mimd");
    assert_eq!(mimd.issue_units_per_sm, 32);
    assert_eq!(mimd.threads_per_issue_unit, 32);
}

/// Every lane of one warp takes a global spin lock, increments a counter and
/// releases the lock. Under SIMT the lanes that failed to take the lock loop
/// forever while the holder waits for them at the reconvergence point.
const SPIN_LOCK: &str = "
    .kernel spin_lock
    ld.arg r0, [0]              // lock
    ld.arg r1, [1]              // counter
    mov r5, %lane
LOCK:
    atom.global.cas.b32 r2, [r0], 0, 1
    cmp.ne.u32 p0, r2, 0
    @p0 bra LOCK
    ld.global.u32 r3, [r1]      // critical section
    add r3, r3, 1
    st.global.u32 [r1], r3
    fence
    atom.global.exch.b32 r4, [r0], 0
";

fn spin_lock(c: GpuConfig) -> (SimResult<LaunchStats>, u32) {
    let mut g = Gpu::new(c).unwrap();
    let (lock, counter) = (g.alloc(4), g.alloc(4));
    let k = assemble(SPIN_LOCK).unwrap();
    let st = g.launch(&k, [1, 1, 1], [32, 1, 1], &[lock as u32, counter as u32]);
    (st, g.read_u32s(counter, 1)[0])
}

#[test]
fn intra_warp_spin_lock_livelocks_under_simt_and_completes_under_its_and_mimd() {
    let mut c = cfg("edu-small", ExecModel::Simt);
    c.max_cycles = 300_000;
    let (r, n) = spin_lock(c.clone());
    let e = r.unwrap_err().to_string();
    assert!(e.contains("exceeded max_cycles"), "{e}");
    assert_eq!(n, 0, "the lock holder never reaches the critical section");

    let mut its = vec![];
    for yield_backedges in [ItsConfig::default().yield_backedges, 4, 64] {
        let mut c = c.clone();
        c.exec_model = ExecModel::Its;
        c.its.yield_backedges = yield_backedges;
        c.max_cycles = 5_000_000;
        let (r, n) = spin_lock(c);
        let st = r.unwrap();
        assert_eq!(n, 32, "every lane entered the critical section once");
        // Each hand-over of the lock needs one yield (the new holder waits at
        // the convergence barrier until the spinners give it up).
        assert!(st.its_yields >= 31, "yields {}", st.its_yields);
        eprintln!("its yield_backedges={yield_backedges}: {} cycles, {} yields", st.cycles, st.its_yields);
        its.push(st.cycles);
    }
    // The holder waits for `yield_backedges` iterations of the spinners per
    // hand-over: more of them cost more.
    assert!(its[0] < its[1] && its[1] < its[2], "{its:?}");

    let mut c = c.clone();
    c.exec_model = ExecModel::Mimd;
    let (r, n) = spin_lock(c);
    let st = r.unwrap();
    assert_eq!(n, 32);
    assert_eq!(st.its_yields, 0);
    // With the default setting the lock passes on within a few spin
    // iterations: ITS stays within a small factor of MIMD, where every
    // thread runs on its own (it used to take 60x as long, the holder
    // waiting for 64 iterations of the spinners at every hand-over).
    assert!(its[0] <= 6 * st.cycles, "its {} cycles, mimd {}", its[0], st.cycles);
}

/// A loop whose lanes leave one per iteration (lane `l` runs `l + 1`
/// iterations) is not a spin: every iteration a lane arrives at the
/// convergence barrier at the loop exit, so the waiting lanes never yield,
/// even with `yield_backedges = 1`, and the SG reconverges at the exit once.
/// (Counting every back edge while lanes wait, the waiting lanes used to be
/// released after `yield_backedges` iterations.)
#[test]
fn its_loops_with_divergent_trip_counts_reconverge_at_the_exit() {
    let k = assemble(
        "
        .kernel trips
        ld.arg r0, [0]
        mov r1, %lane
        add r2, r1, 1
        mov r3, 0
    L:
        add r3, r3, r2
        sub r2, r2, 1
        cmp.ne.u32 p0, r2, 0
        @p0 bra L
        shl r4, r1, 2
        add r4, r4, r0
        st.global.u32 [r4], r3
        ",
    )
    .unwrap();
    for yb in [1, 2, 64] {
        let mut c = cfg("edu-small", ExecModel::Its);
        c.its.yield_backedges = yb;
        let mut g = Gpu::new(c).unwrap();
        let d = g.alloc(4 * 32);
        let st = g.launch(&k, [1, 1, 1], [32, 1, 1], &[d as u32]).unwrap();
        assert_eq!(st.its_yields, 0, "yield_backedges {yb}");
        assert_eq!(st.reconvergences, 1, "yield_backedges {yb}");
        let want: Vec<u32> = (1..=32u32).map(|n| n * (n + 1) / 2).collect();
        assert_eq!(g.read_u32s(d, 32), want);
    }
}

/// SG collectives after a loop with divergent trip counts (lane `l` runs
/// `100 l` iterations, each reading memory): whatever the lanes did in the
/// loop, `sgreduce` counts all 32 lanes and `sgshuffle` reads lane 31's count,
/// under every model. The loop's exit depends on what it loads, so under
/// ITS with a small `drift_backedges` the lanes that left the loop early are
/// released by yields (the gaps between exits exceed it); they used to run
/// the collectives on their own and see a partial SG (7 lanes instead of 32).
#[test]
fn its_collectives_wait_for_lanes_released_by_yields() {
    let k = assemble(
        "
        .kernel its_yield
        ld.arg r0, [0]
        mov r1, %lane
        mul.u32 r2, r1, 100
        mov r3, 0
    LOOP:
        cmp.ge.u32 p0, r3, r2
        @p0 bra DONE
        ld.global.u32 r8, [r0]
        add r3, r3, 1
        add r3, r3, r8
        bra LOOP
    DONE:
        sgreduce.add.u32 r4, 1
        sgshuffle.idx.b32 r5, r3, 31
        sgvote.ballot.b32 r7, p0
        mov r6, %lid.x
        shl r6, r6, 4
        add r6, r6, r0
        st.global.u32 [r6], r4
        st.global.u32 [r6+4], r5
        st.global.u32 [r6+8], r7
        ",
    )
    .unwrap();
    let want: Vec<u32> = (0..32).flat_map(|_| [32, 3100, u32::MAX, 0]).collect();
    let mut runs = vec![];
    for (model, yb, drift) in [
        (ExecModel::Simt, 2, 64),
        (ExecModel::Mimd, 2, 64),
        (ExecModel::Its, 1, 32),
        (ExecModel::Its, 2, 64),
        (ExecModel::Its, 64, 4096),
    ] {
        let mut c = cfg("edu-small", model);
        c.its.yield_backedges = yb;
        c.its.drift_backedges = drift;
        let mut g = Gpu::new(c).unwrap();
        let d = g.alloc(16 * 32);
        let st = g.launch(&k, [1, 1, 1], [32, 1, 1], &[d as u32]).unwrap();
        assert_eq!(g.read_u32s(d, 4 * 32), want, "{model:?} yield_backedges {yb} drift_backedges {drift}");
        runs.push(st.its_yields);
    }
    assert!(runs[2] > 0 && runs[3] > 0, "the ITS runs yield: {runs:?}");
    assert_eq!(runs[4], 0, "gaps of 100 iterations stay below drift_backedges 4096: {runs:?}");
}

/// Lane `l` runs `gap * l` iterations of a loop, then 40 straight-line
/// instructions. Lanes leave the loop `gap` iterations apart, more than
/// `yield_backedges` (2), yet nothing waits for the lanes waiting at the
/// exit: the loop's exit depends on a counter, not on what it loads, so it
/// ends on its own whether or not it reads memory. ITS therefore issues
/// exactly what SIMT issues and reconverges once, with no yield. (Counting
/// every back edge without an arrival, the waiting lanes used to be
/// released after two iterations and ran the 40 instructions one by one:
/// 3.7x the SG instructions at gap 3.)
#[test]
fn its_loops_with_sparse_divergent_exits_issue_as_simt() {
    for load in [false, true] {
        let body = if load { "ld.global.u32 r7, [r0]\n add r5, r5, r7\n" } else { "" };
        let src = format!(
            ".kernel sparse
            ld.arg r0, [0]
            ld.arg r1, [1]
            mov r2, %lane
            mul.u32 r3, r2, r1
            mov r4, 0
            mov r5, 0
        L:
            cmp.ge.u32 p0, r4, r3
            @p0 bra D
            {body}
            add r5, r5, r4
            add r4, r4, 1
            bra L
        D:
            {}
            mov r6, %lid.x
            shl r6, r6, 2
            add r6, r6, r0
            st.global.u32 [r6], r5",
            "add r5, r5, 3\n".repeat(40)
        );
        let k = assemble(&src).unwrap();
        for gap in [3u32, 8, 20] {
            let mut runs = vec![];
            for model in [ExecModel::Simt, ExecModel::Its] {
                let mut g = Gpu::new(cfg("edu-small", model)).unwrap();
                let d = g.alloc(4 * 32);
                let st = g.launch(&k, [1, 1, 1], [32, 1, 1], &[d as u32, gap]).unwrap();
                let n = |l: u32| l * gap;
                let want: Vec<u32> = (0..32).map(|l| n(l) * n(l).saturating_sub(1) / 2 + 120).collect();
                assert_eq!(g.read_u32s(d, 32), want, "{model:?} gap {gap} load {load}");
                runs.push(st);
            }
            let (simt, its) = (&runs[0], &runs[1]);
            assert_eq!(its.its_yields, 0, "gap {gap} load {load}");
            assert_eq!(its.warp_insts, simt.warp_insts, "gap {gap} load {load}");
            assert_eq!(its.cycles, simt.cycles, "gap {gap} load {load}");
        }
    }
}

/// One lane runs `n` iterations of a loop that reads memory, the others
/// one, then all run 300 instructions. The exit depends on a counter, not on
/// the loads, so the loop never yields however long the last lane runs:
/// ITS issues exactly what SIMT issues and reconverges once. (A bound of
/// `drift_backedges` such iterations used to release the waiting lanes, and
/// the 300 instructions ran twice: at n = 65, 1009 SG instructions against
/// 705 and 27% more cycles.)
#[test]
fn its_long_divergent_tails_reconverge_as_simt() {
    let src = format!(
        ".kernel tail
        ld.arg r0, [0]
        ld.arg r1, [1]
        mov r2, %lane
        cmp.eq.u32 p5, r2, 31
        mov r3, 1
        @p5 mov r3, r1
        mov r4, 0
        mov r5, 0
    L:
        cmp.ge.u32 p0, r4, r3
        @p0 bra D
        ld.global.u32 r7, [r0]
        add r5, r5, r7
        add r4, r4, 1
        bra L
    D:
        {}
        mov r6, %lid.x
        shl r6, r6, 2
        add r6, r6, r0
        st.global.u32 [r6], r5",
        "add r5, r5, 1\n".repeat(300)
    );
    let k = assemble(&src).unwrap();
    for (n, drift) in [(64, 64), (65, 64), (1000, 64), (1000, 1)] {
        let mut runs = vec![];
        for model in [ExecModel::Simt, ExecModel::Its] {
            let mut c = cfg("edu-small", model);
            c.its.drift_backedges = drift;
            let mut g = Gpu::new(c).unwrap();
            let d = g.alloc(4 * 32);
            let st = g.launch(&k, [1, 1, 1], [32, 1, 1], &[d as u32, n]).unwrap();
            assert_eq!(g.read_u32s(d, 32), vec![300; 32], "{model:?} n {n}");
            runs.push(st);
        }
        let (simt, its) = (&runs[0], &runs[1]);
        assert_eq!((its.its_yields, its.reconvergences), (0, 1), "n {n} drift {drift}");
        assert_eq!(its.warp_insts, simt.warp_insts, "n {n} drift {drift}");
        assert_eq!(its.cycles, simt.cycles, "n {n} drift {drift}");
    }
}

/// A spin lock whose exit also tests a timeout counter: the counter changes
/// every iteration, so the spin test never fires, and the lock holder, which
/// waits at the loop's exit, is released by the `drift_backedges` bound
/// (forward progress). Every lane gets the lock; the bound sets how long
/// each hand-over takes.
#[test]
fn its_spin_with_a_timeout_counter_completes_through_the_drift_bound() {
    let k = assemble(
        "
        .kernel timeout_spin
        ld.arg r0, [0]              // lock
        ld.arg r1, [1]              // counter
        mov r6, 0
    LOCK:
        atom.global.cas.b32 r2, [r0], 0, 1
        cmp.eq.u32 p0, r2, 0
        @p0 bra GOT
        add r6, r6, 1
        cmp.lt.u32 p1, r6, 1000000000
        @p1 bra LOCK
    GOT:
        ld.global.u32 r3, [r1]      // critical section
        add r3, r3, 1
        st.global.u32 [r1], r3
        fence
        atom.global.exch.b32 r4, [r0], 0
        ",
    )
    .unwrap();
    let mut cycles = vec![];
    for drift in [64, 256] {
        let mut c = cfg("edu-small", ExecModel::Its);
        c.its.drift_backedges = drift;
        c.max_cycles = 5_000_000;
        let mut g = Gpu::new(c).unwrap();
        let (lock, counter) = (g.alloc(4), g.alloc(4));
        let st = g.launch(&k, [1, 1, 1], [32, 1, 1], &[lock as u32, counter as u32]).unwrap();
        assert_eq!(g.read_u32s(counter, 1)[0], 32, "drift {drift}");
        assert_eq!(st.its_yields, 31, "drift {drift}: one yield per hand-over");
        cycles.push(st.cycles);
    }
    assert!(cycles[1] > 3 * cycles[0], "four times the bound, about four times the cycles: {cycles:?}");
}

/// A spin lock whose spinning lanes also count their attempts: the count
/// changes every iteration, but the lock's exit does not depend on it, so the
/// no-progress test does not watch it and the loop is still a spin. The lock
/// passes on as fast as without the count (it used to take 32 times as
/// many spinner iterations per hand-over: 15x the cycles of one
/// WG, and four WGs on edu-tiny exceeded 10M cycles where the plain spin
/// lock takes under 1M).
#[test]
fn its_spin_lock_counting_attempts_is_still_a_spin() {
    let src = SPIN_LOCK.replace("LOCK:\n", "LOCK:\n    add r6, r6, 1\n");
    assert_ne!(src, SPIN_LOCK);
    let counting = assemble(&src).unwrap();
    for (preset, grid, block) in [("edu-small", 1, 32), ("edu-tiny", 2, 64)] {
        let mut cycles = vec![];
        for k in [assemble(SPIN_LOCK).unwrap(), counting.clone()] {
            let mut c = cfg(preset, ExecModel::Its);
            c.max_cycles = 2_000_000;
            let mut g = Gpu::new(c).unwrap();
            let (lock, counter) = (g.alloc(4), g.alloc(4));
            let st = g.launch(&k, [grid, 1, 1], [block, 1, 1], &[lock as u32, counter as u32]).unwrap();
            assert_eq!(g.read_u32s(counter, 1)[0], grid * block, "{preset}");
            assert!(st.its_yields > 0, "{preset}: the holder is released by yields");
            cycles.push(st.cycles);
        }
        // The count costs one instruction per iteration, nothing more.
        assert!(cycles[1] * 10 <= cycles[0] * 11, "{preset}: {cycles:?}");
    }
}

/// Every thread loads `in[tid * stride]` and stores it to `out[tid]`.
const STRIDED: &str = "
    .kernel strided
    ld.arg r0, [0]
    ld.arg r1, [1]
    ld.arg r2, [2]              // stride (elements)
    mov r3, %wgid.x
    mov r4, %wgsize.x
    mov r5, %lid.x
    mad.u32 r6, r3, r4, r5
    mul.u32 r7, r6, r2
    shl r7, r7, 2
    add r7, r7, r0
    ld.global.u32 r8, [r7]
    shl r9, r6, 2
    add r9, r9, r1
    st.global.u32 [r9], r8
";

fn strided(c: GpuConfig, stride: u32) -> LaunchStats {
    let n = 2048u32;
    let mut g = Gpu::new(c).unwrap();
    let din = g.alloc(4 * (n * stride) as u64);
    let dout = g.alloc(4 * n as u64);
    g.write_u32s(din, &(0..n * stride).collect::<Vec<_>>());
    let st = g
        .launch(&assemble(STRIDED).unwrap(), [n / 256, 1, 1], [256, 1, 1], &[din as u32, dout as u32, stride])
        .unwrap();
    assert_eq!(g.read_u32s(dout, n as usize), (0..n).map(|i| i * stride).collect::<Vec<_>>());
    st
}

#[test]
fn coalescing_advantage_is_visible_in_simt_and_absent_in_mimd() {
    let n = 2048u64;
    let simt = cfg("edu-small", ExecModel::Simt);
    let mimd = cfg("edu-small", ExecModel::Mimd);
    let mut window = mimd.clone();
    window.mimd.coalesce_window = 4;
    // SIMT: a unit-stride warp load touches 4 sectors (8 x 4 B each), a
    // stride-32 load 32 sectors.
    let (u, s) = (strided(simt.clone(), 1), strided(simt, 32));
    assert_eq!(u.global_load_transactions, n / 8);
    assert_eq!(s.global_load_transactions, n);
    // Coalescing efficiency covers the (unit-stride) stores too.
    assert!(
        u.coalescing_efficiency > 0.99 && s.coalescing_efficiency < 0.25,
        "{} {}",
        u.coalescing_efficiency,
        s.coalescing_efficiency
    );
    // MIMD: every thread makes its own request; the stride does not matter.
    let (mu, ms) = (strided(mimd.clone(), 1), strided(mimd, 32));
    assert_eq!(mu.global_load_transactions, n);
    assert_eq!(ms.global_load_transactions, n);
    assert_eq!(mu.coalescing_efficiency, ms.coalescing_efficiency);
    assert!((mu.coalescing_efficiency - 0.125).abs() < 1e-9);
    assert_eq!(mu.coalesce_merges, 0);
    // With a coalescing window, same-sector requests of neighbouring cores
    // merge again (unit stride only).
    let (wu, ws) = (strided(window.clone(), 1), strided(window, 32));
    assert!(wu.global_load_transactions < n / 2, "{}", wu.global_load_transactions);
    assert!(wu.coalesce_merges > 0 && wu.coalescing_efficiency > 2.0 * mu.coalescing_efficiency);
    assert_eq!(ws.global_load_transactions, n);
    assert!(wu.l1.accesses < mu.l1.accesses);
    eprintln!(
        "unit-stride load transactions: simt {} mimd {} mimd+window {}; cycles simt {} mimd {} mimd+window {}",
        u.global_load_transactions,
        mu.global_load_transactions,
        wu.global_load_transactions,
        u.cycles,
        mu.cycles,
        wu.cycles
    );
}

/// `n` independent adds per thread (eight rotating registers: a dependent
/// instruction is eight issues away, more than the ALU latency).
fn issue_bound_kernel(n: u32) -> Kernel {
    let mut s = String::from(".kernel adds\n");
    for i in 0..n {
        let r = i % 8;
        s.push_str(&format!("add r{r}, r{r}, 1\n"));
    }
    assemble(&s).unwrap()
}

#[test]
fn mimd_issue_bound_throughput_is_cores_times_issue_width() {
    let k = issue_bound_kernel(1024);
    for (cores, width) in [(32u32, 1u32), (16, 2), (8, 4)] {
        let mut c = cfg("edu-small", ExecModel::Mimd);
        c.kernel_launch_latency = 0;
        c.block_launch_latency = 0;
        c.mimd.cores_per_sm = cores;
        c.issue_width = width;
        let mut g = Gpu::new(c.clone()).unwrap();
        // Two threads per core issue slot, on every SM.
        let threads = cores * width * 2;
        let st = g.launch(&k, [c.num_sms, 1, 1], [threads, 1, 1], &[]).unwrap();
        let peak = (c.num_sms * cores * width) as f64;
        eprintln!("mimd {cores} cores x width {width}: thread IPC {:.2} (peak {peak})", st.thread_ipc);
        assert_eq!(st.issue_units_per_sm, cores);
        assert!(st.thread_ipc <= peak);
        assert!(st.thread_ipc > 0.97 * peak, "{} vs {peak}", st.thread_ipc);
        assert!(st.issue_utilization > 0.97);
        // Per-core breakdown: every core issued its two threads' adds.
        assert_eq!(st.scheduler_stalls.len(), (c.num_sms * cores) as usize);
        for s in &st.scheduler_stalls {
            assert_eq!(s.issued, 2 * width as u64 * 1025);
            assert_eq!(s.total(), st.cycles * width as u64);
        }
    }
}

#[test]
fn collectives_in_divergent_code_match_simt() {
    // Lanes < 16 shuffle among themselves inside an if; the others skip it.
    // A warp-wide shuffle and votes follow the reconvergence point.
    let src = "
        .kernel coll
        ld.arg r0, [0]
        mov r1, %lane
        mov r2, 100
        cmp.lt.u32 p0, r1, 16
        @!p0 bra JOIN
        sgshuffle.xor.b32 r2, r1, 1
        sgvote.ballot.b32 r6, p0
        add r2, r2, r6
    JOIN:
        sgshuffle.down.b32 r3, r2, 4
        and r7, r1, 3
        cmp.eq.u32 p1, r7, 0
        sgvote.ballot.b32 r8, p1
        sgvote.any p2, p1
        sgvote.all p3, p1
        sel.u32 r9, 1, 0, p2
        sel.u32 r10, 2, 0, p3
        add r3, r3, r8
        add r3, r3, r9
        add r3, r3, r10
        mov r4, %lid.x
        shl r4, r4, 2
        add r4, r4, r0
        st.global.u32 [r4], r3
    ";
    let k = assemble(src).unwrap();
    let mut results = vec![];
    for m in MODELS {
        let mut g = Gpu::new(cfg("edu-small", m)).unwrap();
        let out = g.alloc(4 * 96);
        let st = g.launch(&k, [1, 1, 1], [80, 1, 1], &[out as u32]).unwrap();
        if m == ExecModel::Mimd {
            // 3 warps (the last one partial): the if-shuffle and its ballot
            // for every warp with lanes < 16, then 4 warp-wide collectives.
            assert_eq!(st.collectives, 3 * 2 + 3 * 4);
        }
        results.push(g.read_u32s(out, 80));
    }
    assert_eq!(results[0], results[1], "its");
    assert_eq!(results[0], results[2], "mimd");
    // Spot check against the SIMT definition.
    let r2 = |l: u32| if l < 16 { (l ^ 1) + 0xffff } else { 100 };
    assert_eq!(results[0][0], r2(4) + 0x1111_1111 + 1);
}

#[test]
fn its_reconverges_at_the_join() {
    // Divergent if/else: the lanes reconverge at the join (one convergence
    // barrier released per warp), with the same results as SIMT.
    let k =
        Gpu::assemble(include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu/divergence_demo.simt")))
            .unwrap();
    let mut g = Gpu::new(cfg("edu-small", ExecModel::Its)).unwrap();
    let d = g.alloc(4 * 256);
    let st = g.launch(&k, [2, 1, 1], [128, 1, 1], &[d as u32]).unwrap();
    assert_eq!(st.divergent_branches, 8);
    assert_eq!(st.reconvergences, 8);
    assert_eq!(st.its_yields, 0);
}

#[test]
fn mimd_shape_defaults_and_validation() {
    let c = cfg("edu-small", ExecModel::Mimd);
    assert_eq!(c.mimd_shape(), (32, 32));
    let e = c.effective();
    assert_eq!((e.warp_size, e.schedulers_per_sm, e.max_warps_per_sm), (1, 32, 1024));
    assert_eq!((e.alu.units, e.alu.lanes, e.sfu.units, e.ldst.units), (32, 1, 8, 32));
    let tiny = cfg("edu-tiny", ExecModel::Mimd);
    assert_eq!(tiny.mimd_shape(), (8, 32));
    // Thread capacity: a 512-thread block does not fit 8 cores x 32 contexts.
    let mut g = Gpu::new(tiny).unwrap();
    let k = assemble("exit").unwrap();
    // The limit is thread contexts, and the limiter and the error say so.
    assert_eq!(g.occupancy(&k, [256, 1, 1]).unwrap().1, "thread contexts");
    let e = g.launch(&k, [1, 1, 1], [512, 1, 1], &[]).unwrap_err().to_string();
    assert!(e.contains("does not fit on a CU (limited by thread contexts)"), "{e}");
    assert_eq!(g.launch(&k, [1, 1, 1], [256, 1, 1], &[]).unwrap().occupancy_limiter, "thread contexts");
    let mut g = Gpu::new(cfg("edu-tiny", ExecModel::Simt)).unwrap();
    assert_eq!(g.launch(&k, [1, 1, 1], [256, 1, 1], &[]).unwrap().occupancy_limiter, "SGs");
    let mut bad = cfg("edu-small", ExecModel::Its);
    bad.its.yield_backedges = 0;
    assert!(bad.validate().is_err());
    // The default model is SIMT and old configurations still load.
    let old = r#"{"name": "x", "num_sms": 2}"#;
    let c: GpuConfig = serde_json::from_str(old).unwrap();
    assert_eq!(c.exec_model, ExecModel::Simt);
    assert_eq!(GpuConfig::default().exec_model, ExecModel::Simt);
}

/// A loop with per-lane trip counts and a guarded `exit` in its body: the
/// lanes that stay reconverge after the loop under every model (a lane that
/// exits leaves the SG, so the exit does not move the reconvergence point).
/// SG collectives, shuffles and WG barriers after the loop see every live
/// lane.
#[test]
fn guarded_exit_in_a_loop_reconverges() {
    // `exit_lane` 99: no lane exits; 5: lane 5 exits on its first trip.
    let src = |exit_lane: u32| {
        format!(
            ".kernel loop_exit
    ld.arg r0, [0]
    mov r1, %lane
    and r2, r1, 3
    add r2, r2, 1
LOOP:
    cmp.eq.u32 p2, r2, 0
    @p2 bra END
    sub r2, r2, 1
    cmp.eq.u32 p4, r1, {exit_lane}
    @p4 exit
    bra LOOP
END:
    sgreduce.add.u32 r4, 1
    sgshuffle.idx.b32 r7, r1, 31
    mov r5, %lid.x
    shl r5, r5, 3
    add r5, r5, r0
    st.global.u32 [r5], r4
    st.global.u32 [r5+4], r7
"
        )
    };
    for model in MODELS {
        for (exit_lane, live) in [(99u32, 32u32), (5, 31)] {
            let mut g = Gpu::new(cfg("edu-small", model)).unwrap();
            let out = g.alloc(8 * 32);
            g.launch(&Gpu::assemble(&src(exit_lane)).unwrap(), [1, 1, 1], [32, 1, 1], &[out as u32]).unwrap();
            let v = g.read_u32s(out, 64);
            for lane in 0..32 {
                if lane == exit_lane {
                    continue;
                }
                assert_eq!(v[2 * lane as usize], live, "{model:?} exit {exit_lane}: sgreduce in lane {lane}");
                assert_eq!(v[2 * lane as usize + 1], 31, "{model:?} exit {exit_lane}: shfl in lane {lane}");
            }
        }
        // A WG barrier and a local-memory exchange after such a loop.
        let k = Gpu::assemble(
            ".kernel loop_exit_bar
.local 256
    ld.arg r0, [0]
    mov r1, %lid.x
    and r2, r1, 3
LOOP:
    cmp.eq.u32 p2, r2, 0
    @p2 bra END
    sub r2, r2, 1
    cmp.eq.u32 p4, r1, 999
    @p4 exit
    bra LOOP
END:
    shl r3, r1, 2
    st.local.u32 [r3], r1
    barrier.wait
    add r4, r1, 33
    and r4, r4, 63
    shl r4, r4, 2
    ld.local.u32 r5, [r4]
    add r6, r0, r3
    st.global.u32 [r6], r5
",
        )
        .unwrap();
        let mut g = Gpu::new(cfg("edu-small", model)).unwrap();
        let out = g.alloc(4 * 64);
        g.launch(&k, [1, 1, 1], [64, 1, 1], &[out as u32]).unwrap();
        let want: Vec<u32> = (0..64).map(|t| (t + 33) % 64).collect();
        assert_eq!(g.read_u32s(out, 64), want, "{model:?} barrier after the loop");
    }
}

/// MIMD cores share the scalar units they have fewer of than cores in round
/// robin: on edu-tiny, 8 threads (8 cores) of independent `div.u32` share 2
/// scalar SFU units, so each core issues one every 4 cycles. With fixed
/// priority the first cores ran ahead into their write-after-write limit
/// (16 destination registers, 40-cycle divides) and the others finished in
/// a slow tail.
#[test]
fn mimd_shared_units_are_granted_round_robin() {
    let kernel = |n: usize, regs: usize| {
        let body: String = (0..n).map(|i| format!("div.u32 r{}, r1, 3\n", 2 + i % regs)).collect();
        assemble(&format!(".kernel k\nld.param r0, [0]\nmov r1, 7\n{body}st.global.u32 [r0], r1\n")).unwrap()
    };
    let run = |n: usize, regs: usize| {
        let mut g = Gpu::new(cfg("edu-tiny", ExecModel::Mimd)).unwrap();
        let out = g.alloc(64);
        g.launch(&kernel(n, regs), [1, 1, 1], [8, 1, 1], &[out as u32]).unwrap()
    };
    for regs in [16, 64] {
        let (a, b) = (run(100, regs), run(200, regs));
        let per = (b.cycles - a.cycles) as f64 / 100.0;
        assert_eq!(per, 4.0, "{regs} registers: {per} cycles per divide");
        // Every core issued the same number of instructions.
        let issued: Vec<u64> = b.scheduler_stalls.iter().map(|s| s.issued).collect();
        assert!(issued.iter().all(|&i| i == issued[0]), "{issued:?}");
    }
}

/// A WG collective on each side of an if/else is an error under every
/// model; a collective on one side only gives the same result under all.
#[test]
fn wg_collectives_in_divergent_code_behave_alike_under_every_model() {
    let both = "
        .kernel k
        ld.param r0, [0]
        mov r1, %tid.x
        and r2, r1, 1
        setp.eq.u32 p0, r2, 0
        @p0 bra A
        wgreduce.add.u32 r5, r1
        bra J
    A:
        wgreduce.add.u32 r5, r2
    J:
        shl r3, r1, 2
        add r3, r3, r0
        st.global.u32 [r3], r5
    ";
    let one = "
        .kernel k
        ld.param r0, [0]
        mov r1, %tid.x
        mov r5, 0
        and r2, r1, 1
        setp.eq.u32 p0, r2, 0
        @p0 bra J
        wgreduce.add.u32 r5, r1
    J:
        shl r3, r1, 2
        add r3, r3, r0
        st.global.u32 [r3], r5
    ";
    let mut results = vec![];
    for m in MODELS {
        let mut g = Gpu::new(cfg("edu-small", m)).unwrap();
        let out = g.alloc(4 * 64);
        let e = g.launch(&assemble(both).unwrap(), [1, 1, 1], [64, 1, 1], &[out as u32]).unwrap_err().to_string();
        assert!(e.contains("must reach the same collective"), "{m:?}: {e}");
        let mut g = Gpu::new(cfg("edu-small", m)).unwrap();
        let out = g.alloc(4 * 64);
        g.launch(&assemble(one).unwrap(), [1, 1, 1], [64, 1, 1], &[out as u32]).unwrap();
        results.push(g.read_u32s(out, 64));
    }
    // The odd work-items sum to 1 + 3 + ... + 63 = 1024.
    let want: Vec<u32> = (0..64).map(|i| if i % 2 == 1 { 1024 } else { 0 }).collect();
    for r in &results {
        assert_eq!(*r, want);
    }
}

/// Lanes of an SG that skipped a WG collective reaching another one is an
/// error under every model: under ITS and MIMD the lanes that took part
/// still wait at the first.
#[test]
fn wg_collective_after_a_divergent_one_is_rejected_under_every_model() {
    let src = "
        .kernel k
        ld.param r0, [0]
        mov r1, %tid.x
        and r2, r1, 1
        setp.eq.u32 p0, r2, 0
        @p0 bra SKIP
        wgreduce.add.u32 r5, r1
    SKIP:
        wgreduce.add.u32 r6, r2
        add r5, r5, r6
        shl r3, r1, 2
        add r3, r3, r0
        st.global.u32 [r3], r5
    ";
    for m in MODELS {
        let mut g = Gpu::new(cfg("edu-small", m)).unwrap();
        let out = g.alloc(4 * 64);
        let e = g.launch(&assemble(src).unwrap(), [1, 1, 1], [64, 1, 1], &[out as u32]).unwrap_err().to_string();
        assert!(e.contains("must reach the same collective"), "{m:?}: {e}");
    }
}
