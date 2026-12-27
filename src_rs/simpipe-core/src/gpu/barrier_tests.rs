//! Timing of work-group barriers, checked against closed-form expectations:
//! arrival skew and SG wait, the release latency (once per instance), the
//! drain of a fence-carrying barrier, `barrier.arrive` producer/consumer
//! timing, the issue-slot attribution of SGs at barriers, the execution
//! models, and determinism under host threads and event skipping.
//!
//! Most kernels record `%clock` (the issue cycle of the `mov`) just before
//! and just after a barrier. With one SG per scheduler and per pipeline,
//! an SG issues one instruction per cycle when nothing else holds it, so a
//! barrier issued right after the clock read `c` arrives at `c + 1`, and the
//! clock read right after the barrier issues exactly when the SG resumes:
//! `max(last arrival + 1, drain) + barrier.release_latency`.

use super::*;

macro_rules! example {
    ($name:literal) => {
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/gpu/", $name))
    };
}

/// One CU whose `n` schedulers each own an ALU, SFU and LD/ST unit: SG `i`
/// of a WG runs on scheduler `i` without competing for issue.
fn per_sg_config(n: u32, latency: u32) -> GpuConfig {
    let mut c = preset("edu-small").unwrap();
    c.num_sms = 1;
    c.schedulers_per_sm = n;
    c.alu.units = n;
    c.sfu.units = n;
    c.ldst.units = n;
    c.barrier.release_latency = latency;
    c
}

/// SG `i` spins `i * 3` loop iterations, then reads `%clock` (c), arrives
/// at barrier 0, and reads `%clock` again (d). Lane 0 of SG `i` writes c
/// and d to words 2i and 2i+1 of buffer [0].
const SKEW: &str = "
.kernel skew
    ld.arg r0, [0]
    mov r1, %lid.x
    shr r2, r1, 5
    mul.u32 r3, r2, 3
    mov r4, 0
LOOP:
    cmp.ge.u32 p0, r4, r3
    @p0 bra DONE
    add r4, r4, 1
    bra LOOP
DONE:
    mov r5, %clock
    barrier.wait 0
    mov r6, %clock
    and r7, r1, 31
    cmp.ne.u32 p1, r7, 0
    @p1 exit
    shl r8, r2, 3
    add r8, r8, r0
    st.global.u32 [r8], r5
    st.global.u32 [r8+4], r6
";

/// Run `src` on one WG of `sgs` SGs of 32 threads; returns the statistics
/// and the first `words` words of the output buffer.
fn run_one_wg(cfg: GpuConfig, src: &str, sgs: u32, words: usize) -> (LaunchStats, Vec<u32>) {
    let mut g = Gpu::new(cfg).unwrap();
    let k = Gpu::assemble(src).unwrap();
    let o = g.alloc(4 * words.max(1024) as u64);
    let s = g.launch(&k, [1, 1, 1], [32 * sgs, 1, 1], &[o as u32]).unwrap();
    (s, g.read_u32s(o, words))
}

/// SGs reaching a barrier at known skews: every SG resumes at the last
/// arrival + 1 + the release latency, and each waits the difference.
#[test]
fn arrival_skew_gives_the_expected_wait() {
    let n = 4u32;
    for latency in [0u32, 5, 17] {
        let mut cfg = per_sg_config(n, latency);
        cfg.timeline_interval = 64;
        let (s, out) = run_one_wg(cfg, SKEW, n, 2 * n as usize);
        let c: Vec<u64> = (0..n as usize).map(|i| out[2 * i] as u64).collect();
        let d: Vec<u64> = (0..n as usize).map(|i| out[2 * i + 1] as u64).collect();
        // The spin loop takes a fixed number of cycles per iteration, so the
        // arrivals are evenly spaced.
        let step = c[1] - c[0];
        assert!(step > 0, "{c:?}");
        for (i, &ci) in c.iter().enumerate() {
            assert_eq!(ci - c[0], i as u64 * step, "arrivals {c:?}");
        }
        let (first, last) = (c[0] + 1, c[n as usize - 1] + 1);
        let resume = last + 1 + latency as u64;
        assert!(d.iter().all(|&x| x == resume), "L={latency}: resume {d:?}, expected {resume}");
        let b = &s.barrier;
        assert_eq!((b.executed, s.barriers, b.sync_arrivals, b.arrive_arrivals), (1, 1, n as u64, 0));
        assert_eq!(b.wait_max, last - first);
        assert_eq!(b.wait_total, last - first);
        assert_eq!(b.wait_mean, (last - first) as f64);
        assert_eq!(b.release_latency_cycles, latency as u64);
        assert_eq!((b.fenced, b.fence_drain_cycles), (0, 0));
        // Each SG waits from the cycle after its arrival to the one before
        // it resumes.
        let lost: Vec<u64> = c.iter().map(|&ci| resume - 1 - (ci + 1)).collect();
        assert_eq!(b.wait_by_sg, lost, "L={latency}");
        assert_eq!(b.sg_wait_cycles, lost.iter().sum::<u64>());
        assert_eq!(
            b.by_id,
            vec![BarrierIdStats { id: 0, executed: 1, wait_total: last - first, wait_max: last - first }]
        );
        let bar = s.pc_profile.iter().find(|p| p.text.starts_with("barrier.wait")).unwrap();
        assert_eq!(bar.barrier_wait, b.sg_wait_cycles);
        assert_eq!(bar.execs, n as u64);
        // Barrier slots: per SG and at the barrier PC they sum to the
        // breakdown. With a release latency every waiting cycle of an SG is
        // a barrier slot of its scheduler.
        assert_eq!(b.slots_by_sg.iter().sum::<u64>(), s.stalls.barrier);
        assert_eq!(bar.stalls.barrier, s.stalls.barrier);
        if latency > 0 {
            assert_eq!(b.slots_by_sg, lost, "L={latency}");
        }
        // The timeline counts the waiting SGs over the same cycles.
        let sg_cycles: f64 = s
            .timeline
            .iter()
            .scan(0u64, |prev, t| {
                let w = t.cycle - *prev;
                *prev = t.cycle;
                Some(t.barrier_warps * w as f64)
            })
            .sum();
        assert!((sg_cycles - b.sg_wait_cycles as f64).abs() < 1e-6, "{sg_cycles} vs {}", b.sg_wait_cycles);
    }
}

/// Balanced SGs passing `m` barriers in a loop: the release latency is
/// added exactly once per barrier instance, on the critical path of every
/// instance (registers start at zero and nothing is in flight when the SGs
/// arrive, so no other stall hides it).
#[test]
fn release_latency_is_added_once_per_instance() {
    let m = 6;
    let src = format!(
        ".kernel bars\nLOOP:\n    barrier.wait 0\n    add r1, r1, 1\n    cmp.lt.u32 p0, r1, {m}\n    @p0 bra LOOP\n"
    );
    let k = Gpu::assemble(&src).unwrap();
    let run = |latency: u32, sms: u32, wgs: u32| {
        let mut cfg = per_sg_config(4, latency);
        cfg.num_sms = sms;
        let mut g = Gpu::new(cfg).unwrap();
        g.launch(&k, [wgs, 1, 1], [128, 1, 1], &[]).unwrap()
    };
    let base = run(0, 1, 1);
    assert_eq!(base.barrier.executed, m);
    for latency in [1u32, 7, 40] {
        let s = run(latency, 1, 1);
        assert_eq!(s.barrier.executed, m);
        assert_eq!(s.barrier.release_latency_cycles, m * latency as u64);
        assert_eq!(s.cycles, base.cycles + m * latency as u64, "L={latency}");
        // Every SG waits the latency at every instance (they arrive together).
        assert_eq!(s.barrier.sg_wait_cycles, base.barrier.sg_wait_cycles + 4 * m * latency as u64);
        // Several WGs on several CUs: still once per instance.
        let s = run(latency, 2, 6);
        assert_eq!(s.barrier.executed, 6 * m);
        assert_eq!(s.barrier.release_latency_cycles, 6 * m * latency as u64);
    }
}

/// A barrier with a fence waits for an outstanding store to be
/// acknowledged: an SG resumes the cycle after a `fence` after the same
/// store would have issued, and the drain is reported.
#[test]
fn fenced_barrier_waits_for_the_store_acknowledgement() {
    // Store, then the fence (fence or fenced barrier), then read the clock.
    let kernel = |sync: &str| {
        format!(
            ".kernel f\n    ld.arg r0, [0]\n    mov r1, 7\n    st.global.u32 [r0+64], r1\n    {sync}\n    mov r2, %clock\n    st.global.u32 [r0], r2\n"
        )
    };
    for model in [MemoryModel::Coherent, MemoryModel::Relaxed] {
        for latency in [0u32, 9] {
            let mut cfg = per_sg_config(1, latency);
            cfg.memory_model = model;
            let clock = |sync: &str| {
                let (s, out) = run_one_wg(cfg.clone(), &kernel(sync), 1, 1);
                (s, out[0] as u64)
            };
            let (_, m) = clock("fence.dev");
            let (plain, p) = clock("barrier.wait 0");
            let (fenced, f) = clock("barrier.wait.dev 0");
            // fence issues at the acknowledgement `ack` (an L2 round trip
            // after the store) and the clock one cycle later; the fenced
            // barrier completes at `ack` and resumes at `ack` + 1 + L, as
            // if each SG had fenced before arriving. Without the fence the
            // barrier resumes the cycle after it arrived (+ L).
            let ack = m - 1;
            let arrival = p - 1 - latency as u64;
            assert!(ack > arrival + 1, "{model:?}: ack {ack} arrival {arrival}");
            assert_eq!(f, ack + 1 + latency as u64, "{model:?} L={latency}");
            let b = &fenced.barrier;
            assert_eq!((b.executed, b.fenced), (1, 1));
            assert_eq!(b.fence_drain_cycles, ack - arrival, "{model:?}");
            assert_eq!(b.sg_wait_cycles, f - 1 - arrival);
            assert_eq!((plain.barrier.fenced, plain.barrier.fence_drain_cycles), (0, 0));
            assert_eq!(fenced.cycles - plain.cycles, b.fence_drain_cycles, "{model:?} L={latency}");
        }
    }
    // The fence covers the other SGs' memory operations: SG 0 arrives first
    // and resumes only when SG 1's store, issued before SG 1 arrived, is
    // acknowledged.
    let src = ".kernel g
        ld.arg r0, [0]
        mov r1, %lid.x
        shr r2, r1, 5
        cmp.eq.u32 p0, r2, 0
        @p0 bra WAIT
        mov r3, 5
        st.global.u32 [r0+256], r3
        mov r4, %clock
        barrier.wait.dev 0
        bra AFTER
    WAIT:
        mov r4, %clock
        barrier.wait.dev 0
    AFTER:
        mov r5, %clock
        and r6, r1, 31
        cmp.ne.u32 p1, r6, 0
        @p1 exit
        shl r7, r2, 3
        add r7, r7, r0
        st.global.u32 [r7], r4
        st.global.u32 [r7+4], r5
    ";
    let (s, out) = run_one_wg(per_sg_config(2, 0), src, 2, 4);
    let (c0, d0, c1, d1) = (out[0] as u64, out[1] as u64, out[2] as u64, out[3] as u64);
    assert!(c0 < c1, "SG 0 arrives first: {out:?}");
    let last = c1 + 1;
    // Both resume at the same cycle; SG 1 branches first.
    assert_eq!(d1, d0 + 1, "both resume together: {out:?}");
    assert!(d0 > last + 1, "the store was still in flight at the last arrival: {out:?}");
    assert_eq!(s.barrier.fence_drain_cycles, d0 - (last + 1));
}

/// `barrier.arrive`: the producer does not wait; the consumer resumes at the
/// producer's arrival + 1 + the release latency.
#[test]
fn bar_arrive_producer_consumer_timing() {
    let src = ".kernel pc
        ld.arg r0, [0]
        mov r1, %lid.x
        shr r2, r1, 5
        cmp.ne.u32 p0, r2, 0
        @p0 bra CONSUMER
        mov r3, 0
    SPIN:
        add r3, r3, 1
        cmp.lt.u32 p1, r3, 20
        @p1 bra SPIN
        mov r4, %clock
        barrier.arrive 1, 64
        mov r5, %clock
        bra OUT
    CONSUMER:
        mov r4, %clock
        barrier.wait 1, 64
        mov r5, %clock
    OUT:
        and r6, r1, 31
        cmp.ne.u32 p2, r6, 0
        @p2 exit
        shl r7, r2, 3
        add r7, r7, r0
        st.global.u32 [r7], r4
        st.global.u32 [r7+4], r5
    ";
    for exec in [ExecModel::Simt, ExecModel::Its] {
        for latency in [0u32, 12] {
            let mut cfg = per_sg_config(2, latency);
            cfg.exec_model = exec;
            let (s, out) = run_one_wg(cfg, src, 2, 4);
            let (pc, pd, cc, cd) = (out[0] as u64, out[1] as u64, out[2] as u64, out[3] as u64);
            // The producer passes the barrier without waiting.
            assert_eq!(pd, pc + 2, "{exec:?}: producer {out:?}");
            // The consumer arrived first and resumes after the producer's
            // arrival.
            let arrival = pc + 1;
            assert!(cc + 1 < arrival, "{exec:?}: {out:?}");
            assert_eq!(cd, arrival + 1 + latency as u64, "{exec:?} L={latency}: {out:?}");
            let b = &s.barrier;
            assert_eq!((b.executed, b.sync_arrivals, b.arrive_arrivals), (1, 1, 1), "{exec:?}");
            assert_eq!(b.wait_max, arrival - (cc + 1));
            assert_eq!(b.wait_by_sg, vec![0, cd - 1 - (cc + 1)]);
            assert_eq!(b.by_id.iter().map(|x| (x.id, x.executed)).collect::<Vec<_>>(), vec![(1, 1)]);
        }
    }
    // MIMD: every thread arrives on its own (32 producers, 32 consumers).
    let mut cfg = per_sg_config(2, 3);
    cfg.exec_model = ExecModel::Mimd;
    let (s, _) = run_one_wg(cfg, src, 2, 4);
    let b = &s.barrier;
    assert_eq!((b.executed, b.sync_arrivals, b.arrive_arrivals), (1, 32, 32));
    assert_eq!(b.release_latency_cycles, 3);
    assert_eq!(b.wait_by_sg.len(), 64);
}

/// Under ITS an SG whose lanes pass `barrier.arrive` on different paths
/// arrives once, when its last lane does; under SIMT each path arrives.
#[test]
fn its_counts_a_divergent_bar_arrive_once() {
    let src = ".kernel d
        mov r1, %lid.x
        shr r2, r1, 5
        cmp.ne.u32 p0, r2, 0
        @p0 bra CONSUMER
        and r3, r1, 31
        cmp.lt.u32 p1, r3, 16
        @p1 bra LOW
        barrier.arrive 1, 64
        exit
    LOW:
        barrier.arrive 1, 64
        exit
    CONSUMER:
        barrier.wait 1, 64
    ";
    let mut cfg = per_sg_config(2, 0);
    cfg.exec_model = ExecModel::Its;
    let (s, _) = run_one_wg(cfg.clone(), src, 2, 1);
    assert_eq!((s.barrier.executed, s.barrier.arrive_arrivals, s.barrier.sync_arrivals), (1, 1, 1));
    cfg.exec_model = ExecModel::Simt;
    let (s, _) = run_one_wg(cfg, src, 2, 1);
    assert_eq!((s.barrier.executed, s.barrier.arrive_arrivals), (1, 2));
}

/// SGs at a barrier leave the ready pool: while the SG that the others wait
/// for stalls on memory, the scheduler's slots are memory stalls, not
/// barrier stalls.
#[test]
fn sgs_at_a_barrier_leave_the_ready_pool() {
    let src = ".kernel r
        ld.arg r0, [0]
        mov r1, %lid.x
        shr r2, r1, 5
        cmp.eq.u32 p0, r2, 0
        @p0 bra SYNC
        ld.global.u32 r3, [r0]
        add r3, r3, 1
        ld.global.u32 r4, [r0+128]
        add r4, r4, r3
    SYNC:
        barrier.wait 0
    ";
    for sched in [SchedPolicy::Gto, SchedPolicy::Lrr, SchedPolicy::TwoLevel] {
        let mut cfg = per_sg_config(1, 0);
        cfg.scheduler = sched;
        let (s, _) = run_one_wg(cfg, src, 2, 64);
        assert_eq!(s.stalls.barrier, 0, "{sched:?}: {:?}", s.stalls);
        assert!(s.stalls.memory > 0, "{sched:?}");
        // SG 0 still waited all that time.
        assert!(s.barrier.wait_by_sg[0] > 0 && s.barrier.wait_by_sg[1] == 0, "{:?}", s.barrier.wait_by_sg);
    }
}

/// The same balanced kernel gives the same barrier timing under SIMT and
/// ITS (no divergence inside an SG), and under MIMD every thread arrives.
#[test]
fn execution_models_time_barriers_consistently() {
    let mut out = Vec::new();
    for exec in [ExecModel::Simt, ExecModel::Its] {
        let mut cfg = per_sg_config(4, 6);
        cfg.exec_model = exec;
        let (s, o) = run_one_wg(cfg, SKEW, 4, 8);
        out.push((s.barrier, o));
    }
    assert_eq!(out[0], out[1]);
    let mut cfg = per_sg_config(4, 6);
    cfg.exec_model = ExecModel::Mimd;
    let (s, o) = run_one_wg(cfg, SKEW, 4, 8);
    let b = &s.barrier;
    assert_eq!((b.executed, b.sync_arrivals), (1, 128));
    // Every thread resumes at the last arrival + 1 + 6.
    let last = (0..4).map(|i| o[2 * i] as u64).max().unwrap();
    assert!(b.wait_by_sg.contains(&6), "the last thread waits only the latency");
    assert!((0..4).all(|i| o[2 * i + 1] as u64 >= last + 2 + 6), "{o:?}");
}

/// While SGs wait at a barrier, `LaunchRun::barrier_waits` reports them:
/// waiting for arrivals, then released with a pending resume cycle.
#[test]
fn barrier_waits_are_visible_during_a_launch() {
    let mut g = Gpu::new(per_sg_config(4, 30)).unwrap();
    let k = Gpu::assemble(SKEW).unwrap();
    let o = g.alloc(64);
    let params = [o as u32];
    let mut run = g.begin_launch(&k, [1, 1, 1], [128, 1, 1], &params).unwrap();
    let (mut saw_waiting, mut saw_released) = (false, false);
    while run.step(1).unwrap() {
        let now = run.cycle();
        for w in run.barrier_waits() {
            assert_eq!((w.cu, w.wg_slot, w.id), (0, 0, 0));
            assert_eq!(w.sg_slot, w.sg_in_wg);
            assert!(w.since < now);
            assert_eq!(k.instrs[w.pc as usize].op, isa::Opcode::Bar);
            match w.release_at {
                None => {
                    assert!(w.arrived >= 1 && w.arrived < w.need && w.need == 4, "{w:?}");
                    saw_waiting = true;
                }
                Some(r) => {
                    assert!(r >= now, "{w:?} at {now}");
                    assert_eq!((w.arrived, w.need), (0, 0));
                    saw_released = true;
                }
            }
        }
    }
    assert!(saw_waiting && saw_released);
    let s = run.finish().unwrap();
    assert_eq!(s.barrier.release_latency_cycles, 30);
    // Stepping in any increments gives the statistics of a plain launch.
    let whole = g.launch(&k, [1, 1, 1], [128, 1, 1], &params).unwrap();
    assert!(s == whole);
    for step in [3u64, 7, 64] {
        let mut run = g.begin_launch(&k, [1, 1, 1], [128, 1, 1], &params).unwrap();
        while run.step(step).unwrap() {}
        assert!(run.finish().unwrap() == whole, "steps of {step}");
    }
}

/// Launch with event skipping on or off and a given number of host threads.
fn launch_with(cfg: &GpuConfig, k: &Kernel, grid: u32, params: &[u32], no_skip: bool, threads: u32) -> LaunchStats {
    let mut g = Gpu::new(cfg.clone()).unwrap();
    let a = g.alloc(4 * 16384);
    g.write_u32s(a, &vec![1u32; 16384]);
    let o = g.alloc(4 * 64);
    let mut cfg = g.cfg.clone();
    cfg.host_threads = threads;
    let eff = cfg.effective();
    let mut p = vec![a as u32, o as u32];
    p.extend_from_slice(params);
    let mut e = sm::Engine::new(&eff, k, &p, [grid, 1, 1], [256, 1, 1], &mut g.mem, &g.allocations).unwrap();
    e.set_logical_warp(cfg.warp_size);
    e.no_skip = no_skip;
    e.run().unwrap()
}

/// Barrier timing with a release latency and fences is deterministic: the
/// same statistics with and without event skipping and for any number of
/// host threads, under every execution model.
#[test]
fn barrier_timing_is_deterministic() {
    let fenced = example!("reduce_shared.simt").replace("barrier.wait", "barrier.wait.dev");
    for (src, latency) in [(example!("reduce_shared.simt").to_string(), 4u32), (fenced, 11)] {
        let k = Gpu::assemble(&src).unwrap();
        for exec in [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd] {
            let mut cfg = preset("research-medium").unwrap();
            cfg.exec_model = exec;
            cfg.barrier.release_latency = latency;
            cfg.timeline_interval = 200;
            let grid = if exec == ExecModel::Mimd { 8 } else { 32 };
            let base = launch_with(&cfg, &k, grid, &[256 * grid], false, 1);
            assert!(base.barrier.executed > 0 && base.barrier.sg_wait_cycles > 0, "{exec:?}");
            for (no_skip, threads) in [(true, 1), (false, 4), (true, 3)] {
                let s = launch_with(&cfg, &k, grid, &[256 * grid], no_skip, threads);
                assert!(s == base, "{exec:?} L={latency} no_skip={no_skip} threads={threads}");
            }
        }
    }
}

/// Barriers with a scope modifier carry a fence (the drain is timed at the
/// barrier); the release latency is validated.
#[test]
fn fence_modifier_and_configuration() {
    let k =
        Gpu::assemble(".kernel x\nbarrier.wait.dev 0\nbarrier.arrive.dev 1, 32\nbarrier.wait.wg 3\nbarrier.wait 2\n")
            .unwrap();
    let fence = |i: usize| super::sm::barrier_carries_fence(&k.instrs[i]);
    assert!(fence(0) && fence(1) && fence(2) && !fence(3));
    assert!(
        k.disasm().contains("barrier.wait.dev 0") && k.disasm().contains("barrier.arrive.dev 1, 32"),
        "{}",
        k.disasm()
    );
    let mut cfg = preset("edu-small").unwrap();
    cfg.barrier.release_latency = 2_000_000;
    let e = cfg.validate().unwrap_err().to_string();
    assert!(e.contains("barrier.release_latency"), "{e}");
    // Older configurations without the key keep the default.
    let mut v = serde_json::to_value(preset("edu-small").unwrap()).unwrap();
    v.as_object_mut().unwrap().remove("barrier");
    let back: GpuConfig = serde_json::from_value(v).unwrap();
    assert_eq!(back.barrier.release_latency, 0);
    // Older statistics without the barrier fields still load.
    let mut v = serde_json::to_value(LaunchStats::default()).unwrap();
    v.as_object_mut().unwrap().remove("barrier");
    let _: LaunchStats = serde_json::from_value(v).unwrap();
}

/// The teaching example (Lab 12): every thread stores its closed-form sum;
/// with unequal work the SG with the most work never waits; a release
/// latency of L adds exactly `phases * L` cycles and `SGs * phases * L`
/// SG-cycles of wait, with equal and with unequal work.
#[test]
fn barrier_imbalance_example_matches_the_lab() {
    let k = Gpu::assemble(example!("barrier_imbalance.simt")).unwrap();
    let (phases, base) = (4u32, 32u32);
    let run = |extra: u32, latency: u32| {
        let mut cfg = preset("edu-small").unwrap();
        cfg.num_sms = 1;
        cfg.barrier.release_latency = latency;
        let mut g = Gpu::new(cfg).unwrap();
        let o = g.alloc(4 * 256);
        let s = g.launch(&k, [1, 1, 1], [256, 1, 1], &[o as u32, phases, base, extra]).unwrap();
        (s, g.read_u32s(o, 256))
    };
    for extra in [0u32, 16] {
        let (s, out) = run(extra, 0);
        for (t, &v) in out.iter().enumerate() {
            let w = base + (t as u32 / 32) * extra;
            assert_eq!(v, phases * w * w.saturating_sub(1) / 2, "thread {t}");
        }
        let b = &s.barrier;
        assert_eq!((b.executed, b.sync_arrivals), (phases as u64, 8 * phases as u64));
        assert_eq!(b.wait_by_sg.len(), 8);
        assert_eq!(b.wait_by_sg.iter().sum::<u64>(), b.sg_wait_cycles);
        if extra > 0 {
            assert_eq!(b.wait_by_sg[7], 0, "{:?}", b.wait_by_sg);
            assert!(b.wait_by_sg[0] > b.wait_by_sg[7]);
        }
        let (sl, _) = run(extra, 20);
        assert_eq!(sl.cycles, s.cycles + phases as u64 * 20, "extra {extra}");
        assert_eq!(sl.barrier.release_latency_cycles, phases as u64 * 20);
        assert_eq!(sl.barrier.sg_wait_cycles, b.sg_wait_cycles + 8 * phases as u64 * 20);
    }
}

/// WG collectives and the grid barrier are timed like barriers: their SGs
/// resume at completion + 1 + the release latency (once per collective and
/// per WG released from the grid barrier), and they count in the SG wait
/// and the barrier slots, whose per-SG and per-PC sums stay exact.
#[test]
fn collectives_and_the_grid_barrier_pay_the_release_latency() {
    // A collective with known arrivals: SG i spins i * 3 iterations, reads
    // the clock (c), joins wgreduce, and reads the clock again (d).
    let coll = SKEW.replace("barrier.wait 0", "wgreduce.add.u32 r9, r1");
    for latency in [0u32, 9] {
        let (s, out) = run_one_wg(per_sg_config(4, latency), &coll, 4, 8);
        let last = (0..4).map(|i| out[2 * i] as u64).max().unwrap() + 1;
        for i in 0..4 {
            assert_eq!(out[2 * i + 1] as u64, last + 1 + latency as u64, "L={latency}: {out:?}");
        }
        let b = &s.barrier;
        assert_eq!((s.wg_collectives, b.executed, b.sync_releases), (1, 0, 1));
        assert_eq!(b.release_latency_cycles, latency as u64);
        let lost: u64 = (0..4).map(|i| last + latency as u64 - (out[2 * i] as u64 + 1)).sum();
        assert_eq!(b.sg_wait_cycles, lost);
        let at = s.pc_profile.iter().find(|p| p.text.starts_with("wgreduce")).unwrap();
        assert_eq!(at.barrier_wait, lost);
        assert_eq!(at.stalls.barrier, s.stalls.barrier);
    }
    // The grid barrier of a cooperative launch, with collectives around it.
    let k = Gpu::assemble(example!("grid_reduce.simt")).unwrap();
    let run = |latency: u32| {
        let mut cfg = preset("edu-small").unwrap();
        cfg.barrier.release_latency = latency;
        let mut g = Gpu::new(cfg).unwrap();
        let n = 2048u32;
        let d = g.alloc(4 * n as u64);
        g.write_u32s(d, &(0..n).collect::<Vec<_>>());
        let (p, o) = (g.alloc(4 * 8), g.alloc(4));
        let s = g.launch_cooperative(&k, [8, 1, 1], [128, 1, 1], &[d as u32, p as u32, o as u32, n, 0]).unwrap();
        assert_eq!(g.read_u32s(o, 1)[0], (0..n).sum::<u32>());
        s
    };
    let (s0, s7) = (run(0), run(7));
    for s in [&s0, &s7] {
        let b = &s.barrier;
        assert_eq!(s.grid_syncs, 1);
        // Collectives (9) and the 8 WGs released from the grid barrier.
        assert_eq!(b.sync_releases, s.wg_collectives + 8 * s.grid_syncs);
        assert_eq!(b.slots_by_sg.iter().sum::<u64>(), s.stalls.barrier);
        assert_eq!(s.pc_profile.iter().map(|p| p.stalls.barrier).sum::<u64>(), s.stalls.barrier);
        assert_eq!(s.pc_profile.iter().map(|p| p.barrier_wait).sum::<u64>(), b.sg_wait_cycles);
    }
    assert_eq!(s7.barrier.release_latency_cycles, 7 * (s7.barrier.executed + s7.barrier.sync_releases));
    assert!(s7.cycles > s0.cycles && s7.barrier.sg_wait_cycles > s0.barrier.sg_wait_cycles);
}

/// A barrier thread count that is not a multiple of the SG size is rejected
/// with the same message under every execution model (under MIMD, where
/// every thread arrives on its own, it would otherwise deadlock).
#[test]
fn barrier_thread_count_is_validated_under_every_model() {
    let src = "
.kernel k
    ld.param r0, [0]
    mov r1, %tid.x
    bar.sync 1, 33
    shl r2, r1, 2
    add r2, r2, r0
    st.global.u32 [r2], r1
";
    for model in [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd] {
        let mut c = preset("edu-small").unwrap();
        c.exec_model = model;
        let mut g = Gpu::new(c).unwrap();
        let k = Gpu::assemble(src).unwrap();
        let o = g.alloc(4 * 64);
        let e = g.launch(&k, [1, 1, 1], [64, 1, 1], &[o as u32]).unwrap_err().to_string();
        assert!(
            e.contains("barrier thread count 33 must be a multiple of the SG size (32) and at most the WG size (64)"),
            "{model:?}: {e}"
        );
    }
}
