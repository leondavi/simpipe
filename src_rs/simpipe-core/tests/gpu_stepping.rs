//! Stepping a GPU launch (`Gpu::begin_launch`, `LaunchRun::step`) must give
//! exactly the results of `Gpu::launch`, whatever the step sizes, and the
//! live statistics between steps must only grow.

use simpipe_core::gpu::{self, ExecModel, Gpu, GpuConfig, LaunchStats, SchedPolicy};

fn example(rel: &str) -> String {
    let path = format!("{}/../../examples/gpu/{rel}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn lcg(seed: &mut u64) -> u32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 33) as u32
}

/// A kernel launch: buffers (words, random or zero), scalars, grid, block.
struct Case {
    kernel: &'static str,
    buffers: Vec<(usize, bool)>,
    scalars: Vec<u32>,
    grid: [u32; 3],
    block: [u32; 3],
}

fn cases() -> Vec<Case> {
    let mm = 32u32;
    vec![
        Case {
            kernel: "vector_add.simt",
            buffers: vec![(2048, true), (2048, true), (2048, false)],
            scalars: vec![2048],
            grid: [8, 1, 1],
            block: [256, 1, 1],
        },
        Case {
            kernel: "reduce_shared.simt",
            buffers: vec![(4096, true), (16, false)],
            scalars: vec![4096],
            grid: [16, 1, 1],
            block: [256, 1, 1],
        },
        Case {
            kernel: "histogram_atomic.simt",
            buffers: vec![(4096, true), (16, false)],
            scalars: vec![4096, 16],
            grid: [16, 1, 1],
            block: [256, 1, 1],
        },
        Case {
            kernel: "matmul_tiled.simt",
            buffers: vec![((mm * mm) as usize, true), ((mm * mm) as usize, true), ((mm * mm) as usize, false)],
            scalars: vec![mm],
            grid: [mm / 16, mm / 16, 1],
            block: [16, 16, 1],
        },
        Case {
            kernel: "divergence_demo.simt",
            buffers: vec![(1024, false)],
            scalars: vec![],
            grid: [8, 1, 1],
            block: [128, 1, 1],
        },
    ]
}

/// Allocate and fill the buffers of `case`; returns the parameters and the
/// (address, words) of every buffer.
fn setup(g: &mut Gpu, case: &Case) -> (Vec<u32>, Vec<(u64, usize)>) {
    let mut seed = 11u64;
    let mut params = vec![];
    let mut bufs = vec![];
    for &(n, random) in &case.buffers {
        let a = g.alloc(4 * n as u64);
        let vals: Vec<u32> = (0..n).map(|_| if random { lcg(&mut seed) % 1000 } else { 0 }).collect();
        g.write_u32s(a, &vals);
        params.push(a as u32);
        bufs.push((a, n));
    }
    params.extend_from_slice(&case.scalars);
    (params, bufs)
}

type Outcome = (Result<LaunchStats, String>, Vec<Vec<u32>>);

fn run_launch(cfg: &GpuConfig, case: &Case) -> Outcome {
    let mut g = Gpu::new(cfg.clone()).unwrap();
    let k = Gpu::assemble(&example(case.kernel)).unwrap();
    let (params, bufs) = setup(&mut g, case);
    let st = g.launch(&k, case.grid, case.block, &params).map_err(|e| e.to_string());
    let mem = bufs.iter().map(|&(a, n)| g.read_u32s(a, n)).collect();
    (st, mem)
}

/// Check that `later` extends `earlier` (live statistics of the same launch).
fn assert_grows(earlier: &LaunchStats, later: &LaunchStats, what: &str) {
    assert!(later.cycles >= earlier.cycles, "{what}: cycles went back");
    assert!(later.warp_insts >= earlier.warp_insts, "{what}: warp_insts went back");
    assert!(later.thread_insts >= earlier.thread_insts, "{what}: thread_insts went back");
    assert!(later.l2.accesses >= earlier.l2.accesses, "{what}: l2 accesses went back");
    assert!(later.l1.accesses >= earlier.l1.accesses, "{what}: l1 accesses went back");
    assert!(later.dram.bytes >= earlier.dram.bytes, "{what}: dram bytes went back");
    assert!(later.stalls.total() >= earlier.stalls.total(), "{what}: issue slots went back");
    for (a, b) in earlier.sm_active_cycles.iter().zip(&later.sm_active_cycles) {
        assert!(b >= a, "{what}: sm_active_cycles went back");
    }
    for (a, b) in earlier.scheduler_stalls.iter().zip(&later.scheduler_stalls) {
        assert!(b.total() >= a.total(), "{what}: scheduler_stalls went back");
    }
    // Closed timeline windows and memory samples never change afterwards.
    assert!(later.timeline.starts_with(&earlier.timeline), "{what}: timeline is not extended");
    assert!(later.mem_timeline.starts_with(&earlier.mem_timeline), "{what}: mem_timeline is not extended");
}

/// Run `case` in steps of `chunk` cycles. Live statistics are checked every
/// `stats_every` steps (0 = never).
fn run_stepped(cfg: &GpuConfig, case: &Case, chunk: u64, stats_every: u64) -> Outcome {
    let mut g = Gpu::new(cfg.clone()).unwrap();
    let k = Gpu::assemble(&example(case.kernel)).unwrap();
    let (params, bufs) = setup(&mut g, case);
    let what = format!("{} chunk {chunk}", case.kernel);
    let mut run = g.begin_launch(&k, case.grid, case.block, &params).unwrap();
    assert_eq!(run.cycle(), 0);
    let mut prev: Option<LaunchStats> = None;
    let mut steps = 0u64;
    let mut failed = None;
    loop {
        let before = run.cycle();
        let more = match run.step(chunk) {
            Ok(more) => more,
            Err(e) => {
                assert!(run.is_done(), "{what}: not done after an error");
                assert_eq!(run.step(chunk), Ok(false), "{what}: step after an error");
                failed = Some(e.to_string());
                break;
            }
        };
        assert_eq!(more, !run.is_done());
        if more {
            assert_eq!(run.cycle(), before.saturating_add(chunk), "{what}: step stopped early");
        } else {
            assert!(run.cycle() - before <= chunk, "{what}: step overshot");
        }
        steps += 1;
        if stats_every > 0 && (steps.is_multiple_of(stats_every) || !more) {
            let s = run.stats();
            assert_eq!(s.cycles, run.cycle(), "{what}: live cycles");
            // Taking statistics changes nothing: twice gives the same.
            assert!(s == run.stats(), "{what}: stats() is not repeatable");
            let _ = run.read_u32s(bufs[0].0, bufs[0].1);
            if let Some(p) = &prev {
                assert_grows(p, &s, &what);
            }
            prev = Some(s);
        }
        if !more {
            break;
        }
    }
    let last = run.stats();
    let mem_live: Vec<Vec<u32>> = bufs.iter().map(|&(a, n)| run.read_u32s(a, n)).collect();
    let st = run.finish().map_err(|e| e.to_string());
    match (&failed, &st) {
        (Some(e), Err(f)) => assert_eq!(e, f, "{what}: finish() reports another error"),
        (Some(e), Ok(_)) => panic!("{what}: step failed ({e}) but finish() succeeded"),
        (None, Ok(fin)) => {
            assert!(last == *fin, "{what}: stats() after the last step differ from finish(): {}", diff(&last, fin))
        }
        (None, Err(e)) => panic!("{what}: finish() failed after the launch ended: {e}"),
    }
    let mem: Vec<Vec<u32>> = bufs.iter().map(|&(a, n)| g.read_u32s(a, n)).collect();
    assert!(mem == mem_live, "{what}: read_u32s() differs from the device memory");
    (st, mem)
}

/// The top-level statistics that differ between two launches.
fn diff(a: &LaunchStats, b: &LaunchStats) -> String {
    let (va, vb) = (serde_json::to_value(a).unwrap(), serde_json::to_value(b).unwrap());
    let (oa, ob) = (va.as_object().unwrap(), vb.as_object().unwrap());
    let mut out = Vec::new();
    for (k, x) in oa {
        if Some(x) != ob.get(k) {
            let s = |v: &serde_json::Value| v.to_string().chars().take(300).collect::<String>();
            out.push(format!("{k}: {} vs {}", s(x), s(&ob[k])));
        }
    }
    out.join("; ")
}

fn assert_same(reference: &Outcome, got: &Outcome, what: &str) {
    match (&reference.0, &got.0) {
        (Ok(a), Ok(b)) => assert!(a == b, "{what}: statistics differ: {}", diff(a, b)),
        (a, b) => assert_eq!(a.as_ref().err(), b.as_ref().err(), "{what}: results differ"),
    }
    assert!(reference.1 == got.1, "{what}: buffers differ");
}

fn config(preset: &str, model: ExecModel, sched: SchedPolicy, threads: u32, timeline: u64) -> GpuConfig {
    let mut cfg = gpu::preset(preset).unwrap();
    cfg.exec_model = model;
    cfg.scheduler = sched;
    cfg.host_threads = threads;
    cfg.timeline_interval = timeline;
    cfg
}

/// Every case on two GPUs, with several schedulers, host thread counts and
/// timelines, in steps of 1, 7, 1000 and all cycles at once.
fn stepping_matches_launch(model: ExecModel) {
    for preset in ["edu-small", "research-medium"] {
        for case in cases() {
            for (sched, threads, timeline) in [
                (SchedPolicy::Lrr, 1, 0),
                (SchedPolicy::Gto, 4, 0),
                (SchedPolicy::Gto, 1, 64),
                (SchedPolicy::TwoLevel, 4, 50),
            ] {
                let cfg = config(preset, model, sched, threads, timeline);
                let what =
                    format!("{preset} {} {model:?} {sched:?} threads={threads} timeline={timeline}", case.kernel);
                let reference = run_launch(&cfg, &case);
                assert!(reference.0.is_ok(), "{what}: {:?}", reference.0);
                for (chunk, stats_every) in [(1, 97), (7, 1), (1000, 1), (u64::MAX, 1)] {
                    let got = run_stepped(&cfg, &case, chunk, stats_every);
                    assert_same(&reference, &got, &format!("{what} chunk {chunk}"));
                }
            }
        }
    }
}

#[test]
fn stepping_matches_launch_simt() {
    stepping_matches_launch(ExecModel::Simt);
}

#[test]
fn stepping_matches_launch_its() {
    stepping_matches_launch(ExecModel::Its);
}

#[test]
fn stepping_matches_launch_mimd() {
    stepping_matches_launch(ExecModel::Mimd);
}

#[test]
fn stepping_reports_launch_errors() {
    // `max_cycles` is reached in the middle of the launch.
    let case = &cases()[3];
    for model in [ExecModel::Simt, ExecModel::Mimd] {
        for threads in [1, 4] {
            let mut cfg = config("edu-small", model, SchedPolicy::Gto, threads, 64);
            cfg.max_cycles = 700;
            let reference = run_launch(&cfg, case);
            assert!(reference.0.is_err(), "max_cycles was not reached");
            for chunk in [1, 7, 100, 700, u64::MAX] {
                let got = run_stepped(&cfg, case, chunk, 1);
                assert_same(&reference, &got, &format!("{model:?} threads={threads} max_cycles chunk {chunk}"));
            }
        }
    }
    // A kernel fault (an out-of-bounds shared memory access whose address
    // comes from a global load) in the middle of the launch.
    let src = "
        .shared 16
        ld.param r0, [0]
        ld.global.u32 r1, [r0]
        add r2, r1, 16
        ld.shared.u32 r3, [r2]
    ";
    let k = Gpu::assemble(src).unwrap();
    let mut g = Gpu::from_preset("edu-small").unwrap();
    let buf = g.alloc(4);
    let params = [buf as u32];
    let want = g.launch(&k, [4, 1, 1], [64, 1, 1], &params).unwrap_err();
    assert!(want.to_string().contains("out-of-bounds local-memory"), "{want}");
    let mut run = g.begin_launch(&k, [4, 1, 1], [64, 1, 1], &params).unwrap();
    let mut got = None;
    for _ in 0..100_000 {
        match run.step(3) {
            Ok(true) => {}
            Ok(false) => break,
            Err(e) => {
                got = Some(e);
                break;
            }
        }
    }
    assert_eq!(got.as_ref(), Some(&want));
    assert!(run.cycle() > 3, "the fault should come after a few steps");
    assert_eq!(run.error(), Some(&want));
    assert_eq!(run.finish().unwrap_err(), want);
}

#[test]
fn stepping_keeps_warm_caches() {
    // Two launches on one device with warm caches: the second one starts
    // with the caches the first left, whether either launch was stepped.
    let case = &cases()[3];
    for model in [ExecModel::Simt, ExecModel::Mimd] {
        for threads in [1, 4] {
            let mut cfg = config("research-medium", model, SchedPolicy::Gto, threads, 100);
            cfg.warm_caches = true;
            let k = Gpu::assemble(&example(case.kernel)).unwrap();
            let run_pair = |chunks: [Option<u64>; 2]| {
                let mut g = Gpu::new(cfg.clone()).unwrap();
                let (params, bufs) = setup(&mut g, case);
                let mut out = vec![];
                for chunk in chunks {
                    let st = match chunk {
                        None => g.launch(&k, case.grid, case.block, &params).unwrap(),
                        Some(c) => {
                            let mut run = g.begin_launch(&k, case.grid, case.block, &params).unwrap();
                            while run.step(c).unwrap() {
                                let _ = run.stats();
                            }
                            run.finish().unwrap()
                        }
                    };
                    assert!(g.last_stats.as_ref() == Some(&st));
                    out.push(st);
                }
                let mem: Vec<Vec<u32>> = bufs.iter().map(|&(a, n)| g.read_u32s(a, n)).collect();
                (out, mem)
            };
            let reference = run_pair([None, None]);
            assert!(reference.0[1].l2.hits > reference.0[0].l2.hits, "the second launch should hit in the warm caches");
            for chunks in [[Some(7), None], [None, Some(1000)], [Some(1000), Some(7)]] {
                let got = run_pair(chunks);
                for i in 0..2 {
                    assert!(
                        reference.0[i] == got.0[i],
                        "{model:?} threads={threads} {chunks:?} launch {i}: {}",
                        diff(&reference.0[i], &got.0[i])
                    );
                }
                assert!(reference.1 == got.1, "{model:?} threads={threads} {chunks:?}: buffers differ");
            }
        }
    }
}

#[test]
fn abandoned_launch_leaves_the_device_usable() {
    let case = &cases()[0];
    let cfg = config("edu-small", ExecModel::Simt, SchedPolicy::Gto, 1, 0);
    let reference = run_launch(&cfg, case);
    let mut g = Gpu::new(cfg).unwrap();
    let k = Gpu::assemble(&example(case.kernel)).unwrap();
    let (params, bufs) = setup(&mut g, case);
    {
        let mut run = g.begin_launch(&k, case.grid, case.block, &params).unwrap();
        let s = run.stats();
        assert_eq!((s.cycles, s.warp_insts, s.stalls.total()), (0, 0, 0));
        assert_eq!(run.step(0), Ok(true));
        assert_eq!(run.cycle(), 0);
        assert!(run.step(50).unwrap());
        assert_eq!(run.cycle(), 50);
        assert!(!run.is_done());
    }
    // vector_add rewrites its output completely, so the abandoned partial
    // launch does not change the result of a full one.
    let st = g.launch(&k, case.grid, case.block, &params).unwrap();
    assert!(Ok(st) == reference.0);
    let mem: Vec<Vec<u32>> = bufs.iter().map(|&(a, n)| g.read_u32s(a, n)).collect();
    assert!(mem == reference.1);
}

#[test]
fn launch_run_can_move_to_another_thread() {
    fn send<T: Send>() {}
    send::<simpipe_core::gpu::LaunchRun<'static>>();
}
