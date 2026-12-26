//! Frame-time benchmarks of the heavier views, driven headless with a live
//! run on the worker. They are ignored by default; run them in a release
//! build and read the `PERF` lines on standard error:
//!
//! ```text
//! cargo test --release -p simpipe-ui perf_ -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Each line gives the median, 95th percentile and maximum of the UI pass
//! (`ui`) and of tessellation (`tess`), in milliseconds.

use std::time::{Duration, Instant};

use eframe::egui::{self, vec2, Pos2, RawInput, Rect, Vec2};
use simpipe_core::sim::Program;

use crate::app::{App, Mode, Tab};
use crate::workflow_tests::{app, examples, frame, until};

const SIZE: Vec2 = vec2(1600.0, 900.0);

/// One frame; returns (ui ms, tessellate ms).
fn timed(app: &mut App, ctx: &egui::Context) -> (f64, f64) {
    let input = RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SIZE)), ..Default::default() };
    let mut f = eframe::Frame::_new_kittest();
    let t0 = Instant::now();
    let mut out = ctx.run_ui(input, |ui| eframe::App::ui(app, ui, &mut f));
    let t1 = Instant::now();
    let shapes = std::mem::take(&mut out.shapes);
    std::hint::black_box(ctx.tessellate(shapes, out.pixels_per_point));
    let t2 = Instant::now();
    out.textures_delta.clear();
    ((t1 - t0).as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3)
}

/// Median, 95th percentile and maximum.
fn spread(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    let at = |q: f64| v[((v.len() as f64 - 1.0) * q).round() as usize];
    (at(0.5), at(0.95), v[v.len() - 1])
}

/// `n` frames at about 60 Hz after a warm-up.
fn measure(a: &mut App, ctx: &egui::Context, label: &str, n: usize) {
    for _ in 0..8 {
        timed(a, ctx);
        std::thread::sleep(Duration::from_millis(3));
    }
    let (mut ui, mut te) = (Vec::new(), Vec::new());
    for _ in 0..n {
        let (u, t) = timed(a, ctx);
        ui.push(u);
        te.push(t);
        std::thread::sleep(Duration::from_millis(16));
    }
    let (um, u95, umax) = spread(ui);
    let (tm, t95, _) = spread(te);
    eprintln!("PERF {label:<26} ui med {um:6.2} p95 {u95:6.2} max {umax:6.2} | tess med {tm:5.2} p95 {t95:5.2}");
}

fn program(name: &str, args: &[&str]) -> crate::worker::Source {
    let p = Program::from_file(&examples(&format!("bin/riscv/{name}")).to_string_lossy()).unwrap();
    let mut argv = vec![name.to_string()];
    argv.extend(args.iter().map(|s| s.to_string()));
    crate::worker::Source::Program { prog: p, name: name.into(), args: argv, io: Default::default() }
}

/// Memory, Cores and Dashboard of a 64-core run of mt-stencil.
#[test]
#[ignore = "benchmark: run in release with --ignored"]
fn perf_cpu_64_cores() {
    let (mut a, ctx) = app();
    a.set_preset("ooo-medium");
    a.cfg_value["cores"] = 64.into();
    a.cfg_value["sim"]["multithreaded"] = true.into();
    a.load_source_pub(program("mt-stencil", &["64", "65536", "4000"]));
    a.set_speed(0);
    a.toggle_run();
    until(&mut a, &ctx, |a| {
        a.snap.as_ref().and_then(|s| s.cores.process.as_ref()).is_some_and(|p| p.threads.len() >= 64)
    });
    for t in [Tab::Memory, Tab::Cores, Tab::Dashboard] {
        a.mode = Mode::Cpu;
        a.tab = t;
        measure(&mut a, &ctx, &format!("64c {}", t.label()), 40);
    }
    a.shutdown();
}

const MATMUL: &str = include_str!("../../../examples/gpu/matmul_tiled.simt");

/// The GPU Dashboard and the Buffers tab (64 and 4096 elements) of a live
/// matmul_tiled 512x512 launch on 16 and 128 CUs.
#[test]
#[ignore = "benchmark: run in release with --ignored"]
fn perf_gpu_views() {
    for cus in [16u32, 128] {
        let (mut a, ctx) = app();
        a.mode = Mode::Gpu;
        a.gpu_cfg_value["num_sms"] = cus.into();
        a.kernel_src = MATMUL.into();
        a.kernel_name = "matmul_tiled".into();
        a.assemble();
        use crate::worker::{BufSpec, BufType};
        a.buffers = vec![
            BufSpec { ty: BufType::F32, count: 262144, init: "rand".into() },
            BufSpec { ty: BufType::F32, count: 262144, init: "rand".into() },
            BufSpec { ty: BufType::F32, count: 262144, init: "zero".into() },
        ];
        a.scalars = "512".into();
        a.grid = [32, 32, 1];
        a.block = [16, 16, 1];
        a.launch_gpu();
        until(&mut a, &ctx, |a| a.gpu_result.as_ref().is_some_and(|r| r.stats.cycles > 0) || !a.gpu_busy);
        assert!(a.gpu_busy, "the launch ended early");
        a.tab = Tab::GpuDashboard;
        measure(&mut a, &ctx, &format!("{cus}cu GPU Dashboard"), 30);
        a.tab = Tab::Buffers;
        measure(&mut a, &ctx, &format!("{cus}cu Buffers 64"), 20);
        a.buffer_show = 4096;
        measure(&mut a, &ctx, &format!("{cus}cu Buffers 4096"), 20);
        let tl = a.gpu_result.as_ref().map_or(0, |r| r.stats.timeline.len());
        eprintln!("PERF {cus}cu timeline samples {tl}, still busy {}", a.gpu_busy);
        a.shutdown();
    }
}

/// The GPU Dashboard (plan card, selected launch's cards) and the Buffers
/// tab (4096 elements) of launch plans: tp-hotspot while it runs, overlap
/// once it is done.
#[test]
#[ignore = "benchmark: run in release with --ignored"]
fn perf_gpu_plan() {
    for (key, finish) in [("gpu/plans/tp-hotspot.toml", false), ("gpu/plans/overlap.toml", true)] {
        let (mut a, ctx) = app();
        let e = a.catalog.iter().find(|e| e.key == key).expect("the plan").clone();
        a.mode = Mode::Gpu;
        a.launch_entry(&e, true);
        until(&mut a, &ctx, |a| {
            a.gpu_result.as_ref().is_some_and(|r| r.plan.as_ref().is_some_and(|p| !p.kernels.is_empty())) || !a.gpu_busy
        });
        if finish {
            until(&mut a, &ctx, |a| !a.gpu_busy);
        }
        let state = if a.gpu_busy { "live" } else { "done" };
        let name = key.rsplit('/').next().unwrap_or(key);
        a.buffer_show = 4096;
        a.tab = Tab::GpuDashboard;
        measure(&mut a, &ctx, &format!("{name} {state} GPU Dashboard"), 30);
        a.tab = Tab::Buffers;
        measure(&mut a, &ctx, &format!("{name} {state} Buffers 4096"), 20);
        a.shutdown();
    }
}

/// The frame floor of a live run: near-empty tabs while coremark runs
/// (CPU) and while a matmul launch runs on 16 CUs (GPU).
#[test]
#[ignore = "benchmark: run in release with --ignored"]
fn perf_live_floor() {
    let (mut a, ctx) = app();
    a.open_path(&examples("bin/riscv/coremark"));
    a.set_speed(0);
    a.toggle_run();
    until(&mut a, &ctx, |a| a.snap.as_ref().is_some_and(|s| s.stats.cycles > 10_000));
    for t in [Tab::Registers, Tab::Console, Tab::Events] {
        a.tab = t;
        measure(&mut a, &ctx, &format!("live CPU {}", t.label()), 30);
    }
    a.shutdown();
    let (mut a, ctx) = app();
    a.mode = Mode::Gpu;
    a.gpu_cfg_value["num_sms"] = 16.into();
    a.kernel_src = MATMUL.into();
    a.kernel_name = "matmul_tiled".into();
    a.assemble();
    use crate::worker::{BufSpec, BufType};
    a.buffers = vec![
        BufSpec { ty: BufType::F32, count: 262144, init: "rand".into() },
        BufSpec { ty: BufType::F32, count: 262144, init: "rand".into() },
        BufSpec { ty: BufType::F32, count: 262144, init: "zero".into() },
    ];
    a.scalars = "512".into();
    a.grid = [32, 32, 1];
    a.block = [16, 16, 1];
    a.launch_gpu();
    until(&mut a, &ctx, |a| a.gpu_result.as_ref().is_some_and(|r| r.stats.cycles > 0));
    for t in [Tab::Launch, Tab::Buffers, Tab::Console, Tab::Events] {
        a.tab = t;
        measure(&mut a, &ctx, &format!("live GPU {}", t.label()), 30);
    }
    a.shutdown();
}

/// The Dashboard of a run with 65,536 samples (`sim.max_samples`).
#[test]
#[ignore = "benchmark: run in release with --ignored"]
fn perf_dashboard_long_run() {
    let (mut a, ctx) = app();
    a.open_path(&examples("bin/riscv/coremark"));
    a.set_speed(0);
    a.toggle_run();
    until(&mut a, &ctx, |a| a.snap.as_ref().is_some_and(|s| s.stats.samples.len() > 10));
    a.toggle_run();
    until(&mut a, &ctx, |a| a.snap.as_ref().is_some_and(|s| !s.running));
    for _ in 0..10 {
        frame(&mut a, &ctx, vec![]);
    }
    // Views keep weak references to the snapshot they derived values from.
    ctx.data_mut(|d| d.clear());
    let snap = std::sync::Arc::get_mut(a.snap.as_mut().unwrap()).expect("a unique snapshot");
    let base = snap.stats.samples[0].clone();
    snap.stats.samples = (0..65_536u64)
        .map(|i| {
            let mut x = base.clone();
            x.cycle = (i + 1) * 2000;
            x.insts = x.cycle;
            x.ipc = 1.0 + (i as f64 * 0.01).sin();
            x
        })
        .collect();
    a.tab = Tab::Dashboard;
    measure(&mut a, &ctx, "65536 samples Dashboard", 30);
    a.shutdown();
}

/// Spins frames of one view for profiling, with `sample` or another
/// profiler attached: `PERF_SPIN=gpudash` (the GPU Dashboard of a paused
/// matmul launch), `memory64` (the Memory tab of a paused 64-core run),
/// `live-cpu` (the Registers tab of a running coremark) `live-gpu` (the
/// Buffers tab of a running matmul launch) or `live-gpudash` (its GPU
/// Dashboard).
#[test]
#[ignore = "profiling aid: run in release with --ignored and PERF_SPIN"]
fn perf_spin() {
    let Ok(which) = std::env::var("PERF_SPIN") else { return };
    let (mut a, ctx) = app();
    match which.as_str() {
        "live-cpu" | "live-cpu-late" => {
            a.open_path(&examples("bin/riscv/coremark"));
            a.set_speed(0);
            a.toggle_run();
            until(&mut a, &ctx, |a| a.snap.as_ref().is_some_and(|s| s.stats.cycles > 10_000));
            a.tab = Tab::Registers;
            if which == "live-cpu-late" {
                // 1.5 s into the run, on the Events tab.
                let t0 = Instant::now();
                while t0.elapsed() < Duration::from_millis(1500) {
                    frame(&mut a, &ctx, vec![]);
                    std::thread::sleep(Duration::from_millis(16));
                }
                a.tab = Tab::Events;
            }
        }
        "live-gpu" | "live-gpudash" => {
            a.mode = Mode::Gpu;
            a.kernel_src = MATMUL.into();
            a.kernel_name = "matmul_tiled".into();
            a.assemble();
            use crate::worker::{BufSpec, BufType};
            a.buffers = vec![
                BufSpec { ty: BufType::F32, count: 262144, init: "rand".into() },
                BufSpec { ty: BufType::F32, count: 262144, init: "rand".into() },
                BufSpec { ty: BufType::F32, count: 262144, init: "zero".into() },
            ];
            a.scalars = "512".into();
            a.grid = [32, 32, 1];
            a.block = [16, 16, 1];
            a.launch_gpu();
            until(&mut a, &ctx, |a| a.gpu_result.as_ref().is_some_and(|r| r.stats.cycles > 0));
            a.tab = if which == "live-gpu" { Tab::Buffers } else { Tab::GpuDashboard };
        }
        "memory64" => {
            a.set_preset("ooo-medium");
            a.cfg_value["cores"] = 64.into();
            a.cfg_value["sim"]["multithreaded"] = true.into();
            a.load_source_pub(program("mt-stencil", &["64", "65536", "4000"]));
            a.set_speed(0);
            a.toggle_run();
            until(&mut a, &ctx, |a| {
                a.snap.as_ref().and_then(|s| s.cores.process.as_ref()).is_some_and(|p| p.threads.len() >= 64)
            });
            a.toggle_run();
            a.tab = Tab::Memory;
        }
        _ => {
            a.mode = Mode::Gpu;
            a.kernel_src = MATMUL.into();
            a.kernel_name = "matmul_tiled".into();
            a.assemble();
            use crate::worker::{BufSpec, BufType};
            a.buffers = vec![
                BufSpec { ty: BufType::F32, count: 262144, init: "rand".into() },
                BufSpec { ty: BufType::F32, count: 262144, init: "rand".into() },
                BufSpec { ty: BufType::F32, count: 262144, init: "zero".into() },
            ];
            a.scalars = "512".into();
            a.grid = [32, 32, 1];
            a.block = [16, 16, 1];
            a.launch_gpu();
            until(&mut a, &ctx, |a| a.gpu_result.as_ref().is_some_and(|r| r.stats.timeline.len() > 30_000));
            a.gpu_toggle();
            a.tab = Tab::GpuDashboard;
        }
    }
    measure(&mut a, &ctx, &format!("spin {which}"), 30);
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(10) {
        timed(&mut a, &ctx);
        std::thread::sleep(Duration::from_millis(4));
    }
    a.shutdown();
}
