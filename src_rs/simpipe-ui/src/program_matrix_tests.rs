//! Every program the app lists, started the way a click starts it: the
//! entry picked in the PROGRAM menu or on the Home tab (`launch_entry`),
//! then Run (CPU) or Launch (GPU), driven frame by frame until it ends or
//! reaches a cycle bound. A program passes when it runs without an error,
//! with no launch problem shown, and with the expected result where one is
//! known; GPU programs also give exactly the results of the engine run
//! directly (`simpipe gpu`, `simpipe gpu --plan`).
//!
//! The default suite runs the fast subset: every GPU program on edu-small
//! under SIMT, every CPU program for a bounded number of cycles. The full
//! matrix (two GPU presets under SIMT, ITS and MIMD; CPU programs to their
//! end on two presets) is `cargo test --release -p simpipe-ui -- --ignored
//! program_matrix`; set `SIMPIPE_MATRIX_OUT` to write its table as
//! Markdown. OpenCL C entries need a SPIR-V capable clang (`SIMPIPE_CLANG`);
//! without one they must show the clear "compiler needed" problem.

use std::time::{Duration, Instant};

use crate::app::{App, Level, Mode, Tab, SPEED_MAX};
use crate::catalog::{Entry, Group};
use crate::workflow_tests::{app, frame};

/// The outcome of one program in one configuration.
#[derive(Clone, Debug)]
struct Row {
    key: String,
    title: String,
    mode: &'static str,
    preset: String,
    model: &'static str,
    /// Ok(note) or Err(why).
    result: Result<String, String>,
}

fn errors(a: &App) -> Vec<String> {
    a.events.iter().filter(|e| e.level == Level::Error).map(|e| e.text.clone()).collect()
}

/// Frames until `done` holds; false after `limit`.
fn wait(a: &mut App, ctx: &eframe::egui::Context, limit: Duration, done: impl Fn(&App) -> bool) -> bool {
    let t0 = Instant::now();
    while !done(a) {
        if t0.elapsed() > limit {
            return false;
        }
        frame(a, ctx, vec![]);
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

fn clang() -> bool {
    simpipe_core::gpu::opencl::compiler_available()
}

/// The entries of both modes, as the PROGRAM menu and Home list them.
fn entries(a: &App) -> Vec<Entry> {
    let mut v = Vec::new();
    for gpu in [false, true] {
        for g in Group::ALL {
            v.extend(crate::catalog::for_mode(&a.catalog, gpu, g).into_iter().cloned());
        }
    }
    v
}

fn f32s(w: &[u32]) -> Vec<f32> {
    w.iter().map(|&x| f32::from_bits(x)).collect()
}

/// The result a GPU program must give, where it is known.
fn check_gpu(key: &str, bufs: &[(crate::worker::BufSpec, Vec<u32>)]) -> Result<(), String> {
    let b = |i: usize| bufs.get(i).map(|x| x.1.clone()).unwrap_or_default();
    let ok = match key {
        "gpu/vector_add.simt" | "gpu/opencl/vector_add.cl" | "gpu/opencl/vector_add.spv" => {
            f32s(&b(2)).iter().enumerate().all(|(i, &v)| v == i as f32 + 1.0)
        }
        "gpu/saxpy.simt" | "gpu/opencl/saxpy.cl" => {
            f32s(&b(1)).iter().enumerate().all(|(i, &v)| v == 2.0 * i as f32 + 1.0)
        }
        "gpu/reduce_shared.simt" | "gpu/sg_shuffle_reduce.simt" => b(1) == [4096],
        "gpu/grid_reduce.simt" => b(2) == [1024],
        "gpu/histogram_atomic.simt" => b(1).iter().map(|&x| x as u64).sum::<u64>() == 4096,
        "gpu/matmul_matrix_unit.simt" => f32s(&b(2)).iter().all(|&v| v == 64.0),
        "gpu/opencl/reduce_local.cl" => f32s(&b(1)).iter().all(|&v| v == 256.0),
        _ => return Ok(()),
    };
    if ok {
        Ok(())
    } else {
        Err("wrong result".into())
    }
}

/// Run GPU entry `e` on `preset` under `model` through the app.
fn run_gpu(e: &Entry, preset: &str, model: &'static str) -> Result<String, String> {
    let (mut a, ctx) = app();
    a.mode = Mode::Gpu;
    a.launch_entry(e, true);
    frame(&mut a, &ctx, vec![]);
    if e.isa == "OpenCL" && !clang() {
        // Without a compiler the entry offers to set up OpenCL support,
        // never a raw failure.
        return match (&a.ocl.sheet, &a.launch_issue) {
            (Some(crate::opencl_ui::OclSheet::Needed { .. }), None) => Ok("needs clang (OpenCL setup offered)".into()),
            (_, other) => Err(format!("no clang, and no OpenCL setup sheet: {other:?} {:?}", errors(&a))),
        };
    }
    if let Some(i) = &a.launch_issue {
        return Err(format!("on open: {}", i.line()));
    }
    if a.kernel.is_err() {
        return Err(format!("kernel does not assemble: {:?}", a.kernel.as_ref().err()));
    }
    a.set_gpu_preset(preset);
    a.gpu_cfg_value["exec_model"] = serde_json::json!(model);
    a.gpu_cfg_value["max_cycles"] = serde_json::json!(200_000_000u64);
    a.set_gpu_speed(crate::worker::GpuSpeed::Max);
    a.set_gpu_chunk(1 << 20);
    let errs_before = errors(&a).len();
    a.launch_gpu();
    frame(&mut a, &ctx, vec![]);
    if !wait(&mut a, &ctx, Duration::from_secs(600), |a| !a.gpu_busy) {
        return Err("timed out".into());
    }
    if let Some(i) = &a.launch_issue {
        // A refusal by design (an SG-wide instruction under MIMD) must be
        // explained as such.
        if model == "mimd" && i.title == "This kernel cannot run under MIMD" {
            return Ok(format!("by design: {}", i.summary));
        }
        return Err(i.line());
    }
    let errs = errors(&a);
    if errs.len() > errs_before {
        return Err(errs[errs_before..].join("; "));
    }
    let r = a.gpu_result.as_ref().ok_or("no result")?;
    let cfg = a.gpu_cfg().map_err(|e| e.to_string())?;
    match (&a.gpu_plan, &r.plan) {
        (Some(p), Some(view)) => {
            if !view.done || view.commands_done != p.commands {
                return Err(format!("plan ended at {} of {} commands", view.commands_done, p.commands));
            }
            // The engine run directly (`simpipe gpu --plan`) gives the same.
            let mut cfg = cfg;
            cfg = simpipe_core::hetero::apply_gpu_sets(cfg, &p.file.set).map_err(|e| e.to_string())?;
            let mut gpu = simpipe_core::gpu::Gpu::new(cfg).map_err(|e| e.to_string())?;
            let (res, bufs) = p.file.run(&mut gpu).map_err(|e| e.to_string())?;
            if res.cycles != view.cycle {
                return Err(format!("{} cycles, the engine gives {}", view.cycle, res.cycles));
            }
            for ((spec, got), b) in r.buffers.iter().zip(&bufs) {
                let want = gpu.read_u32s(b.addr, b.count.min(1 << 16));
                if *got != want {
                    return Err(format!("buffer {} ({}) differs from the engine's", b.name, spec.ty.name()));
                }
            }
            let n = view.kernels.len();
            Ok(format!("{} cycles, {n} launch{}", view.cycle, if n == 1 { "" } else { "es" }))
        }
        (None, None) => {
            check_gpu(&e.key, &r.buffers)?;
            // The engine run directly (`simpipe gpu`) gives the same.
            let scalars: Vec<u32> = a
                .scalars
                .split([',', ' '])
                .filter(|s| !s.trim().is_empty())
                .map(|s| crate::worker::parse_scalar(s).unwrap())
                .collect();
            let want = crate::worker::gpu_launch(cfg, &a.kernel_src, a.grid, a.block, &a.buffers, &scalars)?;
            if want.stats.cycles != r.stats.cycles || want.buffers != r.buffers {
                return Err(format!("{} cycles, the engine gives {}", r.stats.cycles, want.stats.cycles));
            }
            Ok(format!("{} cycles", r.stats.cycles))
        }
        _ => Err("a plan without its results".into()),
    }
}

/// Run CPU entry `e` on `preset` through the app, to its end or `bound`
/// cycles.
fn run_cpu(e: &Entry, preset: &str, bound: u64) -> Result<String, String> {
    let (mut a, ctx) = app();
    a.mode = Mode::Cpu;
    a.set_preset(preset);
    frame(&mut a, &ctx, vec![]);
    let errs_before = errors(&a).len();
    a.launch_entry(e, true);
    a.select_speed(SPEED_MAX);
    frame(&mut a, &ctx, vec![]);
    if a.source.is_none() {
        return Err(format!("did not load: {:?}", errors(&a)));
    }
    let ended = wait(&mut a, &ctx, Duration::from_secs(900), |a| {
        errors(a).len() != errs_before
            || a.snap.as_ref().is_some_and(|s| s.done || s.cycle >= bound)
            || a.last_error.is_some()
    });
    if a.running {
        a.toggle_run();
    }
    let errs = errors(&a);
    if errs.len() > errs_before {
        return Err(errs[errs_before..].join("; "));
    }
    if !ended {
        return Err("timed out".into());
    }
    let s = a.snap.as_ref().ok_or("no snapshot")?;
    if s.done {
        let code = s.stats.exit_code;
        // Benchmarks check their own results and exit 0.
        if matches!(e.group, Group::Benchmark | Group::Parallel) && code.unwrap_or(0) != 0 {
            return Err(format!("exit code {code:?}"));
        }
        Ok(format!("done in {} cycles, exit {}", s.cycle, code.map_or("-".into(), |c| c.to_string())))
    } else {
        Ok(format!("ran {} cycles (bound)", s.cycle))
    }
}

fn table(rows: &[Row]) -> String {
    let mut s = String::from("| Program | Key | Mode | Preset | Model | Result |\n|---|---|---|---|---|---|\n");
    for r in rows {
        let res = match &r.result {
            Ok(n) if n.starts_with("by design") => n.clone(),
            Ok(n) => format!("pass: {n}"),
            Err(e) => format!("**FAIL**: {}", e.replace('|', "/").replace('\n', " ")),
        };
        s.push_str(&format!("| {} | `{}` | {} | {} | {} | {} |\n", r.title, r.key, r.mode, r.preset, r.model, res));
    }
    s
}

fn matrix(gpu_presets: &[&str], models: &[&'static str], cpu_presets: &[&str], bound: u64) -> Vec<Row> {
    let (a, _ctx) = app();
    let all = entries(&a);
    let mut rows = Vec::new();
    for e in all.iter().filter(|e| e.gpu) {
        for p in gpu_presets {
            for m in models {
                let result = run_gpu(e, p, m);
                rows.push(Row {
                    key: e.key.clone(),
                    title: e.title.clone(),
                    mode: "GPU",
                    preset: p.to_string(),
                    model: m,
                    result,
                });
            }
        }
    }
    for e in all.iter().filter(|e| !e.gpu) {
        for p in cpu_presets {
            let result = run_cpu(e, p, bound);
            let preset = if e.config.is_empty() { p.to_string() } else { format!("{p} + {}", e.config.join(" ")) };
            rows.push(Row {
                key: format!("{} ({})", e.key, e.isa),
                title: e.title.clone(),
                mode: "CPU",
                preset,
                model: "-",
                result,
            });
        }
    }
    rows
}

fn report(rows: &[Row]) {
    let md = table(rows);
    if let Ok(p) = std::env::var("SIMPIPE_MATRIX_OUT") {
        std::fs::write(&p, &md).expect("write the matrix");
    }
    let failed: Vec<&Row> = rows.iter().filter(|r| r.result.is_err()).collect();
    assert!(
        failed.is_empty(),
        "{} of {} runs failed:\n{}",
        failed.len(),
        rows.len(),
        table(&failed.into_iter().cloned().collect::<Vec<_>>())
    );
}

/// The fast subset: every GPU program on edu-small under SIMT, every CPU
/// program on ooo-medium for a bounded number of cycles.
#[test]
fn every_listed_program_runs() {
    let bound = if cfg!(debug_assertions) { 20_000 } else { 400_000 };
    let gpu_presets: &[&str] = if cfg!(debug_assertions) { &[] } else { &["edu-small"] };
    let rows = matrix(gpu_presets, &["simt"], &["ooo-medium"], bound);
    report(&rows);
}

/// In debug builds the GPU programs of the fast subset are the small ones
/// (the plans run whole in release).
#[test]
#[cfg(debug_assertions)]
fn every_gpu_kernel_launches_in_debug() {
    let (a, _ctx) = app();
    let mut rows = Vec::new();
    for e in entries(&a).iter().filter(|e| e.gpu && e.plan.is_none() && e.isa != "plan") {
        rows.push(Row {
            key: e.key.clone(),
            title: e.title.clone(),
            mode: "GPU",
            preset: "edu-small".into(),
            model: "simt",
            result: run_gpu(e, "edu-small", "simt"),
        });
    }
    report(&rows);
}

/// The full matrix (see the module documentation).
#[test]
#[ignore = "the full program matrix takes minutes: run with --ignored"]
fn program_matrix() {
    let rows = matrix(
        &["edu-small", "research-medium"],
        &["simt", "its", "mimd"],
        &["ooo-medium", "inorder-scalar"],
        200_000_000,
    );
    report(&rows);
}

/// The reported launch: SPMV (Parboil) from the menu runs its whole plan,
/// with the plan's matrix, and the result is A x.
#[test]
fn spmv_from_the_menu_runs_its_plan() {
    let (mut a, ctx) = app();
    let e = a.catalog.iter().find(|e| e.key == "gpu/thirdparty/parboil/spmv.simt").expect("listed").clone();
    a.mode = Mode::Gpu;
    a.launch_entry(&e, true);
    assert!(a.launch_issue.is_none(), "{:?}", a.launch_issue);
    let p = a.gpu_plan.clone().expect("runs from its plan");
    assert_eq!(p.kernel_key, "spmv");
    assert!(a.kernel_src.contains("spmv_jds_naive"));
    a.tab = Tab::Kernel;
    a.launch_gpu();
    assert!(wait(&mut a, &ctx, Duration::from_secs(120), |a| !a.gpu_busy));
    assert!(a.launch_issue.is_none(), "{:?}", a.launch_issue);
    let r = a.gpu_result.as_ref().unwrap();
    let view = r.plan.as_ref().unwrap();
    assert!(view.done);
    // y = A x from the plan's JDS matrix, computed on the host.
    let buf = |n: &str| p.buffers.iter().find(|b| b.name == n).unwrap().host.clone();
    let (data, index, perm, x, jds_ptr, zcnt) =
        (buf("data"), buf("index"), buf("perm"), buf("x"), buf("jds_ptr"), buf("zcnt"));
    let rows = 512usize;
    let mut want = vec![0f32; rows];
    // Parboil's JDS: rows sorted by length; zcnt gives each group's
    // diagonal count (groups of 32 rows), jds_ptr the diagonals' starts.
    for ix in 0..rows {
        let bound = zcnt[ix / 32] as usize;
        let mut sum = 0f32;
        for &start in jds_ptr.iter().take(bound) {
            let j = start as usize + ix;
            sum += f32::from_bits(data[j]) * f32::from_bits(x[index[j] as usize]);
        }
        want[perm[ix] as usize] = sum;
    }
    let names = &view.buffer_names;
    let y = &r.buffers[names.iter().position(|n| n == "y").unwrap()].1;
    assert_eq!(f32s(y), want, "y = A x");
}

/// A launch whose arguments do not match the kernel's parameters shows the
/// problem with its parameters and fixes, never the raw engine message,
/// and "Fill in and launch" runs it.
#[test]
fn mismatched_arguments_are_explained_and_fixable() {
    let (mut a, ctx) = app();
    let e = a.catalog.iter().find(|e| e.key == "gpu/thirdparty/parboil/spmv.simt").unwrap().clone();
    a.mode = Mode::Gpu;
    // The kernel file alone, as the v0.1.7 menu opened it.
    let g = crate::programs::load_gpu_file(
        match &e.source {
            crate::catalog::EntrySource::File(p) => p,
            _ => unreachable!(),
        },
        None,
    )
    .unwrap();
    a.open_gpu_program(g);
    assert!(a.gpu_plan.is_none());
    // Opened without a launch, it gets arguments of the kinds it declares.
    assert_eq!((a.buffers.len(), a.scalars.split(' ').count()), (7, 1));
    // The arguments of the v0.1.7 report: two buffers and two scalars.
    a.buffers.truncate(2);
    a.scalars = "4096 2.0".into();
    a.launch_gpu();
    assert!(!a.gpu_busy, "nothing runs");
    let i = a.launch_issue.clone().expect("explained");
    assert_eq!(i.title, "The arguments do not match the kernel");
    assert!(i.summary.contains("(buffer, buffer, buffer, buffer, buffer, buffer, buffer, scalar)"), "{}", i.summary);
    assert!(i.summary.contains("tp-spmv.toml"), "{}", i.summary);
    // One clear line as the event; the engine's message in its details.
    let ev = a.events.iter().rev().find(|e| e.level == Level::Error).expect("an event");
    assert_eq!(ev.summary(), i.line());
    assert!(!ev.summary().contains("config error"));
    assert!(ev.details().is_some_and(|d| d.contains("takes 7 buffers")), "{:?}", ev.details());
    assert!(matches!(i.actions[0], crate::launch_issue::Action::OpenPlan(_)));
    // Fill in from the parameter kinds and launch.
    a.launch_issue = None;
    a.grid = [2, 1, 1];
    a.block = [64, 1, 1];
    let (b, s) = crate::launch_issue::fill_arguments(a.kernel.as_ref().unwrap(), 128);
    a.buffers = b;
    a.scalars = s;
    a.launch_gpu();
    assert!(wait(&mut a, &ctx, Duration::from_secs(60), |a| !a.gpu_busy));
    assert!(a.launch_issue.is_none(), "{:?}", a.launch_issue);
}

/// Step (1 cycle, then 1K), Reset and Launch on a kernel and a plan end
/// with the results of a straight run.
#[test]
fn step_reset_and_launch_on_kernels_and_plans() {
    for key in ["gpu/vector_add.simt", "gpu/plans/overlap.toml", "gpu/thirdparty/shoc/md.simt"] {
        let (mut a, ctx) = app();
        let e = a.catalog.iter().find(|e| e.key == key).unwrap().clone();
        a.mode = Mode::Gpu;
        a.launch_entry(&e, true);
        a.set_gpu_speed(crate::worker::GpuSpeed::Max);
        a.set_gpu_chunk(1);
        a.gpu_step();
        assert!(wait(&mut a, &ctx, Duration::from_secs(30), |a| a
            .gpu_result
            .as_ref()
            .is_some_and(|r| { r.plan.as_ref().map_or(r.stats.cycles, |p| p.cycle) >= 1 })));
        a.set_gpu_chunk(1000);
        a.gpu_step();
        assert!(wait(&mut a, &ctx, Duration::from_secs(30), |a| a
            .gpu_result
            .as_ref()
            .is_some_and(|r| { r.plan.as_ref().map_or(r.stats.cycles, |p| p.cycle) >= 1000 })
            || !a.gpu_busy));
        a.gpu_restart();
        a.set_gpu_chunk(1 << 20);
        a.gpu_toggle();
        assert!(wait(&mut a, &ctx, Duration::from_secs(120), |a| !a.gpu_busy && a.gpu_result.is_some()));
        assert!(a.launch_issue.is_none(), "{key}: {:?}", a.launch_issue);
        let stepped = a
            .gpu_result
            .as_ref()
            .map(|r| (r.plan.as_ref().map_or(r.stats.cycles, |p| p.cycle), r.buffers.clone()))
            .unwrap();
        // A straight run.
        a.launch_gpu();
        assert!(wait(&mut a, &ctx, Duration::from_secs(120), |a| !a.gpu_busy && a.gpu_result.is_some()));
        let straight = a
            .gpu_result
            .as_ref()
            .map(|r| (r.plan.as_ref().map_or(r.stats.cycles, |p| p.cycle), r.buffers.clone()))
            .unwrap();
        assert_eq!(stepped, straight, "{key}");
    }
}

/// Programs saved in "Your programs" (a GPU kernel with its launch, a
/// launch plan, a CPU program) start from the menu and run.
#[test]
fn saved_programs_of_each_kind_run() {
    use crate::workflow_tests::{examples, scratch};
    let dir = scratch("matrix-saved");
    let (mut a, ctx) = app();
    a.programs_dir = dir.join("store");
    for (file, gpu) in [("gpu/vector_add.simt", true), ("gpu/plans/tp-md.toml", true), ("riscv/hello.s", false)] {
        a.mode = if gpu { Mode::Gpu } else { Mode::Cpu };
        a.open_import();
        a.wizard.set_file(&examples(file));
        a.wizard.go(2, true);
        if file.ends_with("vector_add.simt") {
            a.grid = [4, 1, 1];
            a.buffers.truncate(3);
            a.scalars = "1024".into();
            for b in a.buffers.iter_mut() {
                b.count = 1024;
            }
        }
        a.wizard.save = true;
        a.wizard_action(crate::wizard::WizardAction::LoadOnly);
    }
    let mine: Vec<Entry> = a.catalog.iter().filter(|e| e.group == Group::Mine).cloned().collect();
    assert_eq!(mine.len(), 3, "{:?}", mine.iter().map(|e| &e.title).collect::<Vec<_>>());
    let _ = ctx;
    for e in &mine {
        let (mut b, ctx_b) = app();
        b.programs_dir = a.programs_dir.clone();
        b.refresh_programs();
        b.mode = if e.gpu { Mode::Gpu } else { Mode::Cpu };
        b.launch_entry(e, true);
        if e.gpu {
            if !b.gpu_busy {
                b.launch_gpu();
            }
            assert!(
                wait(&mut b, &ctx_b, Duration::from_secs(120), |b| !b.gpu_busy && b.gpu_result.is_some()),
                "{}",
                e.title
            );
            assert!(b.launch_issue.is_none(), "{}: {:?}", e.title, b.launch_issue);
        } else {
            b.select_speed(SPEED_MAX);
            assert!(
                wait(&mut b, &ctx_b, Duration::from_secs(120), |b| b.snap.as_ref().is_some_and(|s| s.done)),
                "{}",
                e.title
            );
        }
        assert!(errors(&b).is_empty(), "{}: {:?}", e.title, errors(&b));
    }
    std::fs::remove_dir_all(&dir).ok();
}
