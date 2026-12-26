//! End-to-end tests of the file workflows: saving and loading
//! configurations, exporting statistics and window images, opening
//! programs, traces and kernels. They drive the whole app frame by frame,
//! with scripted answers for the native file dialogs (see
//! [`crate::dialogs::testing`]).

use std::path::{Path, PathBuf};
use std::time::Instant;

use eframe::egui::{self, vec2, Event, Key, Modifiers, Pos2, RawInput, Rect, Vec2, ViewportCommand, ViewportId};
use serde_json::Value;
use simpipe_core::config::{self, SimConfig};

use crate::app::{App, Level, Mode, Tab};
use crate::dialogs::testing::{answer, asked};
use crate::dialogs::Purpose;

pub(crate) const SIZE: Vec2 = vec2(1400.0, 860.0);

pub(crate) fn app() -> (App, egui::Context) {
    let ctx = egui::Context::default();
    let app = App::with_context(&ctx, None);
    (app, ctx)
}

/// One frame; returns the screenshot requests the frame made.
pub(crate) fn frame(app: &mut App, ctx: &egui::Context, events: Vec<Event>) -> Vec<egui::ScreenshotCallback> {
    let input = RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, SIZE)), events, ..Default::default() };
    let mut f = eframe::Frame::_new_kittest();
    let mut out = ctx.run_ui(input, |ui| eframe::App::ui(app, ui, &mut f));
    out.textures_delta.clear();
    let mut shots = Vec::new();
    if let Some(vp) = out.viewport_output.remove(&ViewportId::ROOT) {
        for c in vp.commands {
            if let ViewportCommand::Screenshot(cb) = c {
                shots.push(cb);
            }
        }
    }
    shots
}

/// One frame at `size` points; returns the screenshot requests it made.
pub(crate) fn frame_at(app: &mut App, ctx: &egui::Context, size: Vec2, events: Vec<Event>) {
    let input = RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)), events, ..Default::default() };
    let mut f = eframe::Frame::_new_kittest();
    let mut out = ctx.run_ui(input, |ui| eframe::App::ui(app, ui, &mut f));
    out.textures_delta.clear();
}

/// Run frames until `done` holds (the worker answers asynchronously).
pub(crate) fn until(app: &mut App, ctx: &egui::Context, done: impl Fn(&App) -> bool) {
    let t0 = Instant::now();
    while !done(app) {
        assert!(t0.elapsed().as_secs() < 60, "timed out");
        frame(app, ctx, vec![]);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

pub(crate) fn key(k: Key, modifiers: Modifiers) -> Vec<Event> {
    vec![
        Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers },
        Event::Key { key: k, physical_key: None, pressed: false, repeat: false, modifiers },
    ]
}

/// A fresh scratch folder whose name has a space and non-ASCII letters.
pub(crate) fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("simpipe ui é {tag} {}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub(crate) fn examples(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples").join(rel)
}

fn errors(app: &App) -> Vec<String> {
    app.log.iter().filter(|(_, _, l)| *l == Level::Error).map(|(_, m, _)| m.clone()).collect()
}

fn last_error(app: &App) -> String {
    errors(app).last().cloned().unwrap_or_default()
}

/// The CPU configuration of the panel, as the engine reads it.
fn cpu(app: &App) -> Value {
    serde_json::to_value(app.cpu_cfg().expect("a valid configuration")).unwrap()
}

fn gpu_cfg(app: &App) -> Value {
    serde_json::to_value(app.gpu_cfg().expect("a valid GPU configuration")).unwrap()
}

// ============================================================ configuration

/// Edited presets survive a save and a load, in TOML and in JSON, byte for
/// byte in the engine's view (removed caches and DRAM presets included).
#[test]
fn configurations_round_trip_through_toml_and_json() {
    let dir = scratch("cfg-rt");
    for preset in ["ooo-medium", "inorder-scalar", "ooo-large", "simpipe-mt"] {
        let (mut a, _ctx) = app();
        a.set_preset(preset);
        a.cfg_value["cores"] = 2.into();
        a.cfg_value["mem"]["l3"] = Value::Null;
        a.cfg_value["bpred"]["kind"] = "gshare".into();
        a.cfg_value["freq_ghz"] = 2.5.into();
        let want = cpu(&a);
        for ext in ["toml", "json", "TOML"] {
            let p = a.save_config_to(&dir.join(format!("{preset} edit.{ext}"))).expect("saved");
            let (mut b, _c) = app();
            b.load_config_path(&p);
            assert!(errors(&b).is_empty(), "{preset} {ext}: {:?}", errors(&b));
            assert_eq!(cpu(&b), want, "{preset} through {ext}");
            assert!(b.cfg_dirty, "a loaded configuration waits for Apply");
            assert_eq!(b.arch_file.as_deref(), Some(p.as_path()));
            // The file is what the engine itself reads.
            let direct = SimConfig::from_file(&p.to_string_lossy()).unwrap();
            assert_eq!(serde_json::to_value(direct).unwrap(), want);
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// A name without an extension is saved as JSON with `.json` added, so the
/// file loads back.
#[test]
fn saving_without_an_extension_adds_json() {
    let dir = scratch("cfg-ext");
    let (mut a, _ctx) = app();
    let p = a.save_config_to(&dir.join("my machine")).unwrap();
    assert_eq!(p.file_name().unwrap(), "my machine.json");
    assert!(serde_json::from_str::<Value>(&std::fs::read_to_string(&p).unwrap()).is_ok());
    std::fs::remove_dir_all(&dir).ok();
}

/// GPU configurations save and load in both formats; a GPU file loaded
/// from CPU mode switches to GPU mode instead of failing.
#[test]
fn gpu_configurations_round_trip() {
    let dir = scratch("gpu-rt");
    let (mut a, _ctx) = app();
    a.mode = Mode::Gpu;
    a.set_gpu_preset("research-medium");
    a.gpu_cfg_value["num_sms"] = 6.into();
    let want = gpu_cfg(&a);
    for ext in ["json", "toml"] {
        let p = a.save_config_to(&dir.join(format!("gpu.{ext}"))).unwrap();
        let (mut b, _c) = app();
        assert_eq!(b.mode, Mode::Cpu);
        b.load_config_path(&p);
        assert!(errors(&b).is_empty(), "{ext}: {:?}", errors(&b));
        assert_eq!(b.mode, Mode::Gpu);
        assert_eq!(gpu_cfg(&b), want, "GPU through {ext}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Architecture files (`[arch]` metadata, custom units) load from the
/// configuration buttons, CPU and GPU alike.
#[test]
fn architecture_files_load() {
    let lib = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../simpipe-core/architectures");
    let (mut a, _ctx) = app();
    let p = lib.join("mac-soc.toml");
    a.load_config_path(&p);
    assert!(errors(&a).is_empty(), "{:?}", errors(&a));
    let r = simpipe_core::archlib::resolve(&p.to_string_lossy()).unwrap();
    let want = crate::app::ui_cpu_defaults(simpipe_core::archlib::cpu_config(&r, "ooo-medium").unwrap());
    assert_eq!(cpu(&a), serde_json::to_value(want).unwrap());
    assert!(!a.cfg_value["custom"]["units"].as_array().unwrap().is_empty(), "custom units kept");
    a.load_config_path(&lib.join("edu-matrix-gpu.toml"));
    assert!(errors(&a).is_empty(), "{:?}", errors(&a));
    assert_eq!(a.mode, Mode::Gpu);
}

/// Bad files leave the panel as it was and say what is wrong, with the file
/// named; nothing is loaded in part.
#[test]
fn bad_configuration_files_are_refused_clearly() {
    let dir = scratch("cfg-bad");
    let w = |name: &str, text: &str| {
        let p = dir.join(name);
        std::fs::write(&p, text).unwrap();
        p
    };
    let cases: Vec<(PathBuf, &str)> = vec![
        (w("unknown.toml", "[ooo]\nrob_sise = 64\n"), "did you mean `rob_size`"),
        (w("invalid.toml", "[ooo]\nrob_size = 0\n"), "rob_size"),
        (w("type.json", r#"{"ooo": {"rob_size": "big"}}"#), "`ooo.rob_size`: expected a number"),
        (w("notes.txt", "cores = 2\n"), "end in .toml or .json"),
        (w("toml inside.json", "cores = 2\n[ooo]\nrob_size = 64\n"), "the file is TOML: name it .toml"),
        (w("json inside.toml", r#"{"cores": 2}"#), "the file is JSON: name it .json"),
        (w("broken.toml", "[ooo\nrob_size = 1"), "broken.toml"),
        (dir.join("missing.toml"), "missing.toml"),
        (dir.clone(), "folder"),
    ];
    let (mut a, _ctx) = app();
    a.cfg_value["cores"] = 3.into();
    let before = a.cfg_value.clone();
    for (p, want) in cases {
        let n = errors(&a).len();
        a.load_config_path(&p);
        assert_eq!(errors(&a).len(), n + 1, "{}: one error", p.display());
        let e = last_error(&a);
        assert!(e.contains(want), "{}: {e}", p.display());
        assert_eq!(a.cfg_value, before, "{}: nothing loaded", p.display());
        assert!(a.session.recent.0.is_empty(), "failed loads are not recent files");
    }
    // An upper-case extension is fine.
    let p = w("UPPER.TOML", "cores = 2\n");
    a.load_config_path(&p);
    assert!(errors(&a).len() == 9 && a.cfg_value["cores"] == 2, "{:?}", errors(&a));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let p = w("locked.toml", "cores = 4\n");
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o000)).unwrap();
        // Root reads anything: the check only holds for other users.
        if std::fs::read(&p).is_err() {
            a.load_config_path(&p);
            assert!(last_error(&a).contains("locked.toml"), "{}", last_error(&a));
            assert_eq!(a.cfg_value["cores"], 2);
        }
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
        // A folder that cannot be written: the save fails with a message.
        let ro = dir.join("read only");
        std::fs::create_dir_all(&ro).unwrap();
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555)).unwrap();
        if std::fs::write(ro.join("probe"), "x").is_err() {
            assert!(a.save_config_to(&ro.join("c.toml")).is_none());
            assert!(last_error(&a).contains("configuration not saved"), "{}", last_error(&a));
        }
        std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// After a load, the panel counts the parameters that differ from the
/// preset, and Revert goes back to the preset.
#[test]
fn a_loaded_configuration_shows_its_changes_and_reverts() {
    let dir = scratch("cfg-revert");
    let p = dir.join("two changes.toml");
    std::fs::write(&p, "[ooo]\nrob_size = 96\nlq_size = 40\n").unwrap();
    let (mut a, _ctx) = app();
    assert_eq!(a.cfg_changed(), 0);
    a.load_config_path(&p);
    assert_eq!(a.cfg_changed(), 2);
    assert_eq!(a.cfg_value["ooo"]["rob_size"], 96);
    let preset = a.preset.clone();
    a.set_machine(&preset);
    assert_eq!(a.cfg_changed(), 0);
    assert_eq!(
        a.cfg_value["ooo"]["rob_size"],
        serde_json::to_value(config::preset("ooo-medium").unwrap()).unwrap()["ooo"]["rob_size"]
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// Cmd+S and Cmd+L reach the save and load dialogs; the More menu offers
/// them with those shortcuts; a cancelled dialog changes nothing.
#[test]
fn configuration_shortcuts_save_and_load() {
    let dir = scratch("cfg-keys");
    let (mut a, ctx) = app();
    a.cfg_value["cores"] = 2.into();
    let p = dir.join("keys.toml");
    answer(Some(p.clone()));
    frame(&mut a, &ctx, key(Key::S, Modifiers::COMMAND));
    let d = asked();
    assert_eq!(d.len(), 1);
    assert_eq!(d[0].0, Purpose::Save);
    assert_eq!(d[0].1.file_name.as_deref(), Some("simpipe_config.json"));
    assert!(p.exists());
    let (mut b, ctx_b) = app();
    answer(Some(p.clone()));
    frame(&mut b, &ctx_b, key(Key::L, Modifiers::COMMAND));
    assert_eq!(asked()[0].0, Purpose::Open);
    assert_eq!(b.cfg_value["cores"], 2);
    // Cancelled: nothing happens.
    answer(None);
    frame(&mut b, &ctx_b, key(Key::L, Modifiers::COMMAND));
    assert_eq!(asked().len(), 1);
    assert!(errors(&b).is_empty());
    std::fs::remove_dir_all(&dir).ok();
}

/// The configuration and the recent files come back with the session.
#[test]
fn the_session_restores_the_last_configuration() {
    struct Mem(std::collections::HashMap<String, String>);
    impl eframe::Storage for Mem {
        fn get_string(&self, key: &str) -> Option<String> {
            self.0.get(key).cloned()
        }
        fn set_string(&mut self, key: &str, value: String) {
            self.0.insert(key.into(), value);
        }
        fn remove_string(&mut self, key: &str) {
            self.0.remove(key);
        }
        fn flush(&mut self) {}
    }
    let dir = scratch("session");
    let p = dir.join("big rob.toml");
    std::fs::write(&p, "[ooo]\nrob_size = 300\n").unwrap();
    let (mut a, _ctx) = app();
    a.load_config_path(&p);
    let mut store = Mem(Default::default());
    a.save_session(&mut store);
    let ctx = egui::Context::default();
    let b = App::with_context(&ctx, Some(&store));
    assert_eq!(b.cfg_value["ooo"]["rob_size"], 300);
    assert_eq!(b.session.recent.0.first().map(|r| r.kind), Some(crate::session::RecentKind::Config));
    std::fs::remove_dir_all(&dir).ok();
}

// ==================================================================== exports

/// Host-dependent fields (time and speed of the host).
fn without_host(mut v: Value) -> Value {
    if let Some(o) = v.as_object_mut() {
        for k in ["kips", "host_seconds"] {
            o.remove(k);
        }
    }
    v
}

/// The exported statistics are the engine's own for the same program and
/// configuration (what `simpipe run -c <saved config> --json` writes),
/// field for field.
#[test]
fn exported_statistics_match_the_engine() {
    let dir = scratch("stats");
    let (mut a, ctx) = app();
    let prog = examples("riscv/dep_chain.s");
    a.open_path(&prog);
    until(&mut a, &ctx, |a| a.snap.is_some());
    a.toggle_run();
    until(&mut a, &ctx, |a| a.snap.as_ref().is_some_and(|s| s.done));
    let cfg_file = a.save_config_to(&dir.join("cfg.json")).unwrap();
    answer(Some(dir.join("out")));
    frame(&mut a, &ctx, key(Key::E, Modifiers::COMMAND));
    let d = asked();
    assert_eq!(d[0].1.file_name.as_deref(), Some("dep-chain-s-ooo-medium-stats.json"));
    let out = dir.join("out.json");
    let got: Value = serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).expect("valid JSON");
    // The same run in the engine, as the CLI does it.
    let cfg = SimConfig::from_file(&cfg_file.to_string_lossy()).unwrap();
    let p = simpipe_core::sim::Program::from_file(&prog.to_string_lossy()).unwrap();
    let mut sim = simpipe_core::sim::Simulation::new(cfg, &p, &["dep_chain.s".to_string()]).unwrap();
    let want: Value = serde_json::from_str(&sim.run().unwrap().to_json()).unwrap();
    let (got, want) = (without_host(got), without_host(want));
    let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    assert_eq!(keys(&got), keys(&want), "the same fields");
    for k in keys(&want) {
        if k == "meta" {
            continue;
        }
        assert_eq!(got[&k], want[&k], "field {k}");
    }
    assert!(a.toasts.iter().any(|t| t.text.contains("out.json")), "a confirmation toast");
    assert_eq!(a.session.recent.0[0].kind, crate::session::RecentKind::Results);
    std::fs::remove_dir_all(&dir).ok();
}

/// Statistics export mid-run (partial), refuses with a hint before any run,
/// works for GPU launches, and reports an unwritable path.
#[test]
fn statistics_export_mid_run_gpu_and_errors() {
    let dir = scratch("stats2");
    let (mut a, ctx) = app();
    a.export_stats_json();
    assert!(a.toasts.iter().any(|t| t.text.contains("Nothing to export yet")));
    assert!(asked().is_empty(), "no dialog without statistics");
    let bench = examples("bin/riscv/coremark");
    a.open_path(&bench);
    a.set_speed(0);
    a.toggle_run();
    until(&mut a, &ctx, |a| a.snap.as_ref().is_some_and(|s| s.stats.cycles > 10_000));
    assert!(!a.snap.as_ref().unwrap().done);
    answer(Some(dir.join("partial.json")));
    a.export_stats_json();
    assert_eq!(asked()[0].1.title.as_deref(), Some("Export statistics so far (JSON)"));
    let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("partial.json")).unwrap()).unwrap();
    assert!(v["cycles"].as_u64().unwrap() > 0);
    assert!(a.toasts.iter().any(|t| t.text.contains("so far")));
    a.toggle_run();
    // A path that cannot be written.
    answer(Some(dir.join("no such folder").join("x.json")));
    a.export_stats_json();
    assert!(last_error(&a).contains("statistics not saved"), "{}", last_error(&a));
    asked();
    // GPU: the launch's statistics.
    a.mode = Mode::Gpu;
    a.launch_gpu();
    until(&mut a, &ctx, |a| a.gpu_result.is_some() && !a.gpu_busy);
    answer(Some(dir.join("gpu.json")));
    a.export_stats_json();
    let name = asked()[0].1.file_name.clone().unwrap();
    assert!(name.ends_with("-edu-small-stats.json"), "{name}");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("gpu.json")).unwrap()).unwrap();
    let st = &a.gpu_result.as_ref().unwrap().stats;
    assert_eq!(v["cycles"].as_u64(), Some(st.cycles));
    assert_eq!(v["kernel"].as_str(), Some(st.kernel.as_str()));
    std::fs::remove_dir_all(&dir).ok();
}

/// Window PNG export: the capture the renderer returns is saved at its
/// size; a second export works; no answer from the renderer and an
/// unwritable path end with a message instead of a stuck export.
#[test]
fn window_png_export_saves_the_capture() {
    use eframe::egui::{Color32, ColorImage};
    let dir = scratch("png");
    let (mut a, ctx) = app();
    frame(&mut a, &ctx, vec![]);
    let capture = |a: &mut App, w: usize, h: usize| -> usize {
        let mut asked_for = 0;
        for _ in 0..10 {
            for cb in frame(a, &ctx, vec![]) {
                asked_for += 1;
                let px = (0..w * h).map(|i| Color32::from_rgb((i % 251) as u8, 40, 90)).collect();
                cb.complete(std::sync::Arc::new(ColorImage::new([w, h], px)));
            }
            if !a.export.busy() {
                break;
            }
        }
        asked_for
    };
    answer(Some(dir.join("window one")));
    frame(&mut a, &ctx, key(Key::E, Modifiers::COMMAND | Modifiers::SHIFT));
    assert_eq!(asked()[0].1.file_name.as_deref(), Some("simpipe-home.png"));
    // At 2 pixels per point the capture is twice the window's points.
    assert_eq!(capture(&mut a, 2800, 1720), 1);
    let img = image::open(dir.join("window one.png")).unwrap();
    assert_eq!((img.width(), img.height()), (2800, 1720));
    assert!(a.toasts.iter().any(|t| t.text.contains("window one.png")));
    // Again, at another size, into another file.
    a.tab = Tab::Dashboard;
    answer(Some(dir.join("two.png")));
    a.export_view_png();
    assert_eq!(asked()[0].1.file_name.as_deref(), Some("simpipe-dashboard.png"));
    assert_eq!(capture(&mut a, 1260, 774), 1);
    assert_eq!(image::open(dir.join("two.png")).unwrap().width(), 1260);
    // The renderer never answers: the export gives up with a message.
    a.start_window_png(&dir.join("never.png"));
    for _ in 0..200 {
        frame(&mut a, &ctx, vec![]);
        if !a.export.busy() {
            break;
        }
    }
    assert!(!a.export.busy());
    assert!(last_error(&a).contains("could not be captured"), "{}", last_error(&a));
    assert!(!dir.join("never.png").exists());
    // A folder that does not exist.
    a.start_window_png(&dir.join("missing").join("x.png"));
    capture(&mut a, 10, 10);
    assert!(last_error(&a).contains("image not saved"), "{}", last_error(&a));
    std::fs::remove_dir_all(&dir).ok();
}

// ================================================================ open files

/// Programs of every kind open from a file: ELF (RISC-V and x86-64), RISC-V
/// assembly, a checkpoint, a trace; GPU kernels (SIMT, SPIR-V, a plan) open
/// in GPU mode. Each is remembered in the recent files.
#[test]
fn programs_of_every_kind_open() {
    let dir = scratch("open");
    // A checkpoint of hello.s, taken by the engine.
    let ckpt = dir.join("hello at 5.ckpt");
    {
        let src = std::fs::read_to_string(examples("riscv/hello.s")).unwrap();
        let prog = simpipe_core::sim::Program::RiscvAsm(src);
        let (mut fe, syms) = prog.frontend(&["hello.s".to_string()], &[], false).unwrap();
        let meta = prog.meta();
        let c = simpipe_core::checkpoint::take_checkpoints(
            fe.as_mut(),
            &syms,
            &meta,
            &["hello.s".to_string()],
            &[simpipe_core::checkpoint::CkptAt::Insts(5)],
        )
        .unwrap();
        std::fs::write(&ckpt, c[0].to_bytes()).unwrap();
    }
    let (mut a, ctx) = app();
    for (rel, isa) in [
        (examples("bin/riscv/dhrystone"), "riscv"),
        (examples("bin/x86/dhrystone"), "x86"),
        (examples("riscv/hello.s"), "riscv"),
        (ckpt.clone(), "riscv"),
        (examples("legacy/traces/histtab_tid_0_ctr_0.csv"), "trace"),
    ] {
        a.open_path(&rel);
        assert!(errors(&a).is_empty(), "{}: {:?}", rel.display(), errors(&a));
        assert_eq!(a.mode, Mode::Cpu);
        // Snapshots of the previous program may still be on their way:
        // wait for this one's.
        until(&mut a, &ctx, |a| {
            a.last_error.is_some()
                || a.snap.as_ref().is_some_and(|s| isa == "trace" || s.stats.isa.to_lowercase().contains(isa))
        });
        assert!(a.last_error.is_none(), "{}: {:?}", rel.display(), a.last_error);
        let s = a.snap.as_ref().unwrap();
        assert!(s.stats.isa.to_lowercase().contains(isa) || isa == "trace", "{}: {}", rel.display(), s.stats.isa);
        a.snap = None;
    }
    for (rel, name) in [
        (examples("gpu/saxpy.simt"), "saxpy.simt"),
        (examples("gpu/opencl/vector_add.spv"), "vector_add.spv"),
        (examples("gpu/plans/overlap.toml"), "overlap.toml (vadd)"),
    ] {
        a.mode = Mode::Cpu;
        a.open_path(&rel);
        assert!(errors(&a).is_empty(), "{}: {:?}", rel.display(), errors(&a));
        assert_eq!((a.mode, a.tab), (Mode::Gpu, Tab::Kernel));
        assert_eq!(a.kernel_name, name);
        assert!(a.kernel.is_ok(), "{name}: {:?}", a.kernel.as_ref().err());
    }
    assert_eq!(a.grid, [16, 1, 1], "the plan's launch");
    assert_eq!(a.session.recent.0.len(), 8);
    // A configuration file opened as a program is loaded as a configuration.
    a.open_path(&examples("configs/big_core.toml"));
    assert!(errors(&a).is_empty(), "{:?}", errors(&a));
    assert_eq!(a.mode, Mode::Cpu);
    assert!(a.cfg_dirty);
    std::fs::remove_dir_all(&dir).ok();
}

/// Unsupported, missing and broken files say what is wrong, without a
/// panic, and are not added to the recent files.
#[test]
fn unsupported_files_are_refused_clearly() {
    let dir = scratch("open-bad");
    let png = dir.join("picture.png");
    std::fs::write(&png, [0x89u8, b'P', b'N', b'G', 0, 0, 0xff, 0xfe]).unwrap();
    let bad_spv = dir.join("bad.spv");
    std::fs::write(&bad_spv, b"\x03\x02\x23\x07 not a module").unwrap();
    let (mut a, _ctx) = app();
    for (p, want) in [(png, "unrecognized binary format"), (dir.join("gone.elf"), "no such file"), (bad_spv, "bad.spv")]
    {
        let n = errors(&a).len();
        a.open_path(&p);
        assert_eq!(errors(&a).len(), n + 1, "{}", p.display());
        assert!(last_error(&a).contains(want), "{}: {}", p.display(), last_error(&a));
    }
    assert!(a.session.recent.0.is_empty());
    std::fs::remove_dir_all(&dir).ok();
}

/// Recent files reopen what they name; a file that has gone is dropped with
/// a message.
#[test]
fn recent_files_reopen_and_forget_missing_ones() {
    let dir = scratch("recent");
    let prog = dir.join("dep chain.s");
    std::fs::copy(examples("riscv/dep_chain.s"), &prog).unwrap();
    let (mut a, _ctx) = app();
    a.open_path(&prog);
    a.open_path(&examples("gpu/saxpy.simt"));
    assert_eq!(a.session.recent.0.len(), 2);
    let r = a.session.recent.0[1].clone();
    a.open_recent(&r);
    assert_eq!((a.mode, a.program_name.as_str()), (Mode::Cpu, "dep chain.s"));
    std::fs::remove_file(&prog).unwrap();
    a.open_recent(&r);
    assert!(a.toasts.iter().any(|t| t.text.contains("no longer exists")));
    assert_eq!(a.session.recent.0.len(), 1);
    std::fs::remove_dir_all(&dir).ok();
}

// ============================================================ import wizard

/// Prints its environment (one entry per line), then echoes standard input
/// and the file /data/in.txt.
const ECHO_ASM: &str = r#"    .text
    .globl _start
_start:
    ld   s0, 0(sp)
    addi s1, s0, 2
    slli s1, s1, 3
    add  s1, sp, s1
env_loop:
    ld   a1, 0(s1)
    beqz a1, env_done
    li   a2, 0
len:
    add  t0, a1, a2
    lbu  t1, 0(t0)
    beqz t1, put
    addi a2, a2, 1
    j    len
put:
    li   a0, 1
    li   a7, 64
    ecall
    la   a1, nl
    li   a2, 1
    li   a0, 1
    li   a7, 64
    ecall
    addi s1, s1, 8
    j    env_loop
env_done:
    li   a0, 0
    la   a1, buf
    li   a2, 200
    li   a7, 63
    ecall
    mv   a2, a0
    li   a0, 1
    la   a1, buf
    li   a7, 64
    ecall
    li   a0, -100
    la   a1, path
    li   a2, 0
    li   a7, 56
    ecall
    la   a1, buf
    li   a2, 200
    li   a7, 63
    ecall
    mv   a2, a0
    li   a0, 1
    la   a1, buf
    li   a7, 64
    ecall
    li   a0, 0
    li   a7, 93
    ecall
    .data
nl:   .byte 10
path: .asciz "/data/in.txt"
buf:  .space 256
"#;

/// The inspection of each kind of program: kind, ISA and the facts that
/// identify it (entry point and sections of an ELF file, the kernel of a
/// GPU file).
#[test]
fn the_wizard_inspects_each_kind() {
    use crate::wizard::{inspect_path, ImportKind};
    let fact = |ins: &crate::wizard::Inspection, k: &str| {
        ins.facts.iter().find(|f| f.0 == k).map(|f| f.1.clone()).unwrap_or_default()
    };
    let ins = inspect_path(&examples("bin/riscv/coremark"));
    assert_eq!((ins.kind, ins.ok()), (ImportKind::Elf, true));
    assert_eq!(fact(&ins, "Machine"), "RISC-V");
    assert!(fact(&ins, "Entry point").starts_with("0x"), "{:?}", ins.facts);
    assert!(fact(&ins, "Sections").contains(".text"), "{:?}", ins.facts);
    let ins = inspect_path(&examples("bin/x86/dhrystone"));
    assert_eq!(fact(&ins, "Machine"), "x86-64");
    assert!(fact(&ins, "Sections").contains(".text"));
    let ins = inspect_path(&examples("riscv/hello.s"));
    assert_eq!((ins.kind, ins.isa.as_str()), (ImportKind::Asm, "RISC-V"));
    for (rel, kind) in [
        ("gpu/saxpy.simt", ImportKind::Simt),
        ("gpu/opencl/vector_add.spv", ImportKind::Spirv),
        ("gpu/plans/serial.toml", ImportKind::Plan),
    ] {
        let ins = inspect_path(&examples(rel));
        assert_eq!(ins.kind, kind, "{rel}");
        assert!(ins.ok(), "{rel}: {:?}", ins.checks);
        assert!(!fact(&ins, "Kernel").is_empty(), "{rel}");
        assert!(kind.is_gpu());
    }
    let ins = inspect_path(&examples("legacy/traces/histtab_tid_0_ctr_0.csv"));
    assert_eq!((ins.kind, ins.ok()), (ImportKind::Trace, true));
    let ins = inspect_path(&examples("legacy/traces"));
    assert_eq!(ins.kind, ImportKind::Trace);
    // A checkpoint.
    let dir = scratch("ckpt-inspect");
    let p = dir.join("hello.ckpt");
    let prog = simpipe_core::sim::Program::RiscvAsm(std::fs::read_to_string(examples("riscv/hello.s")).unwrap());
    let (mut fe, syms) = prog.frontend(&["hello.s".to_string()], &[], false).unwrap();
    let c = simpipe_core::checkpoint::take_checkpoints(
        fe.as_mut(),
        &syms,
        &prog.meta(),
        &["hello.s".to_string()],
        &[simpipe_core::checkpoint::CkptAt::Insts(3)],
    )
    .unwrap();
    std::fs::write(&p, c[0].to_bytes()).unwrap();
    let ins = inspect_path(&p);
    assert_eq!((ins.kind, ins.ok(), ins.isa.as_str()), (ImportKind::Checkpoint, true, "RISC-V"));
    assert!(fact(&ins, "Taken after").starts_with('3'));
    // A broken checkpoint and an unknown binary.
    std::fs::write(dir.join("bad.ckpt"), b"SIMPCKPT\x00\x01").unwrap();
    assert!(!inspect_path(&dir.join("bad.ckpt")).ok());
    std::fs::remove_dir_all(&dir).ok();
}

/// A program read from a folder with a space and non-ASCII letters.
fn echo_program(dir: &Path) -> PathBuf {
    let p = dir.join("écho inputs.s");
    std::fs::write(&p, ECHO_ASM).unwrap();
    p
}

/// Run the wizard on `file` through Configure with every input set, then
/// Review and Run; returns the console text once the run ends.
fn import_echo(a: &mut App, ctx: &egui::Context, file: &Path, data: &Path) -> String {
    a.open_import();
    a.wizard.set_file(file);
    a.wizard.go(1, true);
    assert!(a.wizard.blocked().is_none(), "{:?}", a.wizard.inspection.as_ref().map(|i| &i.checks));
    a.wizard.next();
    assert_eq!(a.wizard.step, 2);
    a.wizard.name = "Echo inputs".into();
    a.wizard.description = "Prints its environment, then its input and a file.".into();
    a.wizard.args = "one \"two words\"".into();
    a.wizard.stdin = data.join("stdin.txt").display().to_string();
    a.wizard.env = "GREETING=hello wörld\nMODE=test".into();
    a.wizard.files = format!("/data={}", data.display());
    a.wizard.watchable = false;
    a.wizard.next();
    assert_eq!(a.wizard.step, 3);
    frame(a, ctx, vec![]);
    a.wizard_action(crate::wizard::WizardAction::Run);
    assert!(!a.wizard.open, "Run closes the wizard");
    until(a, ctx, |a| a.snap.as_ref().is_some_and(|s| s.done) || a.last_error.is_some());
    assert!(a.last_error.is_none(), "{:?}", a.last_error);
    frame(a, ctx, vec![]);
    a.console.text.clone()
}

fn echo_inputs(tag: &str) -> (PathBuf, PathBuf) {
    let dir = scratch(tag);
    let data = dir.join("data files");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(data.join("stdin.txt"), "from stdin\n").unwrap();
    std::fs::write(data.join("in.txt"), "from the file\n").unwrap();
    (dir, data)
}

/// The wizard passes the arguments, standard input, files and environment
/// to the program, saves it with a description and every setting, and the
/// saved program runs again with identical results.
#[test]
fn imports_pass_their_inputs_and_save_everything() {
    let (dir, data) = echo_inputs("import");
    let file = echo_program(&dir);
    let (mut a, ctx) = app();
    a.programs_dir = dir.join("store");
    let out = import_echo(&mut a, &ctx, &file, &data);
    assert!(out.contains("GREETING=hello wörld\n") && out.contains("MODE=test\n"), "{out}");
    assert!(out.contains("from stdin\n") && out.contains("from the file\n"), "{out}");
    assert_eq!(a.program_name, "Echo inputs");
    match &a.source {
        Some(crate::worker::Source::Program { args, .. }) => {
            assert_eq!(args, &["écho inputs.s", "one", "two words"]);
        }
        other => panic!("{other:?}"),
    }
    let stats1 = without_host(serde_json::from_str(&a.snap.as_ref().unwrap().stats.to_json()).unwrap());
    // The metadata.
    let metas = crate::programs::list_saved(&a.programs_dir);
    assert_eq!(metas.len(), 1);
    let (meta, p) = (&metas[0].0, metas[0].1.as_ref().unwrap());
    assert!(meta.to_string_lossy().ends_with("echo-inputs.simpipe.json"), "{}", meta.display());
    let v: Value = serde_json::from_str(&std::fs::read_to_string(meta).unwrap()).unwrap();
    for k in [
        "format",
        "name",
        "description",
        "kind",
        "isa",
        "program",
        "args",
        "stdin",
        "files",
        "env",
        "machine",
        "run",
        "created",
        "simpipe_version",
        "about",
        "stresses",
        "size",
        "inputs",
        "origin",
    ] {
        assert!(v.get(k).is_some(), "the metadata has `{k}`: {v:#}");
    }
    assert_eq!(v["format"], "simpipe-program/1");
    assert_eq!(v["kind"], "riscv-asm");
    assert_eq!(v["origin"], "Imported by you");
    assert_eq!(v["about"], v["description"]);
    assert_eq!(p.args, ["one", "two words"]);
    assert_eq!(p.env, ["GREETING=hello wörld", "MODE=test"]);
    assert_eq!(p.files[0].guest, "/data");
    assert_eq!(p.machine, "ooo-medium");
    assert!(p.program.copied && p.program.path.starts_with(&a.programs_dir));
    assert_eq!(p.program.original, simpipe_core::hostpath::canonicalize(&file).unwrap());
    assert_eq!(p.program.sha256, simpipe_core::meta::sha256_hex(ECHO_ASM.as_bytes()));
    // In the menu, with the description.
    let e = a.catalog.iter().find(|e| e.saved.as_deref() == Some(meta.as_path())).expect("in Your programs");
    assert_eq!((e.group, e.about.as_str()), (crate::catalog::Group::Mine, p.description.as_str()));
    assert!(e.fits(false) && !e.fits(true));
    // Run it again from the menu: the same settings, the same statistics.
    let (mut b, ctx_b) = app();
    b.programs_dir = a.programs_dir.clone();
    b.refresh_programs();
    let e = b.catalog.iter().find(|e| e.group == crate::catalog::Group::Mine).unwrap().clone();
    b.launch_entry(&e, true);
    until(&mut b, &ctx_b, |b| b.snap.as_ref().is_some_and(|s| s.done) || b.last_error.is_some());
    frame(&mut b, &ctx_b, vec![]);
    assert_eq!(b.console.text, out, "the same output");
    let stats2 = without_host(serde_json::from_str(&b.snap.as_ref().unwrap().stats.to_json()).unwrap());
    assert_eq!(stats1, stats2, "the same statistics");
    // The original file is never needed again: the copy runs.
    std::fs::remove_file(&file).unwrap();
    b.open_saved_program(meta, false);
    assert!(b.prog_ui.issue.is_none());
    std::fs::remove_dir_all(&dir).ok();
}

/// Edit the description, then remove the entry: the copy goes, the
/// original stays.
#[test]
fn saved_programs_edit_and_remove() {
    let (dir, data) = echo_inputs("edit");
    let file = echo_program(&dir);
    let (mut a, ctx) = app();
    a.programs_dir = dir.join("store");
    import_echo(&mut a, &ctx, &file, &data);
    let meta = crate::programs::list_saved(&a.programs_dir)[0].0.clone();
    a.set_saved_description(&meta, "  A new description.  ").unwrap();
    let p = crate::programs::load_saved(&meta).unwrap();
    assert_eq!((p.description.as_str(), p.about.as_str()), ("A new description.", "A new description."));
    assert!(a.catalog.iter().any(|e| e.about == "A new description."));
    // Edit in the wizard: the same entry is updated.
    a.edit_saved_in_wizard(&meta);
    assert!(a.wizard.open && a.wizard.step == 2);
    assert_eq!(a.wizard.args, "one \"two words\"");
    a.wizard.name = "Echo, renamed".into();
    a.wizard_apply(false);
    assert_eq!(crate::programs::list_saved(&a.programs_dir).len(), 1);
    assert_eq!(crate::programs::load_saved(&meta).unwrap().name, "Echo, renamed");
    let copy = crate::programs::load_saved(&meta).unwrap().program.path;
    assert!(copy.exists());
    // Remove, after the confirmation sheet.
    a.prog_ui.remove = Some((meta.clone(), "Echo".into()));
    a.remove_saved(&meta).unwrap();
    assert!(!meta.exists() && !copy.exists());
    assert!(file.exists(), "the original is never deleted");
    assert!(!a.catalog.iter().any(|e| e.group == crate::catalog::Group::Mine));
    std::fs::remove_dir_all(&dir).ok();
}

/// A missing or changed program file opens a sheet (never a crash); Locate
/// points the entry at a file again.
#[test]
fn missing_or_changed_files_offer_to_locate() {
    let (dir, data) = echo_inputs("missing");
    let file = echo_program(&dir);
    let (mut a, ctx) = app();
    a.programs_dir = dir.join("store");
    import_echo(&mut a, &ctx, &file, &data);
    let meta = crate::programs::list_saved(&a.programs_dir)[0].0.clone();
    let copy = crate::programs::load_saved(&meta).unwrap().program.path;
    std::fs::write(&copy, format!("{ECHO_ASM}\n# edited\n")).unwrap();
    a.open_saved_program(&meta, false);
    assert_eq!(a.prog_ui.issue.as_ref().map(|i| i.state.clone()), Some(crate::programs::FileState::Changed));
    a.prog_ui.issue = None;
    std::fs::remove_file(&copy).unwrap();
    a.open_saved_program(&meta, false);
    assert_eq!(a.prog_ui.issue.as_ref().map(|i| i.state.clone()), Some(crate::programs::FileState::Missing));
    // The sheet draws; Locate answers with the original.
    frame(&mut a, &ctx, vec![]);
    a.relocate_saved(&meta, &file).unwrap();
    a.prog_ui.issue = None;
    a.open_saved_program(&meta, false);
    assert!(a.prog_ui.issue.is_none());
    assert_eq!(a.program_name, "Echo inputs");
    std::fs::remove_dir_all(&dir).ok();
}

/// A program file larger than the copy limit (a large trace) is hashed on a
/// background thread when saved and when opened, never read whole on the
/// UI thread; a change is still noticed.
#[test]
fn large_program_files_are_hashed_in_the_background() {
    use crate::programs::{load_saved, FileState, COPY_LIMIT};
    let (dir, data) = echo_inputs("large");
    let file = echo_program(&dir);
    let (mut a, ctx) = app();
    a.programs_dir = dir.join("store");
    import_echo(&mut a, &ctx, &file, &data);
    let meta = crate::programs::list_saved(&a.programs_dir)[0].0.clone();
    // A sparse file just over the limit: no disk or memory to speak of.
    let big = dir.join("big.csv");
    let f = std::fs::File::create(&big).unwrap();
    f.set_len(COPY_LIMIT + 4096).unwrap();
    drop(f);
    let big = simpipe_core::hostpath::canonicalize(&big).unwrap();
    a.relocate_saved(&meta, &big).unwrap();
    let p = load_saved(&meta).unwrap();
    assert!(!p.program.copied && p.program.sha256.is_empty(), "saved at once, hash pending");
    assert!(a.prog_hash.is_some());
    until(&mut a, &ctx, |a| a.prog_hash.is_none());
    let want = simpipe_core::meta::sha256_file(&big, |_| true).unwrap();
    assert_eq!(load_saved(&meta).unwrap().program.sha256, want, "the hash is stored when ready");
    // Changed in place (same size): opening hashes in the background, then
    // shows the sheet.
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new().write(true).open(&big).unwrap();
        f.seek(SeekFrom::Start(COPY_LIMIT)).unwrap();
        f.write_all(b"x").unwrap();
    }
    a.open_saved_program(&meta, false);
    assert!(a.prog_hash.is_some() && a.prog_ui.issue.is_none());
    frame(&mut a, &ctx, vec![]); // the status bar shows the progress
    until(&mut a, &ctx, |a| a.prog_hash.is_none());
    assert_eq!(a.prog_ui.issue.as_ref().map(|i| i.state.clone()), Some(FileState::Changed));
    std::fs::remove_dir_all(&dir).ok();
}

/// Bad, foreign, newer and older metadata files.
#[test]
fn saved_program_files_of_every_vintage() {
    use crate::programs::{list_saved, load_saved};
    let dir = scratch("vintage");
    let w = |n: &str, t: &str| {
        let p = dir.join(n);
        std::fs::write(&p, t).unwrap();
        p
    };
    let prog = dir.join("hello copy.s");
    std::fs::copy(examples("riscv/hello.s"), &prog).unwrap();
    assert!(load_saved(&w("bad.simpipe.json", "{ not json")).unwrap_err().contains("not valid JSON"));
    assert!(load_saved(&w("arr.simpipe.json", "[1, 2]")).unwrap_err().contains("not a saved program"));
    assert!(load_saved(&w("other.simpipe.json", r#"{"format": "something/1"}"#))
        .unwrap_err()
        .contains("not a saved program"));
    let newer = w("newer.simpipe.json", r#"{"format": "simpipe-program/7", "name": "x"}"#);
    assert!(load_saved(&newer).unwrap_err().contains("newer simpipe"));
    let old = serde_json::json!({ "name": "Old hello", "kind": "riscv-asm", "path": prog });
    let old = w("old.simpipe.json", &old.to_string());
    let p = load_saved(&old).expect("an unversioned file reads");
    assert_eq!((p.name.as_str(), p.program.path.as_path()), ("Old hello", prog.as_path()));
    assert_eq!(p.format, "simpipe-program/1");
    // The list keeps going past the bad ones; the app shows the good one.
    assert_eq!(list_saved(&dir).iter().filter(|(_, r)| r.is_ok()).count(), 1);
    let (mut a, ctx) = app();
    a.programs_dir = dir.clone();
    a.refresh_programs();
    let e = a.catalog.iter().find(|e| e.title == "Old hello").expect("listed").clone();
    a.launch_entry(&e, false);
    until(&mut a, &ctx, |a| a.snap.is_some() || a.last_error.is_some());
    assert!(a.last_error.is_none());
    a.open_saved_program(&dir.join("bad.simpipe.json"), false);
    assert!(last_error(&a).contains("not valid JSON"));
    std::fs::remove_dir_all(&dir).ok();
}

/// GPU kernels import, save their launch and open again with it.
#[test]
fn gpu_imports_save_their_launch() {
    let dir = scratch("gpu-import");
    let k = dir.join("my saxpy.simt");
    std::fs::copy(examples("gpu/vector_add.simt"), &k).unwrap();
    let (mut a, ctx) = app();
    a.programs_dir = dir.join("store");
    a.mode = Mode::Gpu;
    a.open_import();
    assert!(a.wizard.gpu);
    answer(None);
    a.wizard_action(crate::wizard::WizardAction::Browse);
    assert_eq!(asked()[0].1.title.as_deref(), Some("Choose a GPU kernel to import"));
    a.wizard.set_file(&k);
    a.wizard.go(2, true);
    a.wizard.description = "Adds two vectors.".into();
    a.grid = [8, 1, 1];
    a.scalars = "2048".into();
    a.wizard_action(crate::wizard::WizardAction::LoadOnly);
    assert_eq!((a.mode, a.kernel_name.as_str()), (Mode::Gpu, "my saxpy.simt"));
    let metas = crate::programs::list_saved(&a.programs_dir);
    let p = metas[0].1.as_ref().unwrap();
    assert_eq!((p.kind.as_str(), p.machine.as_str()), ("simt", "edu-small"));
    let l = p.gpu.as_ref().expect("the launch");
    assert_eq!((l.grid.as_slice(), l.scalars.as_str()), (&[8, 1, 1][..], "2048"));
    let e = a.catalog.iter().find(|e| e.group == crate::catalog::Group::Mine).unwrap().clone();
    assert!(e.fits(true) && !e.fits(false));
    let (mut b, ctx_b) = app();
    b.programs_dir = a.programs_dir.clone();
    b.refresh_programs();
    b.launch_entry(&e, true);
    assert_eq!((b.mode, b.grid, b.scalars.as_str()), (Mode::Gpu, [8, 1, 1], "2048"));
    until(&mut b, &ctx_b, |b| b.gpu_result.is_some() && !b.gpu_busy);
    let _ = ctx;
    std::fs::remove_dir_all(&dir).ok();
}

/// Cancel (Esc) closes the wizard without loading anything; Back keeps the
/// choices; bad inputs block Next with the reason.
#[test]
fn the_wizard_cancels_goes_back_and_checks_inputs() {
    let (mut a, ctx) = app();
    let dir = scratch("wiz-nav");
    a.programs_dir = dir.join("store");
    a.open_import();
    a.wizard.set_file(&examples("riscv/hello.s"));
    a.wizard.go(2, true);
    a.wizard.args = "x".into();
    a.wizard.go(1, false);
    a.wizard.next();
    assert_eq!((a.wizard.step, a.wizard.args.as_str()), (2, "x"));
    a.wizard.env = "NOEQUALS".into();
    assert!(a.wizard.blocked().is_some());
    a.wizard.next();
    assert_eq!(a.wizard.step, 2, "Next waits for valid inputs");
    a.wizard.env.clear();
    a.wizard.files = "relative=/tmp".into();
    assert!(a.wizard.run_spec().unwrap_err().contains("must start with /"));
    a.wizard.files.clear();
    a.wizard.stdin = dir.join("absent.txt").display().to_string();
    assert!(a.wizard.run_spec().unwrap_err().contains("standard input"));
    a.wizard.stdin.clear();
    frame(&mut a, &ctx, vec![]);
    frame(&mut a, &ctx, key(Key::Escape, Modifiers::NONE));
    assert!(!a.wizard.open);
    assert!(a.source.is_none(), "nothing loaded");
    assert!(crate::programs::list_saved(&a.programs_dir).is_empty(), "nothing saved");
    std::fs::remove_dir_all(&dir).ok();
}

// ===================================================== the mode's programs

/// The PROGRAM menu and the Home tab list only the current mode's
/// programs, and switching modes changes them at once.
#[test]
fn the_menu_and_home_list_the_modes_programs() {
    let (mut a, ctx) = app();
    let gpu_isas = ["SIMT", "OpenCL", "SPIR-V", "plan"];
    for mode in [Mode::Cpu, Mode::Gpu, Mode::Cpu] {
        a.mode = mode;
        a.tab = Tab::Home;
        frame(&mut a, &ctx, vec![]);
        frame(&mut a, &ctx, vec![]);
        let cards: Vec<String> = a.marks.keys().filter(|k| k.starts_with("card:")).cloned().collect();
        assert!(!cards.is_empty());
        for c in &cards {
            let isa = c.rsplit(':').next().unwrap();
            assert_eq!(gpu_isas.contains(&isa), mode == Mode::Gpu, "{mode:?}: Home lists {c}");
        }
        // Open the menu.
        let at = a.marks["program"].center();
        frame(&mut a, &ctx, vec![Event::PointerMoved(at)]);
        let press = |pressed| Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        };
        frame(&mut a, &ctx, vec![press(true)]);
        frame(&mut a, &ctx, vec![press(false)]);
        frame(&mut a, &ctx, vec![]);
        let rows: Vec<String> = a.marks.keys().filter(|k| k.starts_with("prog:")).cloned().collect();
        assert!(!rows.is_empty(), "{mode:?}: the menu opened");
        for r in &rows {
            let isa = r.rsplit(':').next().unwrap();
            assert_eq!(gpu_isas.contains(&isa), mode == Mode::Gpu, "{mode:?}: the menu lists {r}");
        }
        frame(&mut a, &ctx, key(Key::Escape, Modifiers::NONE));
    }
}

// ================================================================ gem5 traces

/// A trace (a file or a directory) gives the app the same cycles and
/// instructions as `simpipe trace` and `simpipe legacy run` on the same
/// machine; a malformed CSV says what is wrong, in the app and in the
/// wizard.
#[test]
fn traces_match_the_cli() {
    let core_run = |cfg: SimConfig, path: &Path| {
        let mut sim = simpipe_core::sim::Simulation::from_trace_path(cfg, &path.to_string_lossy(), 0).unwrap();
        sim.run().unwrap()
    };
    let legacy = simpipe_core::legacy::to_config(&simpipe_core::legacy::Params::default()).unwrap();
    for (path, cfg) in [
        (examples("legacy/traces/histtab_tid_0_ctr_0.csv"), config::preset("simpipe-mt").unwrap()),
        (examples("legacy/traces"), config::preset("simpipe-mt").unwrap()),
        (examples("legacy/traces/histtab_tid_0_ctr_0.csv"), legacy.clone()),
    ] {
        let (mut a, ctx) = app();
        a.cfg_value = serde_json::to_value(crate::app::ui_cpu_defaults(cfg.clone())).unwrap();
        a.open_path(&path);
        until(&mut a, &ctx, |a| a.snap.is_some() || a.last_error.is_some());
        assert!(a.last_error.is_none(), "{}: {:?}", path.display(), a.last_error);
        a.toggle_run();
        until(&mut a, &ctx, |a| a.snap.as_ref().is_some_and(|s| s.done) || a.last_error.is_some());
        let got = &a.snap.as_ref().unwrap().stats;
        let want = core_run(cfg, &path);
        assert_eq!((got.cycles, got.insts), (want.cycles, want.insts), "{}", path.display());
        assert!(got.insts > 0);
    }
    // Malformed CSV files.
    let dir = scratch("bad-trace");
    for (name, text) in
        [("no header.csv", "0x10,0x13\n"), ("bad word.csv", "pc,m_inst\n0x1000,zzz\n"), ("empty.csv", "")]
    {
        let p = dir.join(name);
        std::fs::write(&p, text).unwrap();
        let ins = crate::wizard::inspect_path(&p);
        let (mut a, ctx) = app();
        a.open_path(&p);
        until(&mut a, &ctx, |a| a.snap.is_some() || a.last_error.is_some());
        let app_err = a.last_error.clone();
        let core_err = simpipe_core::sim::Simulation::from_trace_path(
            config::preset("simpipe-mt").unwrap(),
            &p.to_string_lossy(),
            0,
        )
        .err()
        .map(|e| e.to_string());
        // Where the engine refuses the file, the app shows its message and
        // the wizard does not offer Next.
        if let Some(e) = core_err {
            let shown = app_err.unwrap_or_else(|| panic!("{name}: the app loaded what the CLI refuses ({e})"));
            assert!(shown.contains(e.trim_start_matches("load error: ")), "{name}: {shown} / {e}");
            assert!(!ins.ok(), "{name}: the wizard lets it through");
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

// ========================================================= stale snapshots

/// Between sending a load and the worker seeing it, the worker keeps
/// sending snapshots of the previous program. They carry the previous
/// generation and are never shown: here the app's generation moves on
/// without telling the worker, which holds that window open.
#[test]
fn snapshots_of_an_earlier_program_are_never_shown() {
    let (mut a, ctx) = app();
    a.open_path(&examples("bin/x86/coremark"));
    a.set_speed(0);
    a.toggle_run();
    until(&mut a, &ctx, |a| a.snap.as_ref().is_some_and(|s| s.stats.cycles > 1000));
    // The window: the app has moved on, the worker has not.
    a.cpu_gen += 1;
    a.snap = None;
    let name = a.program_name.clone();
    let t0 = Instant::now();
    while t0.elapsed().as_millis() < 300 {
        frame(&mut a, &ctx, vec![]);
        assert!(a.snap.is_none(), "a snapshot of the earlier generation was shown");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(a.program_name, name);
    // Loads one after another while the first still runs: every snapshot
    // shown is the latest program's.
    let (mut b, ctx_b) = app();
    b.open_path(&examples("bin/x86/coremark"));
    b.set_speed(0);
    b.toggle_run();
    until(&mut b, &ctx_b, |b| b.snap.as_ref().is_some_and(|s| s.stats.cycles > 1000));
    for _ in 0..4 {
        b.open_path(&examples("riscv/dep_chain.s"));
        for _ in 0..40 {
            frame(&mut b, &ctx_b, vec![]);
            if let Some(s) = &b.snap {
                assert!(s.stats.isa.to_lowercase().contains("riscv"), "showed {}", s.stats.isa);
            }
            assert_eq!(b.program_name, "dep_chain.s");
        }
        b.open_path(&examples("bin/x86/coremark"));
        b.toggle_run();
        for _ in 0..40 {
            frame(&mut b, &ctx_b, vec![]);
            if let Some(s) = &b.snap {
                assert!(s.stats.isa.to_lowercase().contains("x86"), "showed {}", s.stats.isa);
            }
        }
    }
}

/// The worker stamps snapshots, load notices and errors with the
/// generation of the load they follow.
#[test]
fn worker_events_carry_their_generation() {
    use crate::worker::{Cmd, Event, Source};
    let h = crate::worker::spawn(|| {});
    let prog = |p: &str| Source::Program {
        prog: simpipe_core::sim::Program::from_file(&examples(p).to_string_lossy()).unwrap(),
        name: p.into(),
        args: vec![],
        io: Default::default(),
    };
    let cfg = || Box::new(config::preset("ooo-small").unwrap());
    h.tx.send(Cmd::Generation(1)).unwrap();
    h.tx.send(Cmd::Load { source: prog("bin/riscv/coremark"), cfg: cfg() }).unwrap();
    h.tx.send(Cmd::Run).unwrap();
    h.tx.send(Cmd::Generation(2)).unwrap();
    h.tx.send(Cmd::Load { source: prog("riscv/dep_chain.s"), cfg: cfg() }).unwrap();
    let t0 = Instant::now();
    let mut loaded = vec![];
    let mut last_gen = 0;
    while t0.elapsed().as_secs() < 20 {
        match h.rx.recv_timeout(std::time::Duration::from_millis(200)) {
            Ok(Event::Loaded { gen, name, .. }) => loaded.push((gen, name)),
            Ok(Event::Snapshot) => {
                if let Some(s) = h.snapshots.take() {
                    assert!(s.gen >= last_gen, "generations only grow");
                    last_gen = s.gen;
                }
            }
            Ok(_) => {}
            Err(_) if loaded.len() == 2 && last_gen == 2 => break,
            Err(_) => {}
        }
    }
    assert_eq!(loaded, vec![(1, "bin/riscv/coremark".to_string()), (2, "riscv/dep_chain.s".to_string())]);
    assert_eq!(last_gen, 2);
    // An error is stamped too.
    h.tx.send(Cmd::Generation(3)).unwrap();
    let bad = Source::Trace { path: "/no/such/trace.csv".into() };
    h.tx.send(Cmd::Load { source: bad, cfg: cfg() }).unwrap();
    let t0 = Instant::now();
    loop {
        assert!(t0.elapsed().as_secs() < 10, "no error event");
        if let Ok(Event::Error(gen, _)) = h.rx.recv_timeout(std::time::Duration::from_millis(200)) {
            assert_eq!(gen, 3);
            break;
        }
    }
}

/// Opening another kernel ends the running launch: its late snapshots and
/// its result are not shown as the new kernel's.
#[test]
fn a_new_kernel_never_shows_the_previous_launch() {
    let (mut a, ctx) = app();
    a.mode = Mode::Gpu;
    a.set_gpu_speed(crate::worker::GpuSpeed::StepByStep);
    a.set_gpu_chunk(50);
    a.launch_gpu();
    until(&mut a, &ctx, |a| a.gpu_result.is_some());
    assert!(a.gpu_busy, "the launch is still going");
    a.open_path(&examples("gpu/saxpy.simt"));
    assert!(!a.gpu_busy && a.gpu_result.is_none());
    // saxpy.simt declares two buffers and two scalars (`.params`).
    a.buffers.truncate(2);
    a.scalars = "4096 2.0".into();
    let t0 = Instant::now();
    while t0.elapsed().as_millis() < 1200 {
        frame(&mut a, &ctx, vec![]);
        assert!(a.gpu_result.is_none(), "the previous kernel's launch was shown");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    // The new kernel's own launch shows.
    a.set_gpu_speed(crate::worker::GpuSpeed::Max);
    a.launch_gpu();
    until(&mut a, &ctx, |a| a.gpu_result.is_some() && !a.gpu_busy);
    assert_eq!(a.gpu_result.as_ref().unwrap().stats.kernel, "saxpy");
}

/// The wizard's dry run reads the standard input, environment and files
/// set in Configure, as the real run does, and measures again in Review
/// when they changed.
#[test]
fn the_dry_run_uses_the_programs_inputs() {
    let (dir, data) = echo_inputs("dry");
    let file = echo_program(&dir);
    let (mut a, _ctx) = app();
    a.programs_dir = dir.join("store");
    a.open_import();
    a.wizard.set_file(&file);
    a.wizard.go(1, true);
    a.wizard.start_dry();
    let wait = |a: &App| {
        let t0 = Instant::now();
        while a.wizard.dry.as_ref().unwrap().snapshot().running {
            assert!(t0.elapsed().as_secs() < 20, "dry run timed out");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        a.wizard.dry.as_ref().unwrap().snapshot()
    };
    let first = wait(&a);
    assert!(!first.output.contains("from stdin"), "{first:?}");
    a.wizard.next();
    a.wizard.stdin = data.join("stdin.txt").display().to_string();
    a.wizard.env = "GREETING=hello".into();
    a.wizard.files = format!("/data={}", data.display());
    a.wizard.next();
    assert_eq!(a.wizard.step, 3);
    let second = wait(&a);
    assert!(second.ended, "{second:?}");
    for want in ["GREETING=hello", "from stdin", "from the file"] {
        assert!(second.output.contains(want), "dry-run output lacks {want}: {}", second.output);
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// Closing the app stops its background work promptly: a sweep of long
/// runs, a dry run and a running simulation; with nothing running it
/// costs nothing.
#[test]
fn closing_the_app_stops_background_work_promptly() {
    let (mut idle, ctx) = app();
    frame(&mut idle, &ctx, vec![]);
    let t0 = Instant::now();
    idle.shutdown();
    assert!(t0.elapsed().as_millis() < 500, "an idle shutdown took {:?}", t0.elapsed());

    let (mut app, ctx) = app();
    frame(&mut app, &ctx, vec![]);
    let long = ".text\n_start:\n  li t0, 0\n  li t1, 2000000000\n1:\n  addi t0, t0, 1\n  blt t0, t1, 1b\n  li a7, 93\n  ecall\n";
    let source = || crate::worker::Source::Program {
        prog: simpipe_core::sim::Program::RiscvAsm(long.into()),
        name: "long".into(),
        args: vec![],
        io: Default::default(),
    };
    app.sweep.values = "16, 32, 64, 128".into();
    app.sweep.max_insts = 0;
    app.sweep.start(config::preset("ooo-small").unwrap(), source());
    app.wizard.dry = Some(crate::wizard::start_dry_run(
        crate::wizard::ImportSource::Pasted(long.into()),
        crate::wizard::ImportKind::Asm,
        vec!["long.s".into()],
        Default::default(),
        || {},
    ));
    app.send(crate::worker::Cmd::Load { source: source(), cfg: Box::new(config::preset("ooo-small").unwrap()) });
    app.send(crate::worker::Cmd::Run);
    std::thread::sleep(std::time::Duration::from_millis(300));
    let t0 = Instant::now();
    app.shutdown();
    assert!(t0.elapsed().as_secs() < 3, "the shutdown took {:?}", t0.elapsed());
    while app.sweep.live_threads() > 0 {
        assert!(t0.elapsed().as_secs() < 10, "sweep threads still run");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let dry = app.wizard.dry.as_ref().unwrap();
    while dry.snapshot().running {
        assert!(t0.elapsed().as_secs() < 10, "the dry run still runs");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(dry.snapshot().cancelled || dry.snapshot().capped);
    // The worker has ended.
    while app.worker.tx.send(crate::worker::Cmd::Pause).is_ok() {
        assert!(t0.elapsed().as_secs() < 10, "the worker still runs");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

// ============================== starts, saved programs and catalog overrides
mod r4 {
    use super::*;
    use crate::app::Start;

    /// A saved GPU kernel opened from the menu (autorun) launches with its
    /// saved grid, not the grid the app had before.
    #[test]
    fn r4_saved_gpu_autorun_launches_with_saved_grid() {
        let dir = scratch("r4-gpu-saved");
        let k = dir.join("my vadd.simt");
        std::fs::copy(examples("gpu/vector_add.simt"), &k).unwrap();
        let (mut a, ctx) = app();
        a.programs_dir = dir.join("store");
        a.mode = Mode::Gpu;
        a.open_import();
        a.wizard.set_file(&k);
        a.wizard.go(2, true);
        a.grid = [8, 1, 1];
        a.scalars = "2048".into();
        a.wizard.save = true;
        a.wizard_action(crate::wizard::WizardAction::LoadOnly);
        let e = a.catalog.iter().find(|e| e.group == crate::catalog::Group::Mine).unwrap().clone();
        let (mut b, ctx_b) = app();
        b.programs_dir = a.programs_dir.clone();
        b.refresh_programs();
        assert_eq!(b.grid, [16, 1, 1], "the default grid before");
        b.launch_entry(&e, true);
        until(&mut b, &ctx_b, |b| b.gpu_result.is_some() && !b.gpu_busy);
        let launched = b.gpu_result.as_ref().unwrap().stats.grid;
        let _ = ctx;
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(b.grid, [8, 1, 1], "the panel shows the saved grid");
        assert_eq!(launched, [8, 1, 1], "the launch used the saved grid");
    }

    /// The hover card's "inputs" follows the arguments after an edit.
    #[test]
    fn r4_saved_inputs_follow_edited_args() {
        let (dir, data) = echo_inputs("r4-inputs");
        let file = echo_program(&dir);
        let (mut a, ctx) = app();
        a.programs_dir = dir.join("store");
        import_echo(&mut a, &ctx, &file, &data);
        let meta = crate::programs::list_saved(&a.programs_dir)[0].0.clone();
        a.edit_saved_in_wizard(&meta);
        a.wizard.args = "three".into();
        a.wizard_apply(false);
        let p = crate::programs::load_saved(&meta).unwrap();
        let e = a.catalog.iter().find(|e| e.saved.as_deref() == Some(meta.as_path())).unwrap().clone();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(p.args, ["three"]);
        assert!(!e.inputs.contains("two words"), "stale inputs on the hover card: {:?}", e.inputs);
    }

    fn python_unit() -> Value {
        serde_json::json!({
            "name": "mac", "slot": 0, "impl": "python:mymac:MacArray", "path": "/tmp/nowhere/mymac",
            "count": 1, "latency": 4, "pipelined": true, "interval": 1
        })
    }

    fn give_python_machine(a: &mut App) {
        let c = a.cfg_value.as_object_mut().unwrap();
        let custom = c.entry("custom").or_insert_with(|| serde_json::json!({}));
        custom.as_object_mut().unwrap().insert("units".into(), serde_json::json!([python_unit()]));
        a.cfg_dirty = true;
        assert!(a.py_machine());
        a.cpu_cfg().expect("a valid machine with a Python unit");
    }

    /// Run on a Python machine goes through the gate (mode on, trusted).
    #[test]
    fn r4_python_gate_toggle_run_refuses() {
        let (mut a, ctx) = app();
        a.load_demo(0);
        until(&mut a, &ctx, |a| a.snap.is_some());
        give_python_machine(&mut a);
        a.apply_config();
        a.toggle_run();
        assert!(!a.running, "toggle_run is gated");
    }

    /// Picking a program from the menu / Home with autorun must not skip the gate.
    #[test]
    fn r4_python_gate_launch_entry_bypass() {
        let (mut a, _ctx) = app();
        give_python_machine(&mut a);
        let e = a
            .catalog
            .iter()
            .find(|e| matches!(e.source, crate::catalog::EntrySource::Demo(_)) && !e.gpu)
            .unwrap()
            .clone();
        a.launch_entry(&e, true);
        assert!(!a.running, "launch_entry autorun skipped the Python gate (running = {})", a.running);
    }

    /// The wizard's Run must not skip the gate either.
    #[test]
    fn r4_python_gate_wizard_run_bypass() {
        let (mut a, ctx) = app();
        a.programs_dir = scratch("r4-wiz-py").join("store");
        give_python_machine(&mut a);
        a.open_import();
        a.wizard.set_file(&examples("riscv/hello.s"));
        a.wizard.preset = a.preset.clone();
        a.wizard.go(3, true);
        frame(&mut a, &ctx, vec![]);
        a.wizard_action(crate::wizard::WizardAction::Run);
        assert!(!a.running, "wizard Run skipped the Python gate");
    }

    /// A Parallel catalog entry's overrides stay for the next program.
    #[test]
    fn r4_catalog_overrides_leak_to_next_program() {
        let (mut a, ctx) = app();
        let par = a.catalog.iter().find(|e| !e.config.is_empty()).unwrap().clone();
        a.launch_entry(&par, false);
        until(&mut a, &ctx, |a| a.snap.is_some() || a.last_error.is_some());
        let other = a
            .catalog
            .iter()
            .find(|e| {
                e.config.is_empty()
                    && !e.gpu
                    && e.saved.is_none()
                    && matches!(e.source, crate::catalog::EntrySource::Demo(_))
            })
            .unwrap()
            .clone();
        a.launch_entry(&other, false);
        let cores = a.cpu_cfg().unwrap().cores;
        assert_eq!(cores, 1, "{} runs on {} cores after {}", other.title, cores, par.title);
    }

    /// S on a machine with Python components (stepping disabled in the UI).
    #[test]
    fn r4_step_key_on_python_machine_flips_running() {
        let (mut a, ctx) = app();
        a.load_demo(0);
        until(&mut a, &ctx, |a| a.snap.is_some());
        give_python_machine(&mut a);
        a.running = true; // a delegated run in progress
        a.tab = Tab::Dashboard;
        frame(&mut a, &ctx, key(Key::S, Modifiers::NONE));
        assert!(a.running, "S flipped the transport to Run during a delegated run");
    }

    /// After a GPU launch fails, the status bar must not read "GPU finished".
    #[test]
    fn r4_gpu_status_after_error() {
        let (mut a, ctx) = app();
        a.mode = Mode::Gpu;
        a.kernel_src = include_str!("../../../examples/gpu/vector_add.simt").to_string();
        // Too-large WG for the device: the launch should fail in the engine.
        a.block = [100_000, 1, 1];
        a.launch_gpu_with(true);
        until(&mut a, &ctx, |a| !a.gpu_busy);
        let errs = errors(&a);
        let (_, state) = a.state_for_test();
        assert!(errs.is_empty() || state != "GPU finished", "errors {errs:?} yet the status reads {state}");
    }

    /// "Import again..." on a saved program whose stored copy changed takes
    /// the file again (the sheet must not come back).
    #[test]
    fn r4_reimport_resolves_a_changed_copy() {
        let (dir, data) = echo_inputs("r4-reimport");
        let file = echo_program(&dir);
        let (mut a, ctx) = app();
        a.programs_dir = dir.join("store");
        import_echo(&mut a, &ctx, &file, &data);
        let meta = crate::programs::list_saved(&a.programs_dir)[0].0.clone();
        let copy = crate::programs::load_saved(&meta).unwrap().program.path;
        std::fs::write(&copy, format!("{ECHO_ASM}\n# edited\n")).unwrap();
        a.open_saved_program(&meta, false);
        let issue = a.prog_ui.issue.take().expect("the Changed sheet");
        // What the sheet's "Import again..." does, then Load only.
        let start = [&issue.prog.program.original, &issue.prog.program.path].into_iter().find(|p| p.exists()).cloned();
        a.wizard.open_fresh();
        a.wizard.set_file(start.as_ref().unwrap());
        a.wizard.go(2, true);
        a.wizard.editing = Some(issue.meta.clone());
        a.wizard.save = true;
        a.wizard.name = issue.prog.name.clone();
        a.wizard.stdin = data.join("stdin.txt").display().to_string();
        a.wizard.files = format!("/data={}", data.display());
        a.wizard_apply(false);
        let p = crate::programs::load_saved(&meta).unwrap();
        let state = crate::programs::file_state(&p);
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(state, crate::programs::FileState::Ok, "still {state:?} after Import again");
    }

    /// Every way a simulation starts goes through the one start path and
    /// its Python trust gate. On a machine with Python components that the
    /// gate refuses (Python mode off here, or the code not trusted), no
    /// way runs it: each is held back for the trust sheet, and the step
    /// ways do nothing, as the disabled Step controls. A GPU with Python
    /// components is refused by every GPU way (the app's GPU engine has no
    /// Python environment). Sweeps and comparisons run in the app's own
    /// engine, which cannot build a machine with Python components.
    #[test]
    fn every_start_passes_the_python_gate() {
        let dir = scratch("gate-every-start");
        let (mut a, ctx) = app();
        a.programs_dir = dir.join("store");
        // A saved CPU program (imported before the machine had Python).
        a.open_import();
        a.wizard.set_file(&examples("riscv/hello.s"));
        a.wizard.go(2, true);
        a.wizard.save = true;
        a.wizard_action(crate::wizard::WizardAction::LoadOnly);
        let saved = crate::programs::list_saved(&a.programs_dir)[0].0.clone();
        until(&mut a, &ctx, |a| a.snap.is_some());
        give_python_machine(&mut a);
        a.apply_config();
        let demo = a
            .catalog
            .iter()
            .find(|e| matches!(e.source, crate::catalog::EntrySource::Demo(_)) && !e.gpu)
            .unwrap()
            .clone();
        let with_args = a.catalog.iter().find(|e| !e.args.is_empty() && !e.gpu && e.config.is_empty()).cloned();
        let wizard = |a: &mut App, sampling: bool| {
            a.open_import();
            a.wizard.set_file(&examples("riscv/hello.s"));
            a.wizard.preset = a.preset.clone();
            a.wizard.sampling = sampling;
            a.wizard.go(3, true);
            a.wizard_action(crate::wizard::WizardAction::Run);
        };
        type Way = Box<dyn Fn(&mut App, &egui::Context)>;
        let mut runs: Vec<(&str, Way)> = vec![
            ("the Run button", Box::new(|a, _| a.toggle_run())),
            ("a scripted start", Box::new(|a, _| a.start_running())),
            ("Space", Box::new(|a, ctx| drop(frame(a, ctx, key(Key::Space, Modifiers::NONE))))),
            ("Cmd+R", Box::new(|a, ctx| drop(frame(a, ctx, key(Key::R, Modifiers::COMMAND))))),
            ("a menu or Home pick", Box::new(move |a, _| a.launch_entry(&demo, true))),
            ("a saved program", Box::new(move |a, _| a.open_saved_program(&saved, true))),
            ("the wizard's Run", Box::new(move |a, _| wizard(a, false))),
            ("the wizard's sampled run", Box::new(move |a, _| wizard(a, true))),
            (
                "the trust sheet's Run",
                Box::new(|a, _| {
                    a.pending_start = Some(Start::Run);
                    a.resume_start();
                }),
            ),
        ];
        if let Some(e) = with_args {
            runs.push(("a program with arguments", Box::new(move |a, _| a.launch_entry(&e, true))));
        }
        let steps: Vec<(&str, Way)> = vec![
            ("the Step button", Box::new(|a, _| a.step(1))),
            ("the step menu", Box::new(|a, _| a.step(1_000))),
            ("S", Box::new(|a, ctx| drop(frame(a, ctx, key(Key::S, Modifiers::NONE))))),
            ("Shift+S", Box::new(|a, ctx| drop(frame(a, ctx, key(Key::S, Modifiers::SHIFT))))),
        ];
        for (name, way) in runs.iter().chain(&steps) {
            a.mode = Mode::Cpu;
            a.tab = Tab::Dashboard;
            a.running = false;
            // A start the gate holds back replaces this (GPU launches are
            // never held back).
            let unset = Some(Start::GpuLaunch { run: true });
            a.pending_start = unset;
            a.py.untrusted = None;
            way(&mut a, &ctx);
            assert!(a.py_machine(), "{name}: the machine still has its Python unit");
            assert!(!a.running, "{name} started a run past the Python gate");
            let held = a.pending_start.take();
            if steps.iter().any(|(n, _)| n == name) {
                // Refused before the gate, as the disabled Step controls.
                assert_eq!(held, unset, "{name}");
            } else {
                assert!(held.is_some() && held != unset, "{name} skipped the gate");
            }
        }
        // GPU: every way to launch goes through the start path, and the
        // app's engine has no Python environment: a kernel that uses a
        // Python unit fails with the opt-in message instead of running it.
        let mut b = a;
        b.mode = Mode::Gpu;
        b.tab = Tab::Kernel;
        b.gpu_cfg_value["custom_units"] = serde_json::json!([{
            "name": "mac", "impl": "python:mymac:MacArray", "path": "/tmp/nowhere/mymac"
        }]);
        b.kernel_src = ".kernel x\nxop.mac r1, r0\nexit\n".into();
        b.assemble();
        b.grid = [1, 1, 1];
        b.block = [32, 1, 1];
        b.buffers.clear();
        b.scalars.clear();
        let gpu: Vec<(&str, Way)> = vec![
            ("Launch", Box::new(|a, _| a.launch_gpu())),
            ("the split button", Box::new(|a, _| a.gpu_toggle())),
            ("GPU Step", Box::new(|a, _| a.gpu_step())),
            ("restart", Box::new(|a, _| a.gpu_restart())),
            ("step to the first issue", Box::new(|a, _| a.gpu_step_to_first_issue())),
            ("Space", Box::new(|a, ctx| drop(frame(a, ctx, key(Key::Space, Modifiers::NONE))))),
            ("Cmd+Enter", Box::new(|a, ctx| drop(frame(a, ctx, key(Key::Enter, Modifiers::COMMAND))))),
            ("S", Box::new(|a, ctx| drop(frame(a, ctx, key(Key::S, Modifiers::NONE))))),
            ("R", Box::new(|a, ctx| drop(frame(a, ctx, key(Key::R, Modifiers::NONE))))),
        ];
        for (name, way) in &gpu {
            b.log.clear();
            way(&mut b, &ctx);
            assert!(b.gpu_busy, "{name} did not start a launch");
            if b.gpu_running {
                drop(frame(&mut b, &ctx, vec![]));
            } else {
                b.gpu_toggle();
            }
            until(&mut b, &ctx, |b| !b.gpu_busy);
            let errs = errors(&b);
            assert!(
                errs.iter().any(|m| m.contains("needs Python components")),
                "{name}: the Python unit did not fail with the opt-in message: {errs:?}"
            );
        }
        // Sweeps and comparisons: the in-app engine refuses such a machine.
        let cfg = b.cpu_cfg().unwrap();
        let src = crate::worker::Source::Program {
            prog: simpipe_core::sim::Program::RiscvAsm(std::fs::read_to_string(examples("riscv/hello.s")).unwrap()),
            name: "hello.s".into(),
            args: vec![],
            io: Default::default(),
        };
        assert!(src.build(cfg).is_err(), "the in-app engine built a machine with Python components");
        std::fs::remove_dir_all(&dir).ok();
    }
}

// ============================================================ layout widths

/// No tab or window runs past its right edge: every CPU and GPU tab, and
/// Settings, at the window sizes 1100x700, 1280x800 and 1600x900 and the
/// interface scales 0.9, 1.0 and 1.25 (as points: the window divided by
/// the scale), after a CPU run and a GPU launch have filled the views.
#[test]
fn no_view_overflows_its_width() {
    let (mut a, ctx) = app();
    // Debug builds name the widgets in the report.
    #[cfg(debug_assertions)]
    ctx.global_style_mut(|s| s.debug.show_interactive_widgets = true);
    a.load_demo(0);
    until(&mut a, &ctx, |a| a.snap.is_some());
    a.toggle_run();
    until(&mut a, &ctx, |a| a.snap.as_ref().is_some_and(|s| s.done));
    a.mode = Mode::Gpu;
    a.launch_gpu();
    until(&mut a, &ctx, |a| a.gpu_result.is_some() && !a.gpu_busy);
    let mut found = Vec::new();
    for (w, h) in [(1100.0, 700.0), (1280.0, 800.0), (1600.0, 900.0)] {
        for scale in [0.9f32, 1.0, 1.25] {
            let size = vec2(w / scale, h / scale);
            let views = Tab::CPU
                .iter()
                .map(|t| (Mode::Cpu, Some(*t)))
                .chain(Tab::GPU.iter().map(|t| (Mode::Gpu, Some(*t))))
                .chain([(Mode::Cpu, None)]);
            for (mode, tab) in views {
                a.mode = mode;
                a.session.settings_open = tab.is_none();
                a.tab = tab.unwrap_or(Tab::Dashboard);
                for _ in 0..4 {
                    frame_at(&mut a, &ctx, size, vec![]);
                }
                for o in crate::widgets::horizontal_overflows(&ctx) {
                    let view = tab.map_or("Settings".to_string(), |t| format!("{mode:?} {}", t.label()));
                    found.push(format!(
                        "{w}x{h} at {scale}: {view}: widget {:?} x {:.0}..{:.0}, y {:.0}..{:.0}, clipped at x {:.0}",
                        o.label.as_deref().unwrap_or(""),
                        o.rect.left(),
                        o.rect.right(),
                        o.rect.top(),
                        o.rect.bottom(),
                        o.visible.right()
                    ));
                }
            }
            a.session.settings_open = false;
        }
    }
    // The GPU views of a paused launch (the Cores tab inspects a CU's SGs).
    a.mode = Mode::Gpu;
    a.gpu_restart();
    a.set_gpu_chunk(400);
    a.gpu_step();
    until(&mut a, &ctx, |a| a.gpu_result.as_ref().is_some_and(|r| r.stats.cycles > 0) && !a.gpu_running);
    for (w, h) in [(1100.0, 700.0), (1280.0, 800.0), (1600.0, 900.0)] {
        for scale in [0.9f32, 1.0, 1.25] {
            let size = vec2(w / scale, h / scale);
            for tab in [Tab::GpuCores, Tab::GpuDashboard] {
                a.tab = tab;
                for _ in 0..6 {
                    frame_at(&mut a, &ctx, size, vec![]);
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                for o in crate::widgets::horizontal_overflows(&ctx) {
                    found.push(format!(
                        "{w}x{h} at {scale}: paused {}: widget {:?} x {:.0}..{:.0}, clipped at x {:.0}",
                        tab.label(),
                        o.label.as_deref().unwrap_or(""),
                        o.rect.left(),
                        o.rect.right(),
                        o.visible.right()
                    ));
                }
            }
        }
    }
    assert!(found.is_empty(), "{} overflows:\n{}", found.len(), found.join("\n"));
}
