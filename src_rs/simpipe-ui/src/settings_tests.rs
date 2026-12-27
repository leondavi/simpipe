//! Headless tests of the Settings window and of what each setting does:
//! the top bar's button and the shortcut, persistence and migration, the
//! search, resets, and the effect of each setting on the app. The Python
//! components flow runs against a fake backend (no thread, process,
//! network or file).

use eframe::egui::{self, vec2, Event, Key, Modifiers, PointerButton, Pos2, Vec2};
use simpipe_core::pymode::{self, FindError, PyModeState, Step, SystemPython};

use crate::app::{App, Level, Tab};
use crate::pyflow::{Failure, Packages};
use crate::pymode_ui::{Fake, Msg, Request, Sheet, SheetAction};
use crate::settings::{DigitGroups, GpuPace, Section, Settings, StepUnit};
use crate::settings_ui::Confirm;
use crate::workflow_tests::{app, frame_at, key, scratch};

const SIZE: Vec2 = vec2(1400.0, 860.0);

fn frame(a: &mut App, ctx: &egui::Context) {
    frame_at(a, ctx, SIZE, vec![]);
}

/// Frames until a dialog that just opened has its place (a modal is laid
/// out at its final position from its second frame).
fn settle(a: &mut App, ctx: &egui::Context) {
    for _ in 0..3 {
        frame(a, ctx);
    }
}

fn click(a: &mut App, ctx: &egui::Context, at: Pos2) {
    frame_at(a, ctx, SIZE, vec![Event::PointerMoved(at)]);
    let press =
        |pressed| Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE };
    frame_at(a, ctx, SIZE, vec![press(true)]);
    frame_at(a, ctx, SIZE, vec![press(false)]);
    frame(a, ctx);
}

#[test]
fn the_top_bar_button_opens_and_closes_settings() {
    let (mut a, ctx) = app();
    frame(&mut a, &ctx);
    frame(&mut a, &ctx);
    let gear = a.marks["settings"];
    let more = a.marks["more"];
    assert!(gear.right() <= more.left(), "Settings sits left of More");
    assert_eq!(gear.height(), more.height(), "the same height as the top bar's controls");
    assert!(!a.session.settings_open);
    click(&mut a, &ctx, gear.center());
    assert!(a.session.settings_open, "the button opens Settings");
    assert!(a.marks.contains_key("settings:appearance"), "the window shows its sections");
    // The close button closes it.
    let close = a.marks["settings:close"];
    click(&mut a, &ctx, close.center());
    assert!(!a.session.settings_open);
}

#[test]
fn the_shortcut_toggles_settings() {
    let (mut a, ctx) = app();
    frame(&mut a, &ctx);
    frame_at(&mut a, &ctx, SIZE, key(Key::Comma, Modifiers::COMMAND));
    frame(&mut a, &ctx);
    assert!(a.session.settings_open, "Cmd/Ctrl+, opens Settings");
    frame_at(&mut a, &ctx, SIZE, key(Key::Comma, Modifiers::COMMAND));
    frame(&mut a, &ctx);
    assert!(!a.session.settings_open, "and closes it");
    // The More menu's shortcuts entry opens the keyboard section.
    a.open_settings(Section::Keyboard);
    frame(&mut a, &ctx);
    assert!(a.marks.contains_key("setting:shortcuts"));
}

#[test]
fn every_section_renders_its_settings() {
    let (mut a, ctx) = app();
    a.session.settings_open = true;
    for s in Section::ALL {
        a.session.ui.section = s;
        frame(&mut a, &ctx);
        frame(&mut a, &ctx);
        for (sec, groups) in crate::settings_ui::LAYOUT {
            for (_, keys) in *groups {
                for k in *keys {
                    let shown = a.marks.contains_key(&format!("setting:{k}"));
                    if *sec == s {
                        assert!(shown, "{k} is shown in {s:?}");
                    }
                }
            }
        }
        a.marks.clear();
    }
}

#[test]
fn the_search_filters_settings() {
    let (mut a, ctx) = app();
    a.session.settings_open = true;
    a.session.ui.query = "zoom".into();
    frame(&mut a, &ctx);
    frame(&mut a, &ctx);
    assert!(a.marks.contains_key("setting:scale"));
    assert!(!a.marks.contains_key("setting:autorun"), "settings that do not match are hidden");
    a.marks.clear();
    // Across sections.
    a.session.ui.query = "folder".into();
    frame(&mut a, &ctx);
    for k in ["open_dir", "save_dir", "folders"] {
        assert!(a.marks.contains_key(&format!("setting:{k}")), "{k}");
    }
    assert!(!a.marks.contains_key("setting:scale"));
    // Picking a section clears the search.
    let nav = a.marks["settings:simulation"];
    click(&mut a, &ctx, nav.center());
    assert!(a.session.ui.query.is_empty());
    assert_eq!(a.session.ui.section, Section::Simulation);
}

#[test]
fn sections_and_everything_reset_after_a_confirmation() {
    let (mut a, ctx) = app();
    a.session.settings.console_font = 16.0;
    a.session.settings.reduced_motion = true;
    a.session.settings.autorun = false;
    a.session.settings_open = true;
    a.session.ui.section = Section::Appearance;
    settle(&mut a, &ctx);
    let r = a.marks["settings:reset_section"];
    click(&mut a, &ctx, r.center());
    assert_eq!(a.session.ui.confirm, Some(Confirm::Section(Section::Appearance)));
    assert_eq!(a.session.settings.console_font, 16.0, "nothing changes before the confirmation");
    let ok = a.marks["settings:confirm"];
    click(&mut a, &ctx, ok.center());
    assert_eq!(a.session.settings.console_font, 12.5);
    assert!(!a.session.settings.reduced_motion);
    assert!(!a.session.settings.autorun, "other sections are kept");
    // Everything, from Data and privacy.
    a.session.settings.python_components = true;
    a.session.ui.section = Section::Data;
    settle(&mut a, &ctx);
    let r = a.marks["settings:reset_all"];
    click(&mut a, &ctx, r.center());
    assert_eq!(a.session.ui.confirm, Some(Confirm::All));
    let ok = a.marks["settings:confirm"];
    click(&mut a, &ctx, ok.center());
    assert!(a.session.settings.autorun);
    assert!(a.session.settings.python_components, "Python mode is not a preference to reset");
}

#[test]
fn settings_take_effect() {
    let (mut a, ctx) = app();
    frame(&mut a, &ctx);
    let s = &mut a.session.settings;
    s.ui_scale = 1.25;
    s.console_font = 14.0;
    s.reduced_motion = true;
    s.digit_groups = DigitGroups::Space;
    s.console_lines = 20_000;
    s.events_max = 1_000;
    s.step_unit = StepUnit::Instructions;
    s.gpu_chunk = 100;
    s.gpu_pace = GpuPace::Watch;
    s.cpu_speed = Some(4);
    s.import_max_insts = 10_000_000;
    frame(&mut a, &ctx);
    frame(&mut a, &ctx);
    assert!((ctx.zoom_factor() - 1.25).abs() < 1e-4, "the scale applies");
    assert_eq!(a.console.font, 14.0);
    assert!(crate::theme::reduced_motion() && ctx.global_style().animation_time == 0.0);
    assert_eq!(crate::widgets::fmt_sep(1_234_567), "1\u{202F}234\u{202F}567");
    assert_eq!(a.console.buf.max_lines(), 20_000);
    assert_eq!(a.events.capacity(), 1_000);
    assert!(a.step_insts);
    assert_eq!(a.gpu_chunk, 100);
    assert_eq!(a.gpu_speed, GpuPace::Watch.speed());
    assert_eq!(a.speed_idx, 4);
    assert_eq!(a.wizard.max_insts, 10_000_000);
    // The top bar's own choice stands until the setting changes again.
    a.set_gpu_chunk(10);
    frame(&mut a, &ctx);
    assert_eq!(a.gpu_chunk, 10);
    // Back to the defaults.
    a.session.settings = Settings::default();
    frame(&mut a, &ctx);
    assert!(!crate::theme::reduced_motion() && ctx.global_style().animation_time > 0.0);
    assert_eq!(crate::widgets::fmt_sep(1_234_567), "1,234,567");
}

#[test]
fn console_and_event_caps_drop_the_oldest() {
    let (mut a, ctx) = app();
    for i in 0..3_000 {
        a.console.buf.push(&format!("line {i}\n"), crate::console::OutKind::Out, 0);
        a.log(Level::Info, format!("event {i}"));
    }
    a.session.settings.console_lines = 20_000;
    a.session.settings.events_max = 1_000;
    frame(&mut a, &ctx);
    assert_eq!(a.events.capacity(), 1_000);
    assert!(a.events.iter().count() <= 1_000);
    assert!(a.events.iter().last().unwrap().text.contains("event 2999"), "the newest stay");
}

#[test]
fn errors_open_the_events_tab_when_asked() {
    let (mut a, ctx) = app();
    frame(&mut a, &ctx);
    a.log(Level::Error, "first problem");
    assert_ne!(a.tab, Tab::Events, "off by default");
    a.session.settings.events_on_error = true;
    a.log(Level::Warn, "a warning");
    assert_ne!(a.tab, Tab::Events, "only errors");
    a.log(Level::Error, "second problem");
    assert_eq!(a.tab, Tab::Events);
}

#[test]
fn the_default_folders_start_the_dialogs() {
    let (mut a, ctx) = app();
    let open = scratch("open-dir");
    let save = scratch("save-dir");
    a.session.settings.open_dir = open.to_string_lossy().into_owned();
    a.session.settings.save_dir = save.to_string_lossy().into_owned();
    frame(&mut a, &ctx);
    crate::dialogs::testing::answer(None);
    crate::dialogs::testing::answer(None);
    crate::dialogs::testing::answer(None);
    let _ = crate::dialogs::FileDialog::new().pick_file();
    let _ = crate::dialogs::FileDialog::new().save_file();
    let _ = crate::dialogs::FileDialog::new().set_directory("/elsewhere").pick_file();
    let asked = crate::dialogs::testing::asked();
    assert_eq!(asked[0].1.directory.as_deref(), Some(open.as_path()));
    assert_eq!(asked[1].1.directory.as_deref(), Some(save.as_path()));
    assert_eq!(asked[2].1.directory.as_deref(), Some(std::path::Path::new("/elsewhere")), "a dialog's own folder wins");
    a.session.settings.open_dir.clear();
    frame(&mut a, &ctx);
    crate::dialogs::testing::answer(None);
    let _ = crate::dialogs::FileDialog::new().pick_file();
    assert_eq!(crate::dialogs::testing::asked()[0].1.directory, None);
}

#[test]
fn recent_files_keep_the_chosen_count() {
    let (mut a, ctx) = app();
    for i in 0..20 {
        a.note_recent(std::path::Path::new(&format!("/nonexistent/p{i}.elf")), crate::session::RecentKind::Program);
    }
    assert_eq!(a.session.recent.0.len(), 12);
    a.session.settings.recent_max = 5;
    frame(&mut a, &ctx);
    assert_eq!(a.session.recent.0.len(), 5);
    assert_eq!(a.session.recent.0[0].path, "/nonexistent/p19.elf");
}

#[test]
fn settings_persist_and_the_machines_at_start_apply() {
    let (mut a, ctx) = app();
    frame(&mut a, &ctx);
    a.session.settings.cpu_machine = "ooo-small".into();
    a.session.settings.gpu_machine = "research-medium".into();
    a.session.settings.console_lines = 50_000;
    a.session.settings.digit_groups = DigitGroups::None;
    a.set_preset("ooo-large");
    let text = serde_json::to_string(&a.saved_session()).unwrap();
    let saved = crate::session::parse(&text);
    assert_eq!(saved.settings, a.session.settings, "every setting round-trips");
    let (mut b, ctx2) = app();
    b.restore_saved(saved, &ctx2);
    b.apply_settings(&ctx2);
    assert_eq!(b.preset, "ooo-small", "the CPU machine at start wins over the last one");
    assert_eq!(b.gpu_preset, "research-medium");
    assert_eq!(b.console.buf.max_lines(), 50_000);
    // With "the last one used", the last machine comes back.
    a.session.settings.cpu_machine.clear();
    let saved = crate::session::parse(&serde_json::to_string(&a.saved_session()).unwrap());
    let (mut c, ctx3) = app();
    c.restore_saved(saved, &ctx3);
    assert_eq!(c.preset, "ooo-large");
    crate::widgets::set_digit_groups(DigitGroups::Comma);
}

#[test]
fn an_old_session_file_migrates() {
    // A v0.1.7 session: settings without a version, the keys of then.
    let old = r#"{"settings": {"ui_scale": 1.25, "reopen_last": false, "python_components": false,
        "python_path": ""}, "recent": [], "mode": "cpu", "preset": "ooo-small", "speed_idx": 3}"#;
    let s = crate::session::parse(old);
    assert_eq!(s.settings.version, crate::settings::VERSION);
    assert_eq!(s.settings.ui_scale, 1.25);
    assert!(!s.settings.reopen_last);
    assert_eq!(s.settings.console_lines, Settings::default().console_lines);
    let (mut a, ctx) = app();
    a.restore_saved(s, &ctx);
    assert_eq!((a.preset.as_str(), a.speed_idx), ("ooo-small", 3));
}

#[test]
fn forgetting_the_history_keeps_the_settings() {
    let (mut a, ctx) = app();
    a.note_recent(std::path::Path::new("/nonexistent/a.elf"), crate::session::RecentKind::Program);
    a.console.prefs.wrap = true;
    a.session.settings.autorun = false;
    a.session.settings_open = true;
    a.session.ui.confirm = Some(Confirm::History);
    settle(&mut a, &ctx);
    let ok = a.marks["settings:confirm"];
    click(&mut a, &ctx, ok.center());
    assert!(a.session.recent.0.is_empty() && a.session.last_program.is_none());
    assert!(!a.console.prefs.wrap);
    assert!(!a.session.settings.autorun);
}

// ------------------------------------------------------- Python components

fn fake_app() -> (App, egui::Context) {
    let (mut a, ctx) = app();
    a.py.fake = Some(Fake::default());
    (a, ctx)
}

fn send(a: &mut App, m: Msg) {
    a.py.fake.as_ref().unwrap().tx.as_ref().expect("a thread was started").send(m).unwrap();
    a.py_poll();
}

fn calls(a: &App) -> Vec<String> {
    a.py.fake.as_ref().unwrap().calls.iter().filter(|c| *c != "state").cloned().collect()
}

fn installed() -> PyModeState {
    PyModeState {
        enabled: true,
        env: "/fake/env".into(),
        simpipe_version: pymode::VERSION.into(),
        python_version: "3.12.8".into(),
        env_bytes: 61_000_000,
        ..Default::default()
    }
}

fn found() -> SystemPython {
    SystemPython { path: "/usr/bin/python3".into(), version: "3.12.8".into() }
}

/// Switch on, find Python, consent: the install is running.
fn start_install(a: &mut App, ctx: &egui::Context) {
    a.py_toggle(true, ctx);
    assert!(matches!(a.py.sheet, Some(Sheet::Searching)));
    assert!(a.py.working());
    send(a, Msg::Found(Ok(found())));
    assert!(matches!(a.py.sheet, Some(Sheet::Consent { .. })));
    a.py_sheet_action(ctx, SheetAction::Install(Request { python: Some(found().path), ..Default::default() }));
    assert!(matches!(a.py.sheet, Some(Sheet::Installing(_))));
}

#[test]
fn python_install_succeeds_step_by_step() {
    let (mut a, ctx) = fake_app();
    a.py.torch = true;
    start_install(&mut a, &ctx);
    assert_eq!(calls(&a), ["find", "install(torch=true, upgrade=false, wheel=None)"]);
    for s in [
        Step::FindPython,
        Step::CreateVenv,
        Step::Install { line: "  Downloading numpy-2.2.1.whl (5.1 MB)".into() },
        Step::InstallTorch { line: "Collecting torch".into() },
        Step::Verify,
    ] {
        send(&mut a, Msg::Step(s));
    }
    let Some(Sheet::Installing(p)) = &a.py.sheet else { panic!("installing") };
    assert_eq!(p.downloaded, 5_100_000);
    assert!(p.fraction() > 0.5);
    a.py.fake.as_mut().unwrap().state = installed();
    let pk = Packages { numpy: Some("2.2.1".into()), torch: Some("2.5.1".into()) };
    send(&mut a, Msg::Finished(Ok((installed(), pk.clone()))));
    assert!(matches!(&a.py.sheet, Some(Sheet::Installed { pkgs, .. }) if *pkgs == pk));
    assert!(a.session.settings.python_components, "the switch is on");
    assert!(!a.py.busy());
    let ev = a.events.iter().last().unwrap();
    assert!(ev.text.starts_with("Python components are on: Python 3.12.8, NumPy 2.2.1"));
    assert!(ev.text.contains("Downloading numpy"), "pip's output is in the event's details");
    // Try an example: the Python architecture becomes the machine.
    a.py_sheet_action(&ctx, SheetAction::TryExample);
    assert!(a.py.sheet.is_none() && !a.session.settings_open);
    assert_eq!(a.preset, "mac-soc-py");
}

#[test]
fn python_install_cancels_cleanly() {
    let (mut a, ctx) = fake_app();
    start_install(&mut a, &ctx);
    send(&mut a, Msg::Step(Step::FindPython));
    a.py_sheet_action(&ctx, SheetAction::Cancel);
    assert!(a.py.cancelling(), "the sheet says it is cancelling");
    send(&mut a, Msg::Finished(Err(pymode::CANCELLED.into())));
    assert!(matches!(a.py.sheet, Some(Sheet::Failed { failure: Failure::Cancelled, .. })));
    assert!(!a.session.settings.python_components);
    assert!(a.events.iter().last().unwrap().text.contains("cancelled"));
    assert!(a.events.iter().all(|e| e.level != Level::Error), "a cancel is not an error");
}

#[test]
fn python_install_failures_explain_their_cause_and_retry() {
    for (msg, want) in [
        ("pip could not install simpipe:\nNewConnectionError: Failed to establish a new connection", Failure::Network),
        ("pip could not install simpipe:\nProxyError('Cannot connect to proxy.')", Failure::Proxy),
        ("pip could not install simpipe:\nOSError: [Errno 28] No space left on device", Failure::Disk),
        ("no simpipe 0.1.8 wheels are published yet for this Python", Failure::NoWheels),
        ("the new environment does not import simpipe and NumPy", Failure::Other),
    ] {
        let (mut a, ctx) = fake_app();
        start_install(&mut a, &ctx);
        send(&mut a, Msg::Step(Step::CreateVenv));
        send(&mut a, Msg::Step(Step::Install { line: "Collecting simpipe".into() }));
        send(&mut a, Msg::Finished(Err(msg.into())));
        let Some(Sheet::Failed { failure, progress, .. }) = &a.py.sheet else { panic!("failed: {msg}") };
        assert_eq!(*failure, want, "{msg}");
        assert_eq!(progress.as_ref().unwrap().failed_at, Some(crate::pyflow::Phase::Install));
        let ev = a.events.iter().last().unwrap();
        assert_eq!(ev.level, Level::Error);
        assert!(ev.text.contains(want.title()) && ev.text.contains("Collecting simpipe"), "{}", ev.text);
        // Retry repeats the same install.
        a.py_sheet_action(&ctx, SheetAction::Retry(want));
        assert!(matches!(a.py.sheet, Some(Sheet::Installing(_))));
        let c = calls(&a);
        assert_eq!(c.iter().filter(|c| c.starts_with("install(")).count(), 2, "{c:?}");
    }
}

#[test]
fn no_python_offers_a_search_again() {
    let (mut a, ctx) = fake_app();
    a.py_toggle(true, &ctx);
    let e = FindError { candidates: vec![("python3".into(), "too old".into())], hints: vec![] };
    send(&mut a, Msg::Found(Err(e)));
    let Some(Sheet::Failed { failure, candidates, .. }) = &a.py.sheet else { panic!() };
    assert_eq!(*failure, Failure::NoPython);
    assert_eq!(candidates.len(), 1);
    a.py_sheet_action(&ctx, SheetAction::Retry(Failure::NoPython));
    assert!(matches!(a.py.sheet, Some(Sheet::Searching)));
    assert_eq!(calls(&a), ["find", "find"]);
    // Closing the search drops it.
    a.py_sheet_action(&ctx, SheetAction::Close);
    assert!(a.py.sheet.is_none() && !a.py.busy());
}

#[test]
fn python_switch_on_an_existing_environment_and_off_with_confirmation() {
    let (mut a, ctx) = fake_app();
    let mut s = installed();
    s.enabled = false;
    a.py.fake.as_mut().unwrap().state = s.clone();
    a.py.state = s;
    a.py_toggle(true, &ctx);
    assert!(a.py.sheet.is_none(), "no install: the environment is there");
    assert_eq!(calls(&a), ["switch-on"]);
    assert!(a.session.settings.python_components);
    // Off: asks first, then removes.
    a.py_toggle(false, &ctx);
    assert!(matches!(a.py.sheet, Some(Sheet::TurnOff { remove: true })));
    assert!(a.session.settings.python_components, "nothing changes before the confirmation");
    a.py_sheet_action(&ctx, SheetAction::Close);
    assert!(a.session.settings.python_components, "Cancel keeps it on");
    a.py_toggle(false, &ctx);
    a.py_sheet_action(&ctx, SheetAction::TurnOff(true));
    assert_eq!(calls(&a).last().unwrap(), "disable(remove=true)");
    assert!(!a.session.settings.python_components && a.py.state.env.is_empty());
}

#[test]
fn the_python_section_renders_each_state() {
    let (mut a, ctx) = fake_app();
    a.session.settings_open = true;
    a.session.ui.section = Section::Python;
    settle(&mut a, &ctx);
    assert!(a.marks.contains_key("python:switch"));
    // The switch starts the flow.
    let sw = a.marks["python:switch"];
    click(&mut a, &ctx, sw.center());
    assert!(matches!(a.py.sheet, Some(Sheet::Searching)));
    send(&mut a, Msg::Found(Ok(found())));
    settle(&mut a, &ctx);
    assert!(a.marks.contains_key("python:install") && a.marks.contains_key("python:torch"));
    let inst = a.marks["python:install"];
    click(&mut a, &ctx, inst.center());
    assert!(matches!(a.py.sheet, Some(Sheet::Installing(_))));
    frame(&mut a, &ctx);
    assert!(a.marks.contains_key("python:cancel"));
    send(&mut a, Msg::Finished(Err("pip could not install simpipe: Max retries exceeded".into())));
    frame(&mut a, &ctx);
    assert!(a.marks.contains_key("python:retry"));
}
