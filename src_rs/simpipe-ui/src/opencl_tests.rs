//! Headless tests of OpenCL support in the app: the sheet for a `.cl`
//! kernel without a compiler, the install (success, then the kernel opens
//! and launches; cancel; each failure), "I'll install it myself" (Copy and
//! Check again), a compiler the user picks, the Settings switch (declined,
//! found automatically, off with confirmation) and the import wizard's
//! check. The backend is a fake (no thread, process, network or file).
//!
//! Opening a kernel compiles it with the real engine: where a compiler is
//! available (CI sets SIMPIPE_CLANG) the "no compiler" error is produced by
//! the engine's own message instead, and the kernel then really opens and
//! launches.

use std::path::PathBuf;

use eframe::egui::{self, vec2, Event, Modifiers, PointerButton, Pos2, Vec2};
use simpipe_core::gpu::opencl::{self, CompilerSource};
use simpipe_core::opencl_env::{self, Detected, OclState};
use simpipe_core::pymode::Step;

use crate::app::{App, Level, Mode};
use crate::opencl_ui::{OclAction, OclFake, OclMsg, OclSheet, Reopen};
use crate::pyflow::Failure;
use crate::settings::Section;
use crate::workflow_tests::{app, examples, frame_at};

const SIZE: Vec2 = vec2(1400.0, 860.0);

fn frame(a: &mut App, ctx: &egui::Context) {
    frame_at(a, ctx, SIZE, vec![]);
}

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

fn fake_app() -> (App, egui::Context) {
    let (mut a, ctx) = app();
    a.ocl.fake = Some(OclFake::default());
    (a, ctx)
}

fn send(a: &mut App, m: OclMsg) {
    a.ocl.fake.as_ref().unwrap().tx.as_ref().expect("a thread was started").send(m).unwrap();
    a.ocl_poll();
}

fn calls(a: &App) -> Vec<String> {
    a.ocl.fake.as_ref().unwrap().calls.clone()
}

fn installed() -> OclState {
    OclState {
        enabled: true,
        env: "/fake/opencl/env-0.17.1".into(),
        ziglang_version: opencl_env::ZIGLANG_VERSION.into(),
        python_version: "3.12.8".into(),
        env_bytes: 401_000_000,
        ..Default::default()
    }
}

fn kernel() -> PathBuf {
    examples("gpu/opencl/vector_add.cl")
}

/// Open the OpenCL example from File > Open. Without a compiler the engine
/// refuses it; with one, the same refusal is reported as the engine words it.
fn pick_kernel(a: &mut App) {
    if opencl::compiler_available() {
        a.ocl.reopen = Some(Reopen::Path(kernel()));
        let msg = format!("{}: assembler error: OpenCL: {}", kernel().display(), opencl_env::missing_message());
        a.report_issue(crate::launch_issue::explain(&msg));
    } else {
        a.open_path(&kernel());
    }
}

#[test]
fn a_kernel_without_a_compiler_shows_the_two_ways() {
    let (mut a, ctx) = fake_app();
    pick_kernel(&mut a);
    let Some(OclSheet::Needed { file }) = &a.ocl.sheet else { panic!("the OpenCL sheet") };
    assert_eq!(file, "vector_add.cl");
    assert!(a.launch_issue.is_none(), "no error sheet");
    let ev = a.events.iter().last().unwrap();
    assert_eq!(ev.level, Level::Warn, "a missing compiler is not an error");
    assert!(ev.text.contains("simpipe opencl enable"), "the event keeps both ways: {}", ev.text);
    settle(&mut a, &ctx);
    for m in ["opencl:install", "opencl:myself"] {
        assert!(a.marks.contains_key(m), "{m}");
    }
    let (inst, me) = (a.marks["opencl:install"], a.marks["opencl:myself"]);
    assert!(inst.left() > me.right(), "the primary action sits at the right, the quiet one at the left");
    // "Not now" (or Escape) leaves everything as it was.
    a.ocl_action(&ctx, OclAction::Close);
    assert!(a.ocl.sheet.is_none());
    assert!(calls(&a).is_empty());
}

#[test]
fn the_catalog_names_the_entry_in_the_sheet() {
    if opencl::compiler_available() {
        return;
    }
    let (mut a, _ctx) = fake_app();
    let e = a.catalog.iter().find(|e| e.gpu && e.isa == "OpenCL").cloned().expect("an OpenCL example");
    a.launch_entry(&e, true);
    let Some(OclSheet::Needed { file }) = &a.ocl.sheet else { panic!("the OpenCL sheet") };
    assert_eq!(*file, e.title);
    assert!(matches!(&a.ocl.reopen, Some(Reopen::Entry(x, true)) if x.title == e.title));
}

#[test]
fn installing_from_the_sheet_then_opens_and_launches_the_kernel() {
    let (mut a, ctx) = fake_app();
    pick_kernel(&mut a);
    a.ocl_action(&ctx, OclAction::Install);
    assert!(matches!(a.ocl.sheet, Some(OclSheet::Installing(_))));
    assert_eq!(calls(&a), ["install(upgrade=false)"]);
    for s in [
        Step::FindPython,
        Step::CreateVenv,
        Step::Install { line: "installing ziglang==0.17.1".into() },
        Step::Install { line: "  Downloading ziglang-0.17.1-py3-none-macosx_13_0_arm64.whl (100.4 MB)".into() },
        Step::Verify,
    ] {
        send(&mut a, OclMsg::Step(s));
    }
    let Some(OclSheet::Installing(p)) = &a.ocl.sheet else { panic!("installing") };
    assert!(p.opencl && p.downloaded == 100_400_000);
    assert_eq!(p.label(crate::pyflow::Phase::Install), "Install ziglang 0.17.1");
    a.ocl.fake.as_mut().unwrap().state = installed();
    send(&mut a, OclMsg::Finished(Ok(installed())));
    assert!(calls(&a).contains(&"reopen(vector_add.cl)".to_string()), "{:?}", calls(&a));
    assert!(a.ocl.on(), "the switch reads on");
    assert!(a.events.iter().any(|e| e.text.starts_with("OpenCL support is on: ziglang 0.17.1")));
    if opencl::compiler_available() {
        // The kernel really compiled and launched.
        assert!(a.ocl.sheet.is_none());
        assert_eq!(a.mode, Mode::Gpu);
        assert!(a.kernel.is_ok() && a.gpu_busy, "launched");
    } else {
        // No compiler on this host (the backend was faked): the open was
        // tried again, and the sheet is back rather than a dead end.
        assert!(matches!(a.ocl.sheet, Some(OclSheet::Needed { .. })));
    }
}

#[test]
fn doing_it_myself_shows_the_commands_with_copy() {
    let (mut a, ctx) = fake_app();
    pick_kernel(&mut a);
    a.ocl_action(&ctx, OclAction::Myself);
    assert!(matches!(a.ocl.sheet, Some(OclSheet::Myself { file: Some(_) })));
    settle(&mut a, &ctx);
    for m in ["opencl:copy-install", "opencl:copy-use", "opencl:check", "opencl:use"] {
        assert!(a.marks.contains_key(m), "{m}");
    }
    // Copy confirms with "Copied".
    let (install, _) = opencl_env::self_install_commands();
    let copy = a.marks["opencl:copy-install"];
    click(&mut a, &ctx, copy.center());
    assert!(a.ocl.copied_now(&install), "the command was copied");
    assert!(install.contains("ziglang==0.17.1"));
    let copied = a.marks["opencl:copy-install"];
    assert!(copied.width() > copy.width(), "the button now reads Copied");
    // Check again: not found yet, says so; found, opens the kernel.
    a.ocl_action(&ctx, OclAction::CheckAgain);
    send(&mut a, OclMsg::Detected(Err(opencl_env::missing_message())));
    assert!(a.ocl.note.as_deref().unwrap().contains("No compiler found yet"));
    assert!(matches!(a.ocl.sheet, Some(OclSheet::Myself { .. })));
    a.ocl_action(&ctx, OclAction::CheckAgain);
    let d = Detected {
        command: vec!["/home/you/.simpipe-opencl/bin/python".into(), "-m".into(), "ziglang".into(), "clang".into()],
        source: CompilerSource::Found,
        version: Some("0.17.1".into()),
        location: None,
        bytes: 0,
    };
    send(&mut a, OclMsg::Detected(Ok(d)));
    assert!(calls(&a).contains(&"reopen(vector_add.cl)".to_string()), "{:?}", calls(&a));
    // Back returns to the two ways.
    a.ocl.sheet = Some(OclSheet::Myself { file: Some("vector_add.cl".into()) });
    a.ocl_action(&ctx, OclAction::Back);
    assert!(matches!(a.ocl.sheet, Some(OclSheet::Needed { .. })));
}

#[test]
fn a_compiler_the_user_picks_is_checked_then_used() {
    let (mut a, ctx) = fake_app();
    pick_kernel(&mut a);
    a.ocl_action(&ctx, OclAction::Myself);
    a.ocl_action(&ctx, OclAction::UsePath("/opt/llvm/bin/clang".into()));
    assert!(calls(&a).last().unwrap().starts_with("use("));
    // Refused: the reason shows, the sheet stays.
    send(&mut a, OclMsg::Used(Err("`/opt/llvm/bin/clang` cannot compile OpenCL C to SPIR-V".into())));
    assert!(a.ocl.note.as_deref().unwrap().contains("cannot compile"));
    assert!(a.ocl.sheet.is_some());
    // Accepted: on, and the kernel opens.
    a.ocl_action(&ctx, OclAction::UsePath("/opt/llvm2/bin/clang".into()));
    let s = OclState { enabled: true, custom: vec!["/opt/llvm2/bin/clang".into()], ..Default::default() };
    a.ocl.fake.as_mut().unwrap().state = s.clone();
    send(&mut a, OclMsg::Used(Ok(s)));
    assert!(a.ocl.state.enabled && !a.ocl.state.custom.is_empty());
    assert!(calls(&a).contains(&"reopen(vector_add.cl)".to_string()));
}

#[test]
fn a_cancelled_install_leaves_nothing_and_is_not_an_error() {
    let (mut a, ctx) = fake_app();
    a.ocl_toggle(true);
    assert!(matches!(a.ocl.sheet, Some(OclSheet::Consent)));
    a.ocl_action(&ctx, OclAction::Install);
    send(&mut a, OclMsg::Step(Step::FindPython));
    a.ocl_action(&ctx, OclAction::Cancel);
    assert!(a.ocl.cancelling());
    send(&mut a, OclMsg::Finished(Err(opencl_env::CANCELLED.into())));
    assert!(matches!(a.ocl.sheet, Some(OclSheet::Failed { failure: Failure::Cancelled, .. })));
    assert!(!a.ocl.on());
    assert!(a.events.iter().all(|e| e.level != Level::Error));
}

#[test]
fn each_failure_explains_itself_and_offers_a_way_on() {
    for (msg, want) in [
        ("pip could not install ziglang:\nNewConnectionError: Failed to establish a new connection", Failure::Network),
        ("pip could not install ziglang:\nProxyError('Cannot connect to proxy.')", Failure::Proxy),
        ("pip could not install ziglang:\nOSError: [Errno 28] No space left on device", Failure::Disk),
        ("no ziglang 0.17.1 package is published for this platform (pip said: ...)", Failure::NoWheels),
        ("no usable Python 3.9 or newer (64-bit, with venv) was found", Failure::NoPython),
        ("ziglang's clang did not compile a test kernel", Failure::Other),
    ] {
        let (mut a, ctx) = fake_app();
        a.ocl_toggle(true);
        a.ocl_action(&ctx, OclAction::Install);
        send(&mut a, OclMsg::Step(Step::CreateVenv));
        send(&mut a, OclMsg::Step(Step::Install { line: "Collecting ziglang==0.17.1".into() }));
        send(&mut a, OclMsg::Finished(Err(msg.into())));
        let Some(OclSheet::Failed { failure, .. }) = &a.ocl.sheet else { panic!("failed: {msg}") };
        assert_eq!(*failure, want, "{msg}");
        assert!(!a.ocl.on(), "the switch stays off");
        assert_eq!(a.events.iter().last().unwrap().level, Level::Error);
        settle(&mut a, &ctx);
        assert!(a.marks.contains_key("opencl:retry") && a.marks.contains_key("opencl:use"), "{msg}");
        a.ocl_action(&ctx, OclAction::Retry);
        assert!(matches!(a.ocl.sheet, Some(OclSheet::Installing(_))));
        assert_eq!(calls(&a).iter().filter(|c| c.starts_with("install(")).count(), 2);
    }
}

#[test]
fn the_switch_declined_stays_off_with_the_notice() {
    let (mut a, ctx) = fake_app();
    a.session.settings_open = true;
    a.session.ui.section = Section::OpenCl;
    settle(&mut a, &ctx);
    assert_eq!(calls(&a), ["detect"]);
    send(&mut a, OclMsg::Detected(Err(opencl_env::missing_message())));
    settle(&mut a, &ctx);
    assert!(a.marks.contains_key("opencl:switch") && a.marks.contains_key("setting:opencl_env"));
    let sw = a.marks["opencl:switch"];
    click(&mut a, &ctx, sw.center());
    assert!(matches!(a.ocl.sheet, Some(OclSheet::Consent)));
    settle(&mut a, &ctx);
    assert!(a.marks.contains_key("opencl:install"));
    // Cancel: nothing installed, the switch stays off, and the notice says why.
    a.ocl_action(&ctx, OclAction::Close);
    settle(&mut a, &ctx);
    assert!(!a.ocl.on());
    assert!(!calls(&a).iter().any(|c| c.starts_with("install")));
    assert!(a.session.settings_open, "Settings stays open");
}

#[test]
fn a_compiler_found_automatically_reads_on_and_needs_nothing() {
    let (mut a, ctx) = fake_app();
    a.session.settings_open = true;
    a.session.ui.section = Section::OpenCl;
    settle(&mut a, &ctx);
    let d = Detected {
        command: vec!["python3".into(), "-m".into(), "ziglang".into(), "clang".into()],
        source: CompilerSource::Found,
        version: Some("0.17.1".into()),
        location: Some("/usr/lib/python3/site-packages/ziglang".into()),
        bytes: 401_000_000,
    };
    send(&mut a, OclMsg::Detected(Ok(d)));
    assert!(a.ocl.on() && a.ocl.found_automatically().is_some());
    let sw = a.marks["opencl:switch"];
    settle(&mut a, &ctx);
    click(&mut a, &ctx, sw.center());
    assert!(a.ocl.sheet.is_none(), "the switch is locked on: nothing to install or remove");
    // SIMPIPE_CLANG counts too.
    let d = Detected {
        command: vec!["/opt/clang".into()],
        source: CompilerSource::EnvVar,
        version: None,
        location: None,
        bytes: 0,
    };
    a.ocl.detected = Some(Ok(d));
    assert!(a.ocl.on());
}

#[test]
fn on_then_off_with_confirmation() {
    let (mut a, ctx) = fake_app();
    let mut s = installed();
    s.enabled = false;
    a.ocl.fake.as_mut().unwrap().state = s.clone();
    a.ocl.state = s;
    a.ocl_toggle(true);
    assert!(a.ocl.sheet.is_none(), "the environment is there: no install");
    assert_eq!(calls(&a), ["switch-on"]);
    assert!(a.ocl.on());
    a.ocl_toggle(false);
    assert!(matches!(a.ocl.sheet, Some(OclSheet::TurnOff { remove: true })));
    a.ocl_action(&ctx, OclAction::Close);
    assert!(a.ocl.on(), "Cancel keeps it on");
    a.ocl_toggle(false);
    a.ocl_action(&ctx, OclAction::TurnOff(true));
    assert_eq!(calls(&a).last().unwrap(), "disable(remove=true)");
    assert!(!a.ocl.on() && a.ocl.state.env.is_empty());
}

#[test]
fn the_settings_section_renders_each_state() {
    let (mut a, ctx) = fake_app();
    a.session.settings_open = true;
    a.session.ui.section = Section::OpenCl;
    settle(&mut a, &ctx);
    send(&mut a, OclMsg::Detected(Err(opencl_env::missing_message())));
    a.ocl_toggle(true);
    settle(&mut a, &ctx);
    let inst = a.marks["opencl:install"];
    click(&mut a, &ctx, inst.center());
    assert!(matches!(a.ocl.sheet, Some(OclSheet::Installing(_))));
    frame(&mut a, &ctx);
    assert!(a.marks.contains_key("opencl:cancel"));
    a.ocl.fake.as_mut().unwrap().state = installed();
    send(&mut a, OclMsg::Finished(Ok(installed())));
    assert!(matches!(a.ocl.sheet, Some(OclSheet::Installed { .. })), "from Settings: the success view");
    settle(&mut a, &ctx);
    assert!(a.marks.contains_key("opencl:try"));
    a.ocl_action(&ctx, OclAction::Close);
    settle(&mut a, &ctx);
    assert!(a.marks.contains_key("opencl:repair"), "the status offers Repair");
}

#[test]
fn the_wizard_offers_to_set_up_opencl() {
    if opencl::compiler_available() {
        return;
    }
    let ins = crate::wizard::inspect_path(&kernel());
    assert!(ins.checks.iter().any(|c| c.title == crate::wizard::OPENCL_NEEDED), "{:?}", ins.checks);
    let (mut a, ctx) = fake_app();
    a.wizard.open_fresh();
    a.wizard.set_file(&kernel());
    a.wizard.opencl_setup = true;
    frame(&mut a, &ctx);
    assert!(matches!(a.ocl.sheet, Some(OclSheet::Needed { .. })));
    assert!(matches!(a.ocl.reopen, Some(Reopen::Wizard)));
}
