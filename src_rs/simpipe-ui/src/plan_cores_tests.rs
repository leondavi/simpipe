//! The GPU tabs during a launch plan: the Cores tab shows the compute units
//! of the launch running (named in its header), what the plan does between
//! launches, and the last launch's final state at the end; Step advances
//! the plan and the view follows; the other GPU views follow the launch
//! shown.

use std::time::{Duration, Instant};

use eframe::egui::{self, vec2, Pos2, RawInput, Rect, Vec2};
use simpipe_core::gpu::stream::CommandState;

use crate::app::{App, Mode, Tab};
use crate::workflow_tests::{app, frame};

const SIZE: Vec2 = vec2(1600.0, 900.0);

/// One frame at `size`; every text it painted.
fn texts(a: &mut App, ctx: &egui::Context, size: Vec2) -> Vec<String> {
    let input = RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)), ..Default::default() };
    let mut f = eframe::Frame::_new_kittest();
    let mut out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
    out.textures_delta.clear();
    out.shapes
        .iter()
        .filter_map(|s| match &s.shape {
            egui::Shape::Text(t) => Some(t.galley.text().to_string()),
            _ => None,
        })
        .collect()
}

fn has(t: &[String], s: &str) -> bool {
    t.iter().any(|x| x.contains(s))
}

fn plan_cycle(a: &App) -> u64 {
    a.gpu_result.as_ref().and_then(|r| r.plan.as_ref()).map_or(0, |p| p.cycle)
}

/// Frames until `done` holds (60 s at most).
fn wait(a: &mut App, ctx: &egui::Context, done: impl Fn(&App) -> bool) {
    let t0 = Instant::now();
    while !done(a) {
        assert!(t0.elapsed() < Duration::from_secs(60), "timed out");
        frame(a, ctx, vec![]);
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Open catalog entry `key` (a plan, or a kernel that runs from its plan)
/// on the Cores tab.
fn open(key: &str) -> (App, egui::Context) {
    let (mut a, ctx) = app();
    let e = a.catalog.iter().find(|e| e.key == key).unwrap_or_else(|| panic!("{key} listed")).clone();
    a.mode = Mode::Gpu;
    a.launch_entry(&e, false);
    assert!(a.gpu_plan.is_some(), "{key} runs a plan");
    a.tab = Tab::GpuCores;
    (a, ctx)
}

/// What a stepped plan showed.
#[derive(Default, Debug)]
struct Seen {
    live: usize,
    between: usize,
    launches: Vec<usize>,
}

/// Check the Cores tab against the plan's state, as one frame shows it.
fn check_frame(a: &mut App, ctx: &egui::Context, seen: &mut Seen, key: &str) {
    let t = texts(a, ctx, SIZE);
    let r = a.gpu_result.as_ref().expect("a result");
    let view = r.plan.clone().expect("a plan view");
    assert!(!has(&t, "No launch yet") && !has(&t, "Starting the launch plan"), "{key}: {t:?}");
    assert!(has(&t, "LAUNCH PLAN") && t.contains(&view.name), "{key}: the plan bar");
    let running = view.running_launches();
    match view.focus(a.gpu_plan_sel) {
        Some(c) => {
            // The header names the launch shown, or between launches what
            // the plan is doing (with the launch shown below).
            let title = view.launch_title(c);
            match view.activity() {
                None => assert!(has(&t, &title), "{key}: header {title:?} in {t:?}"),
                Some(_) => {
                    let (i, n) = view.launch_pos(c).unwrap();
                    assert!(has(&t, &format!("launch {i} of {n} shown below")), "{key}: {t:?}");
                }
            }
            let snap = r.cores.as_ref().unwrap_or_else(|| panic!("{key}: the compute units of {title}"));
            assert_eq!(snap.kernel, view.name(c), "{key}: {title}");
            assert!(!snap.cus.is_empty());
            if running.contains(&c) {
                assert!(!snap.done, "{key}: {title} is live");
                assert!(has(&t, "LIVE") || has(&t, "PAUSED"), "{key}: a live pill");
                seen.live += 1;
            } else {
                // Its last live view by default, else its final state.
                assert!(snap.done, "{key}: {title} ended");
                let pill = if view.last_live_of(c).is_some() { "LAST LIVE" } else { "FINAL" };
                assert!(has(&t, pill), "{key}: {title} shows {pill}");
            }
            if !seen.launches.contains(&c) {
                seen.launches.push(c);
            }
        }
        None => assert!(has(&t, "Waiting for the first launch"), "{key}: {t:?}"),
    }
    if let Some(act) = view.activity() {
        assert!(running.is_empty());
        assert!(has(&t, &act.title), "{key}: the activity {act:?} in {t:?}");
        seen.between += 1;
    }
}

/// Step the plan paused, `chunk` cycles at a time, checking every step,
/// then run it to its end.
fn step_through(key: &str, chunk: u64, steps: usize) -> Seen {
    let (mut a, ctx) = open(key);
    a.set_gpu_speed(crate::worker::GpuSpeed::Max);
    a.set_gpu_chunk(chunk);
    let mut seen = Seen::default();
    for i in 0..steps {
        let before = plan_cycle(&a);
        a.gpu_step();
        wait(&mut a, &ctx, |a| !a.gpu_busy || (plan_cycle(a) > before && !a.gpu_running));
        if !a.gpu_busy {
            break;
        }
        assert!(!a.gpu_running, "{key}: paused after step {i}");
        check_frame(&mut a, &ctx, &mut seen, key);
    }
    // Run to the end: the last launch's final state.
    a.set_gpu_chunk(1 << 16);
    if a.gpu_busy {
        a.gpu_toggle();
    }
    wait(&mut a, &ctx, |a| !a.gpu_busy && a.gpu_result.is_some());
    assert!(a.launch_issue.is_none(), "{key}: {:?}", a.launch_issue);
    let view = a.gpu_result.as_ref().and_then(|r| r.plan.clone()).expect("the plan's result");
    assert!(view.done && view.states.iter().all(|s| *s == CommandState::Done));
    let last = view.launch_cmds().max_by_key(|&c| (view.timings[c].start, c)).unwrap();
    assert_eq!(view.focus(None), Some(last), "{key}: the last launch at the end");
    let t = texts(&mut a, &ctx, SIZE);
    assert!(has(&t, &view.launch_title(last)) && has(&t, "finished") && has(&t, "LAST LIVE"), "{key}: {t:?}");
    let snap = a.gpu_result.as_ref().unwrap().cores.clone().expect("the final compute units");
    assert!(snap.done && snap.kernel == view.name(last));
    // Every launch's final state is kept and can be picked.
    for c in view.launch_cmds() {
        assert!(view.cores_of(c).is_some_and(|s| s.done), "{key}: launch {c} kept");
        a.pick_plan_launch(Some(c));
        let t = texts(&mut a, &ctx, SIZE);
        assert!(has(&t, &view.launch_title(c)), "{key}: picked {c}");
        assert_eq!(a.gpu_result.as_ref().unwrap().cores.as_ref().unwrap().kernel, view.name(c));
        assert_eq!(a.gpu_result.as_ref().unwrap().stats.kernel, view.name(c), "the statistics follow");
    }
    a.pick_plan_launch(None);
    seen
}

#[test]
fn a_stepped_plan_shows_its_launches_in_the_cores_tab() {
    // (catalog entry, cycles per step, steps)
    for (key, chunk, steps) in [
        ("gpu/thirdparty/shoc/reduction.simt", 1500, 40),
        ("gpu/thirdparty/shoc/md.simt", 3000, 40),
        ("gpu/thirdparty/rodinia/lud.simt", 2500, 120),
        ("gpu/plans/overlap.toml", 1500, 60),
    ] {
        let seen = step_through(key, chunk, steps);
        assert!(seen.live > 0, "{key}: a launch seen live: {seen:?}");
        assert!(seen.between > 0, "{key}: the copies between launches shown: {seen:?}");
        if key.contains("lud") {
            assert!(seen.launches.len() >= 5, "{key}: the view follows the plan's launches: {seen:?}");
        }
    }
}

/// Step by step, running: the snapshots carry the running launch's compute
/// units at every step; Pause, then Step, advance the plan and the view.
#[test]
fn a_plan_running_step_by_step_updates_the_cores_tab() {
    let (mut a, ctx) = open("gpu/thirdparty/shoc/scan.simt");
    a.set_gpu_speed(crate::worker::GpuSpeed::Watch);
    a.set_gpu_chunk(1000);
    a.gpu_toggle();
    let mut seen = Seen::default();
    let mut cycles = vec![];
    let t0 = Instant::now();
    while seen.live < 6 {
        assert!(t0.elapsed() < Duration::from_secs(60), "timed out: {seen:?}");
        let before = plan_cycle(&a);
        wait(&mut a, &ctx, |a| plan_cycle(a) > before || !a.gpu_busy);
        assert!(a.gpu_busy, "the plan ended before 6 live views");
        check_frame(&mut a, &ctx, &mut seen, "scan");
        cycles.push(plan_cycle(&a));
    }
    assert!(cycles.windows(2).all(|w| w[0] < w[1]));
    // Pause, then Step: the plan and its Cores view advance.
    a.gpu_toggle();
    wait(&mut a, &ctx, |a| !a.gpu_running);
    let at = plan_cycle(&a);
    let cu_cycle = a.gpu_result.as_ref().unwrap().cores.as_ref().map(|c| c.cycle);
    a.gpu_step();
    wait(&mut a, &ctx, |a| plan_cycle(a) > at);
    check_frame(&mut a, &ctx, &mut seen, "scan");
    assert_ne!(a.gpu_result.as_ref().unwrap().cores.as_ref().map(|c| c.cycle), cu_cycle, "the view moved");
    // The other GPU views of the running launch.
    let view = a.gpu_result.as_ref().unwrap().plan.clone().unwrap();
    let focus = view.focus(None).unwrap();
    a.tab = Tab::GpuDashboard;
    let t = texts(&mut a, &ctx, SIZE);
    assert!(has(&t, "Follow the plan") && has(&t, &format!("Kernel {}", view.name(focus))), "dashboard: {t:?}");
    a.tab = Tab::Launch;
    let t = texts(&mut a, &ctx, SIZE);
    assert!(has(&t, "STATE") && has(&t, "done") && (has(&t, "queued") || has(&t, "running")), "launch tab: {t:?}");
    assert_eq!(a.gpu_first_issue_pending(), None, "a plan has no single first issue");
    a.gpu_restart();
}

/// Step the paused plan `chunk` cycles at a time until `f` holds for its
/// view (or the plan ends).
fn step_until(a: &mut App, ctx: &egui::Context, chunk: u64, f: impl Fn(&crate::worker::PlanView) -> bool) {
    a.set_gpu_chunk(chunk);
    for _ in 0..2000 {
        if a.gpu_result.as_ref().and_then(|r| r.plan.as_ref()).is_some_and(|p| f(p))
            || !a.gpu_busy && a.gpu_result.is_some()
        {
            return;
        }
        let before = plan_cycle(a);
        a.gpu_step();
        wait(a, ctx, |a| !a.gpu_busy || (plan_cycle(a) > before && !a.gpu_running));
    }
    panic!("the plan never reached the state");
}

/// The plan views (Cores with its plan bar, Dashboard, Launch, Kernel) fit
/// their width and never paint two texts over each other, before the first
/// launch, in the middle of one, between launches and at the end, at 1100x700,
/// 1280x800 and 1600x900 and the scales 0.9, 1.0 and 1.25.
#[test]
fn plan_views_fit_and_never_overlap() {
    let (mut a, ctx) = open("gpu/thirdparty/rodinia/lud.simt");
    a.set_gpu_speed(crate::worker::GpuSpeed::Max);
    let mut found = Vec::new();
    let mut check = |a: &mut App, state: &str| {
        for (w, h) in [(1100.0, 700.0), (1280.0, 800.0), (1600.0, 900.0)] {
            for scale in [0.9f32, 1.0, 1.25] {
                let size = vec2(w / scale, h / scale);
                for tab in [Tab::GpuCores, Tab::GpuDashboard, Tab::Launch, Tab::Kernel] {
                    a.tab = tab;
                    let mut shapes = Vec::new();
                    for _ in 0..4 {
                        let input =
                            RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)), ..Default::default() };
                        let mut f = eframe::Frame::_new_kittest();
                        let mut out = ctx.run_ui(input, |ui| eframe::App::ui(a, ui, &mut f));
                        out.textures_delta.clear();
                        shapes = out.shapes;
                    }
                    for o in crate::widgets::horizontal_overflows(&ctx) {
                        found.push(format!(
                            "{w}x{h} at {scale}: {state} {}: widget {:?} x {:.0}..{:.0} clipped at {:.0}",
                            tab.label(),
                            o.label,
                            o.rect.left(),
                            o.rect.right(),
                            o.visible.right()
                        ));
                    }
                    for o in crate::widgets::text_overlaps(&shapes) {
                        found.push(format!("{w}x{h} at {scale}: {state} {}: {:?} and {:?}", tab.label(), o.a, o.b));
                    }
                }
            }
        }
    };
    a.set_gpu_chunk(500);
    a.gpu_step();
    wait(&mut a, &ctx, |a| a.gpu_result.is_some() && !a.gpu_running);
    check(&mut a, "before the first launch");
    step_until(&mut a, &ctx, 1000, |p| p.running_launches().len() == 1 && p.focus(None).is_some_and(|c| c > 2));
    check(&mut a, "mid-launch");
    step_until(&mut a, &ctx, 1000, |p| p.next_launch().is_none() && p.activity().is_some());
    check(&mut a, "between launches");
    a.set_gpu_chunk(1 << 16);
    a.gpu_toggle();
    wait(&mut a, &ctx, |a| !a.gpu_busy);
    a.tab = Tab::GpuCores;
    check(&mut a, "finished");
    assert!(found.is_empty(), "{} problems:\n{}", found.len(), found.join("\n"));
}

/// What the plan views show, from the commands' states alone.
#[test]
fn the_launch_shown_and_the_activity_follow_the_commands() {
    use crate::worker::PlanView;
    use simpipe_core::gpu::stream::CommandTiming;
    let t = |kind: &str, label: &str, stream: u32, start: u64| CommandTiming {
        stream,
        kind: kind.into(),
        label: label.into(),
        start,
        bytes: 4096,
        ..Default::default()
    };
    let mut v = PlanView {
        timings: vec![
            t("upload", "0x0", 0, 0),
            t("launch", "a", 0, 0),
            t("launch", "b", 0, 0),
            t("download", "0x0", 0, 0),
        ],
        names: std::sync::Arc::new(vec!["data".into(), "ka".into(), "kb".into(), "out".into()]),
        ..Default::default()
    };
    use CommandState::{Done, Queued, Running};
    v.states = vec![Running, Queued, Queued, Queued];
    assert_eq!(v.focus(None), None);
    let a = v.activity().unwrap();
    assert_eq!((a.kind, a.title.as_str()), ("upload", "Copying buffers (stream 0)"));
    assert_eq!(a.detail, "Uploading data (4.0 KiB)  ·  next up: launch 1 of 2, a");
    v.states = vec![Done, Running, Queued, Queued];
    assert_eq!((v.focus(None), v.focus(Some(2)), v.activity()), (Some(1), Some(1), None), "a queued pick waits");
    assert_eq!(v.launch_title(1), "Launch 1 of 2: a", "launches go by their kernel's name");
    v.timings[2].start = 50;
    v.states = vec![Done, Done, Done, Running];
    assert_eq!((v.focus(None), v.focus(Some(1))), (Some(2), Some(1)));
    let a = v.activity().unwrap();
    assert_eq!((a.kind, a.detail.as_str()), ("download", "Downloading out (4.0 KiB)  ·  every launch has finished"));
    v.done = true;
    v.states = vec![Done; 4];
    assert_eq!((v.focus(None), v.activity()), (Some(2), None));
}

/// A launch shorter than one step still leaves a live view of its WGs and
/// SGs, which the Cores tab shows once it ended (the final state is
/// drained); the same for every launch of a plan run in long steps.
#[test]
fn launches_shorter_than_a_step_leave_a_live_view() {
    let (mut a, ctx) = app();
    a.mode = Mode::Gpu;
    a.tab = Tab::GpuCores;
    a.grid = [1, 1, 1];
    a.block = [64, 1, 1];
    a.set_gpu_speed(crate::worker::GpuSpeed::Max);
    a.set_gpu_chunk(1000);
    for run in [true, false] {
        // Run, or Step once: either way one step ends the launch.
        if run {
            a.launch_gpu();
        } else {
            a.gpu_step();
        }
        wait(&mut a, &ctx, |a| !a.gpu_busy && a.gpu_result.is_some());
        let r = a.gpu_result.as_ref().unwrap();
        assert!(r.stats.cycles < 1000, "the launch fits in one step: {} cycles", r.stats.cycles);
        let last = a.gpu_cores.last_live.clone().expect("a live view of the launch");
        assert!(last.cus.iter().any(|c| c.resident_wgs > 0) && !last.done);
        let t = texts(&mut a, &ctx, SIZE);
        assert!(has(&t, "LAST LIVE") && has(&t, "Last live view"), "shown by default: {t:?}");
        // The final state, on request.
        a.gpu_cores.show_final = true;
        let t = texts(&mut a, &ctx, SIZE);
        assert!(has(&t, "FINAL"), "{t:?}");
        a.gpu_cores.show_final = false;
    }
    // A plan in steps longer than the whole plan.
    let (mut a, ctx) = open("gpu/thirdparty/rodinia/lud.simt");
    a.set_gpu_speed(crate::worker::GpuSpeed::Max);
    a.set_gpu_chunk(1 << 20);
    a.gpu_step();
    wait(&mut a, &ctx, |a| !a.gpu_busy && a.gpu_result.is_some());
    let view = a.gpu_result.as_ref().unwrap().plan.clone().unwrap();
    for c in view.launch_cmds() {
        let l = view.last_live_of(c).unwrap_or_else(|| panic!("launch {c}: a live view"));
        assert!(l.cus.iter().any(|cu| cu.resident_wgs > 0) && l.kernel == view.name(c));
    }
    let t = texts(&mut a, &ctx, SIZE);
    assert!(has(&t, "LAST LIVE") && has(&t, &view.launch_title(view.focus(None).unwrap())), "{t:?}");
}
