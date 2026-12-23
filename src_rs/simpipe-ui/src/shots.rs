//! Screenshot and demo-video modes (for documentation and the website).
//!
//! * `SIMPIPE_UI_SHOTS=<dir>`: loads CoreMark, runs it, captures every tab
//!   (CPU and GPU) to `<dir>/<nn>-<mode>-<tab>.png` and exits.
//! * `SIMPIPE_UI_VIDEO=<file.mp4>`: plays a scripted product tour with an
//!   animated cursor, pipes every frame into ffmpeg (30 fps, H.264) and exits.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

use eframe::egui::{self, pos2, vec2, Color32, Pos2, Rect, Shape, Stroke};

use crate::app::{App, Mode, Tab};

type Slot = Arc<Mutex<Option<Arc<egui::ColorImage>>>>;

fn save_png(path: &std::path::Path, img: &egui::ColorImage) {
    let [w, h] = img.resolution();
    let rgba: Vec<u8> = img.pixels().iter().flat_map(|c| c.to_array()).collect();
    if let Err(e) = image::save_buffer(path, &rgba, w as u32, h as u32, image::ColorType::Rgba8) {
        eprintln!("screenshot {}: {e}", path.display());
    } else {
        eprintln!("saved {}", path.display());
    }
}

// ------------------------------------------------------------- screenshots
enum Phase {
    Start,
    Warm(u32),
    Settle(u32),
    Waiting,
}

pub struct Shots {
    slot: Slot,
    dir: PathBuf,
    plan: Vec<(Mode, Tab)>,
    idx: usize,
    phase: Phase,
}

impl Shots {
    pub fn from_env() -> Option<Shots> {
        let dir = PathBuf::from(std::env::var_os("SIMPIPE_UI_SHOTS")?);
        std::fs::create_dir_all(&dir).ok()?;
        let mut plan: Vec<(Mode, Tab)> = vec![(Mode::Cpu, Tab::Home)];
        plan.extend(Tab::CPU.iter().filter(|t| **t != Tab::Home).map(|&t| (Mode::Cpu, t)));
        plan.extend(Tab::GPU.iter().filter(|t| !matches!(t, Tab::Console | Tab::Home)).map(|&t| (Mode::Gpu, t)));
        Some(Shots { slot: Default::default(), dir, plan, idx: 0, phase: Phase::Start })
    }
}

fn shot_name(i: usize, mode: Mode, tab: Tab) -> String {
    if tab == Tab::Home {
        return "00-home.png".into();
    }
    format!("{:02}-{}-{}.png", i, if mode == Mode::Cpu { "cpu" } else { "gpu" }, format!("{tab:?}").to_lowercase())
}

impl App {
    fn find_entry(&self, title: &str, isa: &str) -> Option<crate::catalog::Entry> {
        self.catalog.iter().find(|e| e.title == title && e.isa == isa).cloned()
    }

    fn load_showcase(&mut self) {
        let has_source = self.source.is_some();
        if !has_source {
            if let Some(e) = self.find_entry("CoreMark", "RISC-V") {
                self.launch_entry(&e, false);
            } else {
                self.load_demo(0);
            }
        }
        self.set_speed(0);
        self.start_running();
    }

    /// Drive screenshot mode; call once per frame.
    pub(crate) fn drive_shots(&mut self, ctx: &egui::Context) {
        let Some(mut s) = self.shots.take() else { return };
        ctx.request_repaint();
        let mut done = false;
        match s.phase {
            Phase::Start => {
                self.mode = Mode::Cpu;
                self.tab = Tab::Home;
                s.phase = Phase::Settle(30);
            }
            Phase::Warm(n) => {
                s.phase = if n == 0 { self.enter(&mut s) } else { Phase::Warm(n - 1) };
            }
            Phase::Settle(n) => {
                if n == 0 && !self.gpu_busy {
                    let slot = s.slot.clone();
                    let c2 = ctx.clone();
                    ctx.request_screenshot(move |img| {
                        *slot.lock().unwrap() = Some(img);
                        c2.request_repaint();
                    });
                    s.phase = Phase::Waiting;
                } else {
                    s.phase = Phase::Settle(n.saturating_sub(1));
                }
            }
            Phase::Waiting => {
                let img = s.slot.lock().unwrap().take();
                if let Some(img) = img {
                    let (mode, tab) = s.plan[s.idx];
                    save_png(&s.dir.join(shot_name(s.idx, mode, tab)), &img);
                    s.idx += 1;
                    if s.idx >= s.plan.len() {
                        done = true;
                    } else if s.idx == 1 {
                        // After the home shot: load the showcase program and let it run.
                        self.load_showcase();
                        s.phase = Phase::Warm(150);
                    } else {
                        s.phase = self.enter(&mut s);
                    }
                }
            }
        }
        if done {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        } else {
            self.shots = Some(s);
        }
    }

    fn enter(&mut self, s: &mut Shots) -> Phase {
        let (mode, tab) = s.plan[s.idx];
        if mode == Mode::Gpu && self.mode != Mode::Gpu {
            if self.running {
                self.toggle_run();
            }
            let gpu_demo = crate::demos::DEMOS.iter().position(|d| d.kind == crate::demos::DemoKind::Simt).unwrap_or(0);
            self.load_demo(gpu_demo);
            self.mode = Mode::Gpu;
            self.launch_gpu();
        }
        self.mode = mode;
        self.tab = tab;
        Phase::Settle(if tab == Tab::Pipeline { 40 } else { 24 })
    }
}

// ------------------------------------------------------------------- video
/// Scripted actions of the product tour, keyed by video time (seconds).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Act {
    MoveTo(&'static str),
    Click,
    OpenShowcase,
    Tab(Tab),
    Speed(u64),
    Hover(Option<usize>),
    Zoom(f32),
    Preset(&'static str),
    Gpu,
    Launch,
    EnsureRunning,
    End,
}

const SCRIPT: &[(f32, Act)] = &[
    (0.8, Act::MoveTo("card:CoreMark:RISC-V")),
    (3.0, Act::Click),
    (3.1, Act::OpenShowcase),
    (3.2, Act::Speed(150_000)),
    (11.0, Act::MoveTo("tab:Pipeline")),
    (12.2, Act::Click),
    (12.3, Act::Tab(Tab::Pipeline)),
    (12.3, Act::EnsureRunning),
    (12.3, Act::Speed(2_500)),
    (16.0, Act::Hover(Some(8))),
    (19.0, Act::Hover(None)),
    (20.0, Act::Zoom(24.0)),
    (24.0, Act::Zoom(16.0)),
    (26.0, Act::MoveTo("tab:Code")),
    (27.2, Act::Click),
    (27.3, Act::Tab(Tab::Code)),
    (27.3, Act::Speed(150_000)),
    (31.0, Act::MoveTo("tab:Memory")),
    (32.2, Act::Click),
    (32.3, Act::Tab(Tab::Memory)),
    (35.0, Act::MoveTo("preset")),
    (36.2, Act::Click),
    (36.3, Act::Preset("inorder-scalar")),
    (36.4, Act::Tab(Tab::Dashboard)),
    (36.5, Act::Speed(150_000)),
    (42.0, Act::MoveTo("mode:GPU")),
    (43.2, Act::Click),
    (43.3, Act::Gpu),
    (46.5, Act::MoveTo("launch")),
    (47.7, Act::Click),
    (47.8, Act::Launch),
    (49.0, Act::Tab(Tab::GpuDashboard)),
    (57.0, Act::End),
];

pub struct Video {
    out: PathBuf,
    slot: Slot,
    ffmpeg: Option<Child>,
    frames: u64,
    step: usize,
    cursor: Pos2,
    from: Pos2,
    target: Pos2,
    move_t0: f32,
    click_t: f32,
    pending: bool,
    size: [usize; 2],
}

impl Video {
    pub fn from_env() -> Option<Video> {
        let out = PathBuf::from(std::env::var_os("SIMPIPE_UI_VIDEO")?);
        if let Some(d) = out.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        Some(Video {
            out,
            slot: Default::default(),
            ffmpeg: None,
            frames: 0,
            step: 0,
            cursor: pos2(800.0, 450.0),
            from: pos2(800.0, 450.0),
            target: pos2(800.0, 450.0),
            move_t0: 0.0,
            click_t: -10.0,
            pending: false,
            size: [0, 0],
        })
    }

    fn t(&self) -> f32 {
        self.frames as f32 / 30.0
    }

    fn start_ffmpeg(&mut self, w: usize, h: usize) {
        let ff = if std::path::Path::new("/opt/homebrew/bin/ffmpeg").exists() {
            "/opt/homebrew/bin/ffmpeg"
        } else {
            "ffmpeg"
        };
        let child = Command::new(ff)
            .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba"])
            .args(["-s", &format!("{w}x{h}"), "-r", "30", "-i", "-"])
            .args(["-vf", "scale=1600:900:flags=lanczos", "-c:v", "libx264", "-preset", "slow", "-crf", "20"])
            .args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
            .arg(&self.out)
            .stdin(Stdio::piped())
            .spawn();
        match child {
            Ok(c) => self.ffmpeg = Some(c),
            Err(e) => eprintln!("cannot start ffmpeg: {e}"),
        }
        self.size = [w, h];
    }

    fn write(&mut self, img: &egui::ColorImage) {
        if self.ffmpeg.is_none() {
            self.start_ffmpeg(img.resolution()[0], img.resolution()[1]);
        }
        if img.resolution() != self.size {
            return;
        }
        if let Some(c) = self.ffmpeg.as_mut() {
            let raw: Vec<u8> = img.pixels().iter().flat_map(|p| p.to_array()).collect();
            if let Some(stdin) = c.stdin.as_mut() {
                let _ = stdin.write_all(&raw);
            }
        }
        self.frames += 1;
    }

    fn finish(&mut self) {
        if let Some(mut c) = self.ffmpeg.take() {
            drop(c.stdin.take());
            let _ = c.wait();
            eprintln!("video written to {} ({} frames)", self.out.display(), self.frames);
        }
    }
}

fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

impl App {
    /// Drive the scripted demo video; call once per frame.
    pub(crate) fn drive_video(&mut self, ctx: &egui::Context) {
        let Some(mut v) = self.video.take() else { return };
        ctx.request_repaint();
        // Collect the previous frame.
        let img = v.slot.lock().unwrap().take();
        if let Some(img) = img {
            v.write(&img);
            v.pending = false;
        }
        let t = v.t();
        // Run due script actions.
        let mut end = false;
        while v.step < SCRIPT.len() && SCRIPT[v.step].0 <= t {
            let act = SCRIPT[v.step].1;
            v.step += 1;
            match act {
                Act::MoveTo(name) => {
                    if let Some(r) = self.marks.get(name) {
                        v.from = v.cursor;
                        v.target = r.center();
                        v.move_t0 = t;
                    }
                }
                Act::Click => v.click_t = t,
                Act::OpenShowcase => {
                    if let Some(e) = self.find_entry("CoreMark", "RISC-V") {
                        self.launch_entry(&e, true);
                    } else {
                        self.load_demo(0);
                        self.start_running();
                    }
                    self.tab = Tab::Dashboard;
                }
                Act::Tab(tb) => self.tab = tb,
                Act::Speed(sp) => self.set_speed(sp),
                Act::Hover(h) => self.pipeline.demo_hover = h,
                Act::Zoom(px) => self.pipeline.px_per_cycle = px,
                Act::Preset(p) => {
                    self.set_preset(p);
                    self.start_running();
                }
                Act::Gpu => {
                    if self.running {
                        self.toggle_run();
                    }
                    let gi =
                        crate::demos::DEMOS.iter().position(|d| d.kind == crate::demos::DemoKind::Simt).unwrap_or(0);
                    self.load_demo(gi);
                    self.mode = Mode::Gpu;
                    self.tab = Tab::Kernel;
                }
                Act::Launch => self.launch_gpu(),
                Act::EnsureRunning => self.start_running(),
                Act::End => end = true,
            }
        }
        // Animate the cursor.
        let k = ease((t - v.move_t0) / 0.9);
        v.cursor = v.from + (v.target - v.from) * k;
        let layer = egui::LayerId::new(egui::Order::Tooltip, egui::Id::unique("demo_cursor"));
        let p = ctx.layer_painter(layer);
        let since = t - v.click_t;
        if (0.0..0.45).contains(&since) {
            let r = 6.0 + since * 60.0;
            let a = ((1.0 - since / 0.45) * 160.0) as u8;
            p.circle_stroke(v.cursor, r, Stroke::new(2.0, Color32::from_rgba_unmultiplied(0x6A, 0xA6, 0xFF, a)));
        }
        draw_cursor(&p, v.cursor);
        if end {
            v.finish();
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        // Request this frame.
        if !v.pending {
            let slot = v.slot.clone();
            ctx.request_screenshot(move |img| {
                *slot.lock().unwrap() = Some(img);
            });
            v.pending = true;
        }
        self.video = Some(v);
    }
}

fn draw_cursor(p: &egui::Painter, at: Pos2) {
    let q = |x: f32, y: f32| at + vec2(x, y);
    // The arrow is concave, so it is filled as two convex parts.
    let head = vec![q(0.0, 0.0), q(0.0, 17.0), q(12.2, 12.2)];
    let tail = vec![q(4.2, 13.2), q(7.2, 19.5), q(9.8, 18.3), q(6.9, 12.2)];
    for part in [&head, &tail] {
        let sh: Vec<Pos2> = part.iter().map(|v| *v + vec2(1.0, 1.5)).collect();
        p.add(Shape::convex_polygon(sh, Color32::from_black_alpha(80), Stroke::NONE));
    }
    p.add(Shape::convex_polygon(head, Color32::WHITE, Stroke::NONE));
    p.add(Shape::convex_polygon(tail, Color32::WHITE, Stroke::NONE));
    let outline =
        vec![q(0.0, 0.0), q(0.0, 17.0), q(4.2, 13.2), q(7.2, 19.5), q(9.8, 18.3), q(6.9, 12.2), q(12.2, 12.2)];
    p.add(Shape::closed_line(outline, Stroke::new(1.3, Color32::BLACK)));
}

/// Named widget rectangles recorded during layout (for scripted demos).
pub type Marks = HashMap<String, Rect>;
