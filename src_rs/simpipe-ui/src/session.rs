//! Session persistence and the Settings window.
//!
//! The app remembers, between runs, the machine configuration, the last
//! program, the interface scale and a list of recent files (eframe stores
//! them in its app-data folder; it also keeps the window size and panel
//! widths). Screenshot and video modes never read or write this state, so
//! they always start from the same defaults.

use std::path::{Path, PathBuf};

use eframe::egui::{self, vec2, Align2, Key, RichText};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use simpipe_core::config::{self, SimConfig};
use simpipe_core::gpu;

use crate::app::{ui_cpu_defaults, ui_gpu_defaults, App, Level, Mode, Tab};
use crate::theme;
use crate::widgets::{self, Icon, Kind};

/// Storage key of the session.
const KEY: &str = "simpipe.session";
/// Recent files kept.
pub const RECENT_MAX: usize = 12;
/// Interface scales offered (the zoom factor).
pub const SCALES: [f32; 8] = [0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0];
pub const SCALE_MIN: f32 = 0.75;
pub const SCALE_MAX: f32 = 2.0;

/// What a recent file is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecentKind {
    /// A program, trace or kernel (opened with the Program picker).
    Program,
    /// A machine configuration (JSON or TOML).
    Config,
    /// A statistics JSON (opened in the Compare tab).
    Results,
}

impl RecentKind {
    pub fn tag(self) -> &'static str {
        match self {
            RecentKind::Program => "program",
            RecentKind::Config => "config",
            RecentKind::Results => "results",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecentFile {
    pub path: String,
    pub kind: RecentKind,
}

/// Most recent first, without duplicates, at most [`RECENT_MAX`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Recent(pub Vec<RecentFile>);

impl Recent {
    /// Put a file at the top (moving it there if it is already listed).
    /// The path is stored absolute (without Windows' `\\?\` prefix), and
    /// an entry naming the same file is replaced, ignoring case on Windows.
    pub fn push(&mut self, path: &Path, kind: RecentKind) {
        let p = simpipe_core::hostpath::canonicalize(path)
            .unwrap_or_else(|_| path.to_path_buf())
            .to_string_lossy()
            .into_owned();
        self.0.retain(|r| !same_path(&r.path, &p, cfg!(windows)));
        self.0.insert(0, RecentFile { path: p, kind });
        self.0.truncate(RECENT_MAX);
    }

    pub fn remove(&mut self, path: &str) {
        self.0.retain(|r| r.path != path);
    }
}

/// Whether two stored paths name the same file: Windows paths ignore case
/// and accept either separator.
fn same_path(a: &str, b: &str, windows: bool) -> bool {
    if windows {
        let norm = |s: &str| s.replace('/', "\\").to_lowercase();
        norm(a) == norm(b)
    } else {
        a == b
    }
}

/// Preferences set in the Settings window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Interface scale (egui zoom factor), [`SCALE_MIN`]..=[`SCALE_MAX`].
    pub ui_scale: f32,
    /// Load the last program again at start (paused).
    pub reopen_last: bool,
    /// Python components (development mode); mirrors the Python-mode state
    /// file, which the CLI shares.
    pub python_components: bool,
    /// The system Python to set the environment up from (empty: search).
    pub python_path: String,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { ui_scale: 1.0, reopen_last: true, python_components: false, python_path: String::new() }
    }
}

/// Everything saved between runs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Saved {
    pub settings: Settings,
    pub recent: Recent,
    /// "cpu" or "gpu".
    pub mode: String,
    pub preset: String,
    /// The CPU configuration tree of the left panel.
    pub cfg: Option<Value>,
    pub gpu_preset: String,
    pub gpu_cfg: Option<Value>,
    /// The last program, trace or kernel opened from a file.
    pub last_program: Option<String>,
    pub speed_idx: Option<usize>,
}

/// Clamp a scale into the offered range (non-finite values reset to 100%).
pub fn clamp_scale(s: f32) -> f32 {
    if s.is_finite() {
        s.clamp(SCALE_MIN, SCALE_MAX)
    } else {
        1.0
    }
}

/// Parse a saved session field by field: a field that no longer reads
/// (another version, a hand edit) falls back to its default and the others
/// are kept; a recent file that does not read is dropped.
pub fn parse(text: &str) -> Saved {
    let mut s = Saved::default();
    let Ok(Value::Object(m)) = serde_json::from_str::<Value>(text) else { return s };
    fn field<T: serde::de::DeserializeOwned>(m: &serde_json::Map<String, Value>, k: &str, into: &mut T) {
        if let Some(v) = m.get(k).and_then(|v| serde_json::from_value(v.clone()).ok()) {
            *into = v;
        }
    }
    if let Some(Value::Object(st)) = m.get("settings") {
        field(st, "ui_scale", &mut s.settings.ui_scale);
        field(st, "reopen_last", &mut s.settings.reopen_last);
        field(st, "python_components", &mut s.settings.python_components);
        field(st, "python_path", &mut s.settings.python_path);
    }
    if let Some(Value::Array(r)) = m.get("recent") {
        s.recent.0 = r.iter().filter_map(|e| serde_json::from_value(e.clone()).ok()).collect();
    }
    field(&m, "mode", &mut s.mode);
    field(&m, "preset", &mut s.preset);
    field(&m, "cfg", &mut s.cfg);
    field(&m, "gpu_preset", &mut s.gpu_preset);
    field(&m, "gpu_cfg", &mut s.gpu_cfg);
    field(&m, "last_program", &mut s.last_program);
    field(&m, "speed_idx", &mut s.speed_idx);
    s.settings.ui_scale = clamp_scale(s.settings.ui_scale);
    s.recent.0.truncate(RECENT_MAX);
    s
}

/// Live session state of the app.
#[derive(Default)]
pub struct Session {
    pub settings: Settings,
    pub recent: Recent,
    pub last_program: Option<String>,
    /// Program to load again on the first frame (cleared when another
    /// program is opened first, e.g. from the command line).
    pub pending_reopen: Option<PathBuf>,
    /// Screenshot or video mode: nothing is read or written.
    pub capture: bool,
    pub settings_open: bool,
    /// The scale applied to the context last.
    applied_scale: Option<f32>,
    /// The minimum window size sent last (points).
    min_size: Option<egui::Vec2>,
}

/// The smallest content the layout is designed for, in points: the window's
/// minimum size grows with the interface scale to keep it (within the
/// monitor), and never goes below 1100 x 680 screen points.
pub const CONTENT_MIN: egui::Vec2 = egui::vec2(720.0, 460.0);

/// The minimum window size in points at interface scale `zoom` on a
/// monitor of `monitor` points.
pub fn min_window(zoom: f32, monitor: Option<egui::Vec2>) -> egui::Vec2 {
    let zoom = zoom.max(0.1);
    let want = egui::vec2((1100.0 / zoom).max(CONTENT_MIN.x), (680.0 / zoom).max(CONTENT_MIN.y));
    match monitor {
        Some(m) if m.x > 0.0 && m.y > 0.0 => want.min(m * 0.92),
        _ => want,
    }
}

/// Platform name of the command modifier, for shortcut hints.
pub fn cmd() -> &'static str {
    if cfg!(target_os = "macos") {
        "Cmd"
    } else {
        "Ctrl"
    }
}

/// A saved CPU configuration, validated and re-serialized, so keys added in
/// a later version appear (with their defaults) in the editor.
fn restored_cpu(v: serde_json::Value) -> Result<serde_json::Value, String> {
    let c = serde_json::from_value::<SimConfig>(v).map_err(|e| e.to_string())?;
    c.validate().map_err(|e| e.to_string())?;
    serde_json::to_value(&c).map_err(|e| e.to_string())
}

/// A saved GPU configuration, as [`restored_cpu`]; `None` if it no longer
/// parses or validates.
fn restored_gpu(v: serde_json::Value) -> Option<serde_json::Value> {
    let c = serde_json::from_value::<gpu::GpuConfig>(v).ok()?;
    c.validate().ok()?;
    serde_json::to_value(&c).ok()
}

/// A machine read from a configuration or architecture file.
pub(crate) enum MachineFile {
    Cpu(Box<SimConfig>),
    Gpu(Box<gpu::GpuConfig>),
}

/// The file name of `p`, for messages.
pub(crate) fn file_label(p: &Path) -> String {
    p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| p.display().to_string())
}

/// Read a CPU or GPU configuration file (`.toml` or `.json`, a full
/// configuration, a partial one over a `preset`, or an architecture file
/// with `[arch]` metadata) and validate it. Every problem is reported at
/// once, with the file named; nothing is loaded from a file with an error.
pub(crate) fn read_machine_file(p: &Path) -> Result<MachineFile, String> {
    let shown = p.display().to_string();
    if p.is_dir() {
        return Err(format!("{shown} is a folder, not a configuration file"));
    }
    let toml = simpipe_core::hostpath::has_extension(p, "toml");
    if !toml && !simpipe_core::hostpath::has_extension(p, "json") {
        return Err(format!("{shown}: configuration files end in .toml or .json"));
    }
    let text = simpipe_core::hostpath::read_input_string(p, simpipe_core::hostpath::MAX_TEXT_BYTES)
        .map_err(|e| format!("{shown}: {e}"))?;
    // The file is parsed here first, so a TOML file named .json (or the
    // reverse) gets a hint instead of a bare parser error.
    let tree = match simpipe_core::archlib::parse_text(&text, toml) {
        Ok(t) => t,
        Err(e) => {
            let other = simpipe_core::archlib::parse_text(&text, !toml).is_ok();
            let hint = match (other, toml) {
                (true, true) => " (the file is JSON: name it .json)",
                (true, false) => " (the file is TOML: name it .toml)",
                _ => "",
            };
            return Err(format!("{shown}: {e}{hint}"));
        }
    };
    let clean = |e: String| e.trim_start_matches("config error: ").to_string();
    let r = simpipe_core::archlib::resolve(&p.to_string_lossy()).map_err(clean)?;
    // A value of the wrong type is named by its key (serde only says what
    // it expected).
    let base = match r.kind {
        simpipe_core::archlib::ArchKind::Cpu => serde_json::to_value(SimConfig::default()).unwrap_or_default(),
        simpipe_core::archlib::ArchKind::Gpu => {
            gpu::preset("edu-small").and_then(|c| serde_json::to_value(c).ok()).unwrap_or_default()
        }
    };
    if let Some(m) = type_mismatch(&tree, &base, "") {
        return Err(format!("{shown}: {m}"));
    }
    match r.kind {
        simpipe_core::archlib::ArchKind::Cpu => {
            let c = simpipe_core::archlib::cpu_config(&r, "ooo-medium")
                .map_err(|e| format!("{shown}: {}", clean(e.to_string())))?;
            c.validate().map_err(|e| format!("{shown}: {}", clean(e.to_string())))?;
            Ok(MachineFile::Cpu(Box::new(c)))
        }
        simpipe_core::archlib::ArchKind::Gpu => {
            let c = simpipe_core::archlib::gpu_config(&r, "edu-small").map_err(|e| clean(e.to_string()))?;
            c.validate().map_err(|e| format!("{shown}: {}", clean(e.to_string())))?;
            Ok(MachineFile::Gpu(Box::new(c)))
        }
    }
}

/// The first value of `v` whose JSON type differs from the same key's in
/// `base` (numbers, booleans and strings; nulls and keys `base` lacks are
/// left to the configuration's own checks).
fn type_mismatch(v: &Value, base: &Value, at: &str) -> Option<String> {
    let (Value::Object(o), Value::Object(b)) = (v, base) else { return None };
    for (k, x) in o {
        let Some(y) = b.get(k) else { continue };
        let path = if at.is_empty() { k.clone() } else { format!("{at}.{k}") };
        let what = |v: &Value| match v {
            Value::Number(_) => Some("a number"),
            Value::Bool(_) => Some("true or false"),
            Value::String(_) => Some("a string"),
            _ => None,
        };
        match (x, y) {
            (Value::Object(_), Value::Object(_)) => {
                if let Some(m) = type_mismatch(x, y, &path) {
                    return Some(m);
                }
            }
            (Value::Null, _) | (_, Value::Null) => {}
            _ => {
                if let (Some(got), Some(want)) = (what(x), what(y)) {
                    if got != want {
                        return Some(format!("`{path}`: expected {want}, got {x}"));
                    }
                }
            }
        }
    }
    None
}

/// The path a configuration is saved to: `.toml` or `.json` as chosen,
/// else `.json` added (the format the file is written in).
pub(crate) fn config_save_path(p: &Path) -> PathBuf {
    let h = |e| simpipe_core::hostpath::has_extension(p, e);
    if h("toml") || h("json") {
        p.to_path_buf()
    } else {
        let mut s = p.as_os_str().to_os_string();
        s.push(".json");
        PathBuf::from(s)
    }
}

/// A shortcut hint such as "Cmd+R" (macOS) or "Ctrl+R".
pub fn sc(key: &str) -> String {
    format!("{}+{key}", cmd())
}

impl App {
    /// Restore the saved session (not in screenshot or video mode).
    pub(crate) fn restore_session(&mut self, storage: Option<&dyn eframe::Storage>, ctx: &egui::Context) {
        self.session.capture = self.shots.is_some() || self.video.is_some();
        if self.session.capture {
            // SIMPIPE_UI_SCALE=1.5 renders the captures at another interface
            // scale (layout checks).
            if let Some(z) = std::env::var("SIMPIPE_UI_SCALE").ok().and_then(|v| v.parse::<f32>().ok()) {
                self.session.settings.ui_scale = clamp_scale(z);
                ctx.set_zoom_factor(self.session.settings.ui_scale);
            }
            return;
        }
        let Some(text) = storage.and_then(|s| s.get_string(KEY)) else { return };
        let saved = parse(&text);
        self.session.settings = saved.settings.clone();
        self.session.recent = saved.recent.clone();
        ctx.set_zoom_factor(self.session.settings.ui_scale);
        self.session.applied_scale = Some(self.session.settings.ui_scale);
        if let (Some(c), true) = (config::preset(&saved.preset), !saved.preset.is_empty()) {
            self.preset = saved.preset.clone();
            self.cfg_editor.defaults = serde_json::to_value(&c).unwrap_or_default();
            self.cfg_value = serde_json::to_value(ui_cpu_defaults(c)).unwrap_or_default();
        } else if !saved.preset.is_empty() && !self.set_machine(&saved.preset) {
            // An architecture that is gone: the default machine instead.
            self.toast(Level::Warn, format!("architecture {} is no longer available; using ooo-medium", saved.preset));
        }
        // A saved configuration that no longer parses (a newer or older
        // version) is dropped for the preset's.
        if let Some(v) = saved.cfg {
            match restored_cpu(v) {
                Ok(v) => self.cfg_value = v,
                Err(e) => self.log(Level::Warn, format!("saved configuration not restored: {e}")),
            }
        }
        if let (Some(c), true) = (gpu::preset(&saved.gpu_preset), !saved.gpu_preset.is_empty()) {
            self.gpu_preset = saved.gpu_preset.clone();
            self.gpu_editor.defaults = serde_json::to_value(&c).unwrap_or_default();
            self.gpu_cfg_value = serde_json::to_value(ui_gpu_defaults(c)).unwrap_or_default();
        }
        if let Some(v) = saved.gpu_cfg.and_then(restored_gpu) {
            self.gpu_cfg_value = v;
        }
        if let Some(i) = saved.speed_idx.filter(|i| *i < crate::app::SPEEDS.len()) {
            self.speed_idx = i;
        }
        if saved.mode == "gpu" {
            self.mode = Mode::Gpu;
        }
        self.session.last_program = saved.last_program.clone();
        if self.session.settings.reopen_last {
            self.session.pending_reopen = saved.last_program.map(PathBuf::from).filter(|p| p.exists());
        }
    }

    /// The state to save.
    pub(crate) fn saved_session(&self) -> Saved {
        Saved {
            settings: self.session.settings.clone(),
            recent: self.session.recent.clone(),
            mode: if self.mode == Mode::Gpu { "gpu" } else { "cpu" }.into(),
            preset: self.preset.clone(),
            cfg: Some(self.cfg_value.clone()),
            gpu_preset: self.gpu_preset.clone(),
            gpu_cfg: Some(self.gpu_cfg_value.clone()),
            last_program: self.session.last_program.clone(),
            speed_idx: Some(self.speed_idx),
        }
    }

    pub(crate) fn save_session(&mut self, storage: &mut dyn eframe::Storage) {
        if self.session.capture {
            return;
        }
        if let Ok(t) = serde_json::to_string(&self.saved_session()) {
            storage.set_string(KEY, t);
        }
    }

    /// Remember a file in the Recent list (and as the last program).
    pub(crate) fn note_recent(&mut self, path: &Path, kind: RecentKind) {
        self.session.recent.push(path, kind);
        if kind == RecentKind::Program {
            self.session.pending_reopen = None;
            self.session.last_program = self.session.recent.0.first().map(|r| r.path.clone());
        }
    }

    /// Per-frame session work: reopen the last program, keep the scale in
    /// range and in step with keyboard zoom (Cmd+Plus / Cmd+Minus / Cmd+0).
    pub(crate) fn session_frame(&mut self, ctx: &egui::Context) {
        if let Some(p) = self.session.pending_reopen.take() {
            let (tab, mode) = (self.tab, self.mode);
            self.open_path(&p);
            // Start where the user left: on Home, with the program ready.
            if tab == Tab::Home {
                self.tab = Tab::Home;
                self.mode = mode;
            }
        }
        if self.session.capture {
            return;
        }
        // The minimum window size follows the scale.
        let min = min_window(ctx.zoom_factor(), ctx.input(|i| i.viewport().monitor_size));
        if self.session.min_size.is_none_or(|m| (m - min).length() > 0.5) {
            self.session.min_size = Some(min);
            ctx.send_viewport_cmd(egui::ViewportCommand::MinInnerSize(min));
        }
        let z = ctx.zoom_factor();
        let want = self.session.settings.ui_scale;
        if self.session.applied_scale != Some(want) {
            ctx.set_zoom_factor(want);
            self.session.applied_scale = Some(want);
        } else if (z - want).abs() > 1e-4 {
            // Changed with the keyboard: adopt it, within range.
            let c = clamp_scale(z);
            self.session.settings.ui_scale = c;
            self.session.applied_scale = Some(c);
            if (c - z).abs() > 1e-4 {
                ctx.set_zoom_factor(c);
            }
        }
    }

    /// Open a file from the Recent list.
    pub(crate) fn open_recent(&mut self, r: &RecentFile) {
        let p = PathBuf::from(&r.path);
        if !p.exists() {
            self.toast(Level::Warn, format!("{} no longer exists", r.path));
            self.session.recent.remove(&r.path);
            return;
        }
        match r.kind {
            RecentKind::Program => self.open_path(&p),
            RecentKind::Config => self.load_config_path(&p),
            RecentKind::Results => self.compare_load_file(&p, None),
        }
    }

    /// Load a CPU configuration file into the left panel (applied with
    /// Apply & reset).
    pub(crate) fn load_config_path(&mut self, p: &Path) {
        match read_machine_file(p) {
            Ok(MachineFile::Cpu(c)) => {
                self.cfg_value = serde_json::to_value(ui_cpu_defaults(*c)).unwrap_or_default();
                self.cfg_dirty = true;
                self.cfg_error = None;
                self.arch_file = Some(p.to_path_buf());
                self.mode = Mode::Cpu;
                self.note_recent(p, RecentKind::Config);
                self.log(Level::Info, format!("loaded configuration {}; apply to use it", p.display()));
                self.toast(Level::Info, format!("Loaded {}: Apply & reset to use it", file_label(p)));
            }
            Ok(MachineFile::Gpu(c)) => {
                self.gpu_cfg_value = serde_json::to_value(ui_gpu_defaults(*c)).unwrap_or_default();
                self.mode = Mode::Gpu;
                self.note_recent(p, RecentKind::Config);
                self.log(Level::Info, format!("loaded GPU configuration {}", p.display()));
                self.toast(Level::Info, format!("Loaded GPU configuration {}", file_label(p)));
            }
            // The file by its name: the message stays short enough to read.
            Err(e) => {
                let short = e.replace(&p.display().to_string(), &file_label(p));
                self.log(Level::Error, format!("configuration not loaded: {short}"))
            }
        }
    }

    /// The Recent files menu (inside the More menu).
    pub(crate) fn recent_menu(&mut self, ui: &mut egui::Ui) {
        let mut open = None;
        let mut clear = false;
        ui.menu_button("Recent files", |ui| {
            ui.set_min_width(340.0);
            if self.session.recent.0.is_empty() {
                ui.label(theme::hint("No recent files yet."));
            }
            for r in &self.session.recent.0 {
                let p = Path::new(&r.path);
                let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or(r.path.clone());
                let exists = p.exists();
                let b = egui::Button::new(RichText::new(name).color(if exists { theme::TEXT } else { theme::TEXT_3 }))
                    .shortcut_text(RichText::new(r.kind.tag()).size(11.0).color(theme::TEXT_3));
                let resp = ui
                    .add_enabled(exists, b)
                    .on_hover_text(&r.path)
                    .on_disabled_hover_text(format!("{} (not found)", r.path));
                if resp.clicked() {
                    open = Some(r.clone());
                    ui.close();
                }
            }
            if !self.session.recent.0.is_empty() {
                ui.separator();
                if ui.button("Clear recent files").clicked() {
                    clear = true;
                    ui.close();
                }
            }
        });
        if let Some(r) = open {
            self.open_recent(&r);
        }
        if clear {
            self.session.recent.0.clear();
        }
    }

    /// The Settings window: interface scale, session options and the
    /// keyboard reference.
    pub(crate) fn settings_window(&mut self, ctx: &egui::Context) {
        if !self.session.settings_open {
            // Read the Python-mode state again next time Settings opens.
            self.py.refreshed = false;
            return;
        }
        let mut open = true;
        let mut reset = false;
        let room = (ctx.content_rect().height() - 110.0).max(200.0);
        egui::Window::new(RichText::new("Settings").family(theme::semibold()).size(15.0).color(theme::TEXT))
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_width(600.0)
            // Below the top bar; in short windows (or at a large scale) the
            // content scrolls.
            .max_height(room)
            .min_height(room.min(780.0))
            .vscroll(true)
            .anchor(Align2::CENTER_TOP, vec2(0.0, 64.0))
            .frame(crate::theme::dialog_frame())
            .show(ctx, |ui| {
                // Narrow windows (or a large scale): as wide as there is room.
                ui.set_width(600.0f32.min(ctx.content_rect().width() - 80.0).max(280.0));
                ui.label(theme::caption("Interface scale"));
                let cur = self.session.settings.ui_scale;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    for s in SCALES {
                        let sel = (s - cur).abs() < 0.005;
                        let label = format!("{:.0}%", s * 100.0);
                        let r = ui.add(egui::Button::selectable(sel, RichText::new(label).family(theme::semibold())));
                        if r.clicked() {
                            self.session.settings.ui_scale = s;
                        }
                    }
                });
                let mut pct = cur * 100.0;
                ui.spacing_mut().slider_width = 320.0;
                let slider = egui::Slider::new(&mut pct, SCALE_MIN * 100.0..=SCALE_MAX * 100.0)
                    .step_by(5.0)
                    .fixed_decimals(0)
                    .suffix("%")
                    .text("scale");
                // Apply on release, so the slider does not move under the pointer.
                let r = ui.add(slider);
                if r.drag_stopped() || (r.changed() && !r.dragged()) {
                    self.session.settings.ui_scale = clamp_scale(pct / 100.0);
                }
                ui.label(theme::hint(format!(
                    "Everything scales, text included. Keyboard: {} / {} / {} (zoom in, out, reset).",
                    sc("Plus"),
                    sc("Minus"),
                    sc("0")
                )));
                ui.add_space(10.0);
                ui.label(theme::caption("Session"));
                ui.checkbox(&mut self.session.settings.reopen_last, "Reopen the last program at start (paused)");
                ui.label(theme::hint(
                    "The configuration, the recent files, the window size and the panel widths are always kept.",
                ));
                ui.horizontal(|ui| {
                    let n = self.session.recent.0.len();
                    ui.add_enabled_ui(n > 0, |ui| {
                        if widgets::button(ui, None, &format!("Clear recent files ({n})"), Kind::Secondary).clicked() {
                            self.session.recent.0.clear();
                        }
                    });
                    if widgets::button(ui, Some(Icon::Reset), "Restore default settings", Kind::Ghost)
                        .on_hover_text("Interface scale 100% and the default session options")
                        .clicked()
                    {
                        reset = true;
                    }
                });
                ui.add_space(10.0);
                self.python_settings_section(ui);
                ui.add_space(10.0);
                ui.label(theme::caption("Keyboard"));
                egui::Grid::new("keys").num_columns(2).spacing([18.0, 4.0]).show(ui, |ui| {
                    for (k, d) in shortcut_list() {
                        ui.label(RichText::new(k).monospace().color(theme::TEXT));
                        ui.label(theme::hint(d));
                        ui.end_row();
                    }
                });
            });
        if reset {
            // Python mode is not a display preference: it stays as it is.
            let (py, path) = (self.session.settings.python_components, self.session.settings.python_path.clone());
            self.session.settings = Settings { python_components: py, python_path: path, ..Settings::default() };
        }
        // Escape closes the window when no text field has focus.
        if ctx.input(|i| i.key_pressed(Key::Escape)) && !ctx.egui_wants_keyboard_input() {
            open = false;
        }
        self.session.settings_open = open;
    }
}

impl App {
    /// Shortcuts with the command modifier: exports, Settings and tab
    /// navigation (called by the main shortcut handler).
    pub(crate) fn app_shortcuts(&mut self, ctx: &egui::Context) {
        use egui::Modifiers as M;
        const NUMS: [Key; 9] =
            [Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5, Key::Num6, Key::Num7, Key::Num8, Key::Num9];
        // The more specific combination first: extra Shift is ignored.
        let (png, json, save, load, settings, prev, next, num) = ctx.input_mut(|i| {
            (
                i.consume_key(M::COMMAND | M::SHIFT, Key::E),
                i.consume_key(M::COMMAND, Key::E),
                i.consume_key(M::COMMAND, Key::S),
                i.consume_key(M::COMMAND, Key::L),
                i.consume_key(M::COMMAND, Key::Comma),
                i.consume_key(M::CTRL | M::SHIFT, Key::Tab),
                i.consume_key(M::CTRL, Key::Tab),
                NUMS.iter().position(|k| i.consume_key(M::COMMAND, *k)),
            )
        });
        if png {
            self.export_view_png();
        }
        if json {
            self.export_stats_json();
        }
        if save {
            self.save_config();
        }
        if load {
            self.load_config();
        }
        if settings {
            self.session.settings_open = !self.session.settings_open;
        }
        let tabs: &[Tab] = if self.mode == Mode::Cpu { &Tab::CPU } else { &Tab::GPU };
        let cur = tabs.iter().position(|t| *t == self.tab).unwrap_or(0);
        if let Some(k) = num.and_then(|k| tab_for_number(k, tabs.len())) {
            self.tab = tabs[k];
        } else if next {
            self.tab = tabs[(cur + 1) % tabs.len()];
        } else if prev {
            self.tab = tabs[(cur + tabs.len() - 1) % tabs.len()];
        }
    }
}

/// The tab index for Cmd/Ctrl+`k + 1` among `len` tabs: 1 to 8 pick the
/// first eight tabs, 9 the last one (as in web browsers), so every tab row
/// reaches its last tab.
fn tab_for_number(k: usize, len: usize) -> Option<usize> {
    match k {
        8 => len.checked_sub(1),
        _ => (k < len).then_some(k),
    }
}

/// Every keyboard shortcut, for the Settings window and the More menu.
pub fn shortcut_list() -> Vec<(String, String)> {
    let c = cmd();
    [
        ("Space".to_string(), "Run / pause (launch, pause, resume in GPU mode)"),
        (format!("{c}+R"), "Run / pause, also while a control has focus"),
        ("S".into(), "Step a cycle or an instruction (the step unit)"),
        ("Shift+S".into(), "Step one instruction"),
        ("R".into(), "Reset (applies pending configuration changes)"),
        (format!("{c}+O"), "Import a program"),
        (format!("{c}+S"), "Save the machine configuration (TOML or JSON)"),
        (format!("{c}+L"), "Load a configuration or architecture file"),
        (format!("{c}+E"), "Export the run's statistics (JSON)"),
        (format!("{c}+Shift+E"), "Export the window as an image (PNG)"),
        (format!("{c}+Enter"), "Launch the kernel (GPU mode)"),
        (format!("{c}+F"), "Filter the pipeline diagram (Pipeline tab)"),
        (format!("{c}+1 .. {c}+8"), "Go to the first .. eighth tab"),
        (format!("{c}+9"), "Go to the last tab"),
        ("Ctrl+Tab".into(), "Next tab (Ctrl+Shift+Tab: previous)"),
        (format!("{c}+,"), "Settings"),
        (format!("{c}+Plus / Minus / 0"), "Interface scale up, down, 100%"),
        ("Tab / Shift+Tab".into(), "Move the keyboard focus between controls"),
        ("Enter or Space".into(), "Press the focused button"),
        ("Ctrl+wheel".into(), "Zoom the pipeline diagram"),
        ("Arrow keys".into(), "Cores tab: move between the cores"),
        ("Enter / Esc".into(), "Cores tab: open / close the selected core's details"),
        ("P / C".into(), "Cores tab: the selected core's pipeline / its code at the PC"),
    ]
    .into_iter()
    .map(|(k, d)| (k, d.to_string()))
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_shortcuts_reach_the_last_tab() {
        assert_eq!(tab_for_number(0, 10), Some(0));
        assert_eq!(tab_for_number(7, 10), Some(7));
        assert_eq!(tab_for_number(8, 10), Some(9), "Cmd+9 is the last (tenth) tab");
        assert_eq!(tab_for_number(8, 6), Some(5));
        assert_eq!(tab_for_number(6, 6), None);
        assert_eq!(tab_for_number(Tab::CPU.len() - 1, Tab::CPU.len()), Some(Tab::CPU.len() - 1));
    }

    #[test]
    fn restored_configurations_gain_keys_added_later() {
        let mut v = serde_json::to_value(config::preset("ooo-small").unwrap()).unwrap();
        v["ooo"]["rob_size"] = serde_json::json!(77);
        // A session saved before `sim.strict_memory` existed.
        v["sim"].as_object_mut().unwrap().remove("strict_memory");
        let r = restored_cpu(v).unwrap();
        assert_eq!(r["ooo"]["rob_size"], 77, "the user's edits are kept");
        assert!(r["sim"].get("strict_memory").is_some(), "the new key appears with its default");
        let mut g = serde_json::to_value(gpu::preset("edu-small").unwrap()).unwrap();
        g.as_object_mut().unwrap().remove("l2_slices");
        assert!(restored_gpu(g).unwrap().get("l2_slices").is_some());
        let mut bad = serde_json::to_value(config::preset("ooo-small").unwrap()).unwrap();
        bad["ooo"]["rob_size"] = serde_json::json!(0);
        assert!(restored_cpu(bad).is_err());
    }

    #[test]
    fn recent_files_dedupe_and_cap() {
        let mut r = Recent::default();
        for i in 0..20 {
            r.push(Path::new(&format!("/nonexistent/p{i}.elf")), RecentKind::Program);
        }
        assert_eq!(r.0.len(), RECENT_MAX);
        assert_eq!(r.0[0].path, "/nonexistent/p19.elf", "newest first");
        r.push(Path::new("/nonexistent/p10.elf"), RecentKind::Program);
        assert_eq!(r.0[0].path, "/nonexistent/p10.elf", "re-opening moves it to the top");
        assert_eq!(r.0.iter().filter(|x| x.path == "/nonexistent/p10.elf").count(), 1);
        assert_eq!(r.0.len(), RECENT_MAX);
        // Same file, another kind: still one entry, with the new kind.
        r.push(Path::new("/nonexistent/p10.elf"), RecentKind::Results);
        assert_eq!(r.0[0].kind, RecentKind::Results);
        r.remove("/nonexistent/p10.elf");
        assert!(r.0.iter().all(|x| x.path != "/nonexistent/p10.elf"));
    }

    #[test]
    fn windows_paths_match_ignoring_case_and_separator() {
        assert!(same_path(r"C:\Users\José\a.elf", r"c:\users\JOSÉ\A.ELF", true));
        assert!(same_path(r"C:\work\a.elf", "C:/work/a.elf", true));
        assert!(!same_path(r"C:\work\a.elf", r"C:\work\b.elf", true));
        assert!(!same_path("/work/A.elf", "/work/a.elf", false), "case matters elsewhere");
    }

    #[test]
    fn existing_paths_are_made_absolute() {
        let mut r = Recent::default();
        r.push(Path::new("."), RecentKind::Program);
        assert!(Path::new(&r.0[0].path).is_absolute());
        assert!(!r.0[0].path.starts_with(r"\\?\"), "no verbatim prefix: {}", r.0[0].path);
    }

    #[test]
    fn sessions_round_trip_and_survive_bad_input() {
        let mut s = Saved { mode: "gpu".into(), preset: "ooo-small".into(), ..Default::default() };
        s.settings.ui_scale = 1.25;
        s.settings.reopen_last = false;
        s.settings.python_components = true;
        s.settings.python_path = "/opt/py/bin/python3".into();
        s.recent.push(Path::new("/nonexistent/a.json"), RecentKind::Results);
        s.last_program = Some("/nonexistent/prog".into());
        s.speed_idx = Some(3);
        let back = parse(&serde_json::to_string(&s).unwrap());
        assert_eq!(back, s);
        // Garbage, missing fields and out-of-range scales fall back to defaults.
        assert_eq!(parse("not json"), Saved::default());
        assert_eq!(parse("{}").settings, Settings::default());
        assert_eq!(parse("{\"settings\": {\"ui_scale\": 9.0}}").settings.ui_scale, SCALE_MAX);
        assert_eq!(parse("{\"settings\": {\"ui_scale\": 0.1}}").settings.ui_scale, SCALE_MIN);
        assert!(parse("{\"settings\": {\"ui_scale\": 0.1}}").settings.reopen_last, "missing fields default");
    }

    /// One unreadable field no longer drops the whole session.
    #[test]
    fn sessions_restore_field_by_field() {
        let mut s = Saved { mode: "gpu".into(), preset: "ooo-small".into(), ..Default::default() };
        s.settings.reopen_last = false;
        s.settings.ui_scale = 1.5;
        s.recent.push(Path::new("/nonexistent/a.elf"), RecentKind::Program);
        s.recent.push(Path::new("/nonexistent/b.json"), RecentKind::Config);
        s.last_program = Some("/nonexistent/a.elf".into());
        let mut v = serde_json::to_value(&s).unwrap();
        v["speed_idx"] = serde_json::json!("fast");
        v["settings"]["ui_scale"] = serde_json::json!("big");
        v["recent"].as_array_mut().unwrap().push(serde_json::json!({"path": 3, "kind": "Program"}));
        v["recent"].as_array_mut().unwrap().insert(0, serde_json::json!({"path": "/x", "kind": "Nope"}));
        let back = parse(&v.to_string());
        assert_eq!(back.speed_idx, None, "the bad field takes its default");
        assert_eq!(back.settings.ui_scale, 1.0);
        assert!(!back.settings.reopen_last, "its neighbour is kept");
        assert_eq!((back.mode.as_str(), back.preset.as_str()), ("gpu", "ooo-small"));
        assert_eq!(back.last_program, s.last_program);
        assert_eq!(back.recent, s.recent, "unreadable recent files are dropped, the others kept");
    }

    #[test]
    fn the_minimum_window_keeps_room_for_the_layout() {
        // 100%: 1100 x 680 points, as before.
        assert_eq!(min_window(1.0, None), egui::vec2(1100.0, 680.0));
        // 200%: the content still gets 720 x 460 points (1440 x 920 on screen).
        assert_eq!(min_window(2.0, None), CONTENT_MIN);
        // 75%: never below 1100 x 680 screen points.
        let m = min_window(0.75, None) * 0.75;
        assert!((m.x - 1100.0).abs() < 0.01 && (m.y - 680.0).abs() < 0.01);
        // A small monitor caps it.
        let small = min_window(2.0, Some(egui::vec2(700.0, 420.0)));
        assert!(small.x <= 700.0 * 0.92 + 1e-3 && small.y <= 420.0 * 0.92 + 1e-3);
    }

    #[test]
    fn scales_stay_in_range() {
        assert_eq!(clamp_scale(f32::NAN), 1.0);
        assert_eq!(clamp_scale(3.0), 2.0);
        assert_eq!(clamp_scale(0.5), 0.75);
        assert!(SCALES.iter().all(|s| (SCALE_MIN..=SCALE_MAX).contains(s)));
        assert!(SCALES.contains(&1.0));
    }

    #[test]
    fn shortcut_hints_name_the_platform_modifier() {
        assert!(sc("R").ends_with("+R"));
        let list = shortcut_list();
        assert!(list.iter().any(|(k, _)| *k == sc("E")));
        assert!(list.iter().any(|(k, _)| *k == sc("R")));
        assert!(list.iter().any(|(k, _)| *k == sc("O")));
        assert!(list.iter().any(|(k, _)| *k == sc("F")), "the pipeline filter");
    }
}
