//! The app's preferences: the model, how it is saved (versioned and read
//! field by field, so files of other versions still load) and the catalogue
//! of settings that the Settings window lists and searches.
//!
//! The settings live in the saved session (`session.rs`, key `settings`).
//! A file of an earlier version is migrated; a key this version does not
//! know is ignored, and a value that does not read (another version, a hand
//! edit) falls back to its default while its neighbours are kept.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::worker::GpuSpeed;

/// Version of the settings format. 1: v0.1.7 (scale, reopen, Python mode);
/// 2: v0.1.8 (appearance, simulation, Console and Events, files).
pub const VERSION: u32 = 2;

/// Interface scales offered (the zoom factor).
pub const SCALES: [f32; 8] = [0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0];
pub const SCALE_MIN: f32 = 0.75;
pub const SCALE_MAX: f32 = 2.0;
/// Console text sizes offered (points), and their names.
pub const CONSOLE_FONTS: [(f32, &str); 4] = [(11.5, "Small"), (12.5, "Default"), (14.0, "Large"), (16.0, "Larger")];
/// Lines the Console can keep.
pub const CONSOLE_LINES: [usize; 4] = [20_000, 50_000, 200_000, 1_000_000];
/// Events the Events tab can keep.
pub const EVENT_CAPS: [usize; 4] = [1_000, 5_000, 20_000, 50_000];
/// Recent files kept, offered.
pub const RECENT_COUNTS: [usize; 5] = [5, 8, 12, 20, 30];
/// GPU cycles per step offered.
pub const GPU_CHUNKS: [u64; 6] = [1, 10, 100, 1_000, 10_000, 100_000];
/// GPU host threads offered (0: automatic).
pub const GPU_THREADS: [u32; 5] = [0, 1, 2, 4, 8];
/// Instruction limits offered for imported programs (0: none).
pub const IMPORT_LIMITS: [u64; 5] = [0, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000];

/// How large counts are grouped: 8142109 as "8,142,109", "8 142 109" or
/// "8142109".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DigitGroups {
    #[default]
    Comma,
    Space,
    None,
}

impl DigitGroups {
    pub const ALL: [DigitGroups; 3] = [DigitGroups::Comma, DigitGroups::Space, DigitGroups::None];

    /// The separator put between groups of three digits.
    pub fn separator(self) -> Option<char> {
        match self {
            DigitGroups::Comma => Some(','),
            // A narrow no-break space: the number never wraps.
            DigitGroups::Space => Some('\u{202F}'),
            DigitGroups::None => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            DigitGroups::Comma => "1,234,567",
            DigitGroups::Space => "1\u{202F}234\u{202F}567",
            DigitGroups::None => "1234567",
        }
    }
}

/// What the CPU Step button advances by at start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StepUnit {
    #[default]
    Cycles,
    Instructions,
}

/// How fast a running GPU launch advances (saved form of [`GpuSpeed`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GpuPace {
    StepByStep,
    Watch,
    #[default]
    Max,
}

impl GpuPace {
    pub const ALL: [GpuPace; 3] = [GpuPace::StepByStep, GpuPace::Watch, GpuPace::Max];

    pub fn speed(self) -> GpuSpeed {
        match self {
            GpuPace::StepByStep => GpuSpeed::StepByStep,
            GpuPace::Watch => GpuSpeed::Watch,
            GpuPace::Max => GpuSpeed::Max,
        }
    }
}

/// Every preference of the app.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// The format version ([`VERSION`] once loaded).
    pub version: u32,

    // ---------------------------------------------------------- appearance
    /// Interface scale (egui zoom factor), [`SCALE_MIN`]..=[`SCALE_MAX`].
    pub ui_scale: f32,
    /// Text size of the Console and the Events list (points).
    pub console_font: f32,
    /// No animations: transitions jump to their end.
    pub reduced_motion: bool,
    /// Grouping of the digits of large counts.
    pub digit_groups: DigitGroups,

    // ---------------------------------------------------------- simulation
    /// The CPU machine at start: a preset or architecture name, or empty
    /// for the one used last.
    pub cpu_machine: String,
    /// The GPU machine at start: a GPU preset, or empty for the last one.
    pub gpu_machine: String,
    /// The CPU speed at start (an index of `app::SPEEDS`), or the last one.
    pub cpu_speed: Option<usize>,
    /// What the CPU Step button advances by.
    pub step_unit: StepUnit,
    /// GPU cycles per step.
    pub gpu_chunk: u64,
    /// How fast a GPU launch advances.
    pub gpu_pace: GpuPace,
    /// Host threads that simulate a GPU launch (0: automatic), or the
    /// machine's own value. Results are the same for every value.
    pub gpu_host_threads: Option<u32>,
    /// Run a program as soon as it is picked from the PROGRAM menu or Home.
    pub autorun: bool,
    /// Load the last program again at start (paused).
    pub reopen_last: bool,
    /// The import wizard's instruction limit (0: the whole program).
    pub import_max_insts: u64,

    // ---------------------------------------------------- console, events
    /// Lines the Console keeps.
    pub console_lines: usize,
    /// Events the Events tab keeps.
    pub events_max: usize,
    /// Show the Events tab when an error is logged.
    pub events_on_error: bool,

    // --------------------------------------------------------------- files
    /// The folder file dialogs open in (empty: the system's choice).
    pub open_dir: String,
    /// The folder save dialogs start in (empty: the system's choice).
    pub save_dir: String,
    /// Recent files kept.
    pub recent_max: usize,

    // -------------------------------------------------------------- python
    /// Python components (development mode); mirrors the Python-mode state
    /// file, which the CLI shares.
    pub python_components: bool,
    /// The system Python to set the environment up from (empty: search).
    pub python_path: String,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            version: VERSION,
            ui_scale: 1.0,
            console_font: 12.5,
            reduced_motion: false,
            digit_groups: DigitGroups::Comma,
            cpu_machine: String::new(),
            gpu_machine: String::new(),
            cpu_speed: None,
            step_unit: StepUnit::Cycles,
            gpu_chunk: 1_000,
            gpu_pace: GpuPace::Max,
            gpu_host_threads: None,
            autorun: true,
            reopen_last: true,
            import_max_insts: 0,
            console_lines: 200_000,
            events_max: 5_000,
            events_on_error: false,
            open_dir: String::new(),
            save_dir: String::new(),
            recent_max: 12,
            python_components: false,
            python_path: String::new(),
        }
    }
}

/// Clamp a scale into the offered range (non-finite values reset to 100%).
pub fn clamp_scale(s: f32) -> f32 {
    if s.is_finite() {
        s.clamp(SCALE_MIN, SCALE_MAX)
    } else {
        1.0
    }
}

impl Settings {
    /// Read the `settings` object of a saved session: migrated from its
    /// version, unknown keys ignored, unreadable values defaulted one by
    /// one, then every value brought into range.
    pub fn from_saved(v: Option<&Value>) -> Settings {
        let Some(Value::Object(saved)) = v else { return Settings::default() };
        let version = saved.get("version").and_then(Value::as_u64).unwrap_or(1);
        let saved = migrate(saved.clone(), version);
        let Ok(Value::Object(mut cur)) = serde_json::to_value(Settings::default()) else {
            return Settings::default();
        };
        // Key by key, so one bad value costs only itself.
        for (k, val) in saved {
            if k == "version" || !cur.contains_key(&k) {
                continue;
            }
            let old = cur.insert(k.clone(), val);
            if serde_json::from_value::<Settings>(Value::Object(cur.clone())).is_err() {
                if let Some(o) = old {
                    cur.insert(k, o);
                }
            }
        }
        let mut s = serde_json::from_value::<Settings>(Value::Object(cur)).unwrap_or_default();
        s.version = VERSION;
        s.sanitize();
        s
    }

    /// Bring every value into its range.
    pub fn sanitize(&mut self) {
        let d = Settings::default();
        self.ui_scale = clamp_scale(self.ui_scale);
        if !self.console_font.is_finite() {
            self.console_font = d.console_font;
        }
        self.console_font = self.console_font.clamp(10.0, 20.0);
        if !valid_arch_name(&self.cpu_machine) {
            self.cpu_machine.clear();
        }
        if !simpipe_core::gpu::PRESETS.contains(&self.gpu_machine.as_str()) {
            self.gpu_machine.clear();
        }
        if self.cpu_speed.is_some_and(|i| i >= crate::app::SPEEDS.len()) {
            self.cpu_speed = None;
        }
        self.gpu_chunk = self.gpu_chunk.clamp(1, 1_000_000);
        self.gpu_host_threads = self.gpu_host_threads.map(|n| n.min(64));
        self.console_lines = self.console_lines.clamp(CONSOLE_LINES[0], CONSOLE_LINES[CONSOLE_LINES.len() - 1]);
        self.events_max = self.events_max.clamp(EVENT_CAPS[0], EVENT_CAPS[EVENT_CAPS.len() - 1]);
        self.recent_max = self.recent_max.clamp(1, crate::session::RECENT_MAX);
    }

    /// These settings with the section `s` back to its defaults (Python
    /// mode is not a preference of a section: it stays).
    pub fn reset_section(&mut self, s: Section) {
        let d = Settings::default();
        match s {
            Section::Appearance => {
                self.ui_scale = d.ui_scale;
                self.console_font = d.console_font;
                self.reduced_motion = d.reduced_motion;
                self.digit_groups = d.digit_groups;
            }
            Section::Simulation => {
                self.cpu_machine = d.cpu_machine;
                self.gpu_machine = d.gpu_machine;
                self.cpu_speed = d.cpu_speed;
                self.step_unit = d.step_unit;
                self.gpu_chunk = d.gpu_chunk;
                self.gpu_pace = d.gpu_pace;
                self.gpu_host_threads = d.gpu_host_threads;
                self.autorun = d.autorun;
                self.reopen_last = d.reopen_last;
                self.import_max_insts = d.import_max_insts;
            }
            Section::Console => {
                self.console_lines = d.console_lines;
                self.events_max = d.events_max;
                self.events_on_error = d.events_on_error;
            }
            Section::Files => {
                self.open_dir = d.open_dir;
                self.save_dir = d.save_dir;
                self.recent_max = d.recent_max;
            }
            Section::Python | Section::OpenCl | Section::Keyboard | Section::Data | Section::About => {}
        }
    }

    /// Every section back to its defaults, Python mode excepted.
    pub fn reset_all(&mut self) {
        for s in Section::ALL {
            self.reset_section(s);
        }
    }
}

/// An empty name (the machine used last) or a machine name as the machine
/// picker stores it: letters, digits, `-`, `_` and `.`, without a path.
fn valid_arch_name(n: &str) -> bool {
    n.is_empty()
        || (n.len() <= 128 && !n.starts_with('.') && n.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)))
}

/// The settings of format `version` in the current format's keys.
fn migrate(mut m: Map<String, Value>, version: u64) -> Map<String, Value> {
    if version <= 1 {
        // v0.1.7 kept the scale, the reopen option and Python mode under
        // the same keys; everything added since takes its default. A scale
        // written by hand as a percentage is read as a factor.
        if let Some(s) = m.get("ui_scale").and_then(Value::as_f64).filter(|s| (50.0..=200.0).contains(s)) {
            m.insert("ui_scale".into(), Value::from(s / 100.0));
        }
    }
    m
}

// ------------------------------------------------------------- catalogue

/// The sections of the Settings window, in the order listed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Section {
    #[default]
    Appearance,
    Simulation,
    Console,
    Files,
    Python,
    OpenCl,
    Keyboard,
    Data,
    About,
}

impl Section {
    pub const ALL: [Section; 9] = [
        Section::Appearance,
        Section::Simulation,
        Section::Console,
        Section::Files,
        Section::Python,
        Section::OpenCl,
        Section::Keyboard,
        Section::Data,
        Section::About,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Section::Appearance => "Appearance",
            Section::Simulation => "Simulation",
            Section::Console => "Console and Events",
            Section::Files => "Files",
            Section::Python => "Python components",
            Section::OpenCl => "OpenCL support",
            Section::Keyboard => "Keyboard",
            Section::Data => "Data and privacy",
            Section::About => "About",
        }
    }

    pub fn blurb(self) -> &'static str {
        match self {
            Section::Appearance => "Scale, text and motion of the interface.",
            Section::Simulation => "The machines, speeds and steps the app starts with.",
            Section::Console => "What the Console and the Events tab keep and show.",
            Section::Files => "Where file dialogs open, and the recent files.",
            Section::Python => "Custom hardware components written in Python.",
            Section::OpenCl => "The compiler that opens OpenCL C kernels (.cl).",
            Section::Keyboard => "Every keyboard shortcut of the app.",
            Section::Data => "The folders simpipe uses, and what it remembers.",
            Section::About => "Version, licence, credits and how to cite simpipe.",
        }
    }

    /// Whether the section has settings to reset.
    pub fn resettable(self) -> bool {
        matches!(self, Section::Appearance | Section::Simulation | Section::Console | Section::Files)
    }

    /// The name used in screenshot file names.
    pub fn slug(self) -> &'static str {
        match self {
            Section::Appearance => "appearance",
            Section::Simulation => "simulation",
            Section::Console => "console",
            Section::Files => "files",
            Section::Python => "python",
            Section::OpenCl => "opencl",
            Section::Keyboard => "keyboard",
            Section::Data => "data",
            Section::About => "about",
        }
    }
}

/// When a change takes effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Applies {
    /// At once.
    Now,
    /// At the next start of the app.
    NextStart,
    /// For the next program imported.
    NextImport,
}

impl Applies {
    /// The chip shown next to the setting (none when it applies at once).
    pub fn chip(self) -> Option<&'static str> {
        match self {
            Applies::Now => None,
            Applies::NextStart => Some("Next start"),
            Applies::NextImport => Some("Next import"),
        }
    }
}

/// One setting (or action) of the Settings window.
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub key: &'static str,
    pub section: Section,
    pub title: &'static str,
    /// One line: what it does.
    pub about: &'static str,
    /// More words the search matches.
    pub words: &'static str,
    pub applies: Applies,
}

const fn it(
    key: &'static str,
    section: Section,
    title: &'static str,
    about: &'static str,
    words: &'static str,
) -> Item {
    Item { key, section, title, about, words, applies: Applies::Now }
}

const fn later(mut i: Item, applies: Applies) -> Item {
    i.applies = applies;
    i
}

use Section as S;

/// Every setting, in the order shown.
#[rustfmt::skip]
pub const ITEMS: &[Item] = &[
    it("scale", S::Appearance, "Interface scale", "Everything scales, text included.", "zoom size ui dpi bigger smaller"),
    it("console_font", S::Appearance, "Console text size", "Text size of the Console and the Events list.", "font monospace code size"),
    it("reduced_motion", S::Appearance, "Reduce motion", "Transitions and highlights appear at once, without animation.", "animation accessibility motion"),
    it("digits", S::Appearance, "Digit grouping", "How counts such as cycles and instructions group their digits.", "number format thousands separator comma space"),
    later(it("cpu_machine", S::Simulation, "CPU machine at start", "The machine the CPU mode starts with.", "preset default architecture configuration"), Applies::NextStart),
    later(it("gpu_machine", S::Simulation, "GPU machine at start", "The machine the GPU mode starts with.", "preset default device"), Applies::NextStart),
    it("cpu_speed", S::Simulation, "CPU speed", "The speed runs start at; the top bar changes it any time.", "cycles per second default rate"),
    it("step_unit", S::Simulation, "CPU step", "What the Step button advances by.", "cycle instruction step resolution"),
    it("gpu_chunk", S::Simulation, "GPU cycles per step", "How far Step advances a GPU launch.", "chunk cycles step"),
    it("gpu_pace", S::Simulation, "GPU launch speed", "How fast a running GPU launch advances.", "watch max speed"),
    it("gpu_threads", S::Simulation, "GPU host threads", "Threads that simulate a launch; the results are the same for every choice.", "parallel cores performance cpu threads"),
    it("autorun", S::Simulation, "Run programs when picked", "Programs picked from the PROGRAM menu or Home start running at once.", "autorun auto start run open"),
    later(it("reopen_last", S::Simulation, "Reopen the last program", "Load the last program again at start, paused.", "session restore resume"), Applies::NextStart),
    later(it("import_limit", S::Simulation, "Instruction limit for imports", "Where the import wizard's Stop after starts.", "max insts maximum instructions stop after cap"), Applies::NextImport),
    it("console_wrap", S::Console, "Wrap long lines", "Long Console lines continue on the next row.", "soft wrap"),
    it("console_numbers", S::Console, "Line numbers", "Number the Console's lines in a gutter.", "gutter"),
    it("console_lines", S::Console, "Console history", "Lines the Console keeps; older lines are dropped.", "buffer cap limit scrollback memory"),
    it("events_max", S::Console, "Event history", "Events the Events tab keeps; older events are dropped.", "log buffer cap limit"),
    it("events_on_error", S::Console, "Show Events on errors", "Switch to the Events tab when an error is logged.", "open error log automatic"),
    it("events_filters", S::Console, "Event filters", "The severities and sources the Events tab shows.", "info warning error source filter"),
    it("open_dir", S::Files, "Open folder", "Where dialogs to open programs, configurations and results start.", "default directory open import"),
    it("save_dir", S::Files, "Save folder", "Where dialogs to save configurations, statistics and images start.", "default directory save export"),
    it("recent_max", S::Files, "Recent files", "How many recent files More > Recent files lists.", "history mru clear"),
    it("python", S::Python, "Python components", "Run hardware components written in Python (development mode). Simulations run slower; the first use installs about 60 MB.", "numpy pytorch venv development mode install enable toggle"),
    it("python_env", S::Python, "Environment", "The private Python environment the components run in.", "venv numpy pytorch update repair remove size location folder"),
    it("python_interpreter", S::Python, "Interpreter", "The Python the environment is created from.", "python path executable choose"),
    it("opencl", S::OpenCl, "OpenCL support", "Lets simpipe open OpenCL C kernels, by compiling them to SPIR-V with an open-source clang (ziglang). The first use installs about 400 MB.", "opencl cl kernel clang ziglang spir-v spirv compiler gpu install enable toggle"),
    it("opencl_env", S::OpenCl, "Compiler", "The compiler simpipe uses for OpenCL C, and where it came from.", "clang ziglang status repair remove size location folder found"),
    it("opencl_compiler", S::OpenCl, "Use a compiler you have", "A clang with the SPIR-V target, a Python with ziglang, or its environment folder.", "clang path executable choose venv simpipe_clang existing"),
    it("shortcuts", S::Keyboard, "Keyboard shortcuts", "Every shortcut of the app.", "keys hotkeys keyboard"),
    it("folders", S::Data, "Folders", "Your programs and architectures, the Python and OpenCL environments, and the saved session.", "home data directory finder explorer location"),
    it("history", S::Data, "Session history", "Forget the recent files, the last program and the view options.", "clear privacy recent forget"),
    it("reset_all", S::Data, "Reset all settings", "Every setting back to its default. Python mode stays as it is.", "defaults restore factory"),
    it("version", S::About, "Version", "simpipe's version and licence.", "about licence license version"),
    it("credits", S::About, "Credits", "Who created simpipe, and how to cite it.", "author cite citation bibtex credits"),
    it("links", S::About, "Links", "The documentation and the website.", "docs documentation website help guide"),
];

/// The item `key` (panics on an unknown key: the keys are this module's).
pub fn item(key: &str) -> &'static Item {
    ITEMS.iter().find(|i| i.key == key).unwrap_or_else(|| panic!("unknown setting {key}"))
}

/// Whether `i` matches `query`: every word of the query appears in its
/// title, description, extra words or section title (case ignored).
pub fn matches(i: &Item, query: &str) -> bool {
    let hay = format!("{} {} {} {}", i.title, i.about, i.words, i.section.title()).to_lowercase();
    query.split_whitespace().all(|w| hay.contains(&w.to_lowercase()))
}

/// The items matching `query`, in the order shown (all when it is blank).
pub fn search(query: &str) -> Vec<&'static Item> {
    ITEMS.iter().filter(|i| matches(i, query)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip_through_json() {
        let mut s = Settings {
            ui_scale: 1.25,
            console_font: 14.0,
            reduced_motion: true,
            digit_groups: DigitGroups::Space,
            cpu_machine: "ooo-small".into(),
            gpu_machine: "research-medium".into(),
            cpu_speed: Some(4),
            step_unit: StepUnit::Instructions,
            gpu_chunk: 100,
            gpu_pace: GpuPace::Watch,
            gpu_host_threads: Some(4),
            autorun: false,
            reopen_last: false,
            import_max_insts: 10_000_000,
            console_lines: 50_000,
            events_max: 20_000,
            events_on_error: true,
            open_dir: "/work/progs".into(),
            save_dir: "/work/out".into(),
            recent_max: 20,
            python_components: true,
            python_path: "/opt/py/bin/python3".into(),
            ..Settings::default()
        };
        s.sanitize();
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(Settings::from_saved(Some(&v)), s);
        assert_eq!(v["version"], VERSION);
    }

    #[test]
    fn version_1_files_migrate() {
        // A v0.1.7 session's settings: four keys and no version.
        let v1 = serde_json::json!({
            "ui_scale": 1.5, "reopen_last": false, "python_components": true, "python_path": "/usr/bin/python3"
        });
        let s = Settings::from_saved(Some(&v1));
        assert_eq!(s.version, VERSION);
        assert_eq!((s.ui_scale, s.reopen_last, s.python_components), (1.5, false, true));
        assert_eq!(s.python_path, "/usr/bin/python3");
        let d = Settings::default();
        assert_eq!((s.console_lines, s.recent_max, s.autorun), (d.console_lines, d.recent_max, d.autorun));
        // A percentage written by hand.
        assert_eq!(Settings::from_saved(Some(&serde_json::json!({"ui_scale": 125}))).ui_scale, 1.25);
    }

    #[test]
    fn unknown_keys_are_ignored_and_bad_values_default_one_by_one() {
        let v = serde_json::json!({
            "version": 99, "future_option": [1, 2], "ui_scale": "big", "autorun": false,
            "digit_groups": "dots", "console_lines": 7, "events_max": 9_000_000, "cpu_speed": 999,
            "cpu_machine": "../../etc", "gpu_machine": "no-such-gpu", "recent_max": 0, "gpu_chunk": 0,
            "console_font": -3.0
        });
        let s = Settings::from_saved(Some(&v));
        let d = Settings::default();
        assert_eq!(s.ui_scale, d.ui_scale, "an unreadable value takes its default");
        assert!(!s.autorun, "its neighbours are kept");
        assert_eq!(s.digit_groups, DigitGroups::Comma);
        assert_eq!(s.console_lines, CONSOLE_LINES[0], "clamped into range");
        assert_eq!(s.events_max, *EVENT_CAPS.last().unwrap());
        assert_eq!(s.cpu_speed, None);
        assert!(s.cpu_machine.is_empty() && s.gpu_machine.is_empty());
        assert_eq!((s.recent_max, s.gpu_chunk, s.console_font), (1, 1, 10.0));
        assert_eq!(Settings::from_saved(None), d);
        assert_eq!(Settings::from_saved(Some(&serde_json::json!("x"))), d);
    }

    #[test]
    fn sections_reset_to_their_defaults_only() {
        let mut s = Settings {
            ui_scale: 2.0,
            reduced_motion: true,
            autorun: false,
            console_lines: 20_000,
            recent_max: 5,
            python_components: true,
            ..Settings::default()
        };
        s.reset_section(Section::Appearance);
        assert_eq!((s.ui_scale, s.reduced_motion), (1.0, false));
        assert!(!s.autorun && s.console_lines == 20_000, "other sections are kept");
        s.reset_all();
        assert!(s.autorun && s.console_lines == 200_000 && s.recent_max == 12);
        assert!(s.python_components, "Python mode is not reset");
    }

    #[test]
    fn search_matches_titles_descriptions_and_extra_words() {
        let keys = |q: &str| search(q).iter().map(|i| i.key).collect::<Vec<_>>();
        assert_eq!(search("").len(), ITEMS.len());
        assert_eq!(keys("zoom"), ["scale"]);
        assert!(keys("font").contains(&"console_font"));
        assert!(keys("THOUSANDS").contains(&"digits"), "case is ignored");
        assert_eq!(keys("gpu step"), ["gpu_chunk"], "every word must match");
        assert!(keys("folder").contains(&"open_dir") && keys("folder").contains(&"folders"));
        assert!(keys("citation").contains(&"credits"));
        assert!(keys("xyzzy").is_empty());
        // Every item has a one-line description and a unique key.
        for i in ITEMS {
            assert!(!i.about.is_empty() && !i.about.contains('\n'), "{}", i.key);
            assert_eq!(ITEMS.iter().filter(|j| j.key == i.key).count(), 1, "{}", i.key);
        }
        // Every section lists at least one item.
        for s in Section::ALL {
            assert!(ITEMS.iter().any(|i| i.section == s), "{s:?}");
        }
    }

    #[test]
    fn digit_groups_name_their_separator() {
        assert_eq!(DigitGroups::Comma.separator(), Some(','));
        assert_eq!(DigitGroups::None.separator(), None);
        assert!(DigitGroups::Space.label().contains('\u{202F}'));
    }
}
