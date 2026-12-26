//! Catalog of runnable programs: built-in demos (always available), the
//! bundled benchmarks in `examples/bin/`, assembly programs, GPU kernels and
//! legacy traces found in the repository, and the programs the user
//! imported ("Your programs").
//!
//! Every program is described by one `[[program]]` table of `catalog.toml`
//! (embedded at build time): its title, a plain description, what it
//! stresses, its size, inputs and origin, and how the menu starts it
//! (arguments, machine overrides, a GPU launch). Adding a program is adding
//! its file under `examples/` and one table; see the header of
//! `catalog.toml` for the fields.

use std::path::{Path, PathBuf};

use eframe::egui::{self, RichText};
use serde::Deserialize;

use crate::demos::{DemoKind, DEMOS};
use crate::programs::LaunchSetup;
use crate::theme;
use crate::worker::{BufSpec, BufType};

/// The program descriptions (see the file's header for the format).
pub const DATA: &str = include_str!("catalog.toml");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    /// Programs the user imported (saved with a description).
    Mine,
    Demo,
    Benchmark,
    Parallel,
    Assembly,
    Gpu,
    Trace,
}

impl Group {
    /// Menu order.
    pub const ALL: [Group; 7] =
        [Group::Mine, Group::Demo, Group::Benchmark, Group::Parallel, Group::Assembly, Group::Gpu, Group::Trace];

    pub fn title(self) -> &'static str {
        match self {
            Group::Mine => "Your programs",
            Group::Demo => "Built-in demos",
            Group::Benchmark => "Open-source benchmarks",
            Group::Parallel => "Multithreaded programs",
            Group::Assembly => "RISC-V assembly examples",
            Group::Gpu => "GPU kernels",
            Group::Trace => "Legacy gem5 traces",
        }
    }

    fn parse(s: &str) -> Option<Group> {
        Some(match s {
            "demo" => Group::Demo,
            "benchmark" => Group::Benchmark,
            "parallel" => Group::Parallel,
            "assembly" => Group::Assembly,
            "gpu" => Group::Gpu,
            "trace" => Group::Trace,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug)]
pub enum EntrySource {
    Demo(usize),
    File(PathBuf),
}

#[derive(Clone, Debug)]
pub struct Entry {
    /// The catalog key (`bin/coremark`, `gpu/saxpy.simt`, `demo/<name>`,
    /// `mine/<file>` for an imported program).
    pub key: String,
    pub title: String,
    pub about: String,
    pub tags: Vec<String>,
    pub group: Group,
    pub isa: &'static str,
    pub source: EntrySource,
    /// Simulated cycles per second when started from the catalog (0 = max).
    pub speed: u64,
    pub stresses: Vec<String>,
    pub size: String,
    pub inputs: String,
    pub modes: String,
    pub origin: String,
    /// Arguments after argv[0].
    pub args: Vec<String>,
    /// `key=value` machine overrides applied when started from the menu.
    pub config: Vec<String>,
    /// The GPU launch to set up.
    pub launch: Option<LaunchSetup>,
    /// The kernel to pick in a file that defines several.
    pub kernel: Option<String>,
    /// The launch plan a GPU kernel runs from (its inputs are structured
    /// data the plan holds): the whole plan runs, the kernel shown.
    pub plan: Option<PathBuf>,
    /// The metadata file of an imported program.
    pub saved: Option<PathBuf>,
    /// GPU program (shown in GPU mode only).
    pub gpu: bool,
}

impl Entry {
    pub fn is_gpu(&self) -> bool {
        self.gpu
    }

    /// Whether the entry belongs to `gpu` mode (GPU programs) or CPU mode
    /// (everything else, CPU programs that drive a GPU included). The menu
    /// and the Home tab both list with this rule.
    pub fn fits(&self, gpu: bool) -> bool {
        self.gpu == gpu
    }

    fn generic(key: String, title: String, group: Group, isa: &'static str, source: EntrySource) -> Entry {
        let gpu = group == Group::Gpu;
        let (about, origin) = match group {
            Group::Gpu => ("GPU kernel found in the examples.", "found in the examples folder"),
            Group::Trace => ("gem5 CSV trace found in the examples.", "found in the examples folder"),
            _ => ("Program found in the examples.", "found in the examples folder"),
        };
        Entry {
            key,
            title,
            about: about.into(),
            tags: vec![],
            group,
            isa,
            source,
            speed: default_speed(group),
            stresses: vec![],
            size: String::new(),
            inputs: String::new(),
            modes: String::new(),
            origin: origin.into(),
            args: vec![],
            config: vec![],
            launch: None,
            kernel: None,
            plan: None,
            saved: None,
            gpu,
        }
    }
}

/// One `[[program]]` table of `catalog.toml`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Info {
    pub key: String,
    pub title: String,
    pub about: String,
    pub stresses: Vec<String>,
    pub origin: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub size: String,
    #[serde(default)]
    pub inputs: String,
    #[serde(default)]
    pub modes: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub config: Vec<String>,
    pub speed: Option<u64>,
    pub group: Option<String>,
    pub launch: Option<LaunchInfo>,
    pub kernel: Option<String>,
    /// A launch plan (a key under examples/) the kernel runs from.
    pub plan: Option<String>,
}

/// A GPU launch as `catalog.toml` writes it.
#[derive(Clone, Debug, Deserialize, serde::Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LaunchInfo {
    pub grid: Vec<u32>,
    pub block: Vec<u32>,
    #[serde(default)]
    pub buffers: Vec<String>,
    #[serde(default)]
    pub scalars: String,
}

impl LaunchInfo {
    /// The Launch tab's setup; an error names what does not read.
    pub fn setup(&self) -> Result<LaunchSetup, String> {
        let dims = |v: &[u32], what: &str| -> Result<[u32; 3], String> {
            if v.is_empty() || v.len() > 3 || v.contains(&0) {
                return Err(format!("{what} needs 1 to 3 dimensions of at least 1"));
            }
            Ok([v[0], v.get(1).copied().unwrap_or(1), v.get(2).copied().unwrap_or(1)])
        };
        let mut buffers = Vec::new();
        for b in &self.buffers {
            let f: Vec<&str> = b.split(':').collect();
            let ty = BufType::ALL
                .into_iter()
                .find(|t| Some(&t.name()) == f.first())
                .ok_or_else(|| format!("buffer `{b}`: the type is u32, i32 or f32"))?;
            let count = f.get(1).and_then(|c| c.parse().ok()).ok_or_else(|| format!("buffer `{b}`: no count"))?;
            buffers.push(BufSpec { ty, count, init: f.get(2).unwrap_or(&"zero").to_string() });
        }
        Ok(LaunchSetup {
            grid: dims(&self.grid, "grid")?,
            block: dims(&self.block, "block")?,
            buffers,
            scalars: self.scalars.replace(',', " "),
        })
    }

    #[cfg(test)]
    pub fn from_setup(l: &LaunchSetup) -> LaunchInfo {
        LaunchInfo {
            grid: l.grid.to_vec(),
            block: l.block.to_vec(),
            buffers: l.buffers.iter().map(|b| format!("{}:{}:{}", b.ty.name(), b.count, b.init)).collect(),
            scalars: l.scalars.clone(),
        }
    }
}

#[derive(Deserialize)]
struct Doc {
    program: Vec<Info>,
}

/// The tables of `catalog.toml`.
pub fn infos() -> Result<Vec<Info>, String> {
    let v = simpipe_core::archlib::parse_text(DATA, true).map_err(|e| format!("catalog.toml: {e}"))?;
    serde_json::from_value::<Doc>(v).map(|d| d.program).map_err(|e| format!("catalog.toml: {e}"))
}

fn default_speed(g: Group) -> u64 {
    match g {
        Group::Demo => 20_000,
        Group::Assembly => 50_000,
        Group::Trace => 2_000,
        _ => 0,
    }
}

/// The directory that contains the examples (a checkout, the app bundle's
/// `Contents/Resources` or `<prefix>/share/simpipe`); see
/// [`simpipe_core::examples::root`].
pub fn repo_root() -> Option<PathBuf> {
    simpipe_core::examples::root()
}

fn sorted_files(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_file()).collect())
        .unwrap_or_default();
    v.sort();
    v
}

fn is_elf(p: &Path) -> bool {
    use std::io::Read;
    let mut b = [0u8; 4];
    std::fs::File::open(p).and_then(|mut f| f.read_exact(&mut b)).map(|_| &b == b"\x7fELF").unwrap_or(false)
}

/// The ISA label of an example file.
fn isa_of(key: &str) -> &'static str {
    let k = key.to_ascii_lowercase();
    if k.ends_with(".simt") {
        "SIMT"
    } else if k.ends_with(".cl") {
        "OpenCL"
    } else if k.ends_with(".spv") {
        "SPIR-V"
    } else if k.starts_with("gpu/") && k.ends_with(".toml") {
        "plan"
    } else if k.ends_with(".csv") {
        "trace"
    } else if k.starts_with("x86/") || k.contains("/x86/") {
        "x86-64"
    } else {
        "RISC-V"
    }
}

/// The group a key belongs to by default.
fn group_of(key: &str) -> Group {
    if key.starts_with("demo/") {
        Group::Demo
    } else if let Some(n) = key.strip_prefix("bin/") {
        if n.starts_with("mt-") || n.starts_with("par-") {
            Group::Parallel
        } else {
            Group::Benchmark
        }
    } else if key.starts_with("gpu/") {
        Group::Gpu
    } else if key.starts_with("legacy/traces/") {
        Group::Trace
    } else {
        Group::Assembly
    }
}

fn entry_from(info: &Info, isa: &'static str, source: EntrySource, ex: Option<&Path>) -> Entry {
    let group = info.group.as_deref().and_then(Group::parse).unwrap_or_else(|| group_of(&info.key));
    Entry {
        key: info.key.clone(),
        title: info.title.clone(),
        about: info.about.clone(),
        // The ISA has its own badge: a tag that repeats it is left out.
        tags: info.tags.iter().filter(|t| !t.eq_ignore_ascii_case(isa)).cloned().collect(),
        group,
        isa,
        source,
        speed: info.speed.unwrap_or_else(|| default_speed(group)),
        stresses: info.stresses.clone(),
        size: info.size.clone(),
        inputs: info.inputs.clone(),
        modes: info.modes.clone(),
        origin: info.origin.clone(),
        args: info.args.clone(),
        config: info.config.clone(),
        launch: info.launch.as_ref().and_then(|l| l.setup().ok()),
        kernel: info.kernel.clone(),
        plan: info.plan.as_ref().and_then(|p| ex.map(|ex| ex.join(p))).filter(|p| p.is_file()),
        saved: None,
        gpu: group == Group::Gpu,
    }
}

/// Built-in demos that are also bundled example files (demo key, file
/// key): the file's entry, with its ready launch, is listed; the demo only
/// stands in for it when the examples are not there.
const DEMO_FILES: [(&str, &str); 1] = [("demo/GPU: vector add", "gpu/vector_add.simt")];

/// Build the full catalog (without the user's programs).
pub fn build() -> Vec<Entry> {
    let infos = infos().unwrap_or_else(|e| {
        eprintln!("{e}");
        Vec::new()
    });
    build_from(&infos, repo_root().as_deref())
}

/// The catalog of `infos` over the examples in `root`.
pub fn build_from(infos: &[Info], root: Option<&Path>) -> Vec<Entry> {
    let mut out = Vec::new();
    for (i, d) in DEMOS.iter().enumerate() {
        let key = format!("demo/{}", d.name);
        let isa = if d.kind == DemoKind::Simt { "SIMT" } else { "RISC-V" };
        let mut e = match infos.iter().find(|x| x.key == key) {
            Some(info) => entry_from(info, isa, EntrySource::Demo(i), None),
            None => {
                let mut e = Entry::generic(key, d.name.into(), Group::Demo, isa, EntrySource::Demo(i));
                e.about = d.about.into();
                e.tags = d.tags.iter().filter(|t| !t.eq_ignore_ascii_case(isa)).map(|t| t.to_string()).collect();
                e.origin = "written for simpipe".into();
                e
            }
        };
        if d.kind == DemoKind::Simt {
            e.group = Group::Gpu;
            e.gpu = true;
        }
        out.push(e);
    }
    let Some(root) = root else { return out };
    let ex = root.join("examples");
    let mut described: Vec<PathBuf> = Vec::new();
    // Prebuilt binaries: RISC-V first (the primary ISA), then x86-64.
    for (dir, isa) in [("riscv", "RISC-V"), ("x86", "x86-64")] {
        for info in infos.iter().filter(|i| i.key.starts_with("bin/")) {
            let p = ex.join("bin").join(dir).join(&info.key[4..]);
            if p.is_file() {
                described.push(p.clone());
                out.push(entry_from(info, isa, EntrySource::File(p), Some(&ex)));
            }
        }
    }
    for info in infos.iter().filter(|i| !i.key.starts_with("bin/") && !i.key.starts_with("demo/")) {
        let p = ex.join(&info.key);
        if p.exists() {
            described.push(p.clone());
            out.push(entry_from(info, isa_of(&info.key), EntrySource::File(p), Some(&ex)));
        }
    }
    // Files of a known kind without a table.
    let rel = |p: &Path| p.strip_prefix(&ex).map(|r| r.to_string_lossy().replace('\\', "/")).unwrap_or_default();
    let has = |p: &Path, e: &str| simpipe_core::hostpath::has_extension(p, e);
    let found = |p: PathBuf, group: Group, out: &mut Vec<Entry>| {
        if described.contains(&p) {
            return;
        }
        let key = rel(&p);
        let name = p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        let title = if group == Group::Assembly && is_elf(&p) { format!("{name} (compiled example)") } else { name };
        out.push(Entry::generic(key.clone(), title, group, isa_of(&key), EntrySource::File(p)));
    };
    for p in sorted_files(&ex.join("riscv")).into_iter().filter(|p| has(p, "s")) {
        found(p, Group::Assembly, &mut out);
    }
    for p in
        sorted_files(&ex.join("riscv").join("build")).into_iter().chain(sorted_files(&ex.join("x86").join("build")))
    {
        if is_elf(&p) {
            found(p, Group::Assembly, &mut out);
        }
    }
    for d in ["gpu", "gpu/opencl", "gpu/opencl/suite", "gpu/plans"] {
        for p in sorted_files(&ex.join(d)) {
            if has(&p, "simt") || has(&p, "cl") || has(&p, "spv") || (has(&p, "toml") && d == "gpu/plans") {
                found(p, Group::Gpu, &mut out);
            }
        }
    }
    for p in sorted_files(&ex.join("legacy").join("traces")).into_iter().filter(|p| has(p, "csv")) {
        found(p, Group::Trace, &mut out);
    }
    let listed = |k: &str, out: &[Entry]| out.iter().any(|e| e.key == k);
    let doubles: Vec<&str> = DEMO_FILES.iter().filter(|(_, f)| listed(f, &out)).map(|(d, _)| *d).collect();
    out.retain(|e| !doubles.contains(&e.key.as_str()));
    // Keep the menu order of the groups, the file's order inside each.
    out.sort_by_key(|e| Group::ALL.iter().position(|g| *g == e.group));
    out
}

/// The entries of `group` for the mode: GPU programs in GPU mode, all the
/// others in CPU mode. The PROGRAM menu and the Home tab list with it.
pub fn for_mode(entries: &[Entry], gpu: bool, group: Group) -> Vec<&Entry> {
    entries.iter().filter(|e| e.group == group && e.fits(gpu)).collect()
}

/// The ISAs an entry is offered in (the same key under several ISAs).
fn isas(entries: &[Entry], e: &Entry) -> String {
    let mut v: Vec<&str> = entries.iter().filter(|x| x.key == e.key).map(|x| x.isa).collect();
    v.dedup();
    v.join(" / ")
}

/// The hover description of a catalog entry: a title line, the description,
/// then small caption rows (what it stresses, where it runs, its size,
/// inputs and origin).
pub fn tooltip_ui(ui: &mut egui::Ui, entries: &[Entry], e: &Entry) {
    ui.set_max_width(360.0);
    ui.spacing_mut().item_spacing.y = 3.0;
    ui.label(RichText::new(&e.title).family(theme::semibold()).size(13.5).color(theme::TEXT));
    ui.label(RichText::new(&e.about).size(12.5).color(theme::TEXT_2));
    ui.add_space(4.0);
    let mut runs = if e.gpu {
        match e.isa {
            "SIMT" => "GPU: SIMT, ITS and MIMD".to_string(),
            "plan" => "GPU launch plan".to_string(),
            isa => format!("GPU ({isa}, translated to SIMT)"),
        }
    } else {
        isas(entries, e)
    };
    if !e.modes.is_empty() {
        runs = format!("{runs}, {}", e.modes);
    }
    let rows = [
        ("Stresses", e.stresses.join(", ")),
        ("Runs on", runs),
        ("Size", e.size.clone()),
        ("Inputs", e.inputs.clone()),
        ("Origin", e.origin.clone()),
    ];
    egui::Grid::new(("catalog_tip", &e.key)).num_columns(2).spacing([10.0, 3.0]).max_col_width(280.0).show(ui, |ui| {
        for (k, v) in rows {
            if v.is_empty() {
                continue;
            }
            ui.label(theme::caption(k));
            ui.add(egui::Label::new(RichText::new(v).size(12.0).color(theme::TEXT_2)).wrap());
            ui.end_row();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn catalog_has_demos_and_known_benchmarks() {
        let c = build_from(&infos().unwrap(), Some(&root()));
        assert!(c.iter().filter(|e| matches!(e.source, EntrySource::Demo(_))).count() >= 4);
        assert!(c.iter().any(|e| e.title == "CoreMark" && e.isa == "RISC-V"));
        assert!(c.iter().any(|e| e.title == "CoreMark" && e.isa == "x86-64"));
        // The v1 sample traces, from examples/legacy/traces.
        assert!(c.iter().any(|e| e.group == Group::Trace && e.key == "legacy/traces/histtab_tid_0_ctr_0.csv"));
        // Groups in menu order.
        let pos: Vec<usize> = c.iter().map(|e| Group::ALL.iter().position(|g| *g == e.group).unwrap()).collect();
        assert!(pos.windows(2).all(|w| w[0] <= w[1]));
    }

    /// Every table reads, names an existing program once, and every listed
    /// program has a description and an origin.
    #[test]
    fn every_entry_is_described() {
        let infos = infos().expect("catalog.toml reads");
        let ex = root().join("examples");
        let mut keys = std::collections::HashSet::new();
        for i in &infos {
            assert!(keys.insert(i.key.clone()), "{}: listed twice", i.key);
            for (f, v) in [("title", &i.title), ("about", &i.about), ("origin", &i.origin)] {
                assert!(!v.trim().is_empty(), "{}: empty {f}", i.key);
            }
            assert!((1..=4).contains(&i.stresses.len()), "{}: 1 to 4 stresses", i.key);
            assert!(i.tags.len() <= 3, "{}: at most 3 tags", i.key);
            let exists = match i.key.split_once('/') {
                Some(("demo", n)) => DEMOS.iter().any(|d| d.name == n),
                Some(("bin", n)) => ex.join("bin/riscv").join(n).is_file() || ex.join("bin/x86").join(n).is_file(),
                _ => ex.join(&i.key).exists(),
            };
            assert!(exists, "{}: no such program", i.key);
            if let Some(g) = &i.group {
                assert!(Group::parse(g).is_some(), "{}: unknown group {g}", i.key);
            }
            if let Some(l) = &i.launch {
                l.setup().unwrap_or_else(|e| panic!("{}: {e}", i.key));
            }
            // A GPU kernel starts with a launch or from its launch plan,
            // which must launch it.
            let kernel_file = i.key.starts_with("gpu/") && !i.key.starts_with("gpu/plans/");
            if kernel_file {
                assert!(i.launch.is_some() || i.plan.is_some(), "{}: needs a launch or a plan", i.key);
                assert!(!(i.launch.is_some() && i.plan.is_some()), "{}: a launch and a plan", i.key);
            }
            if let Some(plan) = &i.plan {
                assert!(kernel_file, "{}: only GPU kernels run from a plan", i.key);
                let p = ex.join(plan);
                assert!(p.is_file(), "{}: no plan {plan}", i.key);
                let plans =
                    simpipe_core::gpu::plan::PlanFile::bundled_for_kernel(&ex.join(&i.key), i.kernel.as_deref());
                assert!(
                    plans.iter().any(|q| std::fs::canonicalize(q).ok() == std::fs::canonicalize(&p).ok()),
                    "{}: {plan} does not launch it ({plans:?})",
                    i.key
                );
            }
            let lower = format!("{} {}", i.about, i.title).to_lowercase();
            for w in ["warp", "cuda", "real programs"] {
                assert!(!lower.contains(w), "{}: vendor or banned wording `{w}`", i.key);
            }
        }
        let c = build_from(&infos, Some(&root()));
        for e in &c {
            assert!(!e.about.trim().is_empty() && !e.origin.trim().is_empty(), "{}", e.key);
            assert!(e.about != "Program found in the examples.", "{}: add a table to catalog.toml", e.key);
            assert!(e.about != "GPU kernel found in the examples.", "{}: add a table to catalog.toml", e.key);
            assert!(e.about != "gem5 CSV trace found in the examples.", "{}: add a table to catalog.toml", e.key);
        }
    }

    /// GPU mode lists only GPU programs, CPU mode everything else; CPU
    /// programs that drive a GPU stay in CPU mode.
    #[test]
    fn each_mode_lists_its_own_groups() {
        let c = build_from(&infos().unwrap(), Some(&root()));
        let groups = |gpu: bool| -> Vec<Group> {
            Group::ALL.into_iter().filter(|g| !for_mode(&c, gpu, *g).is_empty()).collect()
        };
        assert_eq!(groups(true), vec![Group::Gpu]);
        assert_eq!(groups(false), vec![Group::Demo, Group::Benchmark, Group::Parallel, Group::Assembly, Group::Trace]);
        let gpu: Vec<&Entry> = Group::ALL.iter().flat_map(|g| for_mode(&c, true, *g)).collect();
        assert!(gpu.iter().all(|e| matches!(e.isa, "SIMT" | "OpenCL" | "SPIR-V" | "plan")));
        assert!(gpu.iter().any(|e| e.isa == "OpenCL") && gpu.iter().any(|e| e.isa == "plan"));
        let hetero = c.iter().find(|e| e.key == "bin/hetero_demo").expect("the heterogeneous demo");
        assert!(hetero.fits(false) && !hetero.fits(true));
    }

    /// No card repeats its ISA badge as a tag, and a demo that is also an
    /// example file is listed once (as the file, with its launch), the demo
    /// standing in when the examples are not there.
    #[test]
    fn no_duplicate_tags_or_entries() {
        let infos = infos().unwrap();
        let c = build_from(&infos, Some(&root()));
        for e in &c {
            assert!(!e.tags.iter().any(|t| t.eq_ignore_ascii_case(e.isa)), "{}: tag repeats {}", e.key, e.isa);
        }
        for (demo, file) in DEMO_FILES {
            assert!(c.iter().any(|e| e.key == file), "{file}");
            assert!(!c.iter().any(|e| e.key == demo), "{demo} listed beside {file}");
        }
        let alone = build_from(&infos, None);
        assert!(DEMO_FILES.iter().all(|(demo, _)| alone.iter().any(|e| e.key == *demo)));
    }

    #[test]
    fn launches_read_from_the_table() {
        let l = LaunchInfo {
            grid: vec![16],
            block: vec![256],
            buffers: vec!["f32:4096:iota".into(), "u32:8".into()],
            scalars: "4096, 2.0".into(),
        };
        let s = l.setup().unwrap();
        assert_eq!((s.grid, s.block), ([16, 1, 1], [256, 1, 1]));
        assert_eq!(s.buffers[1], BufSpec { ty: BufType::U32, count: 8, init: "zero".into() });
        assert_eq!(s.scalars, "4096  2.0");
        assert_eq!(LaunchInfo::from_setup(&s).setup().unwrap(), s);
        assert!(LaunchInfo { grid: vec![], ..l.clone() }.setup().is_err());
        assert!(LaunchInfo { buffers: vec!["f64:3".into()], ..l }.setup().is_err());
    }
}
