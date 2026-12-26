//! Golden and structural tests of the architecture figures.
//!
//! Regenerate the golden files with `SIMPIPE_BLESS=1 cargo test -p
//! simpipe-core --lib figure::`. Set `SIMPIPE_FIGURE_OUT=<dir>` to write
//! every review case there (render them with `rsvg-convert` to look).

use super::*;
use crate::config::CustomUnit;
use crate::gpu::config::GpuCustomUnit;
use crate::mem::noc::{McPlacement, Topology};

fn cpu(p: &str) -> SimConfig {
    crate::config::preset(p).unwrap()
}

fn gpu(p: &str) -> GpuConfig {
    crate::gpu::preset(p).unwrap()
}

fn multicore(p: &str, cores: u32, topo: Topology) -> SimConfig {
    let mut c = cpu(p);
    c.cores = cores;
    c.mem.noc.topology = topo;
    c.name = format!("{p} · {cores} cores · {}", topo.name());
    c
}

fn mesh16() -> SimConfig {
    let mut c = multicore("ooo-large", 16, Topology::Mesh);
    c.mem.noc.mc_placement = McPlacement::Edges;
    c.mem.dram.channels = 4;
    c.name = "mesh-16".into();
    c
}

fn hetero() -> SimConfig {
    let mut c = cpu("ooo-medium");
    c.gpu.preset = "research-medium".into();
    c.name = "hetero".into();
    c
}

/// A CPU with a Rust and a Python custom unit.
fn cpu_custom() -> SimConfig {
    let mut c = cpu("ooo-medium");
    c.name = "accel-cpu".into();
    c.custom.units = vec![
        CustomUnit {
            name: "mac".into(),
            slot: 0,
            impl_: "builtin:mac_array".into(),
            count: 2,
            latency: 4,
            ..Default::default()
        },
        CustomUnit {
            name: "conv".into(),
            slot: 1,
            impl_: "python:accel.conv:Conv2d".into(),
            latency: 12,
            ..Default::default()
        },
    ];
    c
}

/// A GPU with a Rust and a Python custom unit.
fn gpu_custom() -> GpuConfig {
    let mut g = gpu("edu-small");
    g.name = "accel-gpu".into();
    g.custom_units = vec![
        GpuCustomUnit { name: "tmma".into(), impl_: "builtin:tile_mma".into(), units: 2, ..Default::default() },
        GpuCustomUnit { name: "pymma".into(), impl_: "python:kernels.mma:TileMma".into(), ..Default::default() },
    ];
    g
}

enum Cfg {
    Cpu(Box<SimConfig>),
    Gpu(Box<GpuConfig>),
}

impl Cfg {
    fn chip(&self, o: &FigureOptions) -> Chip {
        match self {
            Cfg::Cpu(c) => cpu::chip(c, o),
            Cfg::Gpu(g) => gpu::chip(g, o),
        }
    }
    fn svg(&self, o: &FigureOptions) -> String {
        match self {
            Cfg::Cpu(c) => cpu_figure(c, o),
            Cfg::Gpu(g) => gpu_figure(g, o),
        }
    }
}

fn opts(theme: Theme, detail: Detail, width: u32) -> FigureOptions {
    FigureOptions { theme, detail, width, title: None }
}

/// Every review case: (name, configuration, options).
fn cases() -> Vec<(String, Cfg, FigureOptions)> {
    let d = FigureOptions::default();
    let mut v: Vec<(String, Cfg, FigureOptions)> = Vec::new();
    for (p, _) in crate::config::PRESETS {
        v.push((format!("cpu-{p}"), Cfg::Cpu(Box::new(cpu(p))), d.clone()));
    }
    for p in crate::gpu::PRESETS {
        v.push((format!("gpu-{p}"), Cfg::Gpu(Box::new(gpu(p))), d.clone()));
    }
    let mut m4 = multicore("ooo-medium", 4, Topology::Mesh);
    m4.mem.noc.mc_placement = McPlacement::Corners;
    m4.mem.dram.channels = 2;
    v.push(("cpu-mesh-4".into(), Cfg::Cpu(Box::new(m4)), d.clone()));
    v.push(("cpu-mesh-16".into(), Cfg::Cpu(Box::new(mesh16())), d.clone()));
    v.push(("cpu-mesh-64".into(), Cfg::Cpu(Box::new(multicore("ooo-small", 64, Topology::Mesh))), d.clone()));
    let mut r8 = multicore("ooo-medium", 8, Topology::Ring);
    r8.mem.noc.mc_placement = McPlacement::Edges;
    r8.mem.dram.channels = 2;
    v.push(("cpu-ring-8".into(), Cfg::Cpu(Box::new(r8)), d.clone()));
    v.push(("cpu-ring-4".into(), Cfg::Cpu(Box::new(multicore("inorder-dual", 4, Topology::Ring))), d.clone()));
    v.push(("cpu-xbar-4".into(), Cfg::Cpu(Box::new(multicore("ooo-medium", 4, Topology::Crossbar))), d.clone()));
    v.push(("cpu-bus-2".into(), Cfg::Cpu(Box::new(multicore("inorder-dual", 2, Topology::None))), d.clone()));
    v.push(("cpu-bus-12".into(), Cfg::Cpu(Box::new(multicore("ooo-medium", 12, Topology::None))), d.clone()));
    v.push(("cpu-bus-64".into(), Cfg::Cpu(Box::new(multicore("ooo-medium", 64, Topology::None))), d.clone()));
    v.push(("cpu-hetero".into(), Cfg::Cpu(Box::new(hetero())), d.clone()));
    v.push(("cpu-custom".into(), Cfg::Cpu(Box::new(cpu_custom())), d.clone()));
    let mut c4 = cpu_custom();
    c4.cores = 4;
    v.push(("cpu-custom-4".into(), Cfg::Cpu(Box::new(c4)), d.clone()));
    v.push(("gpu-custom".into(), Cfg::Gpu(Box::new(gpu_custom())), d.clone()));
    let mut g1 = gpu_custom();
    g1.num_sms = 1;
    v.push(("gpu-custom-1".into(), Cfg::Gpu(Box::new(g1)), d.clone()));
    let mut g128 = gpu("research-large");
    g128.num_sms = 128;
    g128.l2_slices = 8;
    v.push(("gpu-128".into(), Cfg::Gpu(Box::new(g128)), d.clone()));
    let dark = opts(Theme::Dark, Detail::Auto, 1200);
    v.push(("cpu-mesh-16-dark".into(), Cfg::Cpu(Box::new(mesh16())), dark.clone()));
    v.push(("cpu-custom-dark".into(), Cfg::Cpu(Box::new(cpu_custom())), dark.clone()));
    v.push(("gpu-research-medium-dark".into(), Cfg::Gpu(Box::new(gpu("research-medium"))), dark));
    let chip = opts(Theme::Light, Detail::Chip, 1200);
    let core = opts(Theme::Light, Detail::Core, 1200);
    v.push(("cpu-mesh-16-chip".into(), Cfg::Cpu(Box::new(mesh16())), chip.clone()));
    v.push(("cpu-mesh-16-core".into(), Cfg::Cpu(Box::new(mesh16())), core.clone()));
    v.push(("cpu-bus-64-core".into(), Cfg::Cpu(Box::new(multicore("ooo-medium", 64, Topology::None))), core.clone()));
    v.push(("cpu-bus-12-chip".into(), Cfg::Cpu(Box::new(multicore("ooo-medium", 12, Topology::None))), chip.clone()));
    v.push(("gpu-research-large-chip".into(), Cfg::Gpu(Box::new(gpu("research-large"))), chip));
    v.push(("gpu-research-medium-core".into(), Cfg::Gpu(Box::new(gpu("research-medium"))), core));
    let narrow = opts(Theme::Light, Detail::Auto, 640);
    v.push(("cpu-ooo-medium-640".into(), Cfg::Cpu(Box::new(cpu("ooo-medium"))), narrow.clone()));
    v.push(("cpu-hetero-640".into(), Cfg::Cpu(Box::new(hetero())), narrow.clone()));
    v.push(("gpu-edu-small-640".into(), Cfg::Gpu(Box::new(gpu("edu-small"))), narrow));
    v.push((
        "gpu-research-medium-1800".into(),
        Cfg::Gpu(Box::new(gpu("research-medium"))),
        opts(Theme::Light, Detail::Auto, 1800),
    ));
    v
}

/// The golden files: each CPU and GPU preset, a 16-core mesh, a hybrid,
/// custom units, and one dark figure.
const GOLDEN: &[&str] = &[
    "cpu-inorder-scalar",
    "cpu-inorder-dual",
    "cpu-simpipe-mt",
    "cpu-ooo-small",
    "cpu-ooo-medium",
    "cpu-ooo-large",
    "cpu-ideal",
    "cpu-mesh-16",
    "cpu-hetero",
    "cpu-custom",
    "gpu-edu-tiny",
    "gpu-edu-small",
    "gpu-research-medium",
    "gpu-research-large",
    "gpu-custom",
    "cpu-mesh-16-dark",
];

/// The SVG with the version in the footer masked, so a version bump does
/// not change the golden files.
fn masked(svg: &str) -> String {
    svg.replace(&format!("simpipe {}", crate::VERSION), "simpipe VERSION")
}

#[test]
fn golden_svgs() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/figure/testdata");
    let bless = std::env::var("SIMPIPE_BLESS").is_ok_and(|v| v == "1");
    let all = cases();
    let mut stale = Vec::new();
    for name in GOLDEN {
        let (_, c, o) = all.iter().find(|(n, _, _)| n == name).expect("golden case exists");
        let svg = masked(&c.svg(o));
        let path = dir.join(format!("{name}.svg"));
        if bless {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(&path, &svg).unwrap();
        } else if std::fs::read_to_string(&path).map(|g| g.replace("\r\n", "\n")).ok().as_deref() != Some(&svg) {
            stale.push(name.to_string());
        }
    }
    assert!(stale.is_empty(), "figures differ from figure/testdata (SIMPIPE_BLESS=1 to update): {stale:?}");
}

/// Render every case to `SIMPIPE_FIGURE_OUT` (a directory), for review.
#[test]
fn dump_for_review() {
    let Ok(dir) = std::env::var("SIMPIPE_FIGURE_OUT") else { return };
    for (name, c, o) in cases() {
        std::fs::write(format!("{dir}/{name}.svg"), c.svg(&o)).unwrap();
    }
}

/// Render the configurations listed in `$SIMPIPE_FIGURE_CFG/manifest.txt`
/// (`name cpu|gpu light|dark auto|chip|core width`, each `name.json` a
/// complete configuration) to `SIMPIPE_FIGURE_OUT`, for review.
#[test]
fn dump_manifest_for_review() {
    let (Ok(cfg), Ok(out)) = (std::env::var("SIMPIPE_FIGURE_CFG"), std::env::var("SIMPIPE_FIGURE_OUT")) else { return };
    let manifest = std::fs::read_to_string(format!("{cfg}/manifest.txt")).unwrap();
    for line in manifest.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let o = FigureOptions {
            theme: Theme::from_name(f[2]).unwrap(),
            detail: Detail::from_name(f[3]).unwrap(),
            width: f[4].parse().unwrap(),
            title: None,
        };
        let text = std::fs::read_to_string(format!("{cfg}/{}.json", f[0])).unwrap();
        let svg = if f[1] == "gpu" {
            gpu_figure(&serde_json::from_str::<GpuConfig>(&text).unwrap(), &o)
        } else {
            cpu_figure(&SimConfig::from_json(&text).unwrap(), &o)
        };
        std::fs::write(format!("{out}/{}.svg", f[0]), svg).unwrap();
    }
}

/// Check that `s` is well-formed XML (balanced tags, quoted attributes,
/// escaped text); return the number of elements.
fn well_formed(s: &str) -> Result<usize, String> {
    let b = s.as_bytes();
    let mut stack: Vec<&str> = Vec::new();
    let mut i = 0;
    let mut elements = 0;
    let entity_ok = |at: usize| ["&amp;", "&lt;", "&gt;", "&quot;", "&#39;"].iter().any(|e| s[at..].starts_with(e));
    while i < b.len() {
        match b[i] {
            b'<' if b.get(i + 1) == Some(&b'/') => {
                let end = s[i..].find('>').ok_or("unterminated closing tag")? + i;
                let name = &s[i + 2..end];
                if stack.pop() != Some(name) {
                    return Err(format!("unbalanced </{name}> at {i}"));
                }
                i = end + 1;
            }
            b'<' => {
                let mut j = i + 1;
                while j < b.len() && !matches!(b[j], b' ' | b'/' | b'>') {
                    j += 1;
                }
                let name = &s[i + 1..j];
                if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric()) {
                    return Err(format!("bad tag name `{name}` at {i}"));
                }
                // Attributes: name="value" pairs.
                loop {
                    while j < b.len() && b[j] == b' ' {
                        j += 1;
                    }
                    match b.get(j) {
                        Some(b'>') => {
                            stack.push(name);
                            j += 1;
                            break;
                        }
                        Some(b'/') if b.get(j + 1) == Some(&b'>') => {
                            j += 2;
                            break;
                        }
                        Some(_) => {
                            let eq = s[j..].find('=').ok_or("attribute without value")? + j;
                            let an = &s[j..eq];
                            if an.is_empty() || !an.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == ':') {
                                return Err(format!("bad attribute `{an}` in <{name}>"));
                            }
                            if b.get(eq + 1) != Some(&b'"') {
                                return Err(format!("unquoted attribute `{an}` in <{name}>"));
                            }
                            let close = s[eq + 2..].find('"').ok_or("unterminated attribute")? + eq + 2;
                            let val = &s[eq + 2..close];
                            if val.contains('<') {
                                return Err(format!("`<` in attribute `{an}`"));
                            }
                            for (k, _) in val.match_indices('&') {
                                if !entity_ok(eq + 2 + k) {
                                    return Err(format!("bare `&` in attribute `{an}`"));
                                }
                            }
                            j = close + 1;
                        }
                        None => return Err("unterminated tag".into()),
                    }
                }
                elements += 1;
                i = j;
            }
            b'&' => {
                if !entity_ok(i) {
                    return Err(format!("bare `&` in text at {i}"));
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    if !stack.is_empty() {
        return Err(format!("unclosed elements: {stack:?}"));
    }
    Ok(elements)
}

#[test]
fn xml_checker_rejects_bad_documents() {
    assert!(well_formed(r#"<svg a="1"><g><rect x="1"/></g></svg>"#).is_ok());
    assert!(well_formed(r#"<svg><g></svg>"#).is_err());
    assert!(well_formed(r#"<svg a=1></svg>"#).is_err());
    assert!(well_formed(r#"<svg>a & b</svg>"#).is_err());
    assert!(well_formed(r#"<svg a="<"></svg>"#).is_err());
}

#[test]
fn every_figure_is_well_formed_deterministic_and_laid_out() {
    for (name, c, o) in cases() {
        let svg = c.svg(&o);
        assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""), "{name}");
        let n = well_formed(&svg).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(n > 20, "{name}: {n} elements");
        assert_eq!(svg, c.svg(&o), "{name}: not deterministic");
        // No number is cut: no truncated text holds a numeric token.
        for t in svg.split("<text").skip(1) {
            let body = &t[t.find('>').unwrap() + 1..t.find("</text>").unwrap()];
            assert!(!svg::truncates_a_number(body), "{name}: truncated number in `{body}`");
        }
        // No ids, no style element (figures are inlined side by side).
        assert!(!svg.contains(" id=\"") && !svg.contains("<style"), "{name}");

        let chip = c.chip(&o);
        let sc = Scene::build(&chip, &o);
        let canvas = Rect::new(0.0, 0.0, sc.w, sc.h);
        // Every block inside its parent, siblings apart, ids unique.
        let mut ids = std::collections::BTreeSet::new();
        for nd in sc.nodes() {
            assert!(ids.insert(nd.block.id.clone()), "{name}: duplicate id {}", nd.block.id);
            assert!(canvas.contains(&nd.rect), "{name}: {} outside the canvas", nd.block.id);
            assert!(nd.rect.w >= 0.0 && nd.rect.h >= 0.0, "{name}: {} negative", nd.block.id);
            for (i, a) in nd.children.iter().enumerate() {
                assert!(
                    nd.rect.contains(&a.rect),
                    "{name}: {} outside {}: {:?} {:?}",
                    a.block.id,
                    nd.block.id,
                    a.rect,
                    nd.rect
                );
                for z in &nd.children[i + 1..] {
                    assert!(!a.rect.overlaps(&z.rect), "{name}: {} overlaps {}", a.block.id, z.block.id);
                }
            }
            // Coordinates on the half-pixel grid.
            for v in [nd.rect.x, nd.rect.y, nd.rect.w, nd.rect.h] {
                assert_eq!((v * 2.0).fract(), 0.0, "{name}: {} off the grid", nd.block.id);
            }
        }
        // Bands (and the side column) apart from each other.
        let mut tops: Vec<Rect> = sc.bands.iter().map(|b| b.rect).collect();
        tops.extend(sc.side.as_ref().map(|s| s.rect));
        for (i, a) in tops.iter().enumerate() {
            for z in &tops[i + 1..] {
                assert!(!a.overlaps(z), "{name}: bands overlap");
            }
        }
        // Every link drawn, inside the canvas, orthogonal.
        assert!(sc.wires.len() >= chip.links.len(), "{name}: links lost");
        for w in &sc.wires {
            for p in &w.pts {
                assert!(p.0 >= 0.0 && p.0 <= sc.w && p.1 >= 0.0 && p.1 <= sc.h, "{name}: wire off canvas");
            }
            for s in w.pts.windows(2) {
                assert!(s[0].0 == s[1].0 || s[0].1 == s[1].1, "{name}: diagonal wire {:?}", w.pts);
            }
        }
        // Wires never cross, overlap or run closer than 6 px side by side.
        wires_apart(&name, &sc.wires);
        // Every core links to the interconnect (or the next level) once.
        if let Cfg::Cpu(c) = &c {
            let n = c.cores;
            let mesh = c.mem.noc.topology == Topology::Mesh && !c.mem.perfect;
            if !mesh && (n <= 16 || o.detail == Detail::Core) {
                let cores: Vec<u32> = if o.detail == Detail::Core { vec![0] } else { (0..n).collect() };
                for i in cores {
                    let own = |id: &str| id == format!("core{i}") || id.starts_with(&format!("core{i}."));
                    let k = chip.links.iter().filter(|l| own(&l.from)).count();
                    assert_eq!(k, 1, "{name}: core {i} has {k} links");
                }
            }
        }
        // Links join adjacent bands only, between existing blocks.
        for l in &chip.links {
            assert!(chip.blocks().iter().any(|b| b.id == l.from), "{name}: link from unknown {}", l.from);
            assert!(chip.blocks().iter().any(|b| b.id == l.to), "{name}: link to unknown {}", l.to);
        }
    }
}

/// No two wires cross, overlap or run side by side closer than 6 px.
fn wires_apart(name: &str, wires: &[route::Wire]) {
    type Seg = (bool, f64, f64, f64); // vertical?, fixed coordinate, from, to
    let segs = |w: &route::Wire| -> Vec<Seg> {
        w.pts
            .windows(2)
            .filter(|p| p[0] != p[1])
            .map(|p| {
                if p[0].0 == p[1].0 {
                    (true, p[0].0, p[0].1.min(p[1].1), p[0].1.max(p[1].1))
                } else {
                    (false, p[0].1, p[0].0.min(p[1].0), p[0].0.max(p[1].0))
                }
            })
            .collect()
    };
    let all: Vec<Vec<Seg>> = wires.iter().map(segs).collect();
    for i in 0..all.len() {
        for j in i + 1..all.len() {
            for a in &all[i] {
                for b in &all[j] {
                    if a.0 != b.0 {
                        let (v, h) = if a.0 { (a, b) } else { (b, a) };
                        let cross = v.1 > h.2 + 0.5 && v.1 < h.3 - 0.5 && h.1 > v.2 + 0.5 && h.1 < v.3 - 0.5;
                        assert!(
                            !cross,
                            "{name}: wires {i} and {j} cross at ({}, {}): {:?} {:?}",
                            v.1, h.1, wires[i].pts, wires[j].pts
                        );
                    } else {
                        let overlap = a.3.min(b.3) - a.2.max(b.2);
                        assert!(
                            overlap <= 2.0 || (a.1 - b.1).abs() >= 6.0,
                            "{name}: wires {i} and {j} run {} px apart: {:?} {:?}",
                            (a.1 - b.1).abs(),
                            wires[i].pts,
                            wires[j].pts
                        );
                    }
                }
            }
        }
    }
}

/// DRAM channel `c` is wired from the tile (mesh) or stop (ring) of its
/// memory controller, for every placement and for meshes the cores do not
/// fill; with no controllers on the network, from the network itself.
#[test]
fn dram_links_start_at_their_memory_controllers() {
    let o = FigureOptions::default();
    for topo in [Topology::Mesh, Topology::Ring] {
        for (cores, cols, ch) in
            [(7, 0, 3), (5, 3, 3), (16, 0, 4), (16, 0, 8), (16, 0, 2), (9, 0, 6), (4, 0, 5), (3, 3, 2)]
        {
            for place in [McPlacement::None, McPlacement::Corners, McPlacement::Edges] {
                let mut c = multicore("ooo-medium", cores, topo);
                c.mem.noc.mesh_columns = cols;
                c.mem.noc.mc_placement = place;
                c.mem.dram.channels = ch;
                let what = format!("{} {cores} cores {cols} cols {ch} ch {}", topo.name(), place.name());
                let chip = cpu::chip(&c, &o);
                let dram: Vec<&model::Link> = chip.links.iter().filter(|l| l.to.starts_with("dram.")).collect();
                let slices = crate::mem::coherence::l3_slices(&c) as usize;
                let stats = crate::mem::noc::Noc::with_mcs(&c.mem.noc, cores as usize, slices, ch as usize).stats;
                let net = if topo == Topology::Mesh { "mesh" } else { "ring" };
                if place == McPlacement::None {
                    assert!(dram.iter().all(|l| l.from == net), "{what}: {dram:?}");
                    assert_eq!(dram.len(), ch as usize, "{what}");
                    continue;
                }
                assert_eq!(dram.len(), ch as usize, "{what}");
                for chn in 0..ch {
                    let l = dram.iter().find(|l| l.to == format!("dram.ch{chn}")).expect("a link per channel");
                    let at = if topo == Topology::Mesh { "mesh.t" } else { "ring.s" };
                    assert_eq!(l.from, format!("{at}{}", stats.mc_tiles[chn as usize]), "{what}: channel {chn}");
                }
                // The drawn wire starts on that tile and never crosses one.
                let sc = Scene::build(&chip, &o);
                for w in sc.wires.iter().filter(|w| w.kind == Kind::Dram) {
                    let p0 = w.pts[0];
                    let tiles: Vec<&layout::Node> =
                        sc.nodes().into_iter().filter(|n| n.block.id.starts_with(&format!("{net}."))).collect();
                    assert!(
                        tiles.iter().any(|t| {
                            let r = t.rect;
                            p0.0 >= r.x - 0.5
                                && p0.0 <= r.right() + 0.5
                                && p0.1 >= r.y - 0.5
                                && p0.1 <= r.bottom() + 0.5
                        }),
                        "{what}: a DRAM wire starts off the network at {p0:?}"
                    );
                    for t in tiles.iter().filter(|t| matches!(t.block.shape, model::Shape::Tile(_))) {
                        let r = t.rect;
                        for s in w.pts.windows(2) {
                            let (x0, x1) = (s[0].0.min(s[1].0), s[0].0.max(s[1].0));
                            let (y0, y1) = (s[0].1.min(s[1].1), s[0].1.max(s[1].1));
                            let inside =
                                x0 < r.right() - 0.5 && x1 > r.x + 0.5 && y0 < r.bottom() - 0.5 && y1 > r.y + 0.5;
                            assert!(!inside, "{what}: a DRAM wire crosses tile {}", t.block.id);
                        }
                    }
                }
                wires_apart(&what, &sc.wires);
            }
        }
    }
}

/// The figure's lane operations follow the engine's occupancy rule (an SG
/// holds a pipeline for `ceil(sg_size / lanes)` cycles), as does the
/// roofline's compute peak.
#[test]
fn lane_operations_follow_the_occupancy_rule() {
    let mut g = gpu("research-medium");
    for (lanes, mimd, want) in
        [(16, false, 64), (64, false, 128), (24, false, 64), (8, false, 32), (16, true, 64), (64, true, 256)]
    {
        g.alu.lanes = lanes;
        g.exec_model = if mimd { crate::gpu::config::ExecModel::Mimd } else { crate::gpu::config::ExecModel::Simt };
        assert_eq!(gpu::cu_lane_ops(&g), want, "{lanes} lanes, mimd {mimd}");
        let fp32 = crate::gpu::profile::compute_peaks(&g)[0].1;
        assert_eq!(fp32, 2.0 * gpu::lane_ops(&g) as f64, "{lanes} lanes, mimd {mimd}: roofline peak");
    }
}

/// The schedulers bound the lane operations too: one scheduler of one
/// issue slot feeds four 16-lane ALUs with one SG instruction per cycle,
/// 32 lane operations, not 64 (on edu-small's 4 CUs the roofline peak used
/// to be 512 op/cycle where the kernel can reach at most 256). Odd lane
/// counts keep the occupancy rule.
#[test]
fn lane_operations_are_bounded_by_issue() {
    let mut g = gpu("edu-small");
    (g.schedulers_per_sm, g.issue_width, g.alu.units) = (1, 1, 4);
    assert_eq!((g.num_sms, g.alu.lanes), (4, 16));
    assert_eq!(gpu::cu_lane_ops(&g), 32);
    assert_eq!(crate::gpu::profile::compute_peaks(&g)[0].1, 256.0);
    g.issue_width = 2;
    assert_eq!(gpu::cu_lane_ops(&g), 64);
    // Three 24-lane units: an SG takes two passes, 16 lanes each per cycle.
    (g.schedulers_per_sm, g.alu.units, g.alu.lanes) = (4, 3, 24);
    assert_eq!(gpu::cu_lane_ops(&g), 48);
    // MIMD: one issue slot per core.
    g.exec_model = crate::gpu::config::ExecModel::Mimd;
    (g.mimd.cores_per_sm, g.issue_width) = (16, 1);
    assert_eq!(gpu::cu_lane_ops(&g), 16);
}

/// MIMD CUs are drawn as scalar cores with scalar units.
#[test]
fn mimd_is_drawn_as_scalar_cores() {
    let mut g = gpu("research-medium");
    g.exec_model = crate::gpu::config::ExecModel::Mimd;
    let (cores, tpc) = g.mimd_shape();
    let svg = gpu_figure(&g, &FigureOptions::default());
    assert!(svg.contains(&format!("{cores} cores × {tpc} threads")), "MIMD shape");
    assert!(svg.contains("scalar") && !svg.contains("Sched 0"), "no SG schedulers");
}

/// Many custom units: six cards, then one counting the rest by kind.
#[test]
fn many_custom_units_are_summarised() {
    let mut c = cpu("ooo-medium");
    c.custom.units = (0..64)
        .map(|i| CustomUnit {
            name: format!("u{i}"),
            slot: (i % 4) as u8,
            impl_: if i % 2 == 0 { "builtin:mac_array".into() } else { "python:m:Cls".into() },
            ..Default::default()
        })
        .collect();
    let chip = cpu::chip(&c, &FigureOptions::default());
    let cards = chip.blocks().iter().filter(|b| b.id.starts_with("core0.cx.")).count();
    assert_eq!(cards, cpu::CUSTOM_SHOWN + 1);
    let svg = cpu_figure(&c, &FigureOptions::default());
    assert!(svg.contains("+58 more") && svg.contains("29 Rust · 29 Python"));
    assert!(svg.contains("Custom unit (Rust)") && svg.contains("Custom unit (Python)"));
    let sc_h = Scene::build(&chip, &FigureOptions::default()).h;
    assert!(sc_h < 1000.0, "{sc_h} px tall");
}

#[test]
fn every_pool_and_custom_unit_is_drawn() {
    let check_cpu = |c: &SimConfig, o: &FigureOptions| {
        let chip = cpu::chip(c, o);
        let svg = cpu_figure(c, o);
        let ids: Vec<String> = chip.blocks().iter().map(|b| b.id.clone()).collect();
        let fus = if c.model == crate::config::CoreModel::Ooo { &c.ooo.fus } else { &c.inorder.fus };
        for p in fus {
            assert!(ids.contains(&format!("core0.fu.{}", p.name)), "{}: pool {}", c.name, p.name);
            assert!(svg.contains(&format!("{} ×{}", p.name, p.count)), "{}: pool label {}", c.name, p.name);
        }
        for u in &c.custom.units {
            assert!(ids.contains(&format!("core0.cx.{}", u.name)), "{}: unit {}", c.name, u.name);
        }
        (chip, svg)
    };
    for (p, _) in crate::config::PRESETS {
        check_cpu(&cpu(p), &FigureOptions::default());
    }
    let (chip, svg) = check_cpu(&cpu_custom(), &FigureOptions::default());
    assert!(chip.kinds().contains(&Kind::CustomRust) && chip.kinds().contains(&Kind::CustomPython));
    assert!(svg.contains(">RS</text>") && svg.contains(">PY</text>"));
    assert!(svg.contains("Custom unit (Rust)") && svg.contains("Custom unit (Python)"), "legend");
    // Narrow (stacked) cores carry them too.
    let mut c4 = cpu_custom();
    c4.cores = 4;
    for i in 0..4 {
        let ids: Vec<String> =
            cpu::chip(&c4, &FigureOptions::default()).blocks().iter().map(|b| b.id.clone()).collect();
        assert!(ids.contains(&format!("core{i}.cx.conv")), "core {i}");
    }

    let g = gpu_custom();
    let chip = gpu::chip(&g, &FigureOptions::default());
    let ids: Vec<String> = chip.blocks().iter().map(|b| b.id.clone()).collect();
    for i in 0..g.num_sms {
        for u in &g.custom_units {
            assert!(ids.contains(&format!("cu{i}.cx.{}", u.name)), "cu{i} {}", u.name);
        }
        for p in ["alu", "sfu", "ldst", "matrix"] {
            assert!(ids.contains(&format!("cu{i}.{p}")), "cu{i} {p}");
        }
    }
    // An attached GPU's units show in the side column.
    let mut h = hetero();
    h.gpu.set = vec![r#"custom_units=[{"name":"pymma","impl":"python:k.m:Mma"}]"#.into()];
    let chip = cpu::chip(&h, &FigureOptions::default());
    assert!(chip.blocks().iter().any(|b| b.id == "gpu.cx.pymma"), "hetero custom unit");
    // Plain configurations have no custom kinds in the legend.
    assert!(!cpu::chip(&cpu("ooo-medium"), &FigureOptions::default()).kinds().contains(&Kind::CustomRust));
}

#[test]
fn layout_follows_compute_and_topology() {
    let o = FigureOptions::default();
    // Wider pools for more units: ooo-large has 5 ALUs and 1 divider.
    let c = cpu("ooo-large");
    let chip = cpu::chip(&c, &o);
    let sc = Scene::build(&chip, &o);
    let w = |id: &str| sc.nodes().iter().find(|n| n.block.id == id).map(|n| n.rect.w).unwrap();
    assert!(w("core0.fu.alu") > w("core0.fu.div"));
    // Bands: cores, L3, DRAM for one core; an interconnect for several.
    let caps = |c: &SimConfig| cpu::chip(c, &o).bands.iter().map(|b| b.caption.clone()).collect::<Vec<_>>();
    assert_eq!(caps(&cpu("ooo-medium")), ["Core", "L3", "DRAM"]);
    assert_eq!(caps(&cpu("ooo-small")), ["Core", "DRAM"]);
    // A ring holds its L3 slices at its stops, like a mesh at its tiles;
    // four slices and one channel meet at the memory controllers.
    assert_eq!(caps(&multicore("ooo-medium", 4, Topology::Ring)), ["Cores", "Ring", "DRAM"]);
    assert_eq!(caps(&multicore("ooo-medium", 4, Topology::Crossbar)), ["Cores", "Interconnect", "L3", "MC", "DRAM"]);
    assert_eq!(caps(&multicore("ooo-medium", 4, Topology::None)), ["Cores", "Interconnect", "L3", "DRAM"]);
    assert_eq!(caps(&mesh16()), ["Cores · mesh", "DRAM"]);
    assert_eq!(caps(&cpu("simpipe-mt")), ["Core", "Memory"]);
    // A mesh has one tile per router, with its cores and slices.
    let chip = cpu::chip(&mesh16(), &o);
    let tiles: Vec<_> = chip.blocks().into_iter().filter(|b| matches!(b.shape, model::Shape::Tile(_))).collect();
    assert_eq!(tiles.len(), 16);
    let mcs: usize = tiles.iter().map(|b| if let model::Shape::Tile(t) = &b.shape { t.mc.len() } else { 0 }).sum();
    assert_eq!(mcs, 4);
    // Detail: up to 4 detailed cores; an exemplar and tiles up to 16; then a
    // summary grid.
    let count = |c: &SimConfig, o: &FigureOptions, f: &dyn Fn(&model::Block) -> bool| {
        cpu::chip(c, o).blocks().into_iter().filter(|b| f(b)).count()
    };
    let detailed = |b: &model::Block| b.shape == model::Shape::Group && b.id.starts_with("core");
    assert_eq!(count(&multicore("ooo-medium", 4, Topology::None), &o, &detailed), 4);
    // 5 to 16 cores: an exemplar of every core in its own band, and a tile
    // per core.
    assert_eq!(count(&multicore("ooo-medium", 12, Topology::None), &o, &detailed), 0);
    assert_eq!(count(&multicore("ooo-medium", 12, Topology::None), &o, &|b| b.id == "each"), 1);
    assert_eq!(
        count(&multicore("ooo-medium", 12, Topology::None), &o, &|b| b.id.starts_with("core")
            && b.shape == model::Shape::Unit
            && !b.id.contains('.')),
        12
    );
    assert_eq!(
        count(&multicore("ooo-medium", 64, Topology::None), &o, &|b| matches!(
            b.shape,
            model::Shape::Micro { count: 63 }
        )),
        1
    );
    let chip_o = FigureOptions { detail: Detail::Chip, ..o.clone() };
    assert_eq!(count(&multicore("ooo-medium", 4, Topology::None), &chip_o, &detailed), 0);
    // GPU: 16 detailed CUs, then an exemplar with tiles or a summary grid.
    let gcount = |g: &GpuConfig, f: &dyn Fn(&model::Block) -> bool| {
        gpu::chip(g, &o).blocks().into_iter().filter(|b| f(b)).count()
    };
    let gdet = |b: &model::Block| b.shape == model::Shape::Group && b.id.starts_with("cu");
    assert_eq!(gcount(&gpu("research-medium"), &gdet), 16);
    assert_eq!(gcount(&gpu("research-large"), &|b| b.shape == model::Shape::Group && b.id == "each"), 1);
    assert_eq!(gcount(&gpu("research-large"), &|b| matches!(b.shape, model::Shape::Micro { count: 80 })), 1);
    let mut g32 = gpu("research-medium");
    g32.num_sms = 32;
    assert_eq!(gcount(&g32, &|b| b.id.starts_with("cu") && !b.id.contains('.') && b.shape == model::Shape::Unit), 32);
    // Titles and the option override.
    let svg = cpu_figure(&cpu("ooo-medium"), &FigureOptions { title: Some("My <core>".into()), ..o.clone() });
    assert!(svg.contains("My &lt;core&gt;"));
    // Widths are honoured and clamped.
    for (w, want) in [(1200, "width=\"1200\""), (100, "width=\"480\""), (9000, "width=\"4000\"")] {
        let svg = gpu_figure(&gpu("edu-tiny"), &FigureOptions { width: w, ..o.clone() });
        assert!(svg.contains(want), "{w}");
    }
}

#[test]
fn themes_and_options_parse() {
    assert_eq!(Theme::from_name("dark"), Some(Theme::Dark));
    assert_eq!(Theme::from_name("light"), Some(Theme::Light));
    assert_eq!(Theme::from_name("blue"), None);
    assert_eq!(Detail::from_name("chip"), Some(Detail::Chip));
    assert_eq!(Detail::from_name("core"), Some(Detail::Core));
    assert_eq!(Detail::from_name("auto"), Some(Detail::Auto));
    assert_eq!(Detail::from_name("x"), None);
    let c = cpu("ooo-medium");
    let light = cpu_figure(&c, &FigureOptions::default());
    let dark = cpu_figure(&c, &FigureOptions { theme: Theme::Dark, ..FigureOptions::default() });
    assert!(light.contains(theme::LIGHT.bg) && dark.contains(theme::DARK.bg));
}

/// One figure takes well under 5 ms (release build; debug builds are
/// several times slower, so they get a looser bound).
#[test]
fn figures_are_fast() {
    let limit = if cfg!(debug_assertions) { 60.0 } else { 5.0 };
    let heavy = [
        Cfg::Gpu(Box::new(gpu("research-medium"))),
        Cfg::Cpu(Box::new(multicore("ooo-small", 64, Topology::Mesh))),
        Cfg::Cpu(Box::new(hetero())),
    ];
    let o = FigureOptions::default();
    for c in &heavy {
        let _ = c.svg(&o);
        let t = std::time::Instant::now();
        let reps = 10;
        for _ in 0..reps {
            std::hint::black_box(c.svg(&o));
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        assert!(ms < limit, "{ms:.2} ms per figure");
    }
}
