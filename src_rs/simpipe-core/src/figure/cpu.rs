//! The figure model of a CPU configuration.

use super::model::{bytes, count, gbs, trim, Arrange, Band, Block, Chip, Exit, Kind, Link, NetTile, Shape, Side, Stat};
use super::{Detail, FigureOptions};
use crate::config::{CoreModel, FuPool, SimConfig};
use crate::mem::noc::{Noc, Topology};
use crate::mem::CacheConfig;

/// Serde name of a configuration enum (`"gto"`).
pub(super) fn name_of<T: serde::Serialize>(v: &T) -> String {
    serde_json::to_value(v).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
}

/// A custom unit, as far as the figure is concerned.
#[derive(Clone, Debug)]
pub(super) struct Custom {
    pub name: String,
    pub impl_: String,
    pub count: u32,
    pub latency: u32,
}

impl Custom {
    pub fn kind(&self) -> Kind {
        if self.impl_.starts_with("python:") {
            Kind::CustomPython
        } else {
            Kind::CustomRust
        }
    }

    pub fn badge(&self) -> &'static str {
        if self.kind() == Kind::CustomPython {
            "PY"
        } else {
            "RS"
        }
    }

    /// `builtin:mac_array` -> `mac_array`; `python:pkg.mod:Class` -> `Class`.
    pub fn short_impl(&self) -> String {
        let s = self.impl_.rsplit(':').next().unwrap_or(&self.impl_);
        s.rsplit('.').next().unwrap_or(s).to_string()
    }

    /// The unit as a card: the timing on its own line (never cut), then
    /// the implementation (cut first when long).
    pub fn block(&self, id: String, per: &str) -> Block {
        let timing = format!("{} cyc · {}×", self.latency, self.count);
        let sub = vec![timing.clone(), self.short_impl()];
        Block::unit(id, self.kind(), format!("{}{per}", self.name), &sub)
            .badge(Some(self.badge()))
            .weight(self.count as f64)
            .min_w(super::model::natural_width(&self.name, &[timing]).max(96.0) + 20.0)
    }
}

/// Custom units shown one card each before the rest are summarised.
pub(super) const CUSTOM_SHOWN: usize = 6;

/// The cards of `units` (ids `{prefix}.cx.{name}`): the first
/// [`CUSTOM_SHOWN`], then one card counting the rest by implementation.
pub(super) fn custom_blocks(units: &[Custom], prefix: &str, per: &str) -> Vec<Block> {
    let mut v: Vec<Block> =
        units.iter().take(CUSTOM_SHOWN).map(|c| c.block(format!("{prefix}.cx.{}", c.name), per)).collect();
    if units.len() > CUSTOM_SHOWN {
        let rest = &units[CUSTOM_SHOWN..];
        let py = rest.iter().filter(|c| c.kind() == Kind::CustomPython).count();
        let rs = rest.len() - py;
        let mut by = Vec::new();
        if rs > 0 {
            by.push(format!("{rs} Rust"));
        }
        if py > 0 {
            by.push(format!("{py} Python"));
        }
        let kind = if py > rs { Kind::CustomPython } else { Kind::CustomRust };
        let more = format!("+{} more", rest.len());
        v.push(
            Block::unit(format!("{prefix}.cx.more"), kind, more.clone(), &[by.join(" · ")])
                .min_w(super::model::natural_width(&more, &[]).max(96.0)),
        );
    }
    v
}

/// The kinds of custom units present (for the legend, also when summarised).
pub(super) fn custom_kinds(units: &[Custom]) -> Vec<Kind> {
    let mut k: Vec<Kind> = units.iter().map(Custom::kind).collect();
    k.sort();
    k.dedup();
    k
}

/// The custom units of a CPU configuration.
pub(super) fn custom_units(cfg: &SimConfig) -> Vec<Custom> {
    cfg.custom
        .units
        .iter()
        .map(|u| Custom { name: u.name.clone(), impl_: u.impl_.clone(), count: u.count.max(1), latency: u.latency })
        .collect()
}

/// Facts of a CPU configuration the figure uses in several places.
struct Facts<'a> {
    cfg: &'a SimConfig,
    ooo: bool,
    threads: u32,
    fus: &'a [FuPool],
    /// Peak operations issued per cycle by one core.
    peak: u32,
    customs: Vec<Custom>,
    slices: u32,
    line: f64,
}

impl<'a> Facts<'a> {
    fn new(cfg: &'a SimConfig) -> Facts<'a> {
        let ooo = cfg.model == CoreModel::Ooo;
        let fus: &[FuPool] = if ooo { &cfg.ooo.fus } else { &cfg.inorder.fus };
        let units: u32 = fus.iter().map(|p| p.count).sum();
        // The narrowest stage bounds the operations per cycle.
        let width = if ooo {
            let o = &cfg.ooo;
            o.fetch_width.min(o.rename_width).min(o.issue_width).min(o.commit_width)
        } else {
            cfg.inorder.fetch_width.min(cfg.inorder.issue_width)
        };
        Facts {
            cfg,
            ooo,
            threads: cfg.hw_threads_per_core() as u32,
            fus,
            peak: units.min(width).max(1),
            customs: custom_units(cfg),
            slices: crate::mem::coherence::l3_slices(cfg),
            line: cfg.mem.l1d.line_bytes as f64,
        }
    }

    fn core_aside(&self) -> String {
        let t = if self.threads > 1 { format!("{}T · ", self.threads) } else { String::new() };
        format!("{t}{} ops/c", self.peak)
    }

    /// DRAM bytes per core cycle of one channel.
    fn dram_bpc(&self) -> f64 {
        let d = &self.cfg.mem.dram;
        let clk = if d.clock_ghz > 0.0 { d.clock_ghz } else { self.cfg.freq_ghz };
        d.bytes_per_cycle * clk / self.cfg.freq_ghz.max(1e-9)
    }

    /// DRAM peak GB/s of one channel.
    fn dram_gbs(&self) -> f64 {
        let d = &self.cfg.mem.dram;
        let clk = if d.clock_ghz > 0.0 { d.clock_ghz } else { self.cfg.freq_ghz };
        d.bytes_per_cycle * clk
    }
}

fn cache_sub(c: &CacheConfig, wide: bool) -> Vec<String> {
    let mut v = vec![format!("{} · {}-way", bytes(c.size_kb as u64 * 1024), c.assoc)];
    if wide {
        v.push(format!("{} cyc", c.hit_latency));
        v.push(format!("{} MSHRs", c.mshrs));
    } else {
        v.push(format!("{} cyc", c.hit_latency));
    }
    v
}

fn log_frac(n: u32) -> f64 {
    ((n as f64 + 1.0).log2() / 10.0).clamp(0.05, 1.0)
}

/// A core in full detail. `wide`: the sections side by side (a core that
/// has the whole width), else stacked.
fn detailed_core(f: &Facts, p: &str, wide: bool, title: String) -> Block {
    let cfg = f.cfg;
    let p = p.to_string();
    let k = Kind::Compute;
    // Frontend.
    let pred = if !f.ooo && !cfg.inorder.branch_prediction { "none".to_string() } else { cfg.bpred.kind.to_string() };
    let frontend = if f.ooo {
        let o = &cfg.ooo;
        let (fetch, rename) = if wide {
            (
                format!("{}/c · {} B", o.fetch_width, o.fetch_block_bytes),
                format!("{}/c · {}+{}", o.rename_width, o.int_phys_regs, o.fp_phys_regs),
            )
        } else {
            (format!("{}/c", o.fetch_width), format!("{}/c", o.rename_width))
        };
        vec![
            Block::unit(format!("{p}.fetch"), k, "Fetch", &[fetch]),
            Block::unit(format!("{p}.bpred"), k, "Predictor", &[pred]),
            Block::unit(format!("{p}.rename"), k, "Rename", &[rename]),
        ]
    } else {
        let o = &cfg.inorder;
        let (fetch, issue) = if wide {
            (
                format!("{}/c · q{}", o.fetch_width, o.fetch_queue),
                format!("{}/c · {} stages", o.issue_width, o.execute_stages),
            )
        } else {
            (format!("{}/c", o.fetch_width), format!("{}/c", o.issue_width))
        };
        vec![
            Block::unit(format!("{p}.fetch"), k, "Fetch", &[fetch]),
            Block::unit(format!("{p}.bpred"), k, "Predictor", &[pred]),
            Block::unit(format!("{p}.issue"), k, "Issue", &[issue]),
        ]
    };
    let frontend =
        if wide { Block::column(format!("{p}.front"), frontend) } else { Block::flow(format!("{p}.front"), frontend) };
    // Window.
    let meters: Vec<Block> = if f.ooo {
        let o = &cfg.ooo;
        [("ROB", o.rob_size), ("IQ", o.iq_size), ("LQ", o.lq_size), ("SQ", o.sq_size)]
            .iter()
            .map(|(n, v)| Block::meter(format!("{p}.{}", n.to_lowercase()), k, *n, v.to_string(), log_frac(*v)))
            .collect()
    } else {
        let o = &cfg.inorder;
        let mut v = vec![
            Block::meter(format!("{p}.fq"), k, "Fetch queue", o.fetch_queue.to_string(), log_frac(o.fetch_queue)),
            Block::meter(format!("{p}.sb"), k, "Store buffer", o.store_buffer.to_string(), log_frac(o.store_buffer)),
        ];
        if o.threads > 1 {
            v.push(Block::meter(
                format!("{p}.threads"),
                k,
                format!("Threads · {}", name_of(&o.thread_policy)),
                o.threads.to_string(),
                log_frac(o.threads),
            ));
        }
        v
    };
    let window = Block::row(format!("{p}.window"), meters).arrange(Arrange::Grid(2)).gap(10.0);
    // Execute: one chip per functional-unit pool.
    let pools: Vec<Block> = f
        .fus
        .iter()
        .map(|pool| {
            Block::pill(format!("{p}.fu.{}", pool.name), k, format!("{} ×{}", pool.name, pool.count))
                .weight(pool.count as f64)
        })
        .collect();
    let exec = Block::flow(format!("{p}.exec"), pools).gap(5.0);
    // Custom units.
    let custom = (!f.customs.is_empty()).then(|| Block::flow(format!("{p}.custom"), custom_blocks(&f.customs, &p, "")));
    // Private caches.
    let m = &cfg.mem;
    let l1 = Block::row(
        format!("{p}.l1"),
        vec![
            Block::unit(format!("{p}.l1i"), Kind::Memory, "L1I", &cache_sub(&m.l1i, wide)).weight(m.l1i.size_kb as f64),
            Block::unit(format!("{p}.l1d"), Kind::Memory, "L1D", &cache_sub(&m.l1d, wide)).weight(m.l1d.size_kb as f64),
        ],
    );
    let l2 = m.l2.as_ref().map(|c| {
        let s = cache_sub(c, true);
        // Narrow column of a wide core: two lines; a stacked core: one.
        let s = if wide {
            vec![format!("{} · {}", s[0], s[1]), s[2].clone()]
        } else {
            vec![format!("{} · {} · {}", s[0], s[1], s[2])]
        };
        Block::unit(format!("{p}.l2"), Kind::Memory, "L2", &s)
    });

    let perfect = m.perfect;
    let mut core = Block::group(p.clone(), k, title, f.core_aside());
    if wide {
        let mut mem = vec![l1];
        mem.extend(l2);
        let mut cols = vec![
            Block::section(format!("{p}.s.front"), "Frontend", frontend).weight(1.0),
            Block::section(format!("{p}.s.window"), "Window", window).weight(1.3),
            Block::section(format!("{p}.s.exec"), "Execute", exec).weight(2.2),
        ];
        if let Some(c) = custom {
            cols.push(Block::section(format!("{p}.s.custom"), "Custom units", c).weight(1.2));
        }
        if !perfect {
            cols.push(
                Block::section(format!("{p}.s.mem"), "Private caches", Block::column(format!("{p}.mem"), mem))
                    .weight(1.6),
            );
        }
        core = core.arrange(Arrange::Row).gap(18.0).with_children(cols);
    } else {
        let mut rows = vec![frontend, window, exec];
        rows.extend(custom);
        if !perfect {
            rows.push(l1);
            rows.extend(l2);
        }
        core = core.with_children(rows);
    }
    core.weight(f.peak as f64)
}

/// The id of the last private level of a detailed core (where its links
/// leave).
fn core_exit(f: &Facts, i: u32) -> String {
    if f.cfg.mem.perfect {
        format!("core{i}")
    } else if f.cfg.mem.l2.is_some() {
        format!("core{i}.l2")
    } else {
        format!("core{i}.l1")
    }
}

fn compact_core(f: &Facts, i: u32) -> Block {
    let m = &f.cfg.mem;
    let mut sub = vec![format!("{} ops/c", f.peak)];
    if !m.perfect {
        sub.push(format!("L1 {}+{}", bytes(m.l1i.size_kb as u64 * 1024), bytes(m.l1d.size_kb as u64 * 1024)));
        if let Some(l2) = &m.l2 {
            sub.push(format!("L2 {}", bytes(l2.size_kb as u64 * 1024)));
        }
    }
    let mut b = Block::unit(format!("core{i}"), Kind::Compute, format!("Core {i}"), &sub).min_w(16.0);
    b.alt = vec![format!("C{i}"), i.to_string()];
    b
}

/// Width of the bands' content area (the figure less margins, rail and side
/// column).
fn content_width(o: &FigureOptions, side: bool) -> f64 {
    let full = o.width.clamp(480, 4000) as f64 - 2.0 * super::MARGIN - super::RAIL;
    if side {
        full - super::side_width(full) - super::SIDE_GAP
    } else {
        full
    }
}

/// The tile of each core on a ring or mesh.
fn core_tiles(f: &Facts) -> Vec<u32> {
    let cfg = f.cfg;
    Noc::with_mcs(&cfg.mem.noc, cfg.cores as usize, f.slices as usize, 0).stats.core_tiles
}

/// The network tiles of a ring or mesh.
fn net_tiles(f: &Facts) -> (Vec<NetTile>, u32) {
    let cfg = f.cfg;
    let noc = Noc::with_mcs(&cfg.mem.noc, cfg.cores as usize, f.slices as usize, cfg.mem.dram.channels.max(1) as usize);
    let s = &noc.stats;
    let tiles = (0..s.tiles)
        .map(|t| {
            let mut parts: Vec<String> = Vec::new();
            parts.extend(s.core_tiles.iter().enumerate().filter(|(_, &x)| x == t).map(|(c, _)| format!("C{c}")));
            if cfg.mem.l3.is_some() {
                parts.extend(s.slice_tiles.iter().enumerate().filter(|(_, &x)| x == t).map(|(c, _)| format!("S{c}")));
            }
            let mc = s.mc_tiles.iter().enumerate().filter(|(_, &x)| x == t).map(|(m, _)| m as u32).collect();
            NetTile { parts, mc }
        })
        .collect();
    (tiles, s.columns.max(1))
}

/// How DRAM channel `c` leaves a mesh: its memory controller's tile and
/// its exit, in left-to-right order of where the exits reach the mesh's
/// bottom (so the channel cards can be drawn in that order).
struct MeshMc {
    channel: u32,
    tile: u32,
    exit: Exit,
}

/// The exits of the memory controllers of a `cols`-column mesh (`mc_tiles`
/// gives channel `c`'s tile), sorted left to right, with the lanes the left
/// and right margins and the top margin need.
fn mesh_mcs(mc_tiles: &[u32], cols: u32, tiles: u32) -> (Vec<MeshMc>, [u32; 3]) {
    let rows = tiles.div_ceil(cols.max(1)).max(1);
    #[derive(Clone, Copy, PartialEq)]
    enum Side {
        Left,
        Down,
        Right,
    }
    // (channel, tile, row, col, side, from the top row)
    let mut v: Vec<(u32, u32, u32, u32, Side, bool)> = mc_tiles
        .iter()
        .enumerate()
        .map(|(c, &t)| {
            let (row, col) = (t / cols, t % cols);
            let (side, top) = if row + 1 == rows {
                (Side::Down, false)
            } else if col == 0 {
                (Side::Left, false)
            } else if col + 1 == cols {
                (Side::Right, false)
            } else {
                // On the top row (or inside): over the top to the nearer side.
                (if 2 * col + 1 < cols { Side::Left } else { Side::Right }, true)
            };
            (c as u32, t, row, col, side, top)
        })
        .collect();
    // Lanes, outermost first: the side's top-row exits from the farthest,
    // then the side column from the top; a tile with several controllers
    // takes consecutive lanes, nudged apart.
    let mut out: Vec<(u32, u32, Exit, (u32, i64))> = Vec::new();
    let mut lanes = [0u32; 3];
    for side in [Side::Left, Side::Right] {
        let mut s: Vec<_> = v.iter().copied().filter(|e| e.4 == side).collect();
        s.sort_by_key(|&(c, _, row, col, _, top)| {
            let far = if side == Side::Left { cols - col } else { col + 1 };
            (if top { 0 } else { 1 }, if top { cols + 1 - far } else { row }, c)
        });
        let mut level = 0;
        for (lane, &(c, t, _, _, _, top)) in s.iter().enumerate() {
            let same: Vec<u32> = s.iter().filter(|e| e.1 == t).map(|e| e.0).collect();
            let j = same.iter().position(|&x| x == c).unwrap_or(0) as i32;
            let nudge = j - (same.len() as i32 - 1) / 2;
            let top_level = top.then(|| {
                level += 1;
                level - 1
            });
            let exit = match side {
                Side::Left => Exit::Left { lane: lane as u32, top: top_level, nudge },
                _ => Exit::Right { lane: lane as u32, top: top_level, nudge },
            };
            let key = if side == Side::Left { (0, lane as i64) } else { (2, -(lane as i64)) };
            out.push((c, t, exit, key));
        }
        lanes[if side == Side::Left { 0 } else { 1 }] = s.len() as u32;
        lanes[2] = lanes[2].max(level);
    }
    v.retain(|e| e.4 == Side::Down);
    for &(c, t, _, col, _, _) in &v {
        out.push((c, t, Exit::Down, (1, (col as i64) * 4096 + c as i64)));
    }
    out.sort_by_key(|e| (e.3, e.0));
    (out.into_iter().map(|(channel, tile, exit, _)| MeshMc { channel, tile, exit }).collect(), lanes)
}

pub fn chip(cfg: &SimConfig, o: &FigureOptions) -> Chip {
    let f = Facts::new(cfg);
    let n = cfg.cores.max(1);
    let m = &cfg.mem;
    // Perfect memory has no interconnect to draw.
    let topo = if m.perfect { Topology::None } else { m.noc.topology };
    let (mesh, ring) = (topo == Topology::Mesh, topo == Topology::Ring);
    let lb = m.noc.link_bytes as f64;
    let mut bands = Vec::new();
    let mut links = Vec::new();
    // Where the cores' links leave from: (block id, core index).
    let mut exits: Vec<(String, Option<u32>)> = Vec::new();
    let wide_ok = content_width(o, cfg.gpu.enabled()) >= 900.0;
    let (net, cols) = if mesh || ring { net_tiles(&f) } else { (Vec::new(), 1) };
    let core_tile = if mesh || ring { core_tiles(&f) } else { Vec::new() };
    let noc_stats = (mesh || ring)
        .then(|| Noc::with_mcs(&m.noc, n as usize, f.slices as usize, m.dram.channels.max(1) as usize).stats);
    let mc_tiles: Vec<u32> = noc_stats.as_ref().map(|s| s.mc_tiles.clone()).unwrap_or_default();
    let (mesh_mc, lanes) =
        if mesh && !mc_tiles.is_empty() { mesh_mcs(&mc_tiles, cols, net.len() as u32) } else { (Vec::new(), [0; 3]) };
    let cores_caption = if n > 1 { "Cores" } else { "Core" };
    // An exemplar of every core, in its own band (no links: the cores
    // below are the ones connected).
    let each_band = |bands: &mut Vec<Band>| {
        bands.push(Band {
            caption: "Core".into(),
            kind: Kind::Compute,
            block: Block::row(
                "band.each",
                vec![detailed_core(&f, "each", wide_ok, format!("Each core (all {n} alike)"))],
            ),
        });
    };

    // The mesh: one tile per router with its cores, slices and memory
    // controllers, margins for the controllers' lanes.
    let mesh_block = mesh.then(|| {
        let th = if cols <= 4 {
            54.0
        } else if cols <= 8 {
            44.0
        } else {
            36.0
        };
        let kids: Vec<Block> = net
            .iter()
            .enumerate()
            .map(|(t, nt)| {
                Block::unit(format!("mesh.t{t}"), Kind::Neutral, "", &[])
                    .shape(Shape::Tile(nt.clone()))
                    .height(th)
                    .min_w(8.0)
                    .max_w(190.0)
            })
            .collect();
        let side = |k: u32| if k > 0 { super::LANE_EDGE + super::LANE * k as f64 + 3.0 } else { 0.0 };
        let mut b = Block::row("mesh", kids)
            .shape(Shape::Mesh { cols })
            .arrange(Arrange::Grid(cols))
            .gap(if cols > 8 { 10.0 } else { 16.0 })
            .weight(3.0)
            .pad([side(lanes[2]), side(lanes[1]), 0.0, side(lanes[0])]);
        b.kind = Kind::Interconnect;
        b.min_w = cols as f64 * 12.0;
        b.sub = vec![m.noc.link_bytes.to_string()];
        b
    });

    // Band 1: the cores.
    let tiles_row = !mesh
        && match o.detail {
            Detail::Auto => (5..=16).contains(&n),
            Detail::Chip => n <= 16,
            Detail::Core => false,
        };
    match o.detail {
        Detail::Core => {
            let t = if n > 1 { format!("Core 0 (of {n})") } else { "Core 0".to_string() };
            bands.push(Band {
                caption: "Core".into(),
                kind: Kind::Compute,
                block: Block::row("band.cores", vec![detailed_core(&f, "core0", wide_ok, t)]),
            });
            exits.push((core_exit(&f, 0), Some(0)));
        }
        _ if mesh => {
            let mut row = Vec::new();
            if o.detail == Detail::Auto {
                row.push(detailed_core(&f, "each", false, format!("Each core (all {n} alike)")).weight(1.0));
            }
            row.extend(mesh_block.clone());
            bands.push(Band {
                caption: "Cores · mesh".into(),
                kind: Kind::Compute,
                block: Block::row("band.cores", row).gap(16.0),
            });
        }
        _ if tiles_row => {
            if o.detail == Detail::Auto {
                each_band(&mut bands);
            }
            let row = if ring {
                // One cell per ring stop, so every core sits above its stop.
                let cells: Vec<Block> = (0..net.len() as u32)
                    .map(|t| match core_tile.iter().position(|&x| x == t) {
                        Some(c) => compact_core(&f, c as u32).weight(1.0),
                        None => Block::row(format!("cores.gap{t}"), vec![]).min_w(16.0),
                    })
                    .collect();
                Block::row("cores", cells).pad([0.0, 34.0, 0.0, 34.0]).gap(4.0)
            } else {
                Block::row("cores", (0..n).map(|i| compact_core(&f, i).weight(1.0)).collect()).gap(6.0)
            };
            bands.push(Band {
                caption: cores_caption.into(),
                kind: Kind::Compute,
                block: Block::row("band.cores", vec![row]),
            });
            exits.extend((0..n).map(|i| (format!("core{i}"), Some(i))));
        }
        Detail::Auto if n <= 4 => {
            let wide = n == 1 && wide_ok;
            let row: Vec<Block> =
                (0..n).map(|i| detailed_core(&f, &format!("core{i}"), wide, format!("Core {i}"))).collect();
            bands.push(Band {
                caption: cores_caption.into(),
                kind: Kind::Compute,
                block: Block::row("band.cores", row).gap(16.0),
            });
            exits.extend((0..n).map(|i| (core_exit(&f, i), Some(i))));
        }
        _ => {
            // Many cores: core 0 in detail (Auto) and a dense grid.
            let mut row = Vec::new();
            if o.detail == Detail::Auto {
                row.push(detailed_core(&f, "core0", false, "Core 0".into()).weight(1.0));
                exits.push((core_exit(&f, 0), Some(0)));
                row.push(deck(&f, n - 1).weight(3.0));
            } else {
                row.push(deck(&f, n));
            }
            exits.push(("cores.deck".into(), None));
            bands.push(Band {
                caption: cores_caption.into(),
                kind: Kind::Compute,
                block: Block::row("band.cores", row).gap(16.0),
            });
        }
    }

    if m.perfect {
        bands.push(Band {
            caption: "Memory".into(),
            kind: Kind::Memory,
            block: Block::row(
                "band.mem",
                vec![Block::unit(
                    "perfect",
                    Kind::Memory,
                    "Perfect memory",
                    &["every access hits at the L1 latency".into()],
                )],
            ),
        });
        for (e, _) in &exits {
            links.push(Link::new(e.clone(), "perfect", f.line, Kind::Memory));
        }
        return finish(cfg, &f, o, bands, links, None);
    }

    // Band 2: the interconnect.
    let mut attach = String::new();
    // The blocks the next level hangs from.
    let mut upstream: Vec<String> = exits.iter().map(|e| e.0.clone()).collect();
    let mut up_bpc = f.line;
    if mesh {
        if o.detail == Detail::Core {
            bands.push(Band {
                caption: "Mesh".into(),
                kind: Kind::Interconnect,
                block: Block::row("band.noc", vec![mesh_block.clone().expect("a mesh")]),
            });
            for (e, _) in &exits {
                links.push(Link::new(e.clone(), "mesh", lb, Kind::Interconnect));
            }
        }
        upstream = vec!["mesh".into()];
        up_bpc = lb;
        attach = "mesh".into();
    } else if ring {
        let has_mc = net.iter().any(|t| !t.mc.is_empty());
        let stops: Vec<Block> = net
            .iter()
            .enumerate()
            .map(|(t, nt)| {
                Block::unit(format!("ring.s{t}"), Kind::Interconnect, "", &[])
                    .shape(Shape::Stop(nt.clone()))
                    .height(if has_mc { 66.0 } else { 56.0 })
                    .min_w(16.0)
                    .weight(1.0)
            })
            .collect();
        let mut ring_b = Block::row("ring", stops).shape(Shape::Ring).pad([0.0, 34.0, 0.0, 34.0]).gap(4.0);
        ring_b.kind = Kind::Interconnect;
        // The L3 slices sit at the stops (S0, S1, ...).
        let l3 = m.l3.as_ref().map(|l3| {
            let s = f.slices.max(1);
            format!(" · L3 {s} × {} · {} cyc", bytes((l3.size_kb / s) as u64 * 1024), l3.hit_latency)
        });
        ring_b.label =
            format!("{} cyc/hop · {} B links{}", m.noc.hop_latency, m.noc.link_bytes, l3.unwrap_or_default());
        ring_b.sub = vec![m.noc.link_bytes.to_string()];
        bands.push(Band {
            caption: "Ring".into(),
            kind: Kind::Interconnect,
            block: Block::row("band.noc", vec![ring_b]),
        });
        // Each core to its stop.
        for (e, c) in &exits {
            let to = match c {
                Some(c) => format!("ring.s{}", core_tile.get(*c as usize).copied().unwrap_or(0)),
                None => "ring".into(),
            };
            links.push(Link::new(e.clone(), to, lb, Kind::Interconnect));
        }
        upstream = vec!["ring".into()];
        up_bpc = lb;
        attach = "ring".into();
    } else if topo == Topology::Crossbar || n > 1 {
        let (label, sub) = match topo {
            Topology::Crossbar => (
                "Crossbar".to_string(),
                vec![format!("{} cyc", m.noc.hop_latency), format!("{} B/c per port", m.noc.link_bytes)],
            ),
            _ => {
                let proto = m.coherence.protocol.name();
                let s = if proto == "none" {
                    "no coherence".to_string()
                } else {
                    format!("{} coherence", proto.to_uppercase())
                };
                ("Shared bus".to_string(), vec![s, "no interconnect model".into()])
            }
        };
        let bar = Block::unit("noc", Kind::Interconnect, label, &sub).shape(Shape::Bar).height(30.0);
        bands.push(Band {
            caption: "Interconnect".into(),
            kind: Kind::Interconnect,
            block: Block::row("band.noc", vec![bar]),
        });
        let bpc = if topo == Topology::Crossbar { lb } else { f.line };
        for (e, _) in &exits {
            links.push(Link::new(e.clone(), "noc", bpc, Kind::Interconnect));
        }
        upstream = vec!["noc".into()];
        up_bpc = bpc;
        attach = "noc".into();
    }

    // Band 3: the L3 or its slices (at the tiles or stops on a mesh or ring).
    if let (Some(l3), false) = (&m.l3, mesh || ring) {
        let s = f.slices;
        let row = if s <= 1 {
            let mut sub = cache_sub(l3, true);
            sub[0] = format!("{} · {} · {} · {}", sub[0], sub[1], sub[2], l3.replacement.name());
            sub.truncate(1);
            vec![Block::unit("l3", Kind::Memory, "L3 (shared)", &sub)]
        } else if s <= 16 {
            (0..s)
                .map(|i| {
                    let sub = vec![bytes((l3.size_kb / s) as u64 * 1024), format!("{} cyc", l3.hit_latency)];
                    let mut b =
                        Block::unit(format!("l3.s{i}"), Kind::Memory, format!("L3 slice {i}"), &sub).min_w(40.0);
                    b.alt = vec![format!("Slice {i}"), format!("S{i}")];
                    b
                })
                .collect()
        } else {
            vec![Block::unit(
                "l3",
                Kind::Memory,
                format!("{s} × L3 slice"),
                &[format!("{} each · {} cyc", bytes((l3.size_kb / s) as u64 * 1024), l3.hit_latency)],
            )
            .shape(Shape::Deck { count: s })
            .height(52.0)
            .max_w(420.0)]
        };
        let ids: Vec<String> = row.iter().map(|b| b.id.clone()).collect();
        bands.push(Band { caption: "L3".into(), kind: Kind::Memory, block: Block::row("band.l3", row) });
        if upstream.len() == 1 {
            for id in &ids {
                links.push(Link::new(upstream[0].clone(), id.clone(), up_bpc, Kind::Memory));
            }
        } else {
            for u in &upstream {
                links.push(Link::new(u.clone(), ids[0].clone(), up_bpc, Kind::Memory));
            }
        }
        if attach.is_empty() {
            attach = ids[0].clone();
        }
        upstream = ids;
    }

    // Band 4: DRAM channels, wired from their memory controllers.
    let d = &m.dram;
    let ch = d.channels.max(1);
    let bpc = f.dram_bpc();
    let order: Vec<u32> = if mesh_mc.len() == ch as usize {
        mesh_mc.iter().map(|e| e.channel).collect()
    } else if ring && mc_tiles.len() == ch as usize {
        // By stop, so the links keep their order.
        let mut v: Vec<u32> = (0..ch).collect();
        v.sort_by_key(|&c| (mc_tiles[c as usize], c));
        v
    } else {
        (0..ch).collect()
    };
    let row = dram_row(&d.preset, &order, f.dram_gbs());
    let deck = ch > 16;
    let card = |c: u32| if deck { "dram.ch0".to_string() } else { format!("dram.ch{c}") };
    // Slices that don't pair with the channels reach them through the
    // memory controllers (address-interleaved).
    if upstream.len() > 1 && upstream.len() != ch as usize && !mesh && !ring {
        let bar = Block::unit(
            "mcs",
            Kind::Dram,
            if ch == 1 { "Memory controller" } else { "Memory controllers" },
            &[
                format!("{ch} channel{}", if ch == 1 { "" } else { "s" }),
                format!("{} B interleave", d.interleave_bytes),
            ],
        )
        .shape(Shape::Bar)
        .height(30.0);
        bands.push(Band { caption: "MC".into(), kind: Kind::Dram, block: Block::row("band.mcs", vec![bar]) });
        for u in &upstream {
            links.push(Link::new(u.clone(), "mcs", bpc, Kind::Dram));
        }
        upstream = vec!["mcs".into()];
    }
    bands.push(Band { caption: "DRAM".into(), kind: Kind::Dram, block: Block::row("band.dram", row) });
    if !mesh_mc.is_empty() {
        for e in &mesh_mc {
            links.push(Link::new(format!("mesh.t{}", e.tile), card(e.channel), bpc, Kind::Dram).exit(e.exit));
        }
    } else if ring && !mc_tiles.is_empty() {
        for c in 0..ch {
            links.push(Link::new(format!("ring.s{}", mc_tiles[c as usize]), card(c), bpc, Kind::Dram));
        }
    } else if upstream.len() == ch as usize && !deck {
        for (u, c) in upstream.iter().zip(0..ch) {
            links.push(Link::new(u.clone(), card(c), bpc, Kind::Dram));
        }
    } else {
        for u in &upstream {
            for &c in if deck { &order[..1] } else { &order[..] } {
                links.push(Link::new(u.clone(), card(c), bpc, Kind::Dram));
            }
        }
    }
    if attach.is_empty() {
        attach = card(0);
    }

    // The attached GPU.
    let side = cfg.gpu.gpu_config().ok().flatten().map(|g| {
        let block = super::gpu::side_block(&g, &cfg.gpu.preset);
        Side { caption: "GPU".into(), block, attach, bytes_per_cycle: g.host_link.bytes_per_cycle(g.clock_ghz) }
    });
    finish(cfg, &f, o, bands, links, side)
}

/// The DRAM channels, in `order`: a card each, or a deck for many.
pub(super) fn dram_row(preset: &str, order: &[u32], gbs_each: f64) -> Vec<Block> {
    let ch = order.len() as u32;
    let tech = if preset.is_empty() || preset == "custom" { String::new() } else { format!("{preset} · ") };
    if ch <= 16 {
        order
            .iter()
            .map(|&c| {
                let mut sub = vec![gbs(gbs_each)];
                if !tech.is_empty() {
                    sub.insert(0, preset.to_string());
                }
                let mut b = Block::unit(format!("dram.ch{c}"), Kind::Dram, format!("Channel {c}"), &sub)
                    .min_w(40.0)
                    .max_w(280.0);
                b.alt = vec![format!("Ch {c}"), c.to_string()];
                b
            })
            .collect()
    } else {
        vec![Block::unit("dram.ch0", Kind::Dram, format!("{ch} × channel"), &[format!("{tech}{} each", gbs(gbs_each))])
            .shape(Shape::Deck { count: ch })
            .height(52.0)
            .max_w(420.0)]
    }
}

/// Many identical cores: a dense grid of tiles reading "N × core".
fn deck(f: &Facts, n: u32) -> Block {
    let mut b = Block::unit("cores.deck", Kind::Compute, format!("{n} × core"), &[])
        .shape(Shape::Micro { count: n })
        .min_w(150.0);
    b.sub = vec![format!("{} ops/c each", f.peak)];
    b
}

fn finish(
    cfg: &SimConfig,
    f: &Facts,
    o: &FigureOptions,
    bands: Vec<Band>,
    links: Vec<Link>,
    side: Option<Side>,
) -> Chip {
    let n = cfg.cores.max(1);
    let model = if f.ooo {
        format!("{}-wide out-of-order", cfg.ooo.rename_width)
    } else {
        format!("{}-issue in-order", cfg.inorder.issue_width)
    };
    let threads = if f.threads > 1 { format!(" × {} threads", f.threads) } else { String::new() };
    let cores = if n == 1 { "1 core".to_string() } else { format!("{n} cores") };
    let mut sub = format!("{model} · {cores}{threads} · {} GHz", trim(cfg.freq_ghz, "").trim_end());
    if cfg.mem.noc.topology != Topology::None {
        sub.push_str(&format!(" · {}", cfg.mem.noc.topology.name()));
    }
    if !f.customs.is_empty() {
        sub.push_str(&format!(" · {} custom unit{}", f.customs.len(), if f.customs.len() == 1 { "" } else { "s" }));
    }
    let m = &cfg.mem;
    let mut stats = vec![Stat { value: count(f.peak as u64 * n as u64), label: "ops / cycle".into() }];
    if !m.perfect {
        let llc = match (&m.l3, &m.l2) {
            (Some(l3), _) => Some(l3.size_kb as u64 * 1024),
            (None, Some(l2)) => Some(l2.size_kb as u64 * 1024 * n as u64),
            _ => None,
        };
        if let Some(b) = llc {
            stats.push(Stat { value: bytes(b), label: "last-level cache".into() });
        }
        stats.push(Stat { value: gbs(f.dram_gbs() * m.dram.channels.max(1) as f64), label: "DRAM peak".into() });
    }
    // An attached GPU's compute.
    let mut legend_extra = custom_kinds(&f.customs);
    if let Some(g) = cfg.gpu.gpu_config().ok().flatten() {
        stats.push(Stat { value: count(super::gpu::lane_ops(&g) as u64), label: "GPU lane ops / cycle".into() });
        legend_extra.extend(custom_kinds(&super::gpu::custom_units(&g)));
    }
    let _ = o;
    Chip {
        title: if cfg.name.is_empty() { "CPU".into() } else { cfg.name.clone() },
        subtitle: sub,
        stats,
        bands,
        links,
        side,
        footer: format!("{} GHz · {} · simpipe {}", trim(cfg.freq_ghz, "").trim_end(), cfg.name, crate::VERSION),
        legend_extra,
    }
}
