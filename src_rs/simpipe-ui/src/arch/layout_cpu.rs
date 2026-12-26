//! CPU floorplans: one core (out-of-order or in-order) with its private
//! caches and the shared memory side, or a multi-core chip overview.
//!
//! Every layout is a top view of a die: blocks are placed like a floorplan
//! and sized by plausible relative area (caches large, lanes small), with
//! counts and sizes taken from the configuration. Wires are Manhattan routes
//! through the gaps between blocks.

use eframe::egui::{pos2, vec2, Pos2, Rect, Vec2};
use simpipe_core::bpred::DirKind;
use simpipe_core::config::{CoreModel, CustomUnit, FuPool, SimConfig, SmtFetchPolicy};
use simpipe_core::mem::noc::{McPlacement, Topology};

use super::metrics::has_vector_unit;
use super::model::{kib, r, split, Block, Kind, Label, Nav, Probe, Scene};

/// Which CPU picture to draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CpuView {
    /// All cores around the shared memory side (multi-core only).
    Chip,
    /// One core in detail.
    Core(u16),
}

/// Package, die and the usable floor inside the die's pad ring.
pub fn frame(size: Vec2, marking: String) -> (Scene, Rect) {
    // A margin around the package shows the instrument backdrop and HUD.
    let m = vec2((size.x * 0.012).clamp(10.0, 18.0), (size.y * 0.018).clamp(9.0, 14.0));
    let package = Rect::from_min_max(pos2(m.x, m.y), (size - m).to_pos2());
    let band = (size.x.min(size.y) * 0.03).clamp(12.0, 20.0);
    let die = package.shrink(band);
    let floor = die.shrink(band * 0.8);
    (Scene { package, die, marking, ..Default::default() }, floor)
}

pub fn dir_name(k: DirKind) -> &'static str {
    k.label()
}

/// The direction predictor's size line: its tables, or what it is when it
/// has none (an oracle, a static rule).
fn dir_size(bp: &simpipe_core::bpred::BpredConfig) -> String {
    match bp.kind {
        DirKind::Tage | DirKind::TageScL => format!("{} tables", bp.tage_tables),
        DirKind::Perceptron => format!("{} tables", bp.perceptron_tables),
        DirKind::Perfect => "oracle".into(),
        DirKind::StaticNotTaken | DirKind::StaticBtfn => "static".into(),
        DirKind::Bimodal | DirKind::Gshare | DirKind::Tournament => format!("2^{} entries", bp.table_bits),
        _ => String::new(),
    }
}

/// An L1 cache block (`lvl` 0 instruction, 1 data), or with perfect memory
/// the core's port to it.
fn l1_block(cfg: &SimConfig, k: u16, lvl: u8, rect: Rect) -> Block {
    let c = if lvl == 0 { &cfg.mem.l1i } else { &cfg.mem.l1d };
    if cfg.mem.perfect {
        let (t, n) = if lvl == 0 { ("I-port", "Instruction port") } else { ("D-port", "Data port") };
        return Block::new(rect, t, Kind::Io, if lvl == 0 { Probe::FlowFetch(k) } else { Probe::PerfectMem(k) })
            .sub(format!("perfect · {}p", c.ports))
            .name(format!("{n} to the perfect memory (every access hits with L1 latency)"))
            .grid(c.ports.clamp(1, 8) as u16, 1);
    }
    if lvl == 0 {
        Block::new(rect, "L1I", Kind::Cache, Probe::Cache(k, 0))
            .sub(cache_sub(c))
            .name("L1 instruction cache")
            .grid(2, 2)
    } else {
        Block::new(rect, "L1D", Kind::Cache, Probe::Cache(k, 1))
            .sub(format!("{} · {}p", cache_sub(c), c.ports))
            .name("L1 data cache")
            .grid(4, 2)
    }
}

/// Short column label of a functional-unit pool.
pub fn pool_short(name: &str) -> String {
    match name {
        "alu" => "ALU".into(),
        "mul" => "MUL".into(),
        "fpu" => "FP".into(),
        "load" => "LD".into(),
        "store" => "ST".into(),
        "system" => "SYS".into(),
        "div" => "DIV".into(),
        "fpdiv" => "FDIV".into(),
        n => n.chars().take(4).collect::<String>().to_uppercase(),
    }
}

fn cache_sub(c: &simpipe_core::mem::CacheConfig) -> String {
    format!("{} · {}-way", kib(c.size_kb), c.assoc)
}

/// Slices the simulator splits the L3 into (1: a monolithic L3).
pub fn l3_slices(cfg: &SimConfig) -> u32 {
    if cfg.mem.l3.is_none() || cfg.mem.perfect {
        1
    } else {
        simpipe_core::mem::coherence::l3_slices(cfg).max(1)
    }
}

/// Most L3 slices drawn one by one (more are drawn as one L3 block).
const MAX_DRAWN_L3_SLICES: u32 = 32;

/// Sub-title of the L3: size and associativity, or its slices.
fn l3_sub(cfg: &SimConfig, c: &simpipe_core::mem::CacheConfig) -> String {
    match l3_slices(cfg) {
        1 => cache_sub(c),
        n => format!("{} · {n} slices", kib(c.size_kb)),
    }
}

/// Block builder that knows whether it draws a miniature.
pub(super) struct Lay<'a> {
    pub(super) s: &'a mut Scene,
    pub(super) mini: bool,
    pub(super) gap: f32,
}

impl Lay<'_> {
    pub(super) fn add(&mut self, mut b: Block) -> usize {
        if self.mini {
            b.mini = true;
            b.label = Label::None;
        }
        self.s.add(b)
    }
    pub(super) fn wire(&mut self, a: usize, b: usize, pts: Vec<Pos2>, lines: u8, p: Probe, name: &str) {
        if !self.mini {
            self.s.wire(a, b, pts, lines, p, name);
        }
    }
    fn feedback(&mut self, a: usize, b: usize, pts: Vec<Pos2>, p: Probe, name: &str) {
        if !self.mini {
            self.s.feedback(a, b, pts, p, name);
        }
    }
    fn region(&mut self, rect: Rect, label: &str) {
        if !self.mini {
            self.s.region(rect, label);
        }
    }
}

/// Bus width class from a datapath width (micro-ops per cycle).
fn lines(width: u32) -> u8 {
    match width {
        0..=2 => 1,
        3..=5 => 2,
        _ => 3,
    }
}

/// Lay `n` equal cells across `rect` (vertical columns when `cols`).
pub(super) fn cells(rect: Rect, n: usize, gap: f32, cols: bool) -> Vec<Rect> {
    let n = n.max(1);
    let total = if cols { rect.width() } else { rect.height() };
    let g = gap.min(total / n as f32 * 0.25);
    let each = (total - g * (n - 1) as f32) / n as f32;
    (0..n)
        .map(|i| {
            let o = i as f32 * (each + g);
            if cols {
                r(rect.left() + o, rect.top(), each, rect.height())
            } else {
                r(rect.left(), rect.top() + o, rect.width(), each)
            }
        })
        .collect()
}

/// Columns of `widths` (fractions) across `rect` separated by `gap`.
fn columns(rect: Rect, widths: &[f32], gap: f32) -> Vec<Rect> {
    let avail = rect.width() - gap * (widths.len().saturating_sub(1)) as f32;
    let ws = split(avail, widths);
    let mut x = rect.left();
    ws.iter()
        .map(|w| {
            let c = r(x, rect.top(), *w, rect.height());
            x += w + gap;
            c
        })
        .collect()
}

/// Title band height inside a container block.
fn title_band(mini: bool, rect: Rect) -> f32 {
    if mini {
        (rect.height() * 0.12).min(3.0)
    } else {
        (rect.height() * 0.3).clamp(14.0, 20.0)
    }
}

/// The memory side of a single-core die or a core view: L2 column, shared
/// L3 strip and the memory controller with its channel PHYs. Returns the
/// rect left for the core and the indices (l2, l3, mc).
fn memory_side(l: &mut Lay, cfg: &SimConfig, k: u16, floor: Rect) -> (Rect, Option<usize>, Option<usize>, usize) {
    let g = l.gap;
    let m = &cfg.mem;
    if m.perfect {
        // One perfect memory: no caches beyond the core's ports, no misses.
        let w = floor.width() * 0.2;
        let core = r(floor.left(), floor.top(), floor.width() - w - g, floor.height());
        let pm = l.add(perfect_block(cfg, r(core.right() + g, floor.top(), w, floor.height()), u16::MAX));
        return (core, None, None, pm);
    }
    let shared = if cfg.cores > 1 { " (shared)" } else { "" };
    let has_l3 = m.l3.is_some();
    let strip_h = if has_l3 { floor.height() * 0.16 } else { 0.0 };
    let core_h = floor.height() - if has_l3 { strip_h + g } else { 0.0 };
    let l2_w = if m.l2.is_some() || !has_l3 { floor.width() * 0.2 } else { 0.0 };
    let core = r(floor.left(), floor.top(), floor.width() - l2_w - if l2_w > 0.0 { g } else { 0.0 }, core_h);
    let right = r(core.right() + g, floor.top(), l2_w, core_h);
    let mut l2 = None;
    let mut l3 = None;
    let mc_rect;
    let ch = m.dram.channels.max(1);
    if has_l3 {
        let strip = r(floor.left(), floor.bottom() - strip_h, floor.width(), strip_h);
        let mc_w = (floor.width() * 0.2).max(90.0).min(floor.width() * 0.35);
        let l3c = m.l3.as_ref().unwrap();
        let l3r = r(strip.left(), strip.top(), strip.width() - mc_w - g, strip.height());
        let slices = cfg.cores.clamp(1, 16) as u16;
        let nsl = l3_slices(cfg);
        let what = if nsl > 1 { format!("L3 cache{shared}, all {nsl} slices") } else { format!("L3 cache{shared}") };
        l3 = Some(
            l.add(
                Block::new(l3r, "L3", Kind::Cache, Probe::Cache(k, 3))
                    .sub(format!("{}{shared}", l3_sub(cfg, l3c)))
                    .name(what)
                    .grid(if nsl > 1 { nsl.min(16) as u16 } else { slices.max(4) }, 1),
            ),
        );
        mc_rect = r(l3r.right() + g, strip.top(), mc_w, strip.height());
        if let Some(l2c) = &m.l2 {
            l2 = Some(
                l.add(
                    Block::new(right, "L2", Kind::Cache, Probe::Cache(k, 2))
                        .sub(cache_sub(l2c))
                        .name("L2 cache")
                        .grid(2, 4),
                ),
            );
        }
    } else {
        // No L3: the memory controller sits under the L2.
        let mc_h = (core_h * 0.3).max(40.0);
        let l2r = r(right.left(), right.top(), right.width(), core_h - mc_h - g);
        if let Some(l2c) = &m.l2 {
            l2 = Some(l.add(
                Block::new(l2r, "L2", Kind::Cache, Probe::Cache(k, 2)).sub(cache_sub(l2c)).name("L2 cache").grid(2, 4),
            ));
            mc_rect = r(right.left(), l2r.bottom() + g, right.width(), mc_h);
        } else {
            mc_rect = right;
        }
    }
    let mc = l.add(
        Block::new(mc_rect, "Memory controller", Kind::Io, Probe::Dram)
            .sub(format!("{ch} ch · {:.0} B/cyc", m.dram.at_clock(cfg.freq_ghz).bytes_per_cycle * ch as f64))
            .name("Memory controller and DRAM channels")
            .grid(ch.min(16) as u16, 1),
    );
    if let (Some(a), Some(b)) = (l2, l3) {
        let ra = l.s.blocks[a].rect;
        let x = ra.center().x;
        let y1 = l.s.blocks[b].rect.top();
        l.wire(a, b, vec![pos2(x, ra.bottom()), pos2(x, y1)], 2, Probe::FlowMiss(k, 2), "L2 misses to L3");
    }
    if let Some(b) = l3 {
        let rb = l.s.blocks[b].rect;
        let y = rb.center().y;
        l.wire(
            b,
            mc,
            vec![pos2(rb.right(), y), pos2(mc_rect.left(), y)],
            2,
            Probe::FlowMiss(k, 3),
            "L3 misses to DRAM",
        );
    } else if let Some(a) = l2 {
        let ra = l.s.blocks[a].rect;
        let x = ra.center().x;
        l.wire(
            a,
            mc,
            vec![pos2(x, ra.bottom()), pos2(x, mc_rect.top())],
            2,
            Probe::FlowMiss(k, 2),
            "L2 misses to DRAM",
        );
    }
    (core, l2, l3, mc)
}

/// The perfect memory of a configuration with `mem.perfect` (`k`: the core
/// whose accesses it reads, `u16::MAX` for all of them).
fn perfect_block(cfg: &SimConfig, rect: Rect, k: u16) -> Block {
    let lat = cfg.mem.l1d.hit_latency;
    Block::new(rect, "Perfect memory", Kind::Cache, Probe::PerfectMem(k))
        .sub(format!("every access hits · {lat} cyc"))
        .name("Perfect memory: every access hits with the L1 latency (no caches, no misses)")
        .grid(4, 4)
}

/// Out-of-order core floorplan inside `core`. Returns (L1I, L1D) indices.
fn ooo_core(l: &mut Lay, cfg: &SimConfig, k: u16, core: Rect) -> (usize, usize) {
    let o = &cfg.ooo;
    let g = l.gap;
    let mini = l.mini;
    let pad = if mini { 1.0 } else { g * 1.2 };
    let inner = core.shrink(pad);
    // Rows: front end, out-of-order engine + execution, retire + load/store.
    let ch = if mini { g } else { g * 2.2 }; // routing channels between rows
    let rws = {
        let avail = inner.height() - 2.0 * ch;
        let hs = split(avail, &[0.27, 0.42, 0.31]);
        vec![
            r(inner.left(), inner.top(), inner.width(), hs[0]),
            r(inner.left(), inner.top() + hs[0] + ch, inner.width(), hs[1]),
            r(inner.left(), inner.top() + hs[0] + hs[1] + 2.0 * ch, inner.width(), hs[2]),
        ]
    };
    let (ra, rb, rc) = (rws[0], rws[1], rws[2]);
    // Caption strips for the region names at the top of the rows.
    let cap = if mini { 0.0 } else { 12.0 };
    let top_cap = |r: Rect| Rect::from_min_max(pos2(r.left(), r.top() + cap), r.max);
    let (ra_c, rb_c) = (top_cap(ra), top_cap(rb));
    let fe = columns(ra_c, &[0.25, 0.19, 0.15, 0.41], g);
    // ---- branch predictor: direction predictor, BTB, RAS
    let bp = &cfg.bpred;
    let bpu = l.add(
        Block::new(fe[0], "Branch prediction", Kind::Logic, Probe::None).sub(dir_name(bp.kind)).label(Label::Title),
    );
    let tb = title_band(mini, fe[0]);
    let bpin = r(fe[0].left() + 3.0, fe[0].top() + tb, fe[0].width() - 6.0, fe[0].height() - tb - 3.0);
    let bpc = columns(bpin, &[0.44, 0.33, 0.23], 3.0);
    let dir_sub = dir_size(bp);
    l.add(
        Block::new(bpc[0], dir_name(bp.kind), Kind::Cache, Probe::DirPred(k))
            .sub(dir_sub)
            .name(format!("Direction predictor ({})", dir_name(bp.kind))),
    );
    l.add(
        Block::new(bpc[1], "BTB", Kind::Cache, Probe::Btb(k))
            .sub(format!("{}", bp.btb_entries))
            .name("Branch target buffer"),
    );
    l.add(Block::new(bpc[2], "RAS", Kind::Queue, Probe::Ras(k)).sub(bp.ras_entries.to_string()).name("Return stack"));
    // ---- L1I (lower 80% of the column, leaving a routing channel above)
    let l1i_r = r(fe[1].left(), fe[1].top() + fe[1].height() * 0.2, fe[1].width(), fe[1].height() * 0.8);
    let l1i = l.add(l1_block(cfg, k, 0, l1i_r));
    // ---- fetch with its fetch buffer; simultaneous threads get a row of
    // thread chips (PC and fetch buffer each) between the two
    let nt = o.threads.clamp(1, 8) as usize;
    let fetch_h = fe[2].height() * if nt > 1 { 0.42 } else { 0.58 };
    let policy = match o.smt.fetch_policy {
        SmtFetchPolicy::Icount => "ICOUNT",
        SmtFetchPolicy::Rr => "RR",
    };
    let fetch = l.add(
        Block::new(r(fe[2].left(), fe[2].top(), fe[2].width(), fetch_h), "Fetch", Kind::Logic, Probe::Fetch(k))
            .sub(if nt > 1 { format!("{} wide, {policy}", o.fetch_width) } else { format!("{} wide", o.fetch_width) })
            .name(if nt > 1 { "Fetch unit (one thread per cycle)" } else { "Fetch unit" }),
    );
    let mut fq_top = fe[2].top() + fetch_h + 3.0;
    if nt > 1 {
        let th = (fe[2].height() * 0.22).max(6.0);
        let row = r(fe[2].left(), fq_top, fe[2].width(), th);
        for (t, c) in cells(row, nt, 2.0, true).into_iter().enumerate() {
            let lbl = if c.width() >= 18.0 && c.height() >= 12.0 { Label::Title } else { Label::None };
            l.add(
                Block::new(c, format!("T{t}"), Kind::Queue, Probe::Thread(k, t as u16))
                    .name(format!("Hardware thread {t} (PC, rename map and fetch buffer)"))
                    .label(lbl),
            );
        }
        fq_top += th + 3.0;
    }
    let fq = l.add(
        Block::new(
            r(fe[2].left(), fq_top, fe[2].width(), fe[2].bottom() - fq_top),
            "Fetch buffer",
            Kind::Queue,
            Probe::FetchQueue(k),
        )
        .sub(if nt > 1 { format!("{nt} × {}", o.fetch_buffer) } else { o.fetch_buffer.to_string() })
        .stripes(8),
    );
    // ---- decode lanes
    let dec = l.add(
        Block::new(fe[3], "Decode", Kind::Logic, Probe::None)
            .sub(format!("{} lanes", o.fetch_width))
            .label(Label::Title),
    );
    let tb = title_band(mini, fe[3]);
    let din = r(fe[3].left() + 3.0, fe[3].top() + tb, fe[3].width() - 6.0, fe[3].height() - tb - 3.0);
    let nd = o.fetch_width.clamp(1, 32) as usize;
    for (i, c) in cells(din, nd, 3.0, true).into_iter().enumerate() {
        let lbl = if c.width() >= 22.0 { Label::Title } else { Label::None };
        l.add(
            Block::new(c, format!("D{i}"), Kind::Port, Probe::DecodeLane(k, i as u16))
                .name(format!("Decoder lane {}", i + 1))
                .label(lbl),
        );
    }
    // ---- row B: rename, ROB, scheduler, issue ports
    let bc = columns(rb_c, &[0.11, 0.14, 0.15, 0.60], g);
    let ren = l.add(
        Block::new(bc[0], "Rename", Kind::Logic, Probe::None)
            .sub(format!("{} wide", o.rename_width))
            .label(Label::Title)
            .name("Rename and allocate"),
    );
    let tb = title_band(mini, bc[0]);
    let rin = r(bc[0].left() + 3.0, bc[0].top() + tb, bc[0].width() - 6.0, bc[0].height() - tb - 3.0);
    let nr = o.rename_width.clamp(1, 32) as usize;
    for (i, c) in cells(rin, nr, 2.0, false).into_iter().enumerate() {
        l.add(
            Block::new(c, format!("R{i}"), Kind::Port, Probe::RenameLane(k, i as u16))
                .name(format!("Rename lane {}", i + 1))
                .label(if c.height() >= 14.0 && c.width() >= 24.0 { Label::Title } else { Label::None }),
        );
    }
    // Window heights scale with their size (512-entry ROB = full height).
    let scale = |n: u32, full: f32| (0.55 + 0.45 * (n as f32 / full).sqrt()).clamp(0.45, 1.0);
    let rob_r = r(bc[1].left(), bc[1].top(), bc[1].width(), bc[1].height() * scale(o.rob_size, 512.0));
    let rob = l.add(
        Block::new(rob_r, "ROB", Kind::Queue, Probe::Rob(k))
            .sub(o.rob_size.to_string())
            .name("Reorder buffer")
            .stripes((o.rob_size / 16).clamp(4, 24) as u16),
    );
    let iq_r = r(bc[2].left(), bc[2].top(), bc[2].width(), bc[2].height() * scale(o.iq_size, 256.0));
    let iq = l.add(
        Block::new(iq_r, "Scheduler", Kind::Queue, Probe::Iq(k))
            .sub(format!("IQ {}", o.iq_size))
            .name("Issue queue (scheduler)")
            .stripes((o.iq_size / 8).clamp(4, 24) as u16),
    );
    let (ports_box, port_cols) = ports(l, &o.fus, &cfg.custom.units, k, bc[3], o.issue_width);
    // ---- row C: commit, register files, load/store queues, store buffer, L1D
    let cc = columns(rc, &[0.125, 0.28, 0.595], g);
    let commit = l.add(
        Block::new(cc[0], "Commit", Kind::Logic, Probe::Commit(k))
            .sub(format!("{} wide", o.commit_width))
            .name("Commit (retire)"),
    );
    let vec = has_vector_unit(&o.fus);
    let prf = columns(cc[1], if vec { &[0.4, 0.32, 0.28] } else { &[0.55, 0.45] }, 3.0);
    let iprf = l.add(
        Block::new(prf[0], "Int PRF", Kind::Cache, Probe::IntRegs(k))
            .sub(o.int_phys_regs.to_string())
            .name("Integer physical register file")
            .grid(3, 4),
    );
    l.add(
        Block::new(prf[1], "FP PRF", Kind::Cache, Probe::FpRegs(k))
            .sub(o.fp_phys_regs.to_string())
            .name("FP physical register file")
            .grid(2, 4),
    );
    if vec {
        l.add(
            Block::new(prf[2], "Vec PRF", Kind::Cache, Probe::VecRegs(k))
                .sub(o.vec_regs().to_string())
                .name("Vector physical register file")
                .grid(2, 4),
        );
    }
    let ls = columns(top_cap(cc[2]), &[0.15, 0.15, 0.16, 0.54], g * 0.7);
    let lq = l.add(
        Block::new(ls[0], "LQ", Kind::Queue, Probe::Lq(k))
            .sub(o.lq_size.to_string())
            .name("Load queue")
            .stripes((o.lq_size / 8).clamp(3, 16) as u16),
    );
    let sq = l.add(
        Block::new(ls[1], "SQ", Kind::Queue, Probe::Sq(k))
            .sub(o.sq_size.to_string())
            .name("Store queue")
            .stripes((o.sq_size / 8).clamp(3, 16) as u16),
    );
    let sb = l.add(
        Block::new(ls[2], "SB", Kind::Queue, Probe::StoreBuffer(k))
            .sub(o.store_buffer.to_string())
            .name("Store buffer (committed stores)")
            .stripes((o.store_buffer / 2).clamp(3, 16) as u16),
    );
    let l1d = l.add(l1_block(cfg, k, 1, ls[3]));
    // ---- regions (the caption strip is above each content rect)
    let rg = |rect: Rect| Rect::from_min_max(rect.min - vec2(3.0, cap + 1.0), rect.max + vec2(3.0, 3.0));
    l.region(rg(ra_c), "Front end");
    l.region(rg(bc[0].union(bc[2]).union(cc[0]).union(cc[1])), "Out-of-order window");
    l.region(rg(ports_box), "Execution");
    l.region(rg(top_cap(cc[2])), "Load / store");
    // ---- wires
    if !mini {
        let b = |l: &Lay, i: usize| l.s.blocks[i].rect;
        let ch_ab = ra.bottom() + ch * 0.5; // channel between rows A and B
        let ch_bc = rb.bottom() + ch * 0.5;
        let lane = 3.0;
        // Branch prediction -> fetch (over the L1I).
        let (bpr, fr) = (b(l, bpu), b(l, fetch));
        let y = (fe[1].top() + l1i_r.top()) * 0.5;
        l.wire(
            bpu,
            fetch,
            vec![pos2(bpr.right(), y), pos2(fr.left(), y)],
            1,
            Probe::FlowBranchUpdate(k),
            "Predicted fetch target",
        );
        // L1I -> fetch.
        let y = l1i_r.center().y.min(fr.bottom() - 4.0);
        l.wire(
            l1i,
            fetch,
            vec![pos2(l1i_r.right(), y), pos2(fr.left(), y)],
            2,
            Probe::Cache(k, 0),
            "Instruction bytes",
        );
        // Fetch -> decode.
        let dr = b(l, dec);
        let y = fr.center().y;
        l.wire(
            fetch,
            dec,
            vec![pos2(fr.right(), y), pos2(dr.left(), y)],
            lines(o.fetch_width),
            Probe::FlowFetch(k),
            "Fetched micro-ops",
        );
        let _ = fq;
        // Decode -> rename (through the A/B channel, upper lane).
        let rr = b(l, ren);
        let x0 = dr.left() + dr.width() * 0.12;
        let x1 = rr.center().x - lane;
        l.wire(
            dec,
            ren,
            vec![pos2(x0, dr.bottom()), pos2(x0, ch_ab - lane), pos2(x1, ch_ab - lane), pos2(x1, rr.top())],
            lines(o.fetch_width),
            Probe::FlowFetch(k),
            "Decoded micro-ops",
        );
        // Rename -> ROB and -> scheduler (dispatch).
        let robr = b(l, rob);
        let y = robr.top() + robr.height().min(rr.height()) * 0.35;
        l.wire(
            ren,
            rob,
            vec![pos2(rr.right(), y), pos2(robr.left(), y)],
            lines(o.rename_width),
            Probe::FlowRename(k),
            "Dispatch to the ROB",
        );
        let iqr = b(l, iq);
        let x0 = rr.center().x + lane;
        let x1 = iqr.center().x;
        l.wire(
            ren,
            iq,
            vec![pos2(x0, rr.top()), pos2(x0, ch_ab + lane), pos2(x1, ch_ab + lane), pos2(x1, iqr.top())],
            lines(o.rename_width),
            Probe::FlowRename(k),
            "Dispatch to the scheduler",
        );
        // Scheduler -> issue ports: an issue bus along the top of the ports.
        let bus_y = port_cols.first().map(|c| l.s.blocks[*c].rect.top() - 4.0).unwrap_or(ports_box.top());
        let last_x = port_cols.last().map(|c| l.s.blocks[*c].rect.center().x).unwrap_or(ports_box.right());
        let y_iq = iqr.top() + 10.0_f32.min(iqr.height() * 0.3);
        let xm = (iqr.right() + ports_box.left()) * 0.5;
        let first = port_cols.first().copied().unwrap_or(iq);
        l.wire(
            iq,
            first,
            vec![pos2(iqr.right(), y_iq), pos2(xm, y_iq), pos2(xm, bus_y), pos2(last_x, bus_y)],
            lines(o.issue_width),
            Probe::FlowIssue(k),
            "Issue bus",
        );
        for &c in &port_cols {
            let pr = l.s.blocks[c].rect;
            if pr.width() >= 5.0 {
                let p = l.s.blocks[c].probe;
                l.wire(iq, c, vec![pos2(pr.center().x, bus_y), pos2(pr.center().x, pr.top())], 1, p, "Issue port");
            }
        }
        // Ports -> register files (write-back bus through the B/C channel).
        let ir = b(l, iprf);
        let xw = ports_box.left() + 6.0;
        l.wire(
            port_cols.first().copied().unwrap_or(iq),
            iprf,
            vec![
                pos2(xw, ports_box.bottom()),
                pos2(xw, ch_bc),
                pos2(ir.center().x, ch_bc),
                pos2(ir.center().x, ir.top()),
            ],
            lines(o.issue_width),
            Probe::FlowIssue(k),
            "Result write-back",
        );
        // ROB -> commit.
        let cr = b(l, commit);
        let xr = robr.left() + 8.0;
        let xc = cr.center().x;
        l.wire(
            rob,
            commit,
            vec![pos2(xr, robr.bottom()), pos2(xr, ch_bc + lane), pos2(xc, ch_bc + lane), pos2(xc, cr.top())],
            lines(o.commit_width),
            Probe::FlowCommit(k),
            "Retirement",
        );
        // Commit -> branch predictor update (feedback along the core's left edge).
        let xl = core.left() + pad * 0.45;
        let yb = bpr.center().y;
        l.feedback(
            commit,
            bpu,
            vec![pos2(cr.left(), cr.center().y), pos2(xl, cr.center().y), pos2(xl, yb), pos2(bpr.left(), yb)],
            Probe::FlowBranchUpdate(k),
            "Branch outcome update",
        );
        // Load ports -> L1D and LQ, store ports -> SQ, SQ -> SB -> L1D.
        let pool_cols = |l: &Lay, name: &str| -> Vec<usize> {
            port_cols
                .iter()
                .copied()
                .filter(|&c| matches!(l.s.blocks[c].probe, Probe::Port(_, p, _) if o.fus.get(p as usize).is_some_and(|f| f.name == name)))
                .collect()
        };
        let ld = pool_cols(l, "load");
        let st = pool_cols(l, "store");
        let l1dr = b(l, l1d);
        let (lqr, sqr, sbr) = (b(l, lq), b(l, sq), b(l, sb));
        if let Some(&c) = ld.first() {
            let pr = l.s.blocks[c].rect;
            let x = pr.center().x;
            let xd = x.clamp(l1dr.left() + 8.0, l1dr.right() - 8.0);
            l.wire(
                c,
                l1d,
                vec![pos2(x, pr.bottom()), pos2(x, ch_bc + lane), pos2(xd, ch_bc + lane), pos2(xd, l1dr.top())],
                2,
                Probe::FlowLoads(k),
                "Loads",
            );
            let xq = lqr.center().x;
            l.wire(
                c,
                lq,
                vec![
                    pos2(x - 3.0, pr.bottom()),
                    pos2(x - 3.0, ch_bc - lane),
                    pos2(xq, ch_bc - lane),
                    pos2(xq, lqr.top()),
                ],
                1,
                Probe::Lq(k),
                "Load queue entries",
            );
        }
        if let Some(&c) = st.first() {
            let pr = l.s.blocks[c].rect;
            let x = pr.center().x;
            let xq = sqr.center().x;
            l.wire(
                c,
                sq,
                vec![pos2(x, pr.bottom()), pos2(x, ch_bc), pos2(xq, ch_bc), pos2(xq, sqr.top())],
                1,
                Probe::FlowStores(k),
                "Store address and data",
            );
        }
        let y = sqr.center().y;
        l.wire(sq, sb, vec![pos2(sqr.right(), y), pos2(sbr.left(), y)], 1, Probe::FlowStores(k), "Committed stores");
        l.wire(sb, l1d, vec![pos2(sbr.right(), y), pos2(l1dr.left(), y)], 1, Probe::StoreBuffer(k), "Store drain");
        let _ = ir;
    }
    (l1i, l1d)
}

/// Issue-port columns, grouped by pool, inside `area`. Returns the bounding
/// box and the column block indices.
fn ports(
    l: &mut Lay,
    fus: &[FuPool],
    custom: &[CustomUnit],
    k: u16,
    area: Rect,
    issue_width: u32,
) -> (Rect, Vec<usize>) {
    let mini = l.mini;
    let total: u32 =
        fus.iter().map(|p| p.count.max(1)).sum::<u32>() + custom.iter().map(|u| u.count.max(1)).sum::<u32>();
    let groups = fus.len() + custom.len();
    let group_gap = if mini { 1.0 } else { 6.0 };
    let label_h = if mini { 0.0 } else { 16.0 };
    let bus_h = if mini { 0.0 } else { 9.0 };
    let col_area = r(area.left(), area.top() + label_h + bus_h, area.width(), area.height() - label_h - bus_h);
    let avail = col_area.width() - group_gap * (groups.saturating_sub(1)) as f32;
    let unit_w = avail / total.max(1) as f32;
    let col_gap = (unit_w * 0.18).clamp(0.5, 3.0);
    let mut x = col_area.left();
    let mut out = Vec::new();
    let _ = issue_width;
    for (pi, p) in fus.iter().enumerate() {
        let n = p.count.max(1);
        let gw = unit_w * n as f32;
        let grect = r(x, col_area.top(), gw, col_area.height());
        if !mini {
            // Group caption above the issue bus.
            // The caption shortens to fit: "MUL×2", "MUL", "MU".
            let short = pool_short(&p.name);
            let cap = if n > 1 { format!("{short}×{n}") } else { short.clone() };
            let cap_r = r(x, area.top(), gw, label_h - 2.0);
            let mut b = Block::new(cap_r, cap, Kind::Caption, Probe::None).label(Label::Title).sub(short);
            b.name = format!("{} pool", p.name);
            b.mini = true;
            l.s.add(b);
        }
        for (u, c) in cells(grect, n as usize, col_gap, true).into_iter().enumerate() {
            let short = pool_short(&p.name);
            let lbl = if mini || c.width() < 11.0 { Label::None } else { Label::Title };
            let b = Block::new(c, format!("{short}{u}"), Kind::Port, Probe::Port(k, pi as u16, u as u16))
                .name(format!("{} unit {} of {}", p.name, u + 1, n))
                .label(lbl)
                .stripes(if c.height() > 40.0 { 4 } else { 0 })
                .vertical();
            out.push(l.add(b));
        }
        x += gw + group_gap;
    }
    // Custom units: their synthesized pools follow the configured ones
    // (pool index `fus.len() + i`), accented by implementation.
    for (i, cu) in custom.iter().enumerate() {
        let pi = fus.len() + i;
        let n = cu.count.max(1);
        let gw = unit_w * n as f32;
        let grect = r(x, col_area.top(), gw, col_area.height());
        let python = cu.impl_.starts_with("python:");
        let (accent, badge) = if python { (crate::theme::CUSTOM_PY, "PY") } else { (crate::theme::CUSTOM_RS, "RS") };
        if !mini {
            let cap_r = r(x, area.top(), gw, label_h - 2.0);
            let mut b = Block::new(cap_r, cu.name.clone(), Kind::Caption, Probe::None)
                .label(Label::Title)
                .sub(pool_short(&cu.name));
            b.name = format!("custom unit {} (slot {})", cu.name, cu.slot);
            b.mini = true;
            l.s.add(b);
        }
        for (u, c) in cells(grect, n as usize, col_gap, true).into_iter().enumerate() {
            let lbl = if mini || c.width() < 11.0 { Label::None } else { Label::Title };
            let timing = if cu.pipelined { "pipelined" } else { "not pipelined" };
            let b = Block::new(c, format!("{}{u}", cu.name), Kind::Port, Probe::Port(k, pi as u16, u as u16))
                .name(format!(
                    "custom unit {} {} of {}: slot {}, latency {}, {timing}, {}",
                    cu.name,
                    u + 1,
                    n,
                    cu.slot,
                    cu.latency,
                    cu.impl_
                ))
                .label(lbl)
                .vertical()
                .accent(accent, badge);
            out.push(l.add(b));
        }
        x += gw + group_gap;
    }
    (area, out)
}

/// In-order (multithreaded) core floorplan inside `core`. Returns (L1I, L1D).
fn inorder_core(l: &mut Lay, cfg: &SimConfig, k: u16, core: Rect) -> (usize, usize) {
    let io = &cfg.inorder;
    let g = l.gap;
    let mini = l.mini;
    let pad = if mini { 1.0 } else { g * 1.2 };
    let inner = core.shrink(pad);
    let ch = if mini { g } else { g * 2.2 };
    let hs = split(inner.height() - 2.0 * ch, &[0.30, 0.40, 0.30]);
    let ra = r(inner.left(), inner.top(), inner.width(), hs[0]);
    let rb = r(inner.left(), ra.bottom() + ch, inner.width(), hs[1]);
    let rc = r(inner.left(), rb.bottom() + ch, inner.width(), hs[2]);
    let cap = if mini { 0.0 } else { 12.0 };
    let top_cap = |r: Rect| Rect::from_min_max(pos2(r.left(), r.top() + cap), r.max);
    let (ra, rb, rc) = (top_cap(ra), top_cap(rb), top_cap(rc));
    let threads = io.threads.max(1) as usize;
    // At most 64 thread chips; more show as the last 63 and a "+N" chip.
    let nt = threads.min(64);
    let predict = io.branch_prediction;
    let fe = columns(ra, &[0.27, if predict { 0.2 } else { 0.0001 }, 0.2, 0.33], g);
    // ---- hardware threads: PC and fetch queue each
    let thr = l.add(
        Block::new(fe[0], if nt > 1 { "Hardware threads" } else { "Thread" }, Kind::Logic, Probe::None)
            .sub(format!("{threads} × PC + queue {}", io.fetch_queue))
            .label(Label::Title),
    );
    let tb = title_band(mini, fe[0]);
    let tin = r(fe[0].left() + 3.0, fe[0].top() + tb, fe[0].width() - 6.0, fe[0].height() - tb - 3.0);
    let tcells = if nt <= 2 { cells(tin, nt, 3.0, false) } else { grid_cells(tin, nt, 3.0) };
    for (t, c) in tcells.into_iter().enumerate() {
        if threads > nt && t + 1 == nt {
            let more = threads - t;
            let mut b = Block::new(c, format!("+{more}"), Kind::Caption, Probe::None)
                .name(format!("{more} more hardware threads (threads {t} to {})", threads - 1));
            b.mini = mini;
            l.s.add(b);
            break;
        }
        let lbl = if c.height() >= 13.0 && c.width() >= 28.0 { Label::Title } else { Label::None };
        l.add(
            Block::new(c, format!("T{t}"), Kind::Queue, Probe::Thread(k, t as u16))
                .name(format!("Hardware thread {t} (PC and fetch queue)"))
                .label(lbl)
                .stripes(io.fetch_queue.clamp(2, 12) as u16),
        );
    }
    // ---- branch predictor
    let bp = &cfg.bpred;
    let bpu = if predict {
        Some(
            l.add(
                Block::new(fe[1], dir_name(bp.kind), Kind::Cache, Probe::DirPred(k))
                    .sub(format!("BTB {}", bp.btb_entries))
                    .name(format!("Branch predictor ({})", dir_name(bp.kind))),
            ),
        )
    } else {
        None
    };
    let l1i = l.add(l1_block(cfg, k, 0, fe[2]));
    let fetch = l.add(
        Block::new(fe[3], "Fetch", Kind::Logic, Probe::None)
            .sub(format!("{} wide", io.fetch_width))
            .label(Label::Title)
            .name("Fetch (shared by the threads)"),
    );
    let tb = title_band(mini, fe[3]);
    let fin = r(fe[3].left() + 3.0, fe[3].top() + tb, fe[3].width() - 6.0, fe[3].height() - tb - 3.0);
    for (i, c) in cells(fin, io.fetch_width.clamp(1, 32) as usize, 3.0, true).into_iter().enumerate() {
        l.add(
            Block::new(c, format!("F{i}"), Kind::Port, Probe::DecodeLane(k, i as u16))
                .name(format!("Fetch lane {}", i + 1))
                .label(if c.width() >= 20.0 { Label::Title } else { Label::None }),
        );
    }
    // ---- row B: thread select / issue, execute stages, functional units
    let bc = columns(rb, &[0.15, 0.25, 0.60], g);
    let iss = l.add(
        Block::new(bc[0], "Issue", Kind::Logic, Probe::None)
            .sub(format!("{} wide", io.issue_width))
            .label(Label::Title)
            .name("Thread select and issue"),
    );
    let tb = title_band(mini, bc[0]);
    let iin = r(bc[0].left() + 3.0, bc[0].top() + tb, bc[0].width() - 6.0, bc[0].height() - tb - 3.0);
    for (i, c) in cells(iin, io.issue_width.clamp(1, 16) as usize, 2.0, false).into_iter().enumerate() {
        l.add(
            Block::new(c, format!("I{i}"), Kind::Port, Probe::IssueLane(k, i as u16))
                .name(format!("Issue lane {}", i + 1))
                .label(if c.height() >= 14.0 { Label::Title } else { Label::None }),
        );
    }
    let ex = l.add(
        Block::new(bc[1], "Execute", Kind::Logic, Probe::None)
            .sub(format!("{} stages", io.execute_stages))
            .label(Label::Title)
            .name("Execute pipeline"),
    );
    let tb = title_band(mini, bc[1]);
    let ein = r(bc[1].left() + 3.0, bc[1].top() + tb, bc[1].width() - 6.0, bc[1].height() - tb - 3.0);
    let ns = io.execute_stages.clamp(1, 16) as usize;
    for (i, c) in cells(ein, ns, 2.0, true).into_iter().enumerate() {
        l.add(
            Block::new(c, format!("E{}", i + 1), Kind::Port, Probe::ExecStage(k, i as u16))
                .name(format!("Execute stage {}", i + 1))
                .label(if c.width() >= 16.0 { Label::Title } else { Label::None }),
        );
    }
    let (ports_box, port_cols) = ports(l, &io.fus, &cfg.custom.units, k, bc[2], io.issue_width);
    // ---- row C: write-back, store buffer, L1D
    let cc = columns(rc, &[0.28, 0.17, 0.55], g);
    let wb = l.add(
        Block::new(cc[0], "Write-back", Kind::Logic, Probe::Commit(k))
            .sub(if io.forwarding { "bypass on" } else { "no bypass" })
            .name("Write-back and commit"),
    );
    let sb = l.add(
        Block::new(cc[1], "Store buffer", Kind::Queue, Probe::StoreBuffer(k))
            .sub(io.store_buffer.to_string())
            .stripes(io.store_buffer.clamp(2, 16) as u16),
    );
    let l1d = l.add(l1_block(cfg, k, 1, cc[2]));
    let rg = |rect: Rect| Rect::from_min_max(rect.min - vec2(3.0, cap + 1.0), rect.max + vec2(3.0, 3.0));
    l.region(rg(ra), "Front end");
    l.region(rg(bc[0].union(bc[1])), "Issue and execute");
    l.region(rg(ports_box), "Functional units");
    l.region(rg(rc), "Write-back / memory");
    if !mini {
        let b = |l: &Lay, i: usize| l.s.blocks[i].rect;
        let ch_ab = ra.bottom() + ch * 0.5;
        let ch_bc = rb.bottom() + ch * 0.5;
        let (fr, l1r, tr) = (b(l, fetch), b(l, l1i), b(l, thr));
        let y = l1r.center().y;
        l.wire(l1i, fetch, vec![pos2(l1r.right(), y), pos2(fr.left(), y)], 2, Probe::Cache(k, 0), "Instruction bytes");
        if let Some(bpi) = bpu {
            let br = b(l, bpi);
            let yt = br.top() + 5.0;
            let yf = fr.top() + 5.0;
            let xm = l1r.left() - g * 0.5;
            let _ = yf;
            l.wire(
                bpi,
                fetch,
                vec![
                    pos2(br.center().x, br.top()),
                    pos2(br.center().x, ra.top() - 3.0),
                    pos2(fr.center().x, ra.top() - 3.0),
                    pos2(fr.center().x, fr.top()),
                ],
                1,
                Probe::Btb(k),
                "Predicted target",
            );
            let _ = (yt, xm);
        }
        // Fetch -> thread queues (through the A/B channel).
        let x0 = fr.center().x;
        let x1 = tr.center().x;
        l.wire(
            fetch,
            thr,
            vec![pos2(x0, fr.bottom()), pos2(x0, ch_ab - 3.0), pos2(x1, ch_ab - 3.0), pos2(x1, tr.bottom())],
            lines(io.fetch_width),
            Probe::FlowFetch(k),
            "Fetched instructions",
        );
        // Threads -> issue.
        let ir = b(l, iss);
        let x = ir.center().x.min(tr.right() - 6.0);
        l.wire(
            thr,
            iss,
            vec![pos2(x, tr.bottom()), pos2(x, ir.top())],
            lines(io.issue_width),
            Probe::FlowIssue(k),
            "Selected thread",
        );
        // Issue -> execute -> functional units.
        let er = b(l, ex);
        let y = er.center().y;
        l.wire(
            iss,
            ex,
            vec![pos2(ir.right(), y), pos2(er.left(), y)],
            lines(io.issue_width),
            Probe::FlowIssue(k),
            "Issued instructions",
        );
        let bus_y = port_cols.first().map(|c| l.s.blocks[*c].rect.top() - 4.0).unwrap_or(ports_box.top());
        let last_x = port_cols.last().map(|c| l.s.blocks[*c].rect.center().x).unwrap_or(ports_box.right());
        let xm = (er.right() + ports_box.left()) * 0.5;
        let first = port_cols.first().copied().unwrap_or(ex);
        l.wire(
            ex,
            first,
            vec![pos2(er.right(), er.top() + 8.0), pos2(xm, er.top() + 8.0), pos2(xm, bus_y), pos2(last_x, bus_y)],
            lines(io.issue_width),
            Probe::FlowIssue(k),
            "Operand bus",
        );
        for &c in &port_cols {
            let pr = l.s.blocks[c].rect;
            if pr.width() >= 5.0 {
                let p = l.s.blocks[c].probe;
                l.wire(ex, c, vec![pos2(pr.center().x, bus_y), pos2(pr.center().x, pr.top())], 1, p, "Functional unit");
            }
        }
        // Functional units -> write-back, load/store -> L1D / store buffer.
        let wr = b(l, wb);
        let xw = ports_box.left() + 6.0;
        l.wire(
            first,
            wb,
            vec![
                pos2(xw, ports_box.bottom()),
                pos2(xw, ch_bc),
                pos2(wr.center().x, ch_bc),
                pos2(wr.center().x, wr.top()),
            ],
            lines(io.issue_width),
            Probe::Commit(k),
            "Results",
        );
        let l1dr = b(l, l1d);
        let sbr = b(l, sb);
        let find = |l: &Lay, name: &str| {
            port_cols.iter().copied().find(|&c| matches!(l.s.blocks[c].probe, Probe::Port(_, p, _) if io.fus.get(p as usize).is_some_and(|f| f.name == name)))
        };
        if let Some(c) = find(l, "load") {
            let pr = l.s.blocks[c].rect;
            let x = pr.center().x;
            let xd = x.clamp(l1dr.left() + 8.0, l1dr.right() - 8.0);
            l.wire(
                c,
                l1d,
                vec![pos2(x, pr.bottom()), pos2(x, ch_bc + 3.0), pos2(xd, ch_bc + 3.0), pos2(xd, l1dr.top())],
                2,
                Probe::FlowLoads(k),
                "Loads",
            );
        }
        if let Some(c) = find(l, "store") {
            let pr = l.s.blocks[c].rect;
            let x = pr.center().x;
            let xs = sbr.center().x;
            l.wire(
                c,
                sb,
                vec![pos2(x, pr.bottom()), pos2(x, ch_bc - 3.0), pos2(xs, ch_bc - 3.0), pos2(xs, sbr.top())],
                1,
                Probe::FlowStores(k),
                "Stores",
            );
        }
        let y = sbr.center().y;
        l.wire(sb, l1d, vec![pos2(sbr.right(), y), pos2(l1dr.left(), y)], 1, Probe::StoreBuffer(k), "Store drain");
        let _ = vec2(0.0, 0.0);
    }
    (l1i, l1d)
}

/// `n` cells in a near-square grid inside `rect`.
pub fn grid_cells(rect: Rect, n: usize, gap: f32) -> Vec<Rect> {
    let n = n.max(1);
    let aspect = rect.width() / rect.height().max(1.0);
    let mut cols = ((n as f32 * aspect).sqrt().round() as usize).clamp(1, n);
    let mut rows_n = n.div_ceil(cols);
    while cols > 1 && (cols - 1) * rows_n >= n {
        cols -= 1;
        rows_n = n.div_ceil(cols);
    }
    let cw = (rect.width() - gap * (cols - 1) as f32) / cols as f32;
    let rh = (rect.height() - gap * (rows_n - 1) as f32) / rows_n as f32;
    (0..n)
        .map(|i| {
            let (c, rr) = (i % cols, i / cols);
            r(rect.left() + c as f32 * (cw + gap), rect.top() + rr as f32 * (rh + gap), cw, rh)
        })
        .collect()
}

/// A core's floorplan inside `core` (either model). Returns (L1I, L1D).
fn core_plan(l: &mut Lay, cfg: &SimConfig, k: u16, core: Rect) -> (usize, usize) {
    match cfg.model {
        CoreModel::Ooo => ooo_core(l, cfg, k, core),
        CoreModel::InOrder => inorder_core(l, cfg, k, core),
    }
}

pub(super) fn marking(cfg: &SimConfig) -> String {
    format!("SIMPIPE · {}", cfg.name.to_uppercase())
}

/// Build the scene for `view` at `size`.
pub fn build(cfg: &SimConfig, view: CpuView, size: Vec2) -> Scene {
    let multi = cfg.cores > 1;
    match view {
        CpuView::Chip if multi => chip(cfg, size),
        CpuView::Chip => single(cfg, 0, size),
        CpuView::Core(k) => single(cfg, k.min(cfg.cores.saturating_sub(1) as u16), size),
    }
}

pub(super) fn gap_for(floor: Rect) -> f32 {
    (floor.width().min(floor.height()) * 0.014).clamp(4.0, 8.0)
}

/// One core with its L2, the L3 and the memory controller.
fn single(cfg: &SimConfig, k: u16, size: Vec2) -> Scene {
    let (mut s, floor) = frame(size, marking(cfg));
    let gap = gap_for(floor);
    let mut l = Lay { s: &mut s, mini: false, gap };
    let (core, l2, l3, mc) = memory_side(&mut l, cfg, k, floor);
    let (l1i, l1d) = core_plan(&mut l, cfg, k, core);
    if cfg.mem.perfect {
        return s;
    }
    // Private caches -> L2 (or the next level).
    let next = l2.or(l3).unwrap_or(mc);
    let nr = l.s.blocks[next].rect;
    let l1dr = l.s.blocks[l1d].rect;
    let y = l1dr.center().y.clamp(nr.top() + 6.0, nr.bottom() - 6.0);
    if nr.left() > l1dr.right() {
        let xm = (l1dr.right() + nr.left()) * 0.5;
        l.wire(
            l1d,
            next,
            vec![pos2(l1dr.right(), l1dr.center().y), pos2(xm, l1dr.center().y), pos2(xm, y), pos2(nr.left(), y)],
            2,
            Probe::FlowMiss(k, 1),
            "L1D misses and write-backs",
        );
    } else {
        // Straight down, over the next level (not the controller beside it).
        let x = l1dr.center().x.clamp(nr.left() + 12.0, nr.right() - 12.0).max(l1dr.left() + 6.0);
        l.wire(
            l1d,
            next,
            vec![pos2(x, l1dr.bottom()), pos2(x, nr.top())],
            2,
            Probe::FlowMiss(k, 1),
            "L1D misses and write-backs",
        );
    }
    let l1ir = l.s.blocks[l1i].rect;
    let top = core.top() + gap * 0.45;
    let x = l1ir.center().x;
    if nr.left() > l1ir.right() {
        let xr = nr.left() + nr.width() * 0.3;
        l.wire(
            l1i,
            next,
            vec![pos2(x, l1ir.top()), pos2(x, top), pos2(xr, top), pos2(xr, nr.top())],
            1,
            Probe::FlowMiss(k, 0),
            "L1I misses",
        );
    } else {
        // The next level is below the core (an L3 and no L2): along the top,
        // down the core's right edge and along the gap above the L3.
        let xr = core.right() - gap * 0.5;
        let yc = (core.bottom() + nr.top()) * 0.5;
        let xl = nr.right() - 24.0;
        l.wire(
            l1i,
            next,
            vec![pos2(x, l1ir.top()), pos2(x, top), pos2(xr, top), pos2(xr, yc), pos2(xl, yc), pos2(xl, nr.top())],
            1,
            Probe::FlowMiss(k, 0),
            "L1I misses",
        );
    }
    s
}

/// Multi-core overview: core tiles (each with its L2) above and below the
/// shared L3 (and the coherence directory), memory controllers on the left
/// and right die edges. A ring or mesh is drawn as the engine places it
/// (see `layout_noc`).
fn chip(cfg: &SimConfig, size: Vec2) -> Scene {
    let m = &cfg.mem;
    if m.l3.is_some() && !m.perfect {
        match m.noc.topology {
            Topology::Mesh => return super::layout_noc::mesh(cfg, size),
            Topology::Ring => return super::layout_noc::ring(cfg, size),
            _ => {}
        }
    }
    let (mut s, floor) = frame(size, marking(cfg));
    let gap = gap_for(floor);
    let n = cfg.cores.max(1) as usize;
    let ch = if m.perfect { 0 } else { m.dram.channels.max(1) };
    let mc_w = (floor.width() * 0.075).clamp(34.0, 64.0);
    let mut l = Lay { s: &mut s, mini: false, gap };
    // Memory controllers: half the channels on each side.
    let left_ch = ch.div_ceil(2);
    let mut mcs = Vec::new();
    for (side, nch) in [(0, left_ch), (1, ch - left_ch)] {
        if nch == 0 {
            continue;
        }
        let x = if side == 0 { floor.left() } else { floor.right() - mc_w };
        let col = r(x, floor.top(), mc_w, floor.height());
        let first = if side == 0 { 0 } else { left_ch };
        let cells_r = cells(col, nch as usize, gap, false);
        for (i, c) in cells_r.into_iter().enumerate() {
            let idx = first + i as u32;
            mcs.push(
                l.add(
                    Block::new(c, format!("MC{idx}"), Kind::Io, Probe::DramChannel(idx as u16))
                        .sub("DDR PHY")
                        .name(format!("Memory controller and PHY, channel {idx}"))
                        .grid(1, 4)
                        .vertical(),
                ),
            );
        }
    }
    let right_mc = ch > left_ch;
    let side = if ch > 0 { mc_w + gap * 2.0 } else { 0.0 };
    let center =
        r(floor.left() + side, floor.top(), floor.width() - side * if right_mc { 2.0 } else { 1.0 }, floor.height());
    let bar_h = if m.l3.is_some() || m.perfect { center.height() * 0.15 } else { center.height() * 0.07 };
    let bar = r(center.left(), center.center().y - bar_h * 0.5, center.width(), bar_h);
    // The shared L3, slice by slice when the simulator slices it, between
    // two bands of the on-chip interconnect when one is modelled.
    let noc = m.l3.is_some() && !m.perfect && m.noc.topology != Topology::None;
    let band_h = if noc { (bar_h * 0.2).clamp(6.0, 14.0) } else { 0.0 };
    let mut l3_r = r(
        bar.left(),
        bar.top() + band_h + if noc { 2.0 } else { 0.0 },
        bar.width(),
        bar_h - 2.0 * (band_h + if noc { 2.0 } else { 0.0 }),
    );
    // The coherence directory, at the L3's left end (it sits beside the
    // slices: a line's entry is at its home slice), or of the interconnect
    // without an L3.
    let mut bar_body = bar;
    if !m.perfect && simpipe_core::mem::coherence::coherent(cfg) {
        let on = if m.l3.is_some() { l3_r } else { bar };
        let dw = (on.width() * 0.09).clamp(44.0, 110.0);
        let dr = r(on.left(), on.top(), dw, on.height());
        let cap = m.coherence.directory_entries;
        let sub = if cap > 0 { format!("{cap} entries") } else { m.coherence.protocol.name().to_uppercase() };
        l.add(
            Block::new(dr, "Directory", Kind::Logic, Probe::Directory)
                .sub(sub)
                .name(format!("Coherence directory ({})", m.coherence.protocol.name()))
                .label(if dw >= 64.0 { Label::Full } else { Label::Title }),
        );
        let g = (gap * 0.5).min(3.0);
        l3_r = r(dr.right() + g, l3_r.top(), l3_r.right() - dr.right() - g, l3_r.height());
        bar_body = r(dr.right() + g, bar.top(), bar.right() - dr.right() - g, bar.height());
    }
    let mut l3_blocks = Vec::new();
    let bar_i = match &m.l3 {
        _ if m.perfect => l.add(perfect_block(cfg, bar, u16::MAX)),
        Some(l3) => {
            let nsl = l3_slices(cfg);
            if (2..=MAX_DRAWN_L3_SLICES).contains(&nsl) {
                let cs = cells(l3_r, nsl as usize, (gap * 0.5).min(3.0), true);
                let lbl = if cs[0].width() >= 34.0 { Label::Title } else { Label::None };
                for (i, c) in cs.into_iter().enumerate() {
                    l3_blocks.push(
                        l.add(
                            Block::new(c, format!("L3.{i}"), Kind::Cache, Probe::L3Slice(i as u16))
                                .sub(kib(l3.size_kb / nsl))
                                .name(format!("L3 slice {i} of {nsl}"))
                                .label(lbl)
                                .grid(1, 2),
                        ),
                    );
                }
                l3_blocks[0]
            } else {
                let i = l.add(
                    Block::new(l3_r, "L3 (shared)", Kind::Cache, Probe::Cache(0, 3))
                        .sub(l3_sub(cfg, l3))
                        .name(if nsl > 1 {
                            format!("Shared L3 cache, all {nsl} slices")
                        } else {
                            "Shared L3 cache".into()
                        })
                        .grid((n as u16).clamp(2, 16), 1),
                );
                l3_blocks.push(i);
                i
            }
        }
        None => l.add(
            Block::new(bar_body, "Interconnect", Kind::Logic, Probe::None)
                .name("Path from the L2s to the memory controllers (no L3, no interconnect model)")
                .label(Label::Title),
        ),
    };
    // Interconnect bands above (top cores) and below (bottom cores) the L3.
    let bands: Vec<usize> = if noc {
        let topo = match m.noc.topology {
            Topology::Ring => "Ring",
            Topology::Mesh => "Mesh",
            _ => "Crossbar",
        };
        [bar.top(), bar.bottom() - band_h]
            .into_iter()
            .map(|y| {
                l.add(
                    Block::new(
                        r(bar.left(), y, bar.width(), band_h),
                        format!("{topo} interconnect"),
                        Kind::Port,
                        Probe::Noc,
                    )
                    .name(format!(
                        "On-chip interconnect ({}) between the cores and the L3 slices",
                        m.noc.topology.name()
                    ))
                    .label(if band_h >= 11.0 { Label::Title } else { Label::None }),
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    // Core tiles: top and bottom halves.
    let top_n = n.div_ceil(2);
    let halves = [
        (r(center.left(), center.top(), center.width(), bar.top() - gap * 2.0 - center.top()), top_n, true),
        (
            r(center.left(), bar.bottom() + gap * 2.0, center.width(), center.bottom() - bar.bottom() - gap * 2.0),
            n - top_n,
            false,
        ),
    ];
    let mut k = 0usize;
    for (area, cnt, top) in halves {
        if cnt == 0 {
            continue;
        }
        let per_row = cnt.min(8);
        let nrows = cnt.div_ceil(per_row);
        let rws = cells(area, nrows, gap * 2.0, false);
        for (ri, row) in rws.into_iter().enumerate() {
            let in_row = (cnt - ri * per_row).min(per_row);
            for tile in cells(row, in_row, gap * 2.0, true) {
                let kk = k as u16;
                let tile_i = tile_core(&mut l, cfg, kk, tile, top);
                k += 1;
                if m.perfect {
                    continue;
                }
                // L2 -> L3 / interconnect.
                let l2y = if top { tile.bottom() } else { tile.top() };
                let by = if top { bar.top() } else { bar.bottom() };
                let x = tile.center().x;
                let to = bands.get(usize::from(!top)).copied().unwrap_or(bar_i);
                l.wire(
                    tile_i,
                    to,
                    vec![pos2(x, l2y), pos2(x, by)],
                    2,
                    Probe::FlowMiss(kk, 2),
                    "L2 misses and write-backs",
                );
            }
        }
    }
    // L3 (or the L2s) -> memory controllers (both sides): each channel's traffic.
    // With the controllers on a crossbar, their traffic crosses it.
    let xbar_mcs = noc && m.noc.mc_placement != McPlacement::None;
    for (c, &mc) in mcs.iter().enumerate() {
        let mr = l.s.blocks[mc].rect;
        let left = mr.center().x < bar.center().x;
        let from = if xbar_mcs {
            bands.get(c % 2).copied().unwrap_or(bar_i)
        } else {
            if left { l3_blocks.first() } else { l3_blocks.last() }.copied().unwrap_or(bar_i)
        };
        let fr = l.s.blocks[from].rect;
        let y = mr.center().y.clamp(fr.top() + 4.0, fr.bottom() - 4.0);
        let (x0, x1) = if left { (fr.left(), mr.right()) } else { (fr.right(), mr.left()) };
        let my = mr.center().y;
        let xm = (x0 + x1) * 0.5;
        l.wire(
            from,
            mc,
            vec![pos2(x0, y), pos2(xm, y), pos2(xm, my), pos2(x1, my)],
            2,
            Probe::DramChannel(c as u16),
            &format!("Memory traffic, channel {c}"),
        );
    }
    s
}

/// Smallest core area (width, height) that gets a miniature floorplan;
/// smaller tiles (many cores) are drawn as one block.
const MINI_MIN: (f32, f32) = (72.0, 44.0);

/// A core tile of the chip view: a miniature floorplan and the core's L2,
/// or, when the tile is too small for a legible miniature, one block that
/// shows the core's issue utilization (with its L2 as a strip). The tile
/// block (clickable, opens the core) follows its miniature; returns it.
pub(super) fn tile_core(l: &mut Lay, cfg: &SimConfig, k: u16, tile: Rect, top: bool) -> usize {
    let gap = l.gap;
    let title_h = 16.0;
    let has_l2 = cfg.mem.l2.is_some() && !cfg.mem.perfect;
    let l2_h = if has_l2 { (tile.height() * 0.2).clamp(10.0, 40.0) } else { 0.0 };
    let body = r(tile.left() + 3.0, tile.top() + title_h, tile.width() - 6.0, tile.height() - title_h - 3.0);
    let (core_r, l2_r) = if top {
        (
            r(body.left(), body.top(), body.width(), body.height() - l2_h - 2.0),
            r(body.left(), body.bottom() - l2_h, body.width(), l2_h),
        )
    } else {
        (
            r(body.left(), body.top() + l2_h + 2.0, body.width(), body.height() - l2_h - 2.0),
            r(body.left(), body.top(), body.width(), l2_h),
        )
    };
    let mini = core_r.width() >= MINI_MIN.0 && core_r.height() >= MINI_MIN.1;
    // Without a miniature the tile's title is centred: its L2 is a thin
    // strip along the edge facing the L3, clear of the title.
    let l2_r = if mini {
        l2_r
    } else {
        let h = l2_h.min(tile.height() * 0.5 - 11.0);
        let y = if top { tile.bottom() - 3.0 - h } else { tile.top() + 3.0 };
        r(tile.left() + 3.0, y, tile.width() - 6.0, h)
    };
    let l2_mini = |l: &mut Lay| {
        if let Some(l2c) = cfg.mem.l2.as_ref().filter(|_| has_l2) {
            let mut b = Block::new(l2_r, "L2", Kind::Cache, Probe::Cache(k, 2))
                .sub(cache_sub(l2c))
                .name(format!("L2 cache of core {k}"));
            b.mini = true;
            b.label = Label::None;
            l.s.add(b);
        }
    };
    if mini {
        let mut ml = Lay { s: &mut *l.s, mini: true, gap: (gap * 0.4).max(1.5) };
        core_plan(&mut ml, cfg, k, core_r);
        l2_mini(l);
    }
    // A narrow tile shows the core's number only.
    let title = if tile.width() >= 60.0 { format!("Core {k}") } else { k.to_string() };
    let mut b = Block::new(tile, title, Kind::Tile, Probe::Core(k))
        .name(format!("Core {k}"))
        .label(if tile.width() >= 18.0 && tile.height() >= 14.0 { Label::Title } else { Label::None })
        .nav(Nav::Core(k));
    if mini {
        b = b.frame();
    }
    let tile_i = l.s.add(b);
    if !mini && l2_r.height() >= 3.0 {
        // Drawn over the tile, which is a heated block itself here.
        l2_mini(l);
    }
    tile_i
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::arch::metrics::core_of;
    use simpipe_core::config::preset;

    /// Structural checks shared with the GPU layouts.
    pub(crate) fn check_scene(s: &Scene, what: &str) {
        assert!(!s.blocks.is_empty(), "{what}: empty");
        for (i, b) in s.blocks.iter().enumerate() {
            assert!(
                b.rect.width() > 0.0 && b.rect.height() > 0.0,
                "{what}: block {i} {} is empty: {:?}",
                b.title,
                b.rect
            );
            assert!(
                s.die.expand(0.5).contains_rect(b.rect),
                "{what}: block {i} {} at {:?} leaves the die {:?}",
                b.title,
                b.rect,
                s.die
            );
        }
        // Interactive blocks of the same nesting level never overlap: a block
        // either contains another (a container) or is disjoint from it.
        let inter: Vec<&Block> = s.blocks.iter().filter(|b| !b.mini).collect();
        for (i, a) in inter.iter().enumerate() {
            for b in inter.iter().skip(i + 1) {
                let x = a.rect.intersect(b.rect);
                let overlap = x.width() > 0.5 && x.height() > 0.5;
                let nested = a.rect.expand(0.5).contains_rect(b.rect) || b.rect.expand(0.5).contains_rect(a.rect);
                assert!(!overlap || nested, "{what}: {} {:?} overlaps {} {:?}", a.title, a.rect, b.title, b.rect);
            }
        }
        for w in &s.wires {
            assert!(w.from < s.blocks.len() && w.to < s.blocks.len(), "{what}: wire {} has a dangling end", w.name);
            assert!(w.pts.len() >= 2, "{what}: wire {}", w.name);
            for seg in w.pts.windows(2) {
                let d = seg[1] - seg[0];
                assert!(d.x.abs() < 0.01 || d.y.abs() < 0.01, "{what}: wire {} is not Manhattan: {:?}", w.name, seg);
            }
            for p in &w.pts {
                assert!(s.die.expand(1.0).contains(*p), "{what}: wire {} leaves the die at {p:?}", w.name);
            }
        }
    }

    #[test]
    fn floorplans_fit_and_contain_every_unit() {
        let sizes = [vec2(880.0, 520.0), vec2(1200.0, 640.0), vec2(640.0, 420.0)];
        for p in
            ["ooo-small", "ooo-medium", "ooo-large", "ideal", "inorder-scalar", "inorder-dual", "simpipe-mt", "smt"]
        {
            for cores in [1u32, 2, 4, 8] {
                // `smt`: a 4-thread simultaneously multithreaded ooo-medium.
                let mut cfg = preset(if p == "smt" { "ooo-medium" } else { p }).unwrap();
                if p == "smt" {
                    cfg.ooo.threads = 4;
                }
                cfg.cores = cores;
                // Custom units (a built-in MAC array and a Python unit of
                // two instances) get columns of their own.
                if matches!(p, "ooo-medium" | "inorder-dual") {
                    cfg.custom.units = vec![
                        CustomUnit {
                            name: "mac".into(),
                            impl_: "builtin:mac_array".into(),
                            latency: 4,
                            ..Default::default()
                        },
                        CustomUnit {
                            name: "mme".into(),
                            slot: 1,
                            impl_: "python:mme:MatrixEngine".into(),
                            count: 2,
                            ..Default::default()
                        },
                    ];
                }
                for size in sizes {
                    let views = if cores > 1 {
                        vec![CpuView::Chip, CpuView::Core(cores as u16 - 1)]
                    } else {
                        vec![CpuView::Core(0)]
                    };
                    for v in views {
                        let s = build(&cfg, v, size);
                        let what = format!("{p} x{cores} {v:?} {size:?}");
                        check_scene(&s, &what);
                        if let CpuView::Core(k) = v {
                            // Every configured functional unit has its column.
                            let fus = if cfg.model == CoreModel::Ooo { &cfg.ooo.fus } else { &cfg.inorder.fus };
                            for (pi, f) in fus.iter().enumerate() {
                                for u in 0..f.count.max(1) {
                                    assert!(
                                        s.blocks.iter().any(|b| b.probe == Probe::Port(k, pi as u16, u as u16)),
                                        "{what}: no column for {} unit {u}",
                                        f.name
                                    );
                                }
                            }
                            for (i, cu) in cfg.custom.units.iter().enumerate() {
                                for u in 0..cu.count.max(1) {
                                    let b = s
                                        .blocks
                                        .iter()
                                        .find(|b| b.probe == Probe::Port(k, (fus.len() + i) as u16, u as u16))
                                        .unwrap_or_else(|| panic!("{what}: no column for custom unit {} {u}", cu.name));
                                    let badge = if cu.impl_.starts_with("python:") { "PY" } else { "RS" };
                                    assert_eq!(b.accent.map(|a| a.1), Some(badge), "{what}: {}", cu.name);
                                }
                            }
                            let l3 = s.blocks.iter().any(|b| b.probe == Probe::Cache(k, 3));
                            assert_eq!(l3, cfg.mem.l3.is_some() && !cfg.mem.perfect, "{what}: L3 presence");
                            let threads = s.blocks.iter().filter(|b| matches!(b.probe, Probe::Thread(..))).count();
                            let want = match cfg.model {
                                CoreModel::InOrder => cfg.inorder.threads as usize,
                                CoreModel::Ooo if cfg.ooo.threads > 1 => cfg.ooo.threads as usize,
                                CoreModel::Ooo => 0,
                            };
                            assert_eq!(threads, want, "{what}");
                        } else {
                            let tiles = s.blocks.iter().filter(|b| matches!(b.probe, Probe::Core(_))).count();
                            assert_eq!(tiles, cores as usize, "{what}: core tiles");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn many_cores_fit_as_plain_tiles() {
        let sizes = [vec2(880.0, 520.0), vec2(1200.0, 640.0), vec2(640.0, 420.0), vec2(1500.0, 760.0)];
        for p in ["ooo-large", "inorder-dual", "simpipe-mt"] {
            for cores in [16u32, 32, 64] {
                for (topo, mc) in [
                    (Topology::None, McPlacement::None),
                    (Topology::Mesh, McPlacement::None),
                    (Topology::Mesh, McPlacement::Corners),
                    (Topology::Ring, McPlacement::Edges),
                ] {
                    let mut cfg = preset(p).unwrap();
                    cfg.cores = cores;
                    cfg.mem.noc.topology = topo;
                    cfg.mem.noc.mc_placement = mc;
                    cfg.mem.dram.channels = if mc == McPlacement::None { cfg.mem.dram.channels } else { 4 };
                    for size in sizes {
                        let what = format!("{p} x{cores} {topo:?} {mc:?} {size:?}");
                        let s = build(&cfg, CpuView::Chip, size);
                        check_scene(&s, &what);
                        let tiles: Vec<&Block> =
                            s.blocks.iter().filter(|b| matches!(b.probe, Probe::Core(_))).collect();
                        assert_eq!(tiles.len(), cores as usize, "{what}: core tiles");
                        // A tile without a miniature is a heated block of its own.
                        for t in tiles {
                            let mini = s.blocks.iter().any(|b| {
                                b.mini && t.rect.contains_rect(b.rect) && b.probe != Probe::Cache(core_of(t.probe), 2)
                            });
                            assert_eq!(t.frame, mini, "{what}: {} frame {} with miniature {mini}", t.name, t.frame);
                        }
                        let noc = s.blocks.iter().filter(|b| b.probe == Probe::Noc).count();
                        let links = s.wires.iter().filter(|w| matches!(w.probe, Probe::NocLink(_))).count();
                        let modelled = topo != Topology::None && cfg.mem.l3.is_some() && !cfg.mem.perfect;
                        // A crossbar: two bands; a ring: its aggregate in the
                        // middle; a mesh: its links.
                        match topo {
                            _ if !modelled => assert_eq!(noc + links, 0, "{what}: interconnect"),
                            Topology::Mesh => assert!(noc == 0 && links > 0, "{what}: mesh"),
                            Topology::Ring => assert!(noc <= 1 && links == 2 * cores as usize, "{what}: ring"),
                            _ => assert_eq!(noc, 2, "{what}: interconnect"),
                        }
                        let slices = s.blocks.iter().filter(|b| matches!(b.probe, Probe::L3Slice(_))).count();
                        let want = l3_slices(&cfg);
                        let drawn = match topo {
                            Topology::Mesh | Topology::Ring if modelled => want as usize,
                            _ if (2..=MAX_DRAWN_L3_SLICES).contains(&want) => want as usize,
                            _ => 0,
                        };
                        assert_eq!(slices, drawn, "{what}: L3 slices");
                        // One controller per channel (none with perfect memory).
                        for c in 0..cfg.mem.dram.channels as u16 {
                            assert_eq!(
                                s.blocks.iter().filter(|b| b.probe == Probe::DramChannel(c)).count(),
                                usize::from(!cfg.mem.perfect),
                                "{what}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn perfect_memory_is_one_block() {
        for (p, cores) in [("ideal", 1u32), ("ooo-medium", 4), ("simpipe-mt", 1)] {
            let mut cfg = preset(p).unwrap();
            cfg.mem.perfect = true;
            cfg.cores = cores;
            let view = if cores > 1 { CpuView::Chip } else { CpuView::Core(0) };
            let s = build(&cfg, view, vec2(1200.0, 640.0));
            check_scene(&s, p);
            assert!(
                s.blocks.iter().all(|b| !matches!(
                    b.probe,
                    Probe::Cache(..) | Probe::L3Slice(_) | Probe::Dram | Probe::DramChannel(_)
                )),
                "{p}: no caches"
            );
            assert!(
                s.blocks.iter().any(|b| matches!(b.probe, Probe::PerfectMem(_)) && b.title == "Perfect memory"),
                "{p}"
            );
            assert!(s.wires.iter().all(|w| !matches!(w.probe, Probe::FlowMiss(..))), "{p}: no miss wires");
        }
    }

    #[test]
    fn many_in_order_threads_show_their_count() {
        let mut cfg = preset("simpipe-mt").unwrap();
        cfg.inorder.threads = 100;
        let s = build(&cfg, CpuView::Core(0), vec2(1200.0, 640.0));
        let chips = s.blocks.iter().filter(|b| matches!(b.probe, Probe::Thread(..))).count();
        assert_eq!(chips, 63);
        assert!(s.blocks.iter().any(|b| b.title == "+37"));
        assert!(s.blocks.iter().any(|b| b.sub.starts_with("100 × PC")));
    }

    #[test]
    fn instruction_misses_reach_an_l3_without_an_l2() {
        let mut cfg = preset("ooo-medium").unwrap();
        cfg.mem.l2 = None;
        let s = build(&cfg, CpuView::Core(0), vec2(1200.0, 640.0));
        check_scene(&s, "no L2");
        let l3 = s.blocks.iter().position(|b| b.probe == Probe::Cache(0, 3)).unwrap();
        assert!(s.wires.iter().any(|w| w.probe == Probe::FlowMiss(0, 0) && w.to == l3));
        assert!(s.wires.iter().any(|w| w.probe == Probe::FlowMiss(0, 1) && w.to == l3));
    }

    #[test]
    fn coherent_chips_show_the_directory() {
        for topo in [Topology::None, Topology::Crossbar, Topology::Ring, Topology::Mesh] {
            for l3 in [true, false] {
                let mut cfg = preset("ooo-medium").unwrap();
                cfg.cores = 4;
                cfg.mem.noc.topology = topo;
                if !l3 {
                    cfg.mem.l3 = None;
                }
                for mt in [false, true] {
                    cfg.sim.multithreaded = mt;
                    let s = build(&cfg, CpuView::Chip, vec2(1200.0, 640.0));
                    check_scene(&s, "directory");
                    let dir = s.blocks.iter().filter(|b| b.probe == Probe::Directory).count();
                    let want = match (mt, topo) {
                        (false, _) => 0,
                        // Beside each slice of a ring or mesh.
                        (true, Topology::Ring | Topology::Mesh) if l3 => l3_slices(&cfg) as usize,
                        (true, _) => 1,
                    };
                    assert_eq!(dir, want, "{topo:?} L3 {l3} multithreaded {mt}");
                }
            }
        }
    }
}
