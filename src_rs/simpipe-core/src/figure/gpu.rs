//! The figure model of a GPU configuration.

use super::cpu::{name_of, Custom};
use super::model::{bytes, count, gbs, trim, Arrange, Band, Block, Chip, Kind, Link, Shape, Stat};
use super::{Detail, FigureOptions};
use crate::gpu::config::GpuConfig;

/// The custom units of a GPU configuration.
pub(super) fn custom_units(cfg: &GpuConfig) -> Vec<Custom> {
    cfg.custom_units
        .iter()
        .map(|u| Custom { name: u.name.clone(), impl_: u.impl_.clone(), count: u.units.max(1), latency: u.latency })
        .collect()
}

/// ALU lane operations per cycle of one CU, by the engine's occupancy rule:
/// an SG holds a pipeline for `ceil(sg_size / lanes)` cycles, so a unit
/// completes at most `sg_size` lane operations per occupancy (lanes beyond
/// the SG size idle); under MIMD every lane is a scalar unit. The
/// schedulers' issue rate bounds it too (see
/// [`crate::gpu::profile::cu_alu_lane_ops`], the roofline's compute peak).
pub(super) fn cu_lane_ops(cfg: &GpuConfig) -> u32 {
    crate::gpu::profile::cu_alu_lane_ops(cfg).min(u32::MAX as u64) as u32
}

/// ALU lane operations per cycle of the whole GPU.
pub(super) fn lane_ops(cfg: &GpuConfig) -> u32 {
    cu_lane_ops(cfg) * cfg.num_sms.max(1)
}

struct Facts<'a> {
    cfg: &'a GpuConfig,
    /// ALU lanes of one CU (lane operations per cycle).
    lanes: u32,
    /// Matrix multiply-accumulates per cycle of one CU.
    macs: u32,
    customs: Vec<Custom>,
}

impl<'a> Facts<'a> {
    fn new(cfg: &'a GpuConfig) -> Facts<'a> {
        Facts {
            cfg,
            lanes: cu_lane_ops(cfg),
            macs: cfg.matrix.units * cfg.matrix.macs_per_cycle,
            customs: custom_units(cfg),
        }
    }

    fn cu_aside(&self) -> String {
        if self.cfg.exec_model == crate::gpu::config::ExecModel::Mimd {
            let (cores, _) = self.cfg.mimd_shape();
            return format!("{cores} scalar cores");
        }
        if self.macs > 0 {
            format!("{} lanes · {} MAC/c", self.lanes, count(self.macs as u64))
        } else {
            format!("{} lanes", self.lanes)
        }
    }

    fn dram_clock(&self) -> f64 {
        let d = &self.cfg.dram;
        if d.clock_ghz > 0.0 {
            d.clock_ghz
        } else {
            self.cfg.clock_ghz
        }
    }

    /// Peak GB/s of one DRAM channel.
    fn dram_gbs(&self) -> f64 {
        self.cfg.dram.bytes_per_cycle * self.dram_clock()
    }

    /// Bytes per GPU cycle of one DRAM channel.
    fn dram_bpc(&self) -> f64 {
        self.cfg.dram.bytes_per_cycle * self.dram_clock() / self.cfg.clock_ghz.max(1e-9)
    }
}

/// A CU in full detail.
fn detailed_cu(f: &Facts, p: &str, wide: bool, compact: bool, title: String) -> Block {
    let c = f.cfg;
    let p = p.to_string();
    let k = Kind::Compute;
    let mimd = c.exec_model == crate::gpu::config::ExecModel::Mimd;
    let sched = if mimd {
        // MIMD: every thread a scalar context on an array of in-order cores.
        let (cores, tpc) = c.mimd_shape();
        Block::section(
            format!("{p}.s.sched"),
            &format!("Scalar cores · {}", name_of(&c.mimd.thread_policy)),
            Block::row(
                format!("{p}.sched"),
                vec![Block::pill(format!("{p}.sched0"), k, format!("{cores} cores × {tpc} threads"))],
            ),
        )
    } else {
        let scheds: Vec<Block> =
            (0..c.schedulers_per_sm).map(|s| Block::pill(format!("{p}.sched{s}"), k, format!("Sched {s}"))).collect();
        Block::section(
            format!("{p}.s.sched"),
            &format!("SG schedulers · {} · {}/c", name_of(&c.scheduler), c.issue_width),
            Block::flow(format!("{p}.sched"), scheds).gap(5.0),
        )
    };
    let lane = |id: &str, label: &str, units: u32, lanes: u32, value: String| {
        Block::unit(format!("{p}.{id}"), k, label, &[value])
            .shape(Shape::Lanes { units, lanes })
            .height(30.0)
            .min_w(110.0)
            .weight((units * lanes) as f64)
    };
    // MIMD turns every SIMD lane into a scalar unit.
    let pipe = |id: &str, label: &str, q: crate::gpu::config::PipeConfig| {
        if mimd {
            lane(id, label, q.units * q.lanes, 1, format!("{} scalar", q.units * q.lanes))
        } else {
            lane(id, label, q.units, q.lanes, format!("{} × {}", q.units, q.lanes))
        }
    };
    let mut pipes = vec![pipe("alu", "ALU", c.alu), pipe("sfu", "SFU", c.sfu), pipe("ldst", "LD/ST", c.ldst)];
    if c.matrix.units > 0 {
        pipes.push(lane(
            "matrix",
            "Matrix",
            c.matrix.units,
            1,
            format!("{} × {} MAC", c.matrix.units, count(c.matrix.macs_per_cycle as u64)),
        ));
    }
    // Narrow CUs (a grid of them) keep the pipelines two per row.
    let pipes = if compact {
        Block::row(format!("{p}.pipes"), pipes).arrange(Arrange::Grid(2)).gap(10.0)
    } else {
        Block::column(format!("{p}.pipes"), pipes)
    };
    let caption =
        if mimd { "Pipelines · scalar units".to_string() } else { format!("Pipelines · SG {}", c.warp_size) };
    let pipes = Block::section(format!("{p}.s.pipes"), &caption, pipes);
    let custom = (!f.customs.is_empty()).then(|| {
        let cs = super::cpu::custom_blocks(&f.customs, &p, "");
        Block::section(format!("{p}.s.custom"), "Custom units", Block::flow(format!("{p}.custom"), cs))
    });
    let lm = Block::unit(format!("{p}.local"), Kind::Memory, "Local memory", &[bytes(c.shared_mem_per_sm as u64)])
        .weight(c.shared_mem_per_sm as f64);
    let rg = Block::unit(format!("{p}.regs"), Kind::Memory, "Registers", &[bytes(c.regs_per_sm as u64 * 4)])
        .weight(c.regs_per_sm as f64 * 4.0);
    let l1_sub = if compact {
        vec![bytes(c.l1.size_kb as u64 * 1024)]
    } else {
        vec![format!("{} · {} cyc", bytes(c.l1.size_kb as u64 * 1024), c.l1.hit_latency)]
    };
    let l1 = Block::unit(format!("{p}.l1"), Kind::Memory, "L1", &l1_sub).weight(c.l1.size_kb as f64 * 1024.0);
    let mut cu = Block::group(p.clone(), k, title, f.cu_aside());
    if wide {
        let mut cols = vec![sched.weight(1.0), pipes.weight(2.0)];
        if let Some(cx) = custom {
            cols.push(cx.weight(1.2));
        }
        let mem = Block::column(format!("{p}.mem"), vec![Block::row(format!("{p}.store"), vec![lm, rg]), l1]);
        cols.push(Block::section(format!("{p}.s.mem"), "Storage", mem).weight(1.5));
        cu = cu.arrange(Arrange::Row).gap(18.0).with_children(cols);
    } else {
        let mut rows = vec![sched, pipes];
        rows.extend(custom);
        if compact {
            rows.push(Block::row(format!("{p}.store"), vec![lm, rg, l1]));
        } else {
            rows.push(Block::row(format!("{p}.store"), vec![lm, rg]));
            rows.push(l1);
        }
        cu = cu.with_children(rows);
    }
    cu.weight(f.lanes as f64)
}

fn compact_cu(f: &Facts, i: u32) -> Block {
    Block::unit(format!("cu{i}"), Kind::Compute, format!("CU {i}"), &[format!("{} lanes", f.lanes)]).min_w(60.0)
}

fn micro(f: &Facts, n: u32, id: &str) -> Block {
    let mut b = Block::unit(id, Kind::Compute, format!("{n} × CU"), &[]).shape(Shape::Micro { count: n }).min_w(150.0);
    b.sub = vec![format!("{} each", f.cu_aside())];
    b
}

pub fn chip(cfg: &GpuConfig, o: &FigureOptions) -> Chip {
    let f = Facts::new(cfg);
    let n = cfg.num_sms.max(1);
    let cols = ((n as f64).sqrt().ceil() as u32).max(1);
    let mut bands = Vec::new();
    let mut links = Vec::new();
    let mut exits: Vec<String> = Vec::new();
    let wide_ok = o.width >= 1000;
    let content = o.width.clamp(480, 4000) as f64 - 82.0;
    // An exemplar of every CU next to the grid, or in its own band above
    // it when the figure is narrow (it carries no links: the grid does).
    let each = || detailed_cu(&f, "each", false, false, format!("Each CU (all {n} alike)"));
    let mut each_band: Option<Block> = None;

    // Band 1: the CUs.
    let cus: Block = match o.detail {
        Detail::Core => {
            exits.push("cu0".into());
            let t = if n > 1 { format!("CU 0 (of {n})") } else { "CU 0".to_string() };
            Block::row("band.cus", vec![detailed_cu(&f, "cu0", wide_ok, false, t)])
        }
        Detail::Auto if n == 1 => {
            exits.push("cu0".into());
            Block::row("band.cus", vec![detailed_cu(&f, "cu0", wide_ok, false, "CU 0".into())])
        }
        // Detailed CUs while each keeps a legible width.
        Detail::Auto if n <= 16 && content / cols as f64 >= 230.0 => {
            let kids: Vec<Block> =
                (0..n).map(|i| detailed_cu(&f, &format!("cu{i}"), false, true, format!("CU {i}"))).collect();
            for _ in 0..cols.min(n) {
                exits.push("cus".into());
            }
            Block::row("band.cus", vec![Block::row("cus", kids).arrange(Arrange::Grid(cols)).gap(12.0)])
        }
        Detail::Auto | Detail::Chip if n <= 64 => {
            let c = if o.detail == Detail::Chip { cols.max(n.min(8)) } else { cols.max(8).min(n) };
            let kids: Vec<Block> = (0..n).map(|i| compact_cu(&f, i)).collect();
            let grid = Block::row("cus", kids).arrange(Arrange::Grid(c)).weight(3.0);
            for _ in 0..c.min(n) {
                exits.push("cus".into());
            }
            if o.detail == Detail::Auto && content >= 900.0 {
                Block::row("band.cus", vec![each().weight(1.0), grid]).gap(16.0)
            } else {
                if o.detail == Detail::Auto {
                    each_band = Some(each());
                }
                Block::row("band.cus", vec![grid])
            }
        }
        _ => {
            exits.push("cus".into());
            let m = micro(&f, n, "cus").weight(3.0);
            if o.detail == Detail::Auto && content >= 900.0 {
                Block::row("band.cus", vec![each().weight(1.0), m]).gap(16.0)
            } else {
                if o.detail == Detail::Auto {
                    each_band = Some(each());
                }
                Block::row("band.cus", vec![m])
            }
        }
    };
    if let Some(e) = each_band {
        bands.push(Band { caption: "CU".into(), kind: Kind::Compute, block: Block::row("band.each", vec![e]) });
    }
    bands.push(Band { caption: if n > 1 { "CUs".into() } else { "CU".into() }, kind: Kind::Compute, block: cus });

    // Band 2: the crossbar.
    let x = &cfg.xbar;
    let line = cfg.l1.line_bytes as f64;
    let xbpc = if x.port_bytes > 0 { x.port_bytes as f64 } else { line };
    let sub = if x.is_ideal() {
        vec!["ideal: no latency, unlimited bandwidth".to_string()]
    } else {
        let bw = if x.port_bytes > 0 { format!("{} B/c per port", x.port_bytes) } else { "unlimited bandwidth".into() };
        vec![format!("{} cyc", x.latency), bw]
    };
    let bar = Block::unit("xbar", Kind::Interconnect, "Crossbar", &sub).shape(Shape::Bar).height(30.0);
    bands.push(Band {
        caption: "Interconnect".into(),
        kind: Kind::Interconnect,
        block: Block::row("band.xbar", vec![bar]),
    });
    for e in &exits {
        links.push(Link::new(e.clone(), "xbar", xbpc, Kind::Interconnect));
    }

    // Band 3: the L2 or its slices.
    let l2 = &cfg.l2;
    let s = cfg.l2_slices.max(1);
    let row: Vec<Block> = if s == 1 {
        vec![Block::unit(
            "l2",
            Kind::Memory,
            "L2 (shared)",
            &[format!(
                "{} · {}-way · {} cyc · {} MSHRs",
                bytes(l2.size_kb as u64 * 1024),
                l2.assoc,
                l2.hit_latency,
                l2.mshrs
            )],
        )]
    } else if s <= 16 {
        (0..s)
            .map(|i| {
                Block::unit(
                    format!("l2.s{i}"),
                    Kind::Memory,
                    format!("L2 slice {i}"),
                    &[bytes((l2.size_kb / s) as u64 * 1024), format!("{} cyc", l2.hit_latency)],
                )
                .min_w(56.0)
            })
            .collect()
    } else {
        vec![Block::unit(
            "l2",
            Kind::Memory,
            format!("{s} × L2 slice"),
            &[format!("{} each · {} cyc", bytes((l2.size_kb / s) as u64 * 1024), l2.hit_latency)],
        )
        .shape(Shape::Deck { count: s })
        .height(52.0)
        .max_w(420.0)]
    };
    let l2_ids: Vec<String> = row.iter().map(|b| b.id.clone()).collect();
    bands.push(Band { caption: "L2".into(), kind: Kind::Memory, block: Block::row("band.l2", row) });
    for id in &l2_ids {
        links.push(Link::new("xbar", id.clone(), xbpc, Kind::Memory));
    }

    // Band 4: DRAM channels (through the memory controllers when the
    // slices don't pair with the channels).
    let d = &cfg.dram;
    let ch = d.channels.max(1);
    let order: Vec<u32> = (0..ch).collect();
    let row = super::cpu::dram_row(&d.preset, &order, f.dram_gbs());
    let ids: Vec<String> = row.iter().map(|b| b.id.clone()).collect();
    let bpc = f.dram_bpc();
    let mut up = l2_ids.clone();
    if up.len() > 1 && up.len() != ids.len() {
        let bar = Block::unit(
            "mcs",
            Kind::Dram,
            if ch == 1 { "Memory controller" } else { "Memory controllers" },
            &[
                format!("{ch} channel{}", if ch == 1 { "" } else { "s" }),
                format!("{} B interleave", cfg.xbar.interleave_bytes),
            ],
        )
        .shape(Shape::Bar)
        .height(30.0);
        bands.push(Band { caption: "MC".into(), kind: Kind::Dram, block: Block::row("band.mcs", vec![bar]) });
        for u in &up {
            links.push(Link::new(u.clone(), "mcs", bpc, Kind::Dram));
        }
        up = vec!["mcs".into()];
    }
    bands.push(Band { caption: "DRAM".into(), kind: Kind::Dram, block: Block::row("band.dram", row) });
    if up.len() == ids.len() {
        for (u, id) in up.iter().zip(&ids) {
            links.push(Link::new(u.clone(), id.clone(), bpc, Kind::Dram));
        }
    } else {
        for id in &ids {
            links.push(Link::new(up[0].clone(), id.clone(), bpc, Kind::Dram));
        }
    }

    let exec = cfg.exec_model.name().to_uppercase();
    let cus_text = if n == 1 { "1 CU".to_string() } else { format!("{n} CUs") };
    let shape = if cfg.exec_model == crate::gpu::config::ExecModel::Mimd {
        let (cores, tpc) = cfg.mimd_shape();
        format!("{cores} cores × {tpc} threads per CU")
    } else {
        format!("SG {}", cfg.warp_size)
    };
    let mut sub = format!("{cus_text} · {exec} · {shape} · {} GHz", trim(cfg.clock_ghz, "").trim_end());
    if !f.customs.is_empty() {
        sub.push_str(&format!(" · {} custom unit{}", f.customs.len(), if f.customs.len() == 1 { "" } else { "s" }));
    }
    let mut stats = vec![Stat { value: count(f.lanes as u64 * n as u64), label: "lane ops / cycle".into() }];
    if f.macs > 0 {
        stats.push(Stat { value: count(f.macs as u64 * n as u64), label: "MAC / cycle".into() });
    }
    stats.push(Stat { value: bytes(l2.size_kb as u64 * 1024), label: "L2".into() });
    stats.push(Stat { value: gbs(f.dram_gbs() * ch as f64), label: "DRAM peak".into() });
    Chip {
        title: if cfg.name.is_empty() { "GPU".into() } else { cfg.name.clone() },
        subtitle: sub,
        stats,
        bands,
        links,
        side: None,
        footer: format!("{} GHz · {} · simpipe {}", trim(cfg.clock_ghz, "").trim_end(), cfg.name, crate::VERSION),
        legend_extra: super::cpu::custom_kinds(&f.customs),
    }
}

/// The summary of a GPU attached to a CPU (the side column of a CPU figure).
pub(super) fn side_block(cfg: &GpuConfig, preset: &str) -> Block {
    let f = Facts::new(cfg);
    let n = cfg.num_sms.max(1);
    let mut kids = vec![micro(&f, n, "gpu.cus")];
    if !f.customs.is_empty() {
        let cs = super::cpu::custom_blocks(&f.customs, "gpu", " (per CU)");
        kids.push(Block::flow("gpu.custom", cs));
    }
    kids.push(Block::unit(
        "gpu.l2",
        Kind::Memory,
        "L2",
        &[format!(
            "{} · {} slice{}",
            bytes(cfg.l2.size_kb as u64 * 1024),
            cfg.l2_slices.max(1),
            if cfg.l2_slices > 1 { "s" } else { "" }
        )],
    ));
    kids.push(Block::unit(
        "gpu.dram",
        Kind::Dram,
        "Device DRAM",
        &[format!("{} ch · {}", cfg.dram.channels.max(1), gbs(f.dram_gbs() * cfg.dram.channels.max(1) as f64))],
    ));
    let hl = &cfg.host_link;
    kids.push(Block::unit(
        "gpu.link",
        Kind::Interconnect,
        "Host link",
        &[format!("{} B/c · {} cyc", trim(hl.bytes_per_cycle(cfg.clock_ghz), "").trim_end(), hl.latency)],
    ));
    Block::group("gpu", Kind::Compute, format!("GPU · {preset}"), format!("{} GHz", trim(cfg.clock_ghz, "").trim_end()))
        .with_children(kids)
}
