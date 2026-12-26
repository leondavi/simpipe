//! GPU floorplans: the device (compute-unit clusters on both sides of a
//! central L2 spine, memory controllers along the top and bottom edges) and
//! one compute unit (CU) in detail, derived from simpipe's own CU model:
//! SG schedulers (or MIMD cores), register file, ALU / SFU / LD-ST
//! pipelines (and the matrix units, when configured), local-memory banks,
//! L1 data cache and the barrier unit.

use eframe::egui::{pos2, Rect, Vec2};
use simpipe_core::gpu::{ExecModel, GpuConfig, SchedPolicy};

use super::layout_cpu::{frame, grid_cells};
use super::metrics::PIPE_NAMES;
use super::model::{kib, r, split, Block, Kind, Label, Nav, Probe, Scene};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuView {
    Device,
    Cu(u16),
}

fn model_name(m: ExecModel) -> &'static str {
    match m {
        ExecModel::Simt => "SIMT",
        ExecModel::Its => "ITS",
        ExecModel::Mimd => "MIMD",
    }
}

fn policy_name(p: SchedPolicy) -> &'static str {
    match p {
        SchedPolicy::Lrr => "LRR",
        SchedPolicy::Gto => "GTO",
        SchedPolicy::TwoLevel => "two-level",
    }
}

pub fn build(cfg: &GpuConfig, view: GpuView, size: Vec2) -> Scene {
    match view {
        GpuView::Device => device(cfg, size),
        GpuView::Cu(i) => cu(cfg, i.min(cfg.num_sms.saturating_sub(1) as u16), size),
    }
}

fn marking(cfg: &GpuConfig) -> String {
    format!("SIMPIPE · {} · {}", cfg.name.to_uppercase(), model_name(cfg.exec_model))
}

fn gap_for(floor: Rect) -> f32 {
    (floor.width().min(floor.height()) * 0.014).clamp(4.0, 8.0)
}

/// Equal cells along one axis.
fn strip(rect: Rect, n: usize, gap: f32, horizontal: bool) -> Vec<Rect> {
    let n = n.max(1);
    let total = if horizontal { rect.width() } else { rect.height() };
    let g = gap.min(total / n as f32 * 0.3);
    let each = (total - g * (n - 1) as f32) / n as f32;
    (0..n)
        .map(|i| {
            let o = i as f32 * (each + g);
            if horizontal {
                r(rect.left() + o, rect.top(), each, rect.height())
            } else {
                r(rect.left(), rect.top() + o, rect.width(), each)
            }
        })
        .collect()
}

/// Most custom units drawn one by one in a CU: with more, the first
/// `MAX_DRAWN_CUSTOM - 1` and a "+N more" block listing the rest.
pub const MAX_DRAWN_CUSTOM: usize = 6;

/// Custom units drawn one by one, and those the "+N more" block stands for.
pub fn custom_split(n: usize) -> (usize, usize) {
    if n > MAX_DRAWN_CUSTOM {
        (MAX_DRAWN_CUSTOM - 1, n - (MAX_DRAWN_CUSTOM - 1))
    } else {
        (n, 0)
    }
}

/// A custom unit's title: its name, with its count per CU when above one.
pub fn custom_title(name: &str, units: u32) -> String {
    if units > 1 {
        format!("{name} ×{units}")
    } else {
        name.to_string()
    }
}

/// A custom unit's details, as the architecture figure shows them:
/// `builtin:tile_mma` with 2 units and latency 4 is "tile_mma · 2× · 4 cyc".
pub fn custom_sub(imp: &str, units: u32, latency: u32) -> String {
    let s = imp.rsplit(':').next().unwrap_or(imp);
    let short = s.rsplit('.').next().unwrap_or(s);
    format!("{short} · {}× · {latency} cyc", units.max(1))
}

/// Most L2 slices drawn one by one (more are drawn as one L2 block).
const MAX_DRAWN_SLICES: u32 = 64;

/// How many of `n` items to draw when at most `max` fit: all of them, or
/// `max - 1` and a "+N" mark for the rest (returned as N).
pub fn capped(n: usize, max: usize) -> (usize, usize) {
    if n > max {
        (max - 1, n - (max - 1))
    } else {
        (n, 0)
    }
}

/// A "+N" mark in `rect` for `more` items not drawn one by one.
fn more_mark(s: &mut Scene, rect: Rect, more: usize, what: &str) {
    let mut b = Block::new(rect, format!("+{more}"), Kind::Caption, Probe::None)
        .name(format!("{more} more {what}"))
        .label(Label::Title);
    b.mini = true;
    s.add(b);
}

/// Whether every label of a group of cells (`labels` the longest) fits
/// them: units of a group are labelled all or none.
fn group_fits(cell: Rect, longest: &str, vertical: bool) -> bool {
    let need = longest.chars().count() as f32 * 7.0 + 10.0;
    if vertical {
        cell.height() >= need && cell.width() >= 14.0
    } else {
        cell.width() >= need && cell.height() >= 14.0
    }
}

/// CUs per cluster for `n` compute units.
pub fn cluster_size(n: u32) -> u32 {
    match n {
        0..=4 => 1,
        5..=12 => 2,
        13..=40 => 4,
        _ => 8,
    }
}

fn device(cfg: &GpuConfig, size: Vec2) -> Scene {
    let (mut s, floor) = frame(size, marking(cfg));
    let gap = gap_for(floor);
    let n = cfg.num_sms.max(1);
    let ch = cfg.dram.channels.max(1);
    // Memory controllers along the top and bottom edges.
    let mc_h = (floor.height() * 0.085).clamp(18.0, 34.0);
    let top_ch = ch.div_ceil(2);
    let mut mcs = Vec::new();
    for (row, cnt, first) in [(0, top_ch, 0), (1, ch - top_ch, top_ch)] {
        if cnt == 0 {
            continue;
        }
        let y = if row == 0 { floor.top() } else { floor.bottom() - mc_h };
        let band = r(floor.left(), y, floor.width(), mc_h);
        let cells = strip(band, cnt as usize, gap, true);
        for (i, c) in cells.into_iter().enumerate() {
            let idx = first + i as u32;
            let lbl = if c.width() >= 44.0 { Label::Title } else { Label::None };
            mcs.push(
                s.add(
                    Block::new(c, format!("MC{idx}"), Kind::Io, Probe::DramChannel(idx as u16))
                        .name(format!("Memory controller and PHY, channel {idx}"))
                        .label(lbl)
                        .grid((c.width() / 8.0).clamp(2.0, 8.0) as u16, 1),
                ),
            );
        }
    }
    let mut mid =
        r(floor.left(), floor.top() + mc_h + gap * 2.5, floor.width(), floor.height() - 2.0 * (mc_h + gap * 2.5));
    // A sliced L2 is drawn slice by slice (up to MAX_DRAWN_SLICES; more as
    // one block), behind an explicit crossbar, which is drawn whenever it
    // is not ideal; one L2 behind an ideal crossbar is one block.
    let nslices = cfg.l2_slices.max(1);
    let sliced = nslices > 1 || !cfg.xbar.is_ideal();
    let per_slice = (2..=MAX_DRAWN_SLICES).contains(&nslices);
    let cs = cluster_size(n);
    let nclusters = n.div_ceil(cs);
    let xbar = if sliced { gap * 6.0 } else { gap * 3.0 };
    // L2 spine in the middle; a single cluster sits beside it, the pair
    // centred on the die.
    let spine_w = (mid.width() * 0.13).clamp(56.0, 120.0);
    if nclusters == 1 {
        let cw = (mid.width() - spine_w - xbar).min(mid.height() * 1.7);
        let total = cw + xbar + spine_w;
        mid = r(mid.left() + (mid.width() - total) * 0.5, mid.top(), total, mid.height());
    }
    let spine = if nclusters == 1 {
        r(mid.right() - spine_w, mid.top(), spine_w, mid.height())
    } else {
        r(mid.center().x - spine_w * 0.5, mid.top(), spine_w, mid.height())
    };
    let mut slice_blocks = Vec::new();
    let l2 = if per_slice {
        let cells = strip(spine, nslices as usize, (gap * 0.5).min(3.0), false);
        let lbl = if cells[0].height() >= 26.0 {
            Label::Full
        } else if cells[0].height() >= 13.0 {
            Label::Title
        } else {
            Label::None
        };
        for (i, c) in cells.into_iter().enumerate() {
            let sz = cfg.l2.size_kb / nslices + u32::from((i as u32) < cfg.l2.size_kb % nslices);
            slice_blocks.push(
                s.add(
                    Block::new(c, format!("L2.{i}"), Kind::Cache, Probe::L2Slice(i as u16))
                        .sub(kib(sz))
                        .name(format!("L2 slice {i} of {nslices}"))
                        .label(lbl),
                ),
            );
        }
        slice_blocks[0]
    } else {
        let sub = if nslices > 1 {
            format!("{} · {nslices} slices", kib(cfg.l2.size_kb))
        } else {
            format!("{} · {} ports", kib(cfg.l2.size_kb), cfg.l2.ports)
        };
        s.add(
            Block::new(spine, "L2", Kind::Cache, Probe::L2)
                .sub(sub)
                .name("L2 cache (shared by all CUs)")
                .grid(1, nslices.clamp(1, 16) as u16),
        )
    };
    // Clusters on both sides.
    let left_n = nclusters.div_ceil(2);
    // Crossbar channel between the clusters and the spine (an explicit
    // crossbar block on each side with clusters when it is modelled).
    let xbar_blocks: Vec<usize> = if sliced {
        let w = (xbar - 2.0 * gap).max(6.0);
        let mut xs = vec![spine.left() - gap - w];
        if nclusters > left_n {
            xs.push(spine.right() + gap);
        }
        xs.into_iter()
            .map(|x| {
                let rect = r(x, mid.top(), w, mid.height());
                let lbl = if w >= 12.0 { Label::Title } else { Label::None };
                let bw = match cfg.xbar.port_bytes {
                    0 => "unlimited bandwidth".to_string(),
                    b => format!("{b} B/cycle per port"),
                };
                s.add(
                    Block::new(rect, "Crossbar", Kind::Port, Probe::Xbar)
                        .name(format!("Crossbar to the L2 slices: {bw}, latency {} cycles", cfg.xbar.latency))
                        .label(lbl)
                        .vertical(),
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    let sides = [
        (r(mid.left(), mid.top(), spine.left() - xbar - mid.left(), mid.height()), left_n, 0u32, true),
        (
            r(spine.right() + xbar, mid.top(), mid.right() - spine.right() - xbar, mid.height()),
            nclusters - left_n,
            left_n,
            false,
        ),
    ];
    for (area, cnt, first_cluster, left) in sides {
        if cnt == 0 {
            continue;
        }
        // Cluster grid of this side: at most two columns, as square as possible.
        let cols = if cnt >= 3 && area.width() > area.height() * 0.6 { 2 } else { 1 };
        let rows_n = cnt.div_ceil(cols);
        let row_gap = gap * 2.4;
        let col_gap = gap * 2.4;
        let rh = (area.height() - row_gap * (rows_n - 1) as f32) / rows_n as f32;
        let cw = (area.width() - col_gap * (cols - 1) as f32) / cols as f32;
        for ci in 0..cnt {
            let (row, vis_col) = (ci / cols, ci % cols);
            // Clusters are numbered left to right; `col` counts from the spine.
            let col = if left { cols - 1 - vis_col } else { vis_col };
            let x = area.left() + vis_col as f32 * (cw + col_gap);
            let crect = r(x, area.top() + row as f32 * (rh + row_gap), cw, rh);
            let cluster = first_cluster + ci;
            let first_cu = cluster * cs;
            let ncu = cs.min(n - first_cu);
            let title = if cs > 1 { format!("Cluster {cluster}") } else { String::new() };
            let frame_i = if cs > 1 {
                let mut b = Block::new(crect, title, Kind::Caption, Probe::None).label(Label::Title);
                b.name = format!("Cluster {cluster}: CU {} to {}", first_cu, first_cu + ncu - 1);
                b.mini = true;
                Some(s.add(b))
            } else {
                None
            };
            let body =
                if cs > 1 { r(crect.left(), crect.top() + 14.0, crect.width(), crect.height() - 14.0) } else { crect };
            let tiles = grid_cells(body, ncu as usize, gap);
            let mut first_tile = None;
            for (t, tr) in tiles.into_iter().enumerate() {
                let i = (first_cu + t as u32) as u16;
                let ti = cu_tile(&mut s, cfg, i, tr);
                first_tile.get_or_insert(ti);
            }
            // Crossbar link from the cluster's spine-facing edge.
            let from = first_tile.unwrap_or(l2);
            let fx = if left { crect.right() } else { crect.left() };
            let (to, tx) = match xbar_blocks.get(usize::from(!left)) {
                Some(&xb) => (xb, if left { s.blocks[xb].rect.left() } else { s.blocks[xb].rect.right() }),
                None => (l2, if left { spine.left() } else { spine.right() }),
            };
            let cy = crect.center().y;
            let probe = Probe::FlowCluster(first_cu as u16, ncu as u16);
            let name = if cs > 1 {
                format!("Crossbar link, cluster {cluster}")
            } else {
                format!("Crossbar link, CU {first_cu}")
            };
            if col == 0 {
                s.wire(from, to, vec![pos2(fx, cy), pos2(tx, cy)], 2, probe, &name);
            } else {
                // Outer column: through the gap between columns, then the row gap.
                let gx = if left { crect.right() + col_gap * 0.5 } else { crect.left() - col_gap * 0.5 };
                let gy = if row + 1 < rows_n { crect.bottom() + row_gap * 0.5 } else { crect.top() - row_gap * 0.5 };
                s.wire(from, to, vec![pos2(fx, cy), pos2(gx, cy), pos2(gx, gy), pos2(tx, gy)], 2, probe, &name);
            }
            let _ = frame_i;
        }
    }
    // Crossbar -> L2 slices: one link per slice from each side.
    for &xb in &xbar_blocks {
        let xr = s.blocks[xb].rect;
        let targets: Vec<(usize, Rect)> = if slice_blocks.is_empty() {
            vec![(l2, spine)]
        } else {
            slice_blocks.iter().map(|&b| (b, s.blocks[b].rect)).collect()
        };
        for (i, (b, br)) in targets.into_iter().enumerate() {
            let left = xr.center().x < spine.center().x;
            let (x0, x1) = if left { (xr.right(), br.left()) } else { (xr.left(), br.right()) };
            let y = br.center().y;
            let probe = if slice_blocks.is_empty() { Probe::Xbar } else { Probe::L2Slice(i as u16) };
            s.wire(xb, b, vec![pos2(x0, y), pos2(x1, y)], 1, probe, &format!("Crossbar port of L2 slice {i}"));
        }
    }
    // L2 -> memory controllers: a distribution bus along each MC row.
    for (c, &mc) in mcs.iter().enumerate() {
        let mr = s.blocks[mc].rect;
        let top = mr.center().y < spine.center().y;
        let bus_y = if top { mr.bottom() + gap * 1.25 } else { mr.top() - gap * 1.25 };
        let sy = if top { spine.top() } else { spine.bottom() };
        let sx = spine.center().x + (mr.center().x - spine.center().x).clamp(-spine_w * 0.35, spine_w * 0.35);
        let my = if top { mr.bottom() } else { mr.top() };
        let from = if top { l2 } else { slice_blocks.last().copied().unwrap_or(l2) };
        s.wire(
            from,
            mc,
            vec![pos2(sx, sy), pos2(sx, bus_y), pos2(mr.center().x, bus_y), pos2(mr.center().x, my)],
            2,
            Probe::DramChannel(c as u16),
            &format!("DRAM channel {c}"),
        );
    }
    s
}

/// A CU tile of the device view (clickable: opens the CU). Small tiles are
/// one heat block with a pipeline strip; large ones (few CUs) hold a
/// labelled miniature of the CU: issue units, pipelines and memories.
fn cu_tile(s: &mut Scene, cfg: &GpuConfig, i: u16, tr: Rect) -> usize {
    let big = tr.width() >= 140.0 && tr.height() >= 84.0;
    if !big {
        let label = if tr.width() >= 30.0 && tr.height() >= 22.0 { Label::Title } else { Label::None };
        let tile = s.add(
            Block::new(tr, format!("CU {i}"), Kind::Tile, Probe::Cu(i))
                .name(format!("Compute Unit (CU) {i}"))
                .label(label)
                .nav(Nav::Cu(i)),
        );
        // Pipe strip along the bottom: ALU, SFU, LD/ST (and matrix, and
        // the custom units).
        let sh = (tr.height() * 0.2).clamp(3.0, 7.0);
        let st = r(tr.left() + 3.0, tr.bottom() - sh - 3.0, tr.width() - 6.0, sh);
        if tr.height() >= 16.0 {
            let nk = pipe_kinds(cfg);
            let custom = usize::from(!cfg.custom_units.is_empty());
            for (k, c) in strip(st, nk + custom, 2.0, true).into_iter().enumerate() {
                let mut b = if k < nk {
                    Block::new(c, PIPE_NAMES[k], Kind::Port, Probe::PipeKind(i, k as u8))
                } else {
                    tile_custom(cfg, i, c)
                };
                b.mini = true;
                b.label = Label::None;
                s.add(b);
            }
        }
        return tile;
    }
    let tile = s.add(
        Block::new(tr, format!("CU {i}"), Kind::Tile, Probe::Cu(i))
            .name(format!("Compute Unit (CU) {i}"))
            .label(Label::Title)
            .nav(Nav::Cu(i))
            .frame(),
    );
    let mimd = cfg.exec_model == ExecModel::Mimd;
    let body = r(tr.left() + 5.0, tr.top() + 20.0, tr.width() - 10.0, tr.height() - 25.0);
    let hs = split(body.height() - 8.0, &[0.24, 0.44, 0.32]);
    let top_r = r(body.left(), body.top(), body.width(), hs[0]);
    let mid_r = r(body.left(), top_r.bottom() + 4.0, body.width(), hs[1]);
    let bot_r = r(body.left(), mid_r.bottom() + 4.0, body.width(), hs[2]);
    let lbl = |c: Rect, t: &str| {
        if c.width() >= t.len() as f32 * 6.5 + 10.0 && c.height() >= 14.0 {
            Label::Title
        } else {
            Label::None
        }
    };
    // Issue units (at most 16 schedulers or 64 cores, then a "+N" mark).
    let total = issue_units(cfg) as usize;
    let (nsch, more) = capped(total, if mimd { 64 } else { 16 });
    let cells = if mimd {
        grid_cells(top_r, nsch + usize::from(more > 0), 1.5)
    } else {
        strip(top_r, nsch + usize::from(more > 0), 3.0, true)
    };
    let longest = if mimd { String::new() } else { format!("Sched {}", nsch.saturating_sub(1)) };
    let named = !mimd && cells.first().is_some_and(|c| group_fits(*c, &longest, false));
    for (k, c) in cells.into_iter().enumerate() {
        if k == nsch {
            more_mark(s, c, more, if mimd { "MIMD cores" } else { "SG schedulers" });
            break;
        }
        let t = if mimd { format!("C{k}") } else { format!("Sched {k}") };
        s.add(
            Block::new(c, t.clone(), Kind::Logic, Probe::Sched(i, k as u16))
                .name(if mimd { format!("CU {i}, MIMD core {k}") } else { format!("CU {i}, SG scheduler {k}") })
                .label(if named { Label::Title } else { Label::None }),
        );
    }
    // Pipelines, one block per kind, then the custom units as one block.
    let nk = pipe_kinds(cfg);
    let custom = !cfg.custom_units.is_empty();
    let mut weights = [0.46, 0.24, 0.30, 0.22][..nk].to_vec();
    if custom {
        weights.push(0.24);
    }
    let pw = split(mid_r.width() - 3.0 * (weights.len() - 1) as f32, &weights);
    let mut x = mid_r.left();
    for (k, name) in PIPE_NAMES.iter().take(nk).enumerate() {
        let c = r(x, mid_r.top(), pw[k], mid_r.height());
        x += pw[k] + 3.0;
        let units = pipe_units(cfg, k);
        s.add(
            Block::new(c, *name, Kind::Port, Probe::PipeKind(i, k as u8))
                .name(format!("CU {i}, {name} {} ({units} units)", if k == 3 { "units" } else { "pipelines" }))
                .label(lbl(c, name))
                .stripes(units.clamp(1, 16) as u16),
        );
    }
    if custom {
        let c = r(x, mid_r.top(), pw[nk], mid_r.height());
        let b = tile_custom(cfg, i, c);
        let label = lbl(c, "Custom");
        s.add(b.label(label));
    }
    // Memories.
    let bw = split(bot_r.width() - 3.0, &[0.5, 0.5]);
    let lm = r(bot_r.left(), bot_r.top(), bw[0], bot_r.height());
    let l1 = r(lm.right() + 3.0, bot_r.top(), bw[1], bot_r.height());
    s.add(
        Block::new(lm, "Local", Kind::Cache, Probe::LocalMem(i))
            .name(format!("CU {i}, Local Memory"))
            .label(lbl(lm, "Local"))
            .grid((cfg.shared_banks / 4).clamp(1, 8) as u16, 1),
    );
    s.add(
        Block::new(l1, "L1", Kind::Cache, Probe::L1(i))
            .name(format!("CU {i}, L1 data cache"))
            .label(lbl(l1, "L1"))
            .grid(2, 1),
    );
    tile
}

/// A CU tile's custom units as one block: their busy unit-cycles together
/// (the hover lists each), framed and badged "PY" when any runs in Python,
/// else "RS".
fn tile_custom(cfg: &GpuConfig, i: u16, c: Rect) -> Block {
    let python = cfg.custom_units.iter().any(|u| u.impl_.starts_with("python:"));
    let (accent, badge) = if python { (crate::theme::CUSTOM_PY, "PY") } else { (crate::theme::CUSTOM_RS, "RS") };
    let total: u32 = cfg.custom_units.iter().map(|u| u.units.max(1)).sum();
    let names: Vec<&str> = cfg.custom_units.iter().map(|u| u.name.as_str()).collect();
    Block::new(c, "Custom", Kind::Port, Probe::GpuCustomMore(i, 0))
        .name(format!("CU {i}, custom units: {} ({total} per CU)", names.join(", ")))
        .stripes(total.clamp(1, 16) as u16)
        .accent(accent, badge)
}

/// SG schedulers per CU, or MIMD cores.
pub fn issue_units(cfg: &GpuConfig) -> u32 {
    if cfg.exec_model == ExecModel::Mimd {
        cfg.mimd_shape().0
    } else {
        cfg.schedulers_per_sm.max(1)
    }
}

/// Pipeline kinds drawn: ALU, SFU and LD/ST, and the matrix units when the
/// configuration has any.
pub fn pipe_kinds(cfg: &GpuConfig) -> usize {
    if cfg.matrix.units > 0 {
        4
    } else {
        3
    }
}

/// Pipeline units per CU as simulated (MIMD: one scalar unit per lane);
/// kind 3 is the matrix units.
pub fn pipe_units(cfg: &GpuConfig, k: usize) -> u32 {
    if k >= 3 {
        return cfg.matrix.units;
    }
    let p = [cfg.alu, cfg.sfu, cfg.ldst][k];
    if cfg.exec_model == ExecModel::Mimd {
        p.units * p.lanes
    } else {
        p.units
    }
}

fn cu(cfg: &GpuConfig, i: u16, size: Vec2) -> Scene {
    let (mut s, floor) = frame(size, marking(cfg));
    let gap = gap_for(floor);
    let mimd = cfg.exec_model == ExecModel::Mimd;
    let ch = gap * 2.2;
    // Right-hand edge: the CU's port to the L2 crossbar.
    let port_w = (floor.width() * 0.07).clamp(36.0, 60.0);
    let outline = r(floor.left(), floor.top(), floor.width() - port_w - gap * 2.0, floor.height());
    // A caption strip at the top of the outline.
    let body = r(outline.left() + 4.0, outline.top() + 16.0, outline.width() - 8.0, outline.height() - 20.0);
    let hs = split(body.height() - 2.0 * ch, if mimd { &[0.36, 0.36, 0.28] } else { &[0.22, 0.46, 0.32] });
    let ra = r(body.left(), body.top(), body.width(), hs[0]);
    let rb = r(body.left(), ra.bottom() + ch, body.width(), hs[1]);
    let rc = r(body.left(), rb.bottom() + ch, body.width(), hs[2]);
    let title = format!("CU {i}");
    s.region(outline, &format!("{title} · {}", model_name(cfg.exec_model)));
    // ---- issue: SG schedulers, or the MIMD core array
    let slots_w = (ra.width() * 0.14).max(70.0);
    let issue_r = r(ra.left(), ra.top(), ra.width() - slots_w - gap, ra.height());
    let slots_r = r(issue_r.right() + gap, ra.top(), slots_w, ra.height());
    let mut sched_blocks = Vec::new();
    if mimd {
        let (cores, tpc) = cfg.mimd_shape();
        let frame_b = s.add(
            Block::new(issue_r, "Core array", Kind::Logic, Probe::Cu(i))
                .sub(format!("{cores} cores × {tpc} threads"))
                .name(format!("MIMD core array of CU {i}"))
                .label(Label::Title)
                .frame(),
        );
        let inner = r(issue_r.left() + 4.0, issue_r.top() + 20.0, issue_r.width() - 8.0, issue_r.height() - 24.0);
        let (shown, more) = capped(cores as usize, 256);
        let cells = grid_cells(inner, shown + usize::from(more > 0), 2.0);
        let named = cells.first().is_some_and(|c| group_fits(*c, &format!("C{}", shown.saturating_sub(1)), false));
        for (c, cr) in cells.into_iter().enumerate() {
            if c == shown {
                more_mark(&mut s, cr, more, "MIMD cores");
                break;
            }
            let lbl = if named { Label::Title } else { Label::None };
            sched_blocks.push(
                s.add(
                    Block::new(cr, format!("C{c}"), Kind::Logic, Probe::Sched(i, c as u16))
                        .name(format!("MIMD core {c} ({tpc} thread contexts)"))
                        .label(lbl),
                ),
            );
        }
        let _ = frame_b;
    } else {
        let n = cfg.schedulers_per_sm.max(1) as usize;
        // SGs go to the schedulers in turn: the first `max % n` hold one more.
        let (base, rem) = (cfg.max_warps_per_sm as usize / n, cfg.max_warps_per_sm as usize % n);
        let (shown, more) = capped(n, 32);
        for (k, c) in strip(issue_r, shown + usize::from(more > 0), gap, true).into_iter().enumerate() {
            if k == shown {
                more_mark(&mut s, c, more, "SG schedulers");
                break;
            }
            let per = base + usize::from(k < rem);
            let lbl = if c.width() >= 70.0 {
                Label::Full
            } else if c.width() >= 30.0 {
                Label::Title
            } else {
                Label::None
            };
            sched_blocks.push(
                s.add(
                    Block::new(
                        c,
                        if c.width() >= 110.0 { format!("SG scheduler {k}") } else { format!("Sched {k}") },
                        Kind::Logic,
                        Probe::Sched(i, k as u16),
                    )
                    .sub(format!("{} · {per} SGs · {} issue", policy_name(cfg.scheduler), cfg.issue_width))
                    .name(format!("Sub-Group (SG) scheduler {k}"))
                    .label(lbl)
                    .stripes(cfg.issue_width.clamp(1, 8) as u16),
                ),
            );
        }
    }
    let cap = if mimd {
        let (c, t) = cfg.mimd_shape();
        format!("{} threads", c * t)
    } else {
        format!("{} SGs", cfg.max_warps_per_sm)
    };
    let sg = if mimd { String::new() } else { format!(" · SG {}", cfg.warp_size) };
    let slots = s.add(
        Block::new(slots_r, if mimd { "Thread slots" } else { "SG slots" }, Kind::Queue, Probe::SgSlots(i))
            .sub(format!("{cap} · {} WGs{sg}", cfg.max_blocks_per_sm))
            .name(if mimd { "Resident thread contexts" } else { "Resident Sub-Groups (SGs)" })
            .stripes(12),
    );
    // ---- register file and pipelines
    let nk = pipe_kinds(cfg);
    // Custom units get a column beside the matrix units: every unit up to
    // MAX_DRAWN_CUSTOM, beyond it the first ones and a "+N more" block.
    let ncu = cfg.custom_units.len();
    let (drawn, more) = custom_split(ncu);
    let mut weights: Vec<f32> = if nk > 3 { vec![0.15, 0.33, 0.16, 0.2, 0.16] } else { vec![0.17, 0.39, 0.2, 0.24] };
    if ncu > 0 {
        weights.push(0.17);
    }
    let cols = split(rb.width() - (weights.len() - 1) as f32 * gap, &weights);
    let mut x = rb.left();
    let mut col = |w: f32| {
        let c = r(x, rb.top(), w, rb.height());
        x += w + gap;
        c
    };
    let rf_r = col(cols[0]);
    let rf = s.add(
        Block::new(rf_r, "Registers", Kind::Cache, Probe::RegFile(i))
            .sub(format!("{} KiB", cfg.regs_per_sm * 4 / 1024))
            .name("Register file")
            .grid(2, 8),
    );
    let mut pipe_groups = Vec::new();
    for (k, name) in PIPE_NAMES.iter().take(nk).enumerate() {
        let gr = col(cols[k + 1]);
        let units = pipe_units(cfg, k);
        let (sub, what, lanes) = if k == 3 {
            (format!("{units} × {} MAC/cycle", cfg.matrix.macs_per_cycle), "units", 0)
        } else {
            let p = [cfg.alu, cfg.sfu, cfg.ldst][k];
            let sub = if mimd { format!("{units} scalar") } else { format!("{} × {} lanes", p.units, p.lanes) };
            (sub, "pipelines", if mimd { 0 } else { p.lanes })
        };
        let g_i = s.add(
            Block::new(gr, *name, Kind::Logic, Probe::None).sub(sub).name(format!("{name} {what}")).label(Label::Title),
        );
        let inner = r(gr.left() + 3.0, gr.top() + 20.0, gr.width() - 6.0, gr.height() - 23.0);
        let (shown, more) = capped(units as usize, 256);
        let ncells = shown + usize::from(more > 0);
        let cells = if mimd || ncells > 8 { grid_cells(inner, ncells, 2.0) } else { strip(inner, ncells, 3.0, true) };
        // Unit names: A0, S0, LS0, M0; the whole group is labelled or none.
        let abbr = if k == 2 { "LS" } else { &name[..1] };
        let named = (!mimd || k == 3)
            && cells.first().is_some_and(|c| {
                c.height() >= 24.0 && group_fits(*c, &format!("{abbr}{}", shown.saturating_sub(1)), false)
            });
        let mut first = None;
        for (u, c) in cells.into_iter().enumerate() {
            if u == shown {
                more_mark(&mut s, c, more, &format!("{name} units"));
                break;
            }
            let lbl = if named { Label::Title } else { Label::None };
            let b = s.add(
                Block::new(c, format!("{abbr}{u}"), Kind::Port, Probe::Pipe(i, k as u8, u as u16))
                    .name(format!("{name} unit {u}"))
                    .label(lbl)
                    .stripes(lanes.min(32) as u16),
            );
            first.get_or_insert(b);
        }
        pipe_groups.push((g_i, gr, first.unwrap_or(g_i)));
    }
    if ncu > 0 {
        let gr = col(cols[nk + 1]);
        let total: u32 = cfg.custom_units.iter().map(|u| u.units.max(1)).sum();
        let g_i = s.add(
            Block::new(gr, "Custom", Kind::Logic, Probe::None)
                .sub(format!("{total} unit{}", if total > 1 { "s" } else { "" }))
                .name(format!("Custom units (xop): {ncu} kind{}, {total} per CU", if ncu > 1 { "s" } else { "" }))
                .label(Label::Title),
        );
        let inner = r(gr.left() + 3.0, gr.top() + 20.0, gr.width() - 6.0, gr.height() - 23.0);
        let n = drawn + usize::from(more > 0);
        // One row per unit while the rows stay tall enough for a label, else a grid.
        let cells =
            if inner.height() / n as f32 >= 20.0 { strip(inner, n, 3.0, false) } else { grid_cells(inner, n, 3.0) };
        let mut first = None;
        for (j, c) in cells.iter().take(drawn).enumerate() {
            let cu = &cfg.custom_units[j];
            let python = cu.impl_.starts_with("python:");
            let (accent, badge) =
                if python { (crate::theme::CUSTOM_PY, "PY") } else { (crate::theme::CUSTOM_RS, "RS") };
            let lbl = if c.width() >= 30.0 && c.height() >= 16.0 { Label::Title } else { Label::None };
            let b = s.add(
                Block::new(*c, custom_title(&cu.name, cu.units), Kind::Port, Probe::GpuCustom(i, j as u16, 0))
                    .sub(custom_sub(&cu.impl_, cu.units, cu.latency))
                    .name(format!(
                        "custom unit {}: xop.{}, {} per CU, latency {}, interval {}, {}",
                        cu.name,
                        cu.name,
                        cu.units.max(1),
                        cu.latency,
                        cu.interval,
                        cu.impl_
                    ))
                    .label(lbl)
                    .accent(accent, badge),
            );
            first.get_or_insert(b);
        }
        if more > 0 {
            let c = cells[drawn];
            let lbl = if c.width() >= 30.0 && c.height() >= 16.0 { Label::Title } else { Label::None };
            s.add(
                Block::new(c, format!("+{more} more"), Kind::Logic, Probe::GpuCustomMore(i, drawn as u16))
                    .name(format!("{more} more custom units"))
                    .label(lbl),
            );
        }
        pipe_groups.push((g_i, gr, first.unwrap_or(g_i)));
    }
    // ---- local memory, L1, barrier unit
    let bcols = split(rc.width() - 2.0 * gap, &[0.42, 0.42, 0.16]);
    let lm_r = r(rc.left(), rc.top(), bcols[0], rc.height());
    let l1_r = r(lm_r.right() + gap, rc.top(), bcols[1], rc.height());
    let bar_r = r(l1_r.right() + gap, rc.top(), bcols[2], rc.height());
    let banks = cfg.shared_banks.clamp(1, 64) as u16;
    let lm = s.add(
        Block::new(lm_r, "Local Memory", Kind::Cache, Probe::LocalMem(i))
            .sub(format!("{} KiB · {banks} banks", cfg.shared_mem_per_sm / 1024))
            .name("Local Memory (banked scratchpad)")
            .grid(banks.min(16), banks.div_ceil(16).max(1)),
    );
    let l1 = s.add(
        Block::new(l1_r, "L1 data cache", Kind::Cache, Probe::L1(i))
            .sub(format!("{} KiB · {} MSHRs", cfg.l1.size_kb, cfg.l1.mshrs))
            .name("L1 data cache")
            .grid(4, 2),
    );
    let bar = s.add(
        Block::new(bar_r, "Barrier", Kind::Logic, Probe::Barrier(i))
            .sub(format!("{} WGs", cfg.max_blocks_per_sm))
            .name("Barrier unit"),
    );
    // Interface to the L2 crossbar at the die edge.
    let port_r = r(floor.right() - port_w, rb.top(), port_w, rc.bottom() - rb.top());
    let port = s.add(
        Block::new(port_r, "To L2", Kind::Io, Probe::FlowCuL2(i))
            .sub("crossbar")
            .name("Interface to the L2 crossbar")
            .vertical(),
    );
    // ---- wires
    let ch_ab = ra.bottom() + ch * 0.5;
    let ch_bc = rb.bottom() + ch * 0.5;
    // Dispatch bus: schedulers -> pipelines.
    let first_sched = sched_blocks.first().copied().unwrap_or(slots);
    let x_start = issue_r.left() + 8.0;
    let x_end = pipe_groups.last().map(|g| g.1.center().x).unwrap_or(rb.right());
    s.wire(
        first_sched,
        pipe_groups[0].0,
        vec![pos2(x_start, issue_r.bottom()), pos2(x_start, ch_ab), pos2(x_end, ch_ab)],
        3,
        Probe::Cu(i),
        "Dispatch bus",
    );
    for (k, (g_i, gr, _)) in pipe_groups.iter().enumerate() {
        let x = gr.center().x;
        s.wire(
            first_sched,
            *g_i,
            vec![pos2(x, ch_ab), pos2(x, gr.top())],
            2,
            Probe::PipeKind(i, k as u8),
            "Dispatch to the pipelines",
        );
    }
    // Register file operands -> ALU.
    let y = rf_r.center().y;
    s.wire(
        rf,
        pipe_groups[0].0,
        vec![pos2(rf_r.right(), y), pos2(pipe_groups[0].1.left(), y)],
        3,
        Probe::RegFile(i),
        "Operand read",
    );
    // LD/ST -> local memory and L1.
    let (ls_i, ls_r, _) = pipe_groups[2];
    let x0 = ls_r.left() + ls_r.width() * 0.3;
    let x1 = ls_r.left() + ls_r.width() * 0.6;
    let lmx = lm_r.center().x;
    s.wire(
        ls_i,
        lm,
        vec![pos2(x0, ls_r.bottom()), pos2(x0, ch_bc - 3.0), pos2(lmx, ch_bc - 3.0), pos2(lmx, lm_r.top())],
        2,
        Probe::LocalMem(i),
        "Local-memory accesses",
    );
    let l1x = l1_r.center().x;
    s.wire(
        ls_i,
        l1,
        vec![pos2(x1, ls_r.bottom()), pos2(x1, ch_bc + 3.0), pos2(l1x, ch_bc + 3.0), pos2(l1x, l1_r.top())],
        2,
        Probe::FlowCuMem(i),
        "Global loads and stores",
    );
    // L1 -> L2 crossbar port.
    let yl = l1_r.top() + l1_r.height() * 0.62;
    let xm = bar_r.right() + gap;
    s.wire(
        l1,
        port,
        vec![
            pos2(l1_r.right(), yl),
            pos2(l1_r.right() + gap * 0.5, yl),
            pos2(l1_r.right() + gap * 0.5, rc.bottom() + gap * 0.9),
            pos2(xm, rc.bottom() + gap * 0.9),
            pos2(xm, port_r.bottom() - 8.0),
            pos2(port_r.left(), port_r.bottom() - 8.0),
        ],
        2,
        Probe::FlowCuL2(i),
        "L1 misses, stores and atomics",
    );
    // Barrier -> schedulers (release; feedback along the right edge).
    let bx = bar_r.center().x;
    let sr = s.blocks[slots].rect;
    let sx = sr.left() + sr.width() * 0.5;
    let _ = sx;
    let up = (bar_r.right() + gap * 0.5).min(port_r.left() - gap * 0.5);
    s.feedback(
        bar,
        slots,
        vec![
            pos2(bx, bar_r.top()),
            pos2(bx, ch_bc),
            pos2(up, ch_bc),
            pos2(up, ch_ab),
            pos2(sr.center().x, ch_ab),
            pos2(sr.center().x, sr.bottom()),
        ],
        Probe::Barrier(i),
        "Barrier release",
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::layout_cpu::tests::check_scene;
    use eframe::egui::vec2;
    use simpipe_core::gpu::config::GpuCustomUnit;
    use simpipe_core::gpu::preset;

    #[test]
    fn custom_units_read_as_in_the_figure() {
        assert_eq!(custom_sub("builtin:tile_mma", 2, 4), "tile_mma · 2× · 4 cyc");
        assert_eq!(custom_sub("python:pkg.kernels:Conv2d", 0, 12), "Conv2d · 1× · 12 cyc");
        assert_eq!(custom_title("tmma", 2), "tmma ×2");
        assert_eq!(custom_title("tmma", 1), "tmma");
        assert_eq!(custom_split(6), (6, 0));
        assert_eq!(custom_split(12), (5, 7));
    }

    #[test]
    fn gpu_floorplans_fit_for_every_preset_and_model() {
        for p in ["edu-tiny", "edu-small", "research-medium", "research-large"] {
            for model in [ExecModel::Simt, ExecModel::Its, ExecModel::Mimd] {
                let mut cfg = preset(p).unwrap();
                cfg.exec_model = model;
                for size in [vec2(880.0, 520.0), vec2(1200.0, 640.0), vec2(640.0, 420.0)] {
                    let what = format!("{p} {model:?} {size:?}");
                    let s = build(&cfg, GpuView::Device, size);
                    check_scene(&s, &format!("{what} device"));
                    let tiles =
                        s.blocks.iter().filter(|b| matches!(b.probe, Probe::Cu(_)) && b.kind == Kind::Tile).count();
                    assert_eq!(tiles, cfg.num_sms as usize, "{what}: every CU has a tile");
                    for c in 0..cfg.dram.channels as u16 {
                        let mcs = s.blocks.iter().filter(|b| b.probe == Probe::DramChannel(c)).count();
                        assert_eq!(mcs, 1, "{what}: one controller per channel");
                    }
                    let last = cfg.num_sms as u16 - 1;
                    let s = build(&cfg, GpuView::Cu(last), size);
                    check_scene(&s, &format!("{what} CU"));
                    assert_eq!(pipe_kinds(&cfg), if cfg.matrix.units > 0 { 4 } else { 3 }, "{what}");
                    for k in 0..4 {
                        let n = if k < pipe_kinds(&cfg) { pipe_units(&cfg, k).min(256) } else { 0 };
                        let have = s
                            .blocks
                            .iter()
                            .filter(|b| matches!(b.probe, Probe::Pipe(c, kk, _) if c == last && kk as usize == k))
                            .count();
                        assert_eq!(have as u32, n, "{what}: pipeline {k} units");
                    }
                    // Custom units: one accented block each in the CU view.
                    let mut custom = cfg.clone();
                    custom.custom_units = vec![
                        GpuCustomUnit { name: "tmma".into(), impl_: "builtin:tile_mma".into(), ..Default::default() },
                        GpuCustomUnit { name: "pyu".into(), impl_: "python:m:U".into(), ..Default::default() },
                    ];
                    let cs = build(&custom, GpuView::Cu(last), size);
                    check_scene(&cs, &format!("{what} CU with custom units"));
                    for (j, badge) in ["RS", "PY"].iter().enumerate() {
                        let b = cs.blocks.iter().find(|b| b.probe == Probe::GpuCustom(last, j as u16, 0));
                        assert_eq!(b.and_then(|b| b.accent).map(|a| a.1), Some(*badge), "{what}: custom unit {j}");
                    }
                    // Every unit is drawn with its count, up to six; beyond, five and "+N more".
                    for n in [1usize, 2, 5, 6, 7, 12, 64] {
                        custom.custom_units = (0..n)
                            .map(|j| GpuCustomUnit {
                                name: format!("u{j}"),
                                impl_: "builtin:tile_mma".into(),
                                units: 1 + j as u32 % 3,
                                ..Default::default()
                            })
                            .collect();
                        let cs = build(&custom, GpuView::Cu(last), size);
                        check_scene(&cs, &format!("{what} CU with {n} custom units"));
                        let units: Vec<&Block> =
                            cs.blocks.iter().filter(|b| matches!(b.probe, Probe::GpuCustom(..))).collect();
                        let (drawn, more) = custom_split(n);
                        assert_eq!(units.len(), drawn, "{what}: {n} custom units");
                        assert_eq!(drawn + more, n);
                        for (j, b) in units.iter().enumerate() {
                            let k = 1 + j as u32 % 3;
                            let want = if k > 1 { format!("u{j} ×{k}") } else { format!("u{j}") };
                            assert_eq!(b.title, want, "{what}: the title names the count");
                        }
                        let chip = cs.blocks.iter().find(|b| matches!(b.probe, Probe::GpuCustomMore(..)));
                        assert_eq!(chip.map(|b| b.title.clone()), (more > 0).then(|| format!("+{more} more")));
                    }
                    let mut no_matrix = cfg.clone();
                    no_matrix.matrix.units = 0;
                    for v in [GpuView::Device, GpuView::Cu(0)] {
                        let m = build(&no_matrix, v, size);
                        check_scene(&m, &format!("{what} {v:?} without matrix units"));
                        let drawn =
                            m.blocks.iter().any(|b| matches!(b.probe, Probe::Pipe(_, 3, _) | Probe::PipeKind(_, 3)));
                        assert!(!drawn, "{what}: no matrix units configured, none drawn");
                    }
                    let mut sliced = cfg.clone();
                    sliced.l2_slices = cfg.dram.channels;
                    sliced.l2.ports = sliced.l2.ports.max(sliced.l2_slices);
                    sliced.l2.mshrs = sliced.l2.mshrs.max(sliced.l2_slices);
                    sliced.xbar.port_bytes = 32;
                    let d = build(&sliced, GpuView::Device, size);
                    check_scene(&d, &format!("{what} sliced device"));
                    let nsl = d.blocks.iter().filter(|b| matches!(b.probe, Probe::L2Slice(_))).count();
                    assert_eq!(nsl, if sliced.l2_slices > 1 { sliced.l2_slices as usize } else { 0 }, "{what}");
                    // A crossbar on each side that has compute units.
                    let sides = if cfg.num_sms.div_ceil(cluster_size(cfg.num_sms)) > 1 { 2 } else { 1 };
                    assert_eq!(d.blocks.iter().filter(|b| b.probe == Probe::Xbar).count(), sides, "{what}: crossbar");
                    let issue = s.blocks.iter().filter(|b| matches!(b.probe, Probe::Sched(..))).count();
                    assert_eq!(
                        issue as u32,
                        issue_units(&cfg).min(if model == ExecModel::Mimd { 256 } else { 32 }),
                        "{what}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_crossbar_is_drawn_whenever_it_is_modelled() {
        for slices in [1u32, 8, 64, 128] {
            let mut cfg = preset("research-large").unwrap();
            cfg.l2_slices = slices;
            cfg.xbar.port_bytes = 32;
            let s = build(&cfg, GpuView::Device, vec2(1200.0, 640.0));
            check_scene(&s, &format!("{slices} slices"));
            let xb = s.blocks.iter().filter(|b| b.probe == Probe::Xbar).count();
            assert_eq!(xb, 2, "{slices} slices: a crossbar each side");
            let drawn = s.blocks.iter().filter(|b| matches!(b.probe, Probe::L2Slice(_))).count();
            assert_eq!(drawn, if (2..=64).contains(&slices) { slices as usize } else { 0 });
        }
    }

    #[test]
    fn one_cu_sits_in_the_middle() {
        let cfg = preset("edu-tiny").unwrap();
        assert_eq!(cfg.num_sms, 1);
        let s = build(&cfg, GpuView::Device, vec2(1200.0, 640.0));
        let tile = s.blocks.iter().find(|b| b.probe == Probe::Cu(0)).unwrap().rect;
        let l2 = s.blocks.iter().find(|b| matches!(b.probe, Probe::L2 | Probe::L2Slice(0))).unwrap().rect;
        // The CU and the L2 together are centred on the die.
        let group = tile.union(l2);
        assert!((group.center().x - s.die.center().x).abs() < s.die.width() * 0.05, "{group:?} in {:?}", s.die);
        assert!(tile.width() > s.die.width() * 0.3, "the CU uses the room");
    }

    #[test]
    fn limits_show_what_is_left_out() {
        let mut cfg = preset("research-medium").unwrap();
        cfg.schedulers_per_sm = 40;
        cfg.max_warps_per_sm = 90;
        let s = build(&cfg, GpuView::Cu(0), vec2(1400.0, 700.0));
        let scheds = s.blocks.iter().filter(|b| matches!(b.probe, Probe::Sched(..))).count();
        assert_eq!(scheds, 31);
        assert!(s.blocks.iter().any(|b| b.title == "+9"));
        // 90 SGs over 40 schedulers: the first ten hold three, the others two.
        let sub = |k: u16| s.blocks.iter().find(|b| b.probe == Probe::Sched(0, k)).unwrap().sub.clone();
        assert!(sub(9).contains("3 SGs") && sub(10).contains("2 SGs"), "{} / {}", sub(9), sub(10));
        // The SG width is shown.
        let slots = s.blocks.iter().find(|b| b.probe == Probe::SgSlots(0)).unwrap();
        assert!(slots.sub.contains(&format!("SG {}", cfg.warp_size)), "{}", slots.sub);
        // Unit labels: a whole group or none.
        for k in 0..3u8 {
            let units: Vec<&Block> =
                s.blocks.iter().filter(|b| matches!(b.probe, Probe::Pipe(0, kk, _) if kk == k)).collect();
            let named = units.iter().filter(|b| b.label != Label::None).count();
            assert!(named == 0 || named == units.len(), "pipe {k}: {named} of {}", units.len());
        }
    }
}
