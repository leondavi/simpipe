//! Scene model of the architecture view: floorplan blocks, routed wires and
//! grouping regions, in canvas-local coordinates (the origin is the top-left
//! corner of the drawing area).

use eframe::egui::{pos2, Pos2, Rect};

/// What a block or wire measures. Indices refer to the configuration
/// (core, functional-unit pool, compute unit...).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Probe {
    None,
    // ---- CPU (core index first)
    DirPred(u16),
    Btb(u16),
    Ras(u16),
    Fetch(u16),
    FetchQueue(u16),
    DecodeLane(u16, u16),
    RenameLane(u16, u16),
    Rob(u16),
    Iq(u16),
    Lq(u16),
    Sq(u16),
    StoreBuffer(u16),
    IntRegs(u16),
    FpRegs(u16),
    /// Vector physical register file (out-of-order core with a vector unit).
    VecRegs(u16),
    /// Functional unit (core, pool, unit).
    Port(u16, u16, u16),
    Commit(u16),
    /// In-order: issue lane, execute stage, hardware thread.
    IssueLane(u16, u16),
    ExecStage(u16, u16),
    Thread(u16, u16),
    /// Cache level (0 l1i, 1 l1d, 2 l2, 3 l3) of a core (the L3 is shared).
    Cache(u16, u8),
    Dram,
    /// One DRAM channel and its memory controller (CPU and GPU).
    DramChannel(u16),
    /// One slice of a sliced L3.
    L3Slice(u16),
    /// The on-chip interconnect between the cores and the L3 slices.
    Noc,
    /// One link of the interconnect (its index in `NocStats::link_flits`).
    NocLink(u16),
    /// The coherence directory (beside the L3 slices).
    Directory,
    /// A router of a ring or mesh (its tile).
    Router(u16),
    /// The perfect memory (`mem.perfect`) of a core, or of every core
    /// (`u16::MAX`).
    PerfectMem(u16),
    /// A whole core (chip overview).
    Core(u16),
    // ---- CPU wires
    FlowFetch(u16),
    FlowRename(u16),
    FlowIssue(u16),
    FlowCommit(u16),
    FlowLoads(u16),
    FlowStores(u16),
    FlowBranchUpdate(u16),
    /// Misses of a cache level going to the next one.
    FlowMiss(u16, u8),
    // ---- GPU (compute unit index first)
    Cu(u16),
    Sched(u16, u16),
    /// Pipeline unit (cu, kind 0 alu / 1 sfu / 2 ldst / 3 matrix, unit).
    Pipe(u16, u8, u16),
    /// A custom unit of a CU (CU, unit index in `custom_units`, instance).
    GpuCustom(u16, u16, u16),
    /// The custom units of a CU not drawn one by one (CU, first unit index).
    GpuCustomMore(u16, u16),
    /// All units of a pipeline kind.
    PipeKind(u16, u8),
    RegFile(u16),
    SgSlots(u16),
    LocalMem(u16),
    L1(u16),
    Barrier(u16),
    L2,
    GpuDram,
    /// Memory requests of a cluster of compute units (first, count).
    FlowCluster(u16, u16),
    /// Global memory requests of a CU's LD/ST units (to its L1, stores and
    /// atomics past it).
    FlowCuMem(u16),
    /// The part of them a CU sends on to the L2.
    FlowCuL2(u16),
    /// One slice of a sliced L2.
    L2Slice(u16),
    /// The crossbar between the CUs and the L2 slices.
    Xbar,
}

/// Visual family of a block (drives its internal texture).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Control / datapath logic.
    Logic,
    /// SRAM array (caches): fine bit-cell texture.
    Cache,
    /// Queue or window: entry stripes.
    Queue,
    /// Execution lane / unit column.
    Port,
    /// Memory controller and PHY at the die edge.
    Io,
    /// A tile holding a miniature floorplan (cores, compute units).
    Tile,
    /// Text only (group captions).
    Caption,
}

/// How much text a block shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    /// Title and capacity line.
    Full,
    /// Title only.
    Title,
    /// No text (miniatures, dense lanes).
    None,
}

/// Where clicking a block navigates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nav {
    Core(u16),
    Cu(u16),
}

#[derive(Clone, Debug)]
pub struct Block {
    pub rect: Rect,
    pub title: String,
    pub sub: String,
    /// Long name for tooltips and the detail card.
    pub name: String,
    pub kind: Kind,
    pub probe: Probe,
    pub label: Label,
    /// Internal stripes (decoder lanes, queue entries, SIMD lanes).
    pub stripes: u16,
    /// Internal cell grid (banks, slices): columns, rows.
    pub grid: (u16, u16),
    pub nav: Option<Nav>,
    /// Draw the title rotated 90 degrees (narrow columns).
    pub vertical: bool,
    /// Miniature (inside a tile): drawn flat, no glow, not interactive.
    pub mini: bool,
    /// Drawn as a neutral frame: its children carry the heat (tiles
    /// holding a miniature floorplan).
    pub frame: bool,
    /// A custom hardware unit: its accent colour and badge ("RS", "PY").
    pub accent: Option<(eframe::egui::Color32, &'static str)>,
}

impl Block {
    pub fn new(rect: Rect, title: impl Into<String>, kind: Kind, probe: Probe) -> Self {
        let title = title.into();
        Block {
            rect,
            name: title.clone(),
            title,
            sub: String::new(),
            kind,
            probe,
            label: Label::Full,
            stripes: 0,
            grid: (0, 0),
            nav: None,
            vertical: false,
            mini: false,
            frame: false,
            accent: None,
        }
    }
    pub fn sub(mut self, s: impl Into<String>) -> Self {
        self.sub = s.into();
        self
    }
    pub fn name(mut self, s: impl Into<String>) -> Self {
        self.name = s.into();
        self
    }
    pub fn label(mut self, l: Label) -> Self {
        self.label = l;
        self
    }
    pub fn stripes(mut self, n: u16) -> Self {
        self.stripes = n;
        self
    }
    pub fn grid(mut self, c: u16, r: u16) -> Self {
        self.grid = (c, r);
        self
    }
    pub fn nav(mut self, n: Nav) -> Self {
        self.nav = Some(n);
        self
    }
    pub fn vertical(mut self) -> Self {
        self.vertical = true;
        self
    }
    pub fn accent(mut self, c: eframe::egui::Color32, badge: &'static str) -> Self {
        self.accent = Some((c, badge));
        self
    }
    pub fn frame(mut self) -> Self {
        self.frame = true;
        self
    }
}

/// A routed interconnect: a Manhattan polyline from one block to another.
#[derive(Clone, Debug)]
pub struct Wire {
    pub pts: Vec<Pos2>,
    /// Parallel lines drawn (bus width class: 1 narrow .. 3 wide).
    pub lines: u8,
    pub from: usize,
    pub to: usize,
    pub probe: Probe,
    /// Feedback paths (branch update) are drawn dashed.
    pub feedback: bool,
    pub name: String,
    /// Polyline length (for flow animation).
    pub len: f32,
}

/// A dashed grouping outline with a caption.
#[derive(Clone, Debug)]
pub struct Region {
    pub rect: Rect,
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct Scene {
    /// Package outline (the whole drawing).
    pub package: Rect,
    /// Silicon die.
    pub die: Rect,
    pub blocks: Vec<Block>,
    pub wires: Vec<Wire>,
    pub regions: Vec<Region>,
    /// Marking printed in a die corner.
    pub marking: String,
}

impl Default for Scene {
    fn default() -> Self {
        Scene {
            package: Rect::NOTHING,
            die: Rect::NOTHING,
            blocks: Vec::new(),
            wires: Vec::new(),
            regions: Vec::new(),
            marking: String::new(),
        }
    }
}

impl Scene {
    pub fn add(&mut self, b: Block) -> usize {
        self.blocks.push(b);
        self.blocks.len() - 1
    }

    pub fn region(&mut self, rect: Rect, label: &str) {
        self.regions.push(Region { rect, label: label.to_string() });
    }

    /// Add a wire through `pts` (consecutive points must share x or y).
    pub fn wire(&mut self, from: usize, to: usize, pts: Vec<Pos2>, lines: u8, probe: Probe, name: &str) {
        let len = poly_len(&pts);
        self.wires.push(Wire { pts, lines, from, to, probe, feedback: false, name: name.to_string(), len });
    }

    pub fn feedback(&mut self, from: usize, to: usize, pts: Vec<Pos2>, probe: Probe, name: &str) {
        self.wire(from, to, pts, 1, probe, name);
        if let Some(w) = self.wires.last_mut() {
            w.feedback = true;
        }
    }

    /// Topmost interactive block under `p`.
    pub fn block_at(&self, p: Pos2) -> Option<usize> {
        self.blocks.iter().enumerate().rev().find(|(_, b)| !b.mini && b.rect.contains(p)).map(|(i, _)| i)
    }

    /// Wire within `tol` of `p`.
    pub fn wire_at(&self, p: Pos2, tol: f32) -> Option<usize> {
        let mut best = None;
        let mut bd = tol;
        for (i, w) in self.wires.iter().enumerate() {
            for s in w.pts.windows(2) {
                let d = seg_dist(p, s[0], s[1]);
                if d < bd {
                    bd = d;
                    best = Some(i);
                }
            }
        }
        best
    }
}

pub fn poly_len(pts: &[Pos2]) -> f32 {
    pts.windows(2).map(|s| (s[1] - s[0]).length()).sum()
}

/// Point at distance `d` along a polyline (clamped to its ends).
pub fn point_at(pts: &[Pos2], mut d: f32) -> Pos2 {
    for s in pts.windows(2) {
        let l = (s[1] - s[0]).length();
        if d <= l && l > 0.0 {
            return s[0] + (s[1] - s[0]) * (d / l);
        }
        d -= l;
    }
    pts.last().copied().unwrap_or(pos2(0.0, 0.0))
}

fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let l2 = ab.length_sq();
    if l2 <= f32::EPSILON {
        return (p - a).length();
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    (p - (a + ab * t)).length()
}

/// Split `total` into parts proportional to `weights` (sums to `total`).
pub fn split(total: f32, weights: &[f32]) -> Vec<f32> {
    let s: f32 = weights.iter().sum::<f32>().max(1e-6);
    weights.iter().map(|w| total * w / s).collect()
}

/// Rect from left/top/width/height.
pub fn r(x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::from_min_size(pos2(x, y), eframe::egui::vec2(w.max(0.0), h.max(0.0)))
}

/// Human-readable size of a cache in KiB.
pub fn kib(kb: u32) -> String {
    if kb >= 1024 && kb.is_multiple_of(1024) {
        format!("{} MiB", kb / 1024)
    } else {
        format!("{kb} KiB")
    }
}
