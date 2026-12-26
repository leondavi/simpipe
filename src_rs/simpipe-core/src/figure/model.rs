//! The figure model: a tree of blocks built from a configuration, before
//! any coordinates are known.
//!
//! A [`Block`] says what it is ([`Kind`], [`Shape`]), what it shows (label,
//! sub-lines, badge), how much compute or capacity it stands for
//! (`weight`), and how its children are arranged. [`Chip`] is the whole
//! figure: horizontal bands from the cores down to DRAM, the links between
//! adjacent bands, and an optional side column (a GPU attached to a CPU).

/// What a block stands for. It picks the accent colour and the legend entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Compute,
    Memory,
    Interconnect,
    Dram,
    /// A custom unit implemented in Rust (`builtin:*`).
    CustomRust,
    /// A custom unit implemented in Python (`python:*`).
    CustomPython,
    /// Containers and other neutral parts.
    Neutral,
}

impl Kind {
    /// Legend label.
    pub fn legend(self) -> &'static str {
        match self {
            Kind::Compute => "Compute",
            Kind::Memory => "Cache / memory",
            Kind::Interconnect => "Interconnect",
            Kind::Dram => "DRAM",
            Kind::CustomRust => "Custom unit (Rust)",
            Kind::CustomPython => "Custom unit (Python)",
            Kind::Neutral => "",
        }
    }
}

/// Where a memory controller sits on a ring stop or mesh tile.
#[derive(Clone, Debug, PartialEq)]
pub struct NetTile {
    /// Short labels of what sits at the tile: `C3`, `S3`.
    pub parts: Vec<String>,
    /// A memory controller (DRAM channel index) attached here.
    pub mc: Vec<u32>,
}

/// How a block is drawn.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    /// A titled container card (a core, a CU).
    Group,
    /// An invisible container (rows and columns inside a group).
    Plain,
    /// An invisible container with a small caption above its children.
    Section,
    /// A leaf card: label, sub-lines, optional badge.
    Unit,
    /// A small rounded chip (an SG scheduler, an FU pool in a narrow core).
    Pill,
    /// A labelled capacity bar, `frac` of it filled.
    Meter { frac: f64 },
    /// SIMD pipelines: `units` segments of `lanes` lanes each.
    Lanes { units: u32, lanes: u32 },
    /// A stack of identical tiles: "N × core".
    Deck { count: u32 },
    /// A dense grid of `count` tiny tiles (many CUs at a glance).
    Micro { count: u32 },
    /// A bus or crossbar bar.
    Bar,
    /// A ring interconnect: a loop through its children (the stops).
    Ring,
    /// A stop of a ring.
    Stop(NetTile),
    /// A mesh: router links between its children (a grid of tiles).
    Mesh { cols: u32 },
    /// A tile of a mesh: its parts and a router.
    Tile(NetTile),
}

/// How the children of a block are arranged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arrange {
    /// Left to right, widths ∝ sqrt(weight), at least `min_w` each.
    Row,
    /// Top to bottom, full width.
    Column,
    /// A grid of equal cells, this many columns.
    Grid(u32),
    /// Left to right, wrapping to new rows when the natural widths
    /// (`min_w`) don't fit; each row is then stretched to the full width.
    Flow,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    /// Stable identifier, unique in the figure (`core0.l1d`): links refer to
    /// it, and the tests find blocks by it.
    pub id: String,
    pub kind: Kind,
    pub shape: Shape,
    pub label: String,
    pub sub: Vec<String>,
    /// Shorter labels to use, in order, when `label` does not fit.
    pub alt: Vec<String>,
    /// `RS` or `PY` on custom units.
    pub badge: Option<&'static str>,
    /// Compute amount (peak ops per cycle) or capacity: the share of the
    /// row's width is ∝ sqrt(weight).
    pub weight: f64,
    /// Narrowest legible width.
    pub min_w: f64,
    /// Widest useful width: a row whose children all reach it is centred.
    pub max_w: f64,
    /// Height of a leaf (containers are measured from their children).
    pub h: f64,
    pub arrange: Arrange,
    pub gap: f64,
    /// Inner padding: top (includes the header of a group), right, bottom,
    /// left.
    pub pad: [f64; 4],
    pub children: Vec<Block>,
}

impl Block {
    fn new(id: impl Into<String>, kind: Kind, shape: Shape, label: impl Into<String>) -> Block {
        Block {
            id: id.into(),
            kind,
            shape,
            label: label.into(),
            sub: Vec::new(),
            alt: Vec::new(),
            badge: None,
            weight: 1.0,
            min_w: 40.0,
            max_w: f64::INFINITY,
            h: 40.0,
            arrange: Arrange::Row,
            gap: 6.0,
            pad: [0.0; 4],
            children: Vec::new(),
        }
    }

    /// A leaf card.
    pub fn unit(id: impl Into<String>, kind: Kind, label: impl Into<String>, sub: &[String]) -> Block {
        let label = label.into();
        let mut b = Block::new(id, kind, Shape::Unit, label);
        b.sub = sub.to_vec();
        b.h = 24.0 + 14.0 * b.sub.len() as f64;
        b.min_w = natural_width(&b.label, &b.sub);
        b
    }

    /// A small chip.
    pub fn pill(id: impl Into<String>, kind: Kind, label: impl Into<String>) -> Block {
        let label = label.into();
        let mut b = Block::new(id, kind, Shape::Pill, label);
        b.h = 20.0;
        b.min_w = super::theme::text_width(&b.label, 10.5, false) + 14.0;
        b
    }

    /// A capacity meter.
    pub fn meter(id: impl Into<String>, kind: Kind, label: impl Into<String>, value: String, frac: f64) -> Block {
        let mut b = Block::new(id, kind, Shape::Meter { frac: frac.clamp(0.04, 1.0) }, label);
        b.sub = vec![value];
        b.h = 26.0;
        b.min_w = 74.0;
        b
    }

    /// An invisible row.
    pub fn row(id: impl Into<String>, children: Vec<Block>) -> Block {
        let mut b = Block::new(id, Kind::Neutral, Shape::Plain, "");
        b.children = children;
        b.min_w = b.children.iter().map(|c| c.min_w).sum::<f64>() + b.gap * b.children.len().saturating_sub(1) as f64;
        b
    }

    /// An invisible column.
    pub fn column(id: impl Into<String>, children: Vec<Block>) -> Block {
        let mut b = Block::row(id, children);
        b.arrange = Arrange::Column;
        b.min_w = b.children.iter().map(|c| c.min_w).fold(0.0, f64::max);
        b
    }

    /// A wrapping row of chips.
    pub fn flow(id: impl Into<String>, children: Vec<Block>) -> Block {
        let mut b = Block::row(id, children);
        b.arrange = Arrange::Flow;
        b.min_w = b.children.iter().map(|c| c.min_w).fold(0.0, f64::max);
        b
    }

    /// A captioned section (`EXECUTE`) holding one child.
    pub fn section(id: impl Into<String>, caption: &str, child: Block) -> Block {
        let mut b = Block::new(id, Kind::Neutral, Shape::Section, caption);
        b.arrange = Arrange::Column;
        b.pad = [16.0, 0.0, 0.0, 0.0];
        b.weight = child.weight;
        let cap = super::theme::text_width(caption, 9.0, false) + caption.len() as f64 * 1.1;
        b.min_w = child.min_w.max(cap);
        b.children = vec![child];
        b
    }

    /// A titled container card.
    pub fn group(id: impl Into<String>, kind: Kind, label: impl Into<String>, aside: String) -> Block {
        let mut b = Block::new(id, kind, Shape::Group, label);
        b.sub = vec![aside];
        b.arrange = Arrange::Column;
        b.pad = [34.0, 10.0, 10.0, 10.0];
        b.gap = 8.0;
        b
    }

    pub fn with_children(mut self, children: Vec<Block>) -> Block {
        self.children = children;
        let inner = match self.arrange {
            Arrange::Row => {
                self.children.iter().map(|c| c.min_w).sum::<f64>()
                    + self.gap * self.children.len().saturating_sub(1) as f64
            }
            _ => self.children.iter().map(|c| c.min_w).fold(0.0, f64::max),
        };
        let head = super::theme::text_width(&self.label, 12.5, false) + 24.0;
        self.min_w = self.min_w.max(inner.max(head) + self.pad[1] + self.pad[3]);
        self
    }

    pub fn weight(mut self, w: f64) -> Block {
        self.weight = w.max(0.0);
        self
    }

    pub fn min_w(mut self, w: f64) -> Block {
        self.min_w = w;
        self
    }

    pub fn max_w(mut self, w: f64) -> Block {
        self.max_w = w;
        self
    }

    pub fn height(mut self, h: f64) -> Block {
        self.h = h;
        self
    }

    pub fn badge(mut self, b: Option<&'static str>) -> Block {
        self.badge = b;
        self
    }

    pub fn shape(mut self, s: Shape) -> Block {
        self.shape = s;
        self
    }

    pub fn arrange(mut self, a: Arrange) -> Block {
        self.arrange = a;
        self
    }

    pub fn gap(mut self, g: f64) -> Block {
        self.gap = g;
        self
    }

    pub fn pad(mut self, p: [f64; 4]) -> Block {
        self.pad = p;
        self
    }

    /// This block and all its descendants, depth first.
    pub fn walk<'a>(&'a self, out: &mut Vec<&'a Block>) {
        out.push(self);
        for c in &self.children {
            c.walk(out);
        }
    }
}

/// Width a leaf needs for its label and sub-lines.
pub fn natural_width(label: &str, sub: &[String]) -> f64 {
    let l = super::theme::text_width(label, 12.0, false);
    let s = sub.iter().map(|s| super::theme::text_width(s, 10.5, true)).fold(0.0, f64::max);
    (l.max(s) + 20.0).max(40.0)
}

/// A connection between a block of one band and a block of the next band.
#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    pub from: String,
    pub to: String,
    /// Bytes per cycle: the line width is ∝ log2 of it.
    pub bytes_per_cycle: f64,
    pub kind: Kind,
    /// How the link leaves a mesh tile that is not on the bottom row.
    pub exit: Exit,
}

impl Link {
    pub fn new(from: impl Into<String>, to: impl Into<String>, bytes_per_cycle: f64, kind: Kind) -> Link {
        Link { from: from.into(), to: to.into(), bytes_per_cycle, kind, exit: Exit::Down }
    }

    pub fn exit(mut self, e: Exit) -> Link {
        self.exit = e;
        self
    }
}

/// How a link leaves its source. A memory controller on a mesh tile above
/// the bottom row reaches the bottom of the mesh along a lane in the mesh's
/// side margin (`lane` 0 is the outermost), first over the top row in the
/// top margin (`top`: level 0 is the highest) when the tile is on the top
/// row but not in the side column, so it never crosses a tile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Exit {
    /// Straight down from the source's bottom edge.
    #[default]
    Down,
    Left {
        lane: u32,
        top: Option<u32>,
        nudge: i32,
    },
    Right {
        lane: u32,
        top: Option<u32>,
        nudge: i32,
    },
}

/// A horizontal band of the figure.
#[derive(Clone, Debug, PartialEq)]
pub struct Band {
    /// Caption on the rail at the left of the band (`CORES`, `MEMORY`).
    pub caption: String,
    pub kind: Kind,
    pub block: Block,
}

/// The side column (a GPU attached to a CPU), joined to the block `attach`
/// of a band by a horizontal link.
#[derive(Clone, Debug, PartialEq)]
pub struct Side {
    pub caption: String,
    pub block: Block,
    pub attach: String,
    pub bytes_per_cycle: f64,
}

/// One headline number in the header.
#[derive(Clone, Debug, PartialEq)]
pub struct Stat {
    pub value: String,
    pub label: String,
}

/// The whole figure, before layout.
#[derive(Clone, Debug, PartialEq)]
pub struct Chip {
    pub title: String,
    pub subtitle: String,
    pub stats: Vec<Stat>,
    pub bands: Vec<Band>,
    pub links: Vec<Link>,
    pub side: Option<Side>,
    pub footer: String,
    /// Kinds for the legend besides those of the drawn blocks (custom units
    /// summarised in a "+N more" card).
    pub legend_extra: Vec<Kind>,
}

impl Chip {
    /// Every block of the figure.
    pub fn blocks(&self) -> Vec<&Block> {
        let mut v = Vec::new();
        for b in &self.bands {
            b.block.walk(&mut v);
        }
        if let Some(s) = &self.side {
            s.block.walk(&mut v);
        }
        v
    }

    /// Kinds present, in legend order.
    pub fn kinds(&self) -> Vec<Kind> {
        let mut k: Vec<Kind> = self.blocks().iter().map(|b| b.kind).filter(|k| *k != Kind::Neutral).collect();
        k.extend(self.legend_extra.iter().copied());
        k.sort();
        k.dedup();
        k
    }
}

/// Bytes as KiB / MiB / GiB text.
pub fn bytes(n: u64) -> String {
    const K: u64 = 1024;
    if n >= K * K * K {
        trim(n as f64 / (K * K * K) as f64, "GiB")
    } else if n >= K * K {
        trim(n as f64 / (K * K) as f64, "MiB")
    } else if n >= K {
        trim(n as f64 / K as f64, "KiB")
    } else {
        format!("{n} B")
    }
}

/// `x` with at most one decimal, then `unit`.
pub fn trim(x: f64, unit: &str) -> String {
    let r = (x * 10.0).round() / 10.0;
    if (r - r.round()).abs() < 1e-9 {
        format!("{} {unit}", r.round() as i64)
    } else {
        format!("{r:.1} {unit}")
    }
}

/// A count: plain digits below a million, then `1.2M`.
pub fn count(n: u64) -> String {
    if n >= 1_000_000 {
        trim(n as f64 / 1e6, "M").replace(' ', "")
    } else {
        n.to_string()
    }
}

/// A bandwidth in GB/s (TB/s from 1000 GB/s).
pub fn gbs(x: f64) -> String {
    if x >= 1000.0 {
        trim(x / 1000.0, "TB/s")
    } else {
        trim(x, "GB/s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units() {
        assert_eq!(bytes(32 * 1024), "32 KiB");
        assert_eq!(bytes(4 * 1024 * 1024), "4 MiB");
        assert_eq!(bytes(1536 * 1024), "1.5 MiB");
        assert_eq!(bytes(40 * 1024 * 1024), "40 MiB");
        assert_eq!(bytes(100), "100 B");
        assert_eq!(count(1234567), "1.2M");
        assert_eq!(count(16384), "16384");
        assert_eq!(gbs(1523.2), "1.5 TB/s");
        assert_eq!(trim(25.6, "GB/s"), "25.6 GB/s");
    }
}
