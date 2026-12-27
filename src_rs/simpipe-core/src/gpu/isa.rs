//! The Simpipe SIMT ISA: simpipe's own open instruction set for a
//! research/teaching GPU. Every thread owns 32-bit general registers
//! `r0..r255` (as many as `max_regs_per_thread` allows: 255, `r0..r254`,
//! on every preset) and 1-bit predicates `p0..p7`; an SG executes one
//! instruction for all of its active lanes at a time. The assembler's
//! names, and the older spellings it still accepts, are listed in
//! [`super::asm::MNEMONIC_ALIASES`] and [`Sreg::LEGACY_NAMES`].

use serde::{Deserialize, Serialize};
use std::fmt;

/// Operand/data type of an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Ty {
    U32,
    S32,
    F32,
    B32,
    U8,
    S8,
    U16,
    S16,
    /// IEEE binary16, one value in the low half of a register (16-bit in
    /// memory).
    F16,
    /// bfloat16, one value in the low half of a register.
    Bf16,
    /// Two binary16 values packed in a register (element 0 in bits 0..15).
    F16x2,
    /// Two bfloat16 values packed in a register.
    Bf16x2,
}

impl Ty {
    pub fn bytes(self) -> u32 {
        match self {
            Ty::U8 | Ty::S8 => 1,
            Ty::U16 | Ty::S16 | Ty::F16 | Ty::Bf16 => 2,
            _ => 4,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Ty::U32 => "u32",
            Ty::S32 => "s32",
            Ty::F32 => "f32",
            Ty::B32 => "b32",
            Ty::U8 => "u8",
            Ty::S8 => "s8",
            Ty::U16 => "u16",
            Ty::S16 => "s16",
            Ty::F16 => "f16",
            Ty::Bf16 => "bf16",
            Ty::F16x2 => "f16x2",
            Ty::Bf16x2 => "bf16x2",
        }
    }
    pub fn parse(s: &str) -> Option<Ty> {
        Some(match s {
            "u32" => Ty::U32,
            "s32" => Ty::S32,
            "f32" => Ty::F32,
            "b32" => Ty::B32,
            "u8" => Ty::U8,
            "s8" => Ty::S8,
            "u16" => Ty::U16,
            "s16" => Ty::S16,
            "f16" => Ty::F16,
            "bf16" => Ty::Bf16,
            "f16x2" => Ty::F16x2,
            "bf16x2" => Ty::Bf16x2,
            _ => return None,
        })
    }
    #[inline]
    pub fn is_signed(self) -> bool {
        matches!(self, Ty::S32 | Ty::S8 | Ty::S16)
    }
    /// The f32 type (the 16-bit float types are reported by [`Ty::half`]).
    #[inline]
    pub fn is_float(self) -> bool {
        self == Ty::F32
    }
    /// The 16-bit float format of a scalar or packed 16-bit float type.
    #[inline]
    pub fn half(self) -> Option<super::f16::Half> {
        use super::f16::Half;
        match self {
            Ty::F16 | Ty::F16x2 => Some(Half::F16),
            Ty::Bf16 | Ty::Bf16x2 => Some(Half::Bf16),
            _ => None,
        }
    }
    #[inline]
    pub fn is_packed(self) -> bool {
        matches!(self, Ty::F16x2 | Ty::Bf16x2)
    }
}

/// Tile shape of a matrix multiply-accumulate (`tmac`): M x N x K.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tile {
    M8n8k8,
    M16n16k16,
}

impl Tile {
    /// (M, N, K).
    pub fn dims(self) -> (usize, usize, usize) {
        match self {
            Tile::M8n8k8 => (8, 8, 8),
            Tile::M16n16k16 => (16, 16, 16),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Tile::M8n8k8 => "m8n8k8",
            Tile::M16n16k16 => "m16n16k16",
        }
    }
    pub fn parse(s: &str) -> Option<Tile> {
        match s {
            "m8n8k8" => Some(Tile::M8n8k8),
            "m16n16k16" => Some(Tile::M16n16k16),
            _ => None,
        }
    }
}

/// `cmp` comparison. With `.f32`, the plain comparisons are ordered (false
/// when an operand is NaN) except `ne`, which is true for NaN as C's `!=`.
/// The `u` forms are unordered (true when an operand is NaN), `num` is true
/// when neither operand is NaN and `nan` when either is. The `u` forms,
/// `num` and `nan` are float-only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Equ,
    Neu,
    Ltu,
    Leu,
    Gtu,
    Geu,
    Num,
    Nan,
}

impl Cmp {
    pub fn parse(s: &str) -> Option<Cmp> {
        Some(match s {
            "eq" => Cmp::Eq,
            "ne" => Cmp::Ne,
            "lt" => Cmp::Lt,
            "le" => Cmp::Le,
            "gt" => Cmp::Gt,
            "ge" => Cmp::Ge,
            "equ" => Cmp::Equ,
            "neu" => Cmp::Neu,
            "ltu" => Cmp::Ltu,
            "leu" => Cmp::Leu,
            "gtu" => Cmp::Gtu,
            "geu" => Cmp::Geu,
            "num" => Cmp::Num,
            "nan" => Cmp::Nan,
            _ => return None,
        })
    }

    /// True for the comparisons that only exist for `.f32`.
    pub fn float_only(self) -> bool {
        matches!(self, Cmp::Equ | Cmp::Neu | Cmp::Ltu | Cmp::Leu | Cmp::Gtu | Cmp::Geu | Cmp::Num | Cmp::Nan)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Space {
    Global,
    Shared,
    Param,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AtomOp {
    Add,
    Min,
    Max,
    Exch,
    Cas,
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VoteMode {
    Any,
    All,
    Ballot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShflMode {
    Idx,
    Up,
    Down,
    Xor,
}

/// Rounding mode for `cvt` (float -> int and float -> float).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Rnd {
    /// No rounding modifier: float -> int truncates, float -> float is exact.
    None,
    /// Toward zero.
    Zero,
    /// Nearest, ties to even.
    Nearest,
    /// Toward -inf.
    Down,
    /// Toward +inf.
    Up,
}

/// Special (read-only) registers. The variants keep their historical names;
/// the assembler names (`%lid`, `%wgsize`, `%wgid`, `%nwg`, `%gid`, `%lane`,
/// `%sgid`, `%sgsize`, `%cuid`, `%clock`) are in [`Sreg::NAMES`], and the
/// older spellings (`%tid`, `%ntid`, `%ctaid`, `%nctaid`, `%laneid`,
/// `%warpid`, `%warpsize`, `%smid`) in [`Sreg::LEGACY_NAMES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sreg {
    /// `%lid.{x,y,z}`: the thread's index within its WG.
    Tid(u8),
    /// `%wgsize.{x,y,z}`: the WG size.
    Ntid(u8),
    /// `%wgid.{x,y,z}`: the WG's index within the grid.
    Ctaid(u8),
    /// `%nwg.{x,y,z}`: the grid size, in WGs.
    Nctaid(u8),
    /// `%lane`: the lane within the SG.
    LaneId,
    /// `%sgid`: the SG slot.
    WarpId,
    /// `%cuid`: the CU index.
    SmId,
    /// `%clock`: the current cycle (low 32 bits).
    Clock,
    /// `%sgsize`: the SG size.
    WarpSize,
    /// `%gid.{x,y,z}`: the global index, `%wgid * %wgsize + %lid` (wrapping
    /// at 32 bits). Read like any special register: one `mov`.
    Gid(u8),
}

impl Sreg {
    /// The primary names of the per-dimension special registers (written
    /// with `.x`, `.y` or `.z`) and of the others.
    pub const NAMES: [&'static str; 10] =
        ["lid", "wgsize", "wgid", "nwg", "gid", "lane", "sgid", "sgsize", "cuid", "clock"];
    /// Older spellings, accepted as aliases: (legacy, primary).
    pub const LEGACY_NAMES: [(&'static str, &'static str); 8] = [
        ("tid", "lid"),
        ("ntid", "wgsize"),
        ("ctaid", "wgid"),
        ("nctaid", "nwg"),
        ("laneid", "lane"),
        ("warpid", "sgid"),
        ("warpsize", "sgsize"),
        ("smid", "cuid"),
    ];

    pub fn parse(s: &str) -> Option<Sreg> {
        let dim = |c: &str| match c {
            "x" => Some(0u8),
            "y" => Some(1),
            "z" => Some(2),
            _ => None,
        };
        let s = s.strip_prefix('%')?;
        let primary = |n: &str| Sreg::LEGACY_NAMES.iter().find(|(l, _)| *l == n).map_or(n, |(_, p)| *p).to_string();
        if let Some((base, d)) = s.split_once('.') {
            let d = dim(d)?;
            return Some(match primary(base).as_str() {
                "lid" => Sreg::Tid(d),
                "wgsize" => Sreg::Ntid(d),
                "wgid" => Sreg::Ctaid(d),
                "nwg" => Sreg::Nctaid(d),
                "gid" => Sreg::Gid(d),
                _ => return None,
            });
        }
        Some(match primary(s).as_str() {
            "lane" => Sreg::LaneId,
            "sgid" => Sreg::WarpId,
            "cuid" => Sreg::SmId,
            "clock" => Sreg::Clock,
            "sgsize" => Sreg::WarpSize,
            _ => return None,
        })
    }
}

impl fmt::Display for Sreg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const D: [&str; 3] = ["x", "y", "z"];
        match self {
            Sreg::Tid(d) => write!(f, "%lid.{}", D[*d as usize]),
            Sreg::Ntid(d) => write!(f, "%wgsize.{}", D[*d as usize]),
            Sreg::Ctaid(d) => write!(f, "%wgid.{}", D[*d as usize]),
            Sreg::Nctaid(d) => write!(f, "%nwg.{}", D[*d as usize]),
            Sreg::Gid(d) => write!(f, "%gid.{}", D[*d as usize]),
            Sreg::LaneId => f.write_str("%lane"),
            Sreg::WarpId => f.write_str("%sgid"),
            Sreg::SmId => f.write_str("%cuid"),
            Sreg::Clock => f.write_str("%clock"),
            Sreg::WarpSize => f.write_str("%sgsize"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Opcode {
    Mov,
    Add,
    Sub,
    Mul,
    MulHi,
    Mad,
    Div,
    Rem,
    Neg,
    Abs,
    Min,
    Max,
    And,
    Or,
    Xor,
    Not,
    Shl,
    Shr,
    Setp(Cmp),
    Selp,
    Fma,
    Rcp,
    Sqrt,
    Rsqrt,
    Sin,
    Cos,
    Ex2,
    Lg2,
    Cvt,
    Ld(Space),
    St(Space),
    Atom(Space, AtomOp),
    Bra,
    Bar,
    Membar,
    Exit,
    Vote(VoteMode),
    Shfl(ShflMode),
    Nop,
    /// Population count.
    Popc,
    /// Count leading zeros.
    Clz,
    /// Bit reverse.
    Brev,
    /// Bit-field extract: `bfe d, a, pos, len`.
    Bfe,
    /// Bit-field insert: `bfi d, a, b, pos, len` (the low `len` bits of `a`
    /// into `b` at `pos`).
    Bfi,
    /// Byte permute: `perm d, a, b, sel`.
    Perm,
    /// Four-way 8-bit dot product with 32-bit accumulate: `dot4 d, a, b, c`.
    Dot4,
    /// SG-wide tile multiply-accumulate on the matrix unit.
    Tmac(Tile),
    /// Reduction to memory: an atomic without a result.
    Red(Space, AtomOp),
    /// Arrive at a WG barrier without waiting for it.
    BarArrive,
    /// SG-wide reduction (add, min or max) over the active lanes; every
    /// active lane receives the result.
    SgReduce(AtomOp),
    /// SG-wide prefix scan (add, min or max) over the active lanes in lane
    /// order; `true` for the exclusive form.
    SgScan(AtomOp, bool),
    /// WG-wide reduction (add, min or max) over the active lanes of every
    /// SG of the WG; every contributing lane receives the result. The SG
    /// waits until every live SG of its WG has arrived (as at `barrier.wait`).
    WgReduce(AtomOp),
    /// WG-wide prefix scan in work-item order; `true` for the exclusive form.
    WgScan(AtomOp, bool),
    /// WG-wide broadcast: `wgbcast d, a, id` gives every contributing lane
    /// the value `a` of the work-item with linear local id `id`.
    WgBcast,
    /// Grid-wide barrier of a cooperative launch (`grid.sync`).
    GridSync,
    /// SG-wide operation on a configured custom unit: `xop.<name>[.<func>]
    /// D, A[, B[, C]]`. `name` indexes the kernel's `xop_names`; `func`
    /// selects the unit's operation (0..=255).
    Xop {
        name: u8,
        func: u8,
    },
}

/// Execution resource an instruction is issued to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Unit {
    /// Integer/FP32 arithmetic pipeline.
    Alu,
    /// Special function unit: transcendentals, reciprocal, division.
    Sfu,
    /// Load/store unit (global, shared, atomics).
    Ldst,
    /// Control: branches, barriers, exit (no datapath).
    Ctrl,
    /// Matrix unit (tile multiply-accumulate).
    Matrix,
    /// A configured custom unit (`xop`).
    Custom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Operand {
    None,
    Reg(u8),
    Pred {
        idx: u8,
        neg: bool,
    },
    Imm(u32),
    Sreg(Sreg),
    /// Memory address `[base + off]`; `base == None` means absolute.
    Mem {
        base: Option<u8>,
        off: i32,
    },
    /// `n` consecutive registers from `base`: the elements of a vector
    /// load or store, or a matrix fragment. Written `{r4, r5, r6, r7}` or
    /// `{r4..r7}`.
    Vec {
        base: u8,
        n: u8,
    },
}

impl Operand {
    pub fn reg(&self) -> Option<u8> {
        match self {
            Operand::Reg(r) => Some(*r),
            Operand::Mem { base: Some(r), .. } => Some(*r),
            _ => None,
        }
    }
    /// Every register the operand names (a vector's elements included).
    pub fn regs(&self) -> impl Iterator<Item = u8> {
        let (b, n) = match *self {
            Operand::Reg(r) | Operand::Mem { base: Some(r), .. } => (r as u16, 1u16),
            Operand::Vec { base, n } => (base as u16, n as u16),
            _ => (0, 0),
        };
        (b..b + n).map(|r| r as u8)
    }
    pub fn pred(&self) -> Option<u8> {
        match self {
            Operand::Pred { idx, .. } => Some(*idx),
            _ => None,
        }
    }
}

impl fmt::Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Operand::None => Ok(()),
            Operand::Reg(r) => write!(f, "r{r}"),
            Operand::Pred { idx, neg } => write!(f, "{}p{idx}", if *neg { "!" } else { "" }),
            Operand::Imm(v) => {
                if (*v as i32) < 0 && (*v as i32) > -65536 {
                    write!(f, "{}", *v as i32)
                } else if *v < 4096 {
                    write!(f, "{v}")
                } else {
                    write!(f, "0x{v:x}")
                }
            }
            Operand::Sreg(s) => write!(f, "{s}"),
            Operand::Mem { base, off } => match (base, *off) {
                (Some(b), 0) => write!(f, "[r{b}]"),
                (Some(b), o) if o < 0 => write!(f, "[r{b}-{}]", -(o as i64)),
                (Some(b), o) => write!(f, "[r{b}+{o}]"),
                (None, o) => write!(f, "[{o}]"),
            },
            Operand::Vec { base, n } if *n <= 4 => {
                let regs: Vec<String> = (*base as u16..*base as u16 + *n as u16).map(|r| format!("r{r}")).collect();
                write!(f, "{{{}}}", regs.join(", "))
            }
            Operand::Vec { base, n } => write!(f, "{{r{base}..r{}}}", *base as u16 + *n as u16 - 1),
        }
    }
}

/// `Instr::flags`: a load with acquire semantics (`ld.acquire`).
pub const MEM_ACQUIRE: u8 = 1;
/// `Instr::flags`: a store with release semantics (`st.release`).
pub const MEM_RELEASE: u8 = 2;
/// `Instr::flags`: a load cached at the L2 only (`.cg`).
pub const MEM_L2_ONLY: u8 = 4;
/// `Instr::flags`: the memory scope of an ordering, a fence or an atomic
/// (two bits, see [`MemScope`]; 0 is the device scope).
pub const MEM_SCOPE_SHIFT: u8 = 3;
pub const MEM_SCOPE_MASK: u8 = 3 << MEM_SCOPE_SHIFT;
/// `Instr::flags`: sequentially consistent ordering (`.sc`; with
/// `MEM_ACQUIRE | MEM_RELEASE`).
pub const MEM_SC: u8 = 32;
/// `Instr::flags`: a barrier that is also a memory fence at its scope
/// (`barrier.wait.wg`, `barrier.wait.dev`, ...).
pub const MEM_FENCE: u8 = 64;

/// The set of threads an ordering, fence or atomic makes memory accesses
/// visible to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum MemScope {
    /// The threads of one SG.
    Sg,
    /// The threads of one WG (they share a CU and its L1).
    Wg,
    /// Every thread of the device.
    Dev,
    /// The device and the host.
    Sys,
}

impl MemScope {
    /// The scope stored in `Instr::flags`.
    pub fn of_flags(flags: u8) -> MemScope {
        match (flags & MEM_SCOPE_MASK) >> MEM_SCOPE_SHIFT {
            1 => MemScope::Sg,
            2 => MemScope::Wg,
            3 => MemScope::Sys,
            _ => MemScope::Dev,
        }
    }
    /// The scope as bits of `Instr::flags`.
    pub fn flags(self) -> u8 {
        (match self {
            MemScope::Dev => 0,
            MemScope::Sg => 1,
            MemScope::Wg => 2,
            MemScope::Sys => 3,
        }) << MEM_SCOPE_SHIFT
    }
    /// The assembler modifier.
    pub fn name(self) -> &'static str {
        match self {
            MemScope::Sg => "sg",
            MemScope::Wg => "wg",
            MemScope::Dev => "dev",
            MemScope::Sys => "sys",
        }
    }
    /// A modifier naming a scope (`.cta` and `.gl` are the older names of
    /// `.wg` and `.dev`).
    pub fn parse(s: &str) -> Option<MemScope> {
        Some(match s {
            "sg" => MemScope::Sg,
            "wg" | "cta" => MemScope::Wg,
            "dev" | "gl" => MemScope::Dev,
            "sys" => MemScope::Sys,
            _ => return None,
        })
    }
    /// Reaches beyond the CU: other CUs' accesses become visible only through
    /// the L2, so under the relaxed memory model an acquire at this scope
    /// invalidates the CU's L1 and a release waits for earlier accesses.
    #[inline]
    pub fn beyond_cu(self) -> bool {
        self >= MemScope::Dev
    }
}

pub const NO_PC: u32 = u32::MAX;

/// One decoded SIMT instruction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Instr {
    pub op: Opcode,
    /// Full mnemonic, including modifiers, in its primary spelling (e.g.
    /// `cmp.lt.s32`, also for a kernel written `setp.lt.s32`).
    pub mnemonic: String,
    pub ty: Ty,
    /// Source type for `cvt`.
    pub src_ty: Ty,
    pub rnd: Rnd,
    /// Guard predicate `@p` / `@!p`: (index, negated).
    pub guard: Option<(u8, bool)>,
    pub dst: Operand,
    pub srcs: [Operand; 4],
    /// Branch target (instruction index).
    pub target: u32,
    /// Reconvergence point (immediate post-dominator) of a conditional
    /// branch, or [`NO_PC`] if the paths only rejoin at kernel exit.
    pub reconv: u32,
    /// Source line number (1-based).
    pub line: u32,
    /// Memory-ordering and caching modifiers (`MEM_*`).
    #[serde(default)]
    pub flags: u8,
}

impl Instr {
    pub fn new(op: Opcode, mnemonic: &str, line: u32) -> Self {
        Instr {
            op,
            mnemonic: mnemonic.to_string(),
            ty: Ty::U32,
            src_ty: Ty::U32,
            rnd: Rnd::None,
            guard: None,
            dst: Operand::None,
            srcs: [Operand::None; 4],
            target: NO_PC,
            reconv: NO_PC,
            line,
            flags: 0,
        }
    }

    /// Memory scope of the instruction's ordering, fence or atomic.
    #[inline]
    pub fn scope(&self) -> MemScope {
        MemScope::of_flags(self.flags)
    }

    /// Has acquire semantics (`.acquire`, `.acq_rel`, `.sc`, or a fence
    /// that includes them).
    #[inline]
    pub fn acquires(&self) -> bool {
        self.flags & MEM_ACQUIRE != 0
    }

    /// Has release semantics.
    #[inline]
    pub fn releases(&self) -> bool {
        self.flags & MEM_RELEASE != 0
    }

    /// True for the WG collectives (`wgreduce`, `wgscan`, `wgbcast`).
    #[inline]
    pub fn is_wg_collective(&self) -> bool {
        matches!(self.op, Opcode::WgReduce(_) | Opcode::WgScan(..) | Opcode::WgBcast)
    }

    pub fn unit(&self) -> Unit {
        use Opcode::*;
        match self.op {
            Rcp | Sqrt | Rsqrt | Sin | Cos | Ex2 | Lg2 => Unit::Sfu,
            Div | Rem => Unit::Sfu,
            Ld(Space::Param) => Unit::Alu,
            Ld(_) | St(_) | Atom(..) | Red(..) => Unit::Ldst,
            Bra | Bar | BarArrive | Membar | Exit | Nop => Unit::Ctrl,
            WgReduce(_) | WgScan(..) | WgBcast | GridSync => Unit::Ctrl,
            Tmac(_) => Unit::Matrix,
            Xop { .. } => Unit::Custom,
            _ => Unit::Alu,
        }
    }

    /// True for a branch whose lanes may disagree (guarded `bra`).
    pub fn is_cond_branch(&self) -> bool {
        self.op == Opcode::Bra && self.guard.is_some()
    }

    /// Registers read (including address bases and vector elements).
    pub fn src_regs(&self) -> impl Iterator<Item = u8> + '_ {
        self.srcs.iter().flat_map(|o| o.regs())
    }

    /// Registers written (a vector destination's elements included).
    pub fn dst_regs(&self) -> impl Iterator<Item = u8> {
        self.dst.regs()
    }

    /// Predicates read (guard and predicate sources).
    pub fn src_preds(&self) -> impl Iterator<Item = u8> + '_ {
        self.guard.map(|g| g.0).into_iter().chain(self.srcs.iter().filter_map(|o| o.pred()))
    }

    pub fn dst_reg(&self) -> Option<u8> {
        match self.dst {
            Operand::Reg(r) => Some(r),
            _ => None,
        }
    }

    pub fn dst_pred(&self) -> Option<u8> {
        self.dst.pred()
    }

    /// Format the instruction as assembly; `label_of` maps a target PC to a name.
    pub fn format(&self, label_of: &dyn Fn(u32) -> String) -> String {
        let mut s = String::new();
        if let Some((p, neg)) = self.guard {
            s.push_str(&format!("@{}p{p} ", if neg { "!" } else { "" }));
        }
        s.push_str(&self.mnemonic);
        let mut ops: Vec<String> = Vec::new();
        if self.op == Opcode::Bra {
            ops.push(label_of(self.target));
        } else {
            if self.dst != Operand::None {
                ops.push(self.dst.to_string());
            }
            for o in &self.srcs {
                if *o != Operand::None {
                    ops.push(o.to_string());
                }
            }
        }
        if !ops.is_empty() {
            s.push(' ');
            s.push_str(&ops.join(", "));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pre-decoded instruction stays the same size (the custom-unit
    /// opcode fits in the existing layout).
    #[test]
    fn instr_size_guard() {
        assert_eq!(std::mem::size_of::<Opcode>(), 3);
        assert_eq!(std::mem::size_of::<Instr>(), 88);
    }
}
