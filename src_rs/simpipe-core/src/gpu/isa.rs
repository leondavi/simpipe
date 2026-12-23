//! The Simpipe SIMT ISA: an open, PTX-flavoured instruction set for a
//! research/teaching GPU. Every thread owns 32-bit general registers
//! `r0..r255` and 1-bit predicates `p0..p7`; a warp executes one
//! instruction for all of its active lanes at a time.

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
}

impl Ty {
    pub fn bytes(self) -> u32 {
        match self {
            Ty::U8 | Ty::S8 => 1,
            Ty::U16 | Ty::S16 => 2,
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
            _ => return None,
        })
    }
    #[inline]
    pub fn is_signed(self) -> bool {
        matches!(self, Ty::S32 | Ty::S8 | Ty::S16)
    }
    #[inline]
    pub fn is_float(self) -> bool {
        self == Ty::F32
    }
}

/// `setp` comparison. With `.f32`, the plain comparisons are ordered (false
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

/// Special (read-only) registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sreg {
    Tid(u8),
    Ntid(u8),
    Ctaid(u8),
    Nctaid(u8),
    LaneId,
    WarpId,
    SmId,
    Clock,
    WarpSize,
}

impl Sreg {
    pub fn parse(s: &str) -> Option<Sreg> {
        let dim = |c: &str| match c {
            "x" => Some(0u8),
            "y" => Some(1),
            "z" => Some(2),
            _ => None,
        };
        let s = s.strip_prefix('%')?;
        if let Some((base, d)) = s.split_once('.') {
            let d = dim(d)?;
            return Some(match base {
                "tid" => Sreg::Tid(d),
                "ntid" => Sreg::Ntid(d),
                "ctaid" => Sreg::Ctaid(d),
                "nctaid" => Sreg::Nctaid(d),
                _ => return None,
            });
        }
        Some(match s {
            "laneid" => Sreg::LaneId,
            "warpid" => Sreg::WarpId,
            "smid" => Sreg::SmId,
            "clock" => Sreg::Clock,
            "warpsize" => Sreg::WarpSize,
            _ => return None,
        })
    }
}

impl fmt::Display for Sreg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const D: [&str; 3] = ["x", "y", "z"];
        match self {
            Sreg::Tid(d) => write!(f, "%tid.{}", D[*d as usize]),
            Sreg::Ntid(d) => write!(f, "%ntid.{}", D[*d as usize]),
            Sreg::Ctaid(d) => write!(f, "%ctaid.{}", D[*d as usize]),
            Sreg::Nctaid(d) => write!(f, "%nctaid.{}", D[*d as usize]),
            Sreg::LaneId => f.write_str("%laneid"),
            Sreg::WarpId => f.write_str("%warpid"),
            Sreg::SmId => f.write_str("%smid"),
            Sreg::Clock => f.write_str("%clock"),
            Sreg::WarpSize => f.write_str("%warpsize"),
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
}

impl Operand {
    pub fn reg(&self) -> Option<u8> {
        match self {
            Operand::Reg(r) => Some(*r),
            Operand::Mem { base: Some(r), .. } => Some(*r),
            _ => None,
        }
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
        }
    }
}

pub const NO_PC: u32 = u32::MAX;

/// One decoded SIMT instruction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Instr {
    pub op: Opcode,
    /// Full mnemonic as written, including modifiers (e.g. `setp.lt.s32`).
    pub mnemonic: String,
    pub ty: Ty,
    /// Source type for `cvt`.
    pub src_ty: Ty,
    pub rnd: Rnd,
    /// Guard predicate `@p` / `@!p`: (index, negated).
    pub guard: Option<(u8, bool)>,
    pub dst: Operand,
    pub srcs: [Operand; 3],
    /// Branch target (instruction index).
    pub target: u32,
    /// Reconvergence point (immediate post-dominator) of a conditional
    /// branch, or [`NO_PC`] if the paths only rejoin at kernel exit.
    pub reconv: u32,
    /// Source line number (1-based).
    pub line: u32,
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
            srcs: [Operand::None; 3],
            target: NO_PC,
            reconv: NO_PC,
            line,
        }
    }

    pub fn unit(&self) -> Unit {
        use Opcode::*;
        match self.op {
            Rcp | Sqrt | Rsqrt | Sin | Cos | Ex2 | Lg2 => Unit::Sfu,
            Div | Rem => Unit::Sfu,
            Ld(Space::Param) => Unit::Alu,
            Ld(_) | St(_) | Atom(..) => Unit::Ldst,
            Bra | Bar | Membar | Exit | Nop => Unit::Ctrl,
            _ => Unit::Alu,
        }
    }

    /// True for a branch whose lanes may disagree (guarded `bra`).
    pub fn is_cond_branch(&self) -> bool {
        self.op == Opcode::Bra && self.guard.is_some()
    }

    /// Registers read (including address bases).
    pub fn src_regs(&self) -> impl Iterator<Item = u8> + '_ {
        self.srcs.iter().filter_map(|o| o.reg())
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
