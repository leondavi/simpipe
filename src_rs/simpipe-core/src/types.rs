//! Core types shared by every ISA frontend and every timing model.
//!
//! The contract between a functional frontend (RISC-V, x86-64, legacy gem5
//! trace, ...) and a timing model (in-order, out-of-order) is the
//! [`MicroOp`]: a fixed-size, allocation-free record describing exactly one
//! dynamic micro-operation on the *correct* execution path, including its
//! register dependencies, memory footprint and branch outcome.

use serde::{Deserialize, Serialize};
use std::fmt;

pub type Addr = u64;
pub type Cycle = u64;

/// Unified architectural register index.
///
/// Each frontend maps its register files into this flat space; timing models
/// only ever compare indices for equality, so the mapping is free-form as
/// long as it is below [`MAX_ARCH_REGS`].
pub type ArchReg = u16;
pub const REG_NONE: ArchReg = u16::MAX;
pub const MAX_ARCH_REGS: usize = 128;

/// Functional-unit class of a micro-op. Timing models map classes onto
/// functional-unit pools with configurable latency/throughput.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum OpClass {
    Nop = 0,
    IntAlu,
    IntMul,
    IntDiv,
    FpAdd,
    FpMul,
    FpFma,
    FpDiv,
    FpSqrt,
    FpCvt,
    FpMisc,
    SimdAlu,
    SimdMul,
    Load,
    Store,
    Atomic,
    Branch,
    Jump,
    System,
    Fence,
    /// Vector integer ALU, compare, mask and move operations (one micro-op
    /// per datapath beat; see the RISC-V vector unit).
    VecAlu,
    /// Vector integer multiply and multiply-add.
    VecMul,
    /// Vector floating-point arithmetic, conversions and compares.
    VecFp,
    /// Vector integer and floating-point divide and square root.
    VecDiv,
    /// Vector permutations: slides, gathers, compress, scalar moves.
    VecPerm,
    /// Software prefetch: accesses the cache, nothing waits for the data.
    Prefetch,
    /// Custom unit in slot 0..3 (RISC-V `cx`, see `crate::ext`).
    Custom0,
    Custom1,
    Custom2,
    Custom3,
}

impl OpClass {
    pub const COUNT: usize = 30;
    pub const ALL: [OpClass; Self::COUNT] = [
        OpClass::Nop,
        OpClass::IntAlu,
        OpClass::IntMul,
        OpClass::IntDiv,
        OpClass::FpAdd,
        OpClass::FpMul,
        OpClass::FpFma,
        OpClass::FpDiv,
        OpClass::FpSqrt,
        OpClass::FpCvt,
        OpClass::FpMisc,
        OpClass::SimdAlu,
        OpClass::SimdMul,
        OpClass::Load,
        OpClass::Store,
        OpClass::Atomic,
        OpClass::Branch,
        OpClass::Jump,
        OpClass::System,
        OpClass::Fence,
        OpClass::VecAlu,
        OpClass::VecMul,
        OpClass::VecFp,
        OpClass::VecDiv,
        OpClass::VecPerm,
        OpClass::Prefetch,
        OpClass::Custom0,
        OpClass::Custom1,
        OpClass::Custom2,
        OpClass::Custom3,
    ];
    #[inline]
    pub fn idx(self) -> usize {
        self as usize
    }
    pub fn name(self) -> &'static str {
        match self {
            OpClass::Nop => "nop",
            OpClass::IntAlu => "int_alu",
            OpClass::IntMul => "int_mul",
            OpClass::IntDiv => "int_div",
            OpClass::FpAdd => "fp_add",
            OpClass::FpMul => "fp_mul",
            OpClass::FpFma => "fp_fma",
            OpClass::FpDiv => "fp_div",
            OpClass::FpSqrt => "fp_sqrt",
            OpClass::FpCvt => "fp_cvt",
            OpClass::FpMisc => "fp_misc",
            OpClass::SimdAlu => "simd_alu",
            OpClass::SimdMul => "simd_mul",
            OpClass::Load => "load",
            OpClass::Store => "store",
            OpClass::Atomic => "atomic",
            OpClass::Branch => "branch",
            OpClass::Jump => "jump",
            OpClass::System => "system",
            OpClass::Fence => "fence",
            OpClass::VecAlu => "vec_alu",
            OpClass::VecMul => "vec_mul",
            OpClass::VecFp => "vec_fp",
            OpClass::VecDiv => "vec_div",
            OpClass::VecPerm => "vec_perm",
            OpClass::Prefetch => "prefetch",
            OpClass::Custom0 => "custom0",
            OpClass::Custom1 => "custom1",
            OpClass::Custom2 => "custom2",
            OpClass::Custom3 => "custom3",
        }
    }
    pub fn from_name(s: &str) -> Option<OpClass> {
        Self::ALL.iter().copied().find(|c| c.name() == s)
    }
    #[inline]
    pub fn is_mem(self) -> bool {
        matches!(self, OpClass::Load | OpClass::Store | OpClass::Atomic | OpClass::Prefetch)
    }
    /// Executes in the vector unit.
    #[inline]
    pub fn is_vector(self) -> bool {
        matches!(self, OpClass::VecAlu | OpClass::VecMul | OpClass::VecFp | OpClass::VecDiv | OpClass::VecPerm)
    }
    /// A custom-unit class (`Custom0..Custom3`).
    #[inline]
    pub fn is_custom(self) -> bool {
        self as u8 >= OpClass::Custom0 as u8
    }
    /// The custom class of slot `slot` (0..=3).
    #[inline]
    pub fn custom(slot: u8) -> OpClass {
        [OpClass::Custom0, OpClass::Custom1, OpClass::Custom2, OpClass::Custom3][slot as usize & 3]
    }
    #[inline]
    pub fn is_ctrl(self) -> bool {
        matches!(self, OpClass::Branch | OpClass::Jump)
    }
}

impl fmt::Display for OpClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Kind of control transfer, used by branch predictors (RAS, indirect).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum BranchKind {
    /// Conditional direct branch.
    Cond,
    /// Unconditional direct jump.
    Direct,
    /// Unconditional indirect jump (not a return).
    Indirect,
    /// Direct call (pushes return address).
    Call,
    /// Indirect call.
    IndirectCall,
    /// Function return (pops return address).
    Return,
    /// Coroutine swap (RISC-V `jalr` with distinct link registers in rd and
    /// rs1): pops the return address, then pushes a new one.
    ReturnCall,
}

impl BranchKind {
    #[inline]
    pub fn is_call(self) -> bool {
        matches!(self, BranchKind::Call | BranchKind::IndirectCall | BranchKind::ReturnCall)
    }
    #[inline]
    pub fn is_indirect(self) -> bool {
        matches!(self, BranchKind::Indirect | BranchKind::IndirectCall | BranchKind::Return | BranchKind::ReturnCall)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchInfo {
    pub kind: BranchKind,
    pub taken: bool,
    /// Actual next PC when taken.
    pub target: Addr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemInfo {
    pub addr: Addr,
    pub size: u8,
}

/// One dynamic micro-operation on the correct path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MicroOp {
    /// PC of the macro-instruction this micro-op belongs to.
    pub pc: Addr,
    /// Dynamic macro-instruction sequence number (per hardware thread).
    pub seq: u64,
    pub class: OpClass,
    /// Size in bytes of the macro-instruction (only meaningful on the first uop).
    pub inst_bytes: u8,
    /// Index of this uop within its macro-instruction.
    pub uop_idx: u8,
    /// True on the last uop of a macro-instruction.
    pub last_uop: bool,
    /// Serializing: must execute alone at the head of the ROB (CSR, ecall, fence).
    pub serialize: bool,
    pub srcs: [ArchReg; 3],
    pub dsts: [ArchReg; 2],
    pub mem: Option<MemInfo>,
    pub branch: Option<BranchInfo>,
}

impl Default for MicroOp {
    fn default() -> Self {
        MicroOp {
            pc: 0,
            seq: 0,
            class: OpClass::Nop,
            inst_bytes: 4,
            uop_idx: 0,
            last_uop: true,
            serialize: false,
            srcs: [REG_NONE; 3],
            dsts: [REG_NONE; 2],
            mem: None,
            branch: None,
        }
    }
}

impl MicroOp {
    #[inline]
    pub fn new(pc: Addr, class: OpClass) -> Self {
        MicroOp { pc, class, ..Default::default() }
    }
    #[inline]
    pub fn is_load(&self) -> bool {
        matches!(self.class, OpClass::Load | OpClass::Atomic)
    }
    #[inline]
    pub fn is_store(&self) -> bool {
        matches!(self.class, OpClass::Store | OpClass::Atomic)
    }
    #[inline]
    pub fn first_uop(&self) -> bool {
        self.uop_idx == 0
    }
    #[inline]
    pub fn src_iter(&self) -> impl Iterator<Item = ArchReg> + '_ {
        self.srcs.iter().copied().filter(|&r| r != REG_NONE)
    }
    #[inline]
    pub fn dst_iter(&self) -> impl Iterator<Item = ArchReg> + '_ {
        self.dsts.iter().copied().filter(|&r| r != REG_NONE)
    }
    #[inline]
    pub fn add_src(&mut self, r: ArchReg) {
        if r == REG_NONE {
            return;
        }
        for s in self.srcs.iter_mut() {
            if *s == r {
                return;
            }
            if *s == REG_NONE {
                *s = r;
                return;
            }
        }
    }
    #[inline]
    pub fn add_dst(&mut self, r: ArchReg) {
        if r == REG_NONE {
            return;
        }
        for d in self.dsts.iter_mut() {
            if *d == r {
                return;
            }
            if *d == REG_NONE {
                *d = r;
                return;
            }
        }
    }
    /// Next PC on the correct path after this macro-instruction.
    #[inline]
    pub fn next_pc(&self) -> Addr {
        match self.branch {
            Some(b) if b.taken => b.target,
            _ => self.pc.wrapping_add(self.inst_bytes as u64),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Hash)]
#[serde(rename_all = "lowercase")]
pub enum Isa {
    Riscv,
    X86,
    Simt,
    Trace,
}

impl Isa {
    pub fn name(self) -> &'static str {
        match self {
            Isa::Riscv => "riscv",
            Isa::X86 => "x86",
            Isa::Simt => "simt",
            Isa::Trace => "trace",
        }
    }

    /// Architectural (integer, floating-point, vector) registers the
    /// committed state holds, reserved out of the out-of-order core's
    /// physical register files: RISC-V x1..x31, f0..f31 and v0..v31; x86-64
    /// the 16 GPRs and RFLAGS, and 16 XMM registers.
    pub fn arch_regs(self) -> (u32, u32, u32) {
        match self {
            Isa::X86 => (17, 16, 0),
            Isa::Riscv => (31, 32, 32),
            Isa::Simt | Isa::Trace => (31, 32, 0),
        }
    }

    /// The ISA of a statistics `isa` name.
    pub fn from_name(name: &str) -> Option<Isa> {
        [Isa::Riscv, Isa::X86, Isa::Simt, Isa::Trace].into_iter().find(|i| i.name() == name)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum SimError {
    IllegalInstruction {
        pc: Addr,
        raw: u64,
    },
    Unsupported {
        pc: Addr,
        what: String,
    },
    MemoryFault {
        pc: Addr,
        addr: Addr,
    },
    /// The guest's memory would exceed `sim.max_guest_mem_mb` (`mb`).
    MemoryLimit {
        pc: Addr,
        mb: u64,
    },
    Load(String),
    Config(String),
    Asm(String),
    Other(String),
    /// A custom hardware unit (`crate::ext`) failed; `message` holds the
    /// component's own report (for Python, a traceback summary).
    Component {
        unit: String,
        pc: Addr,
        message: String,
    },
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimError::IllegalInstruction { pc, raw } => {
                write!(f, "illegal instruction 0x{raw:x} at pc 0x{pc:x}")
            }
            SimError::Unsupported { pc, what } => write!(f, "unsupported {what} at pc 0x{pc:x}"),
            SimError::MemoryFault { pc, addr } if crate::syscall::below_stack_limit(*addr) => write!(
                f,
                "memory fault: stack overflow: access to 0x{addr:x} at pc 0x{pc:x}, below the {} MiB stack limit (RLIMIT_STACK)",
                crate::syscall::STACK_SIZE >> 20
            ),
            SimError::MemoryFault { pc, addr } => {
                write!(f, "memory fault: access to unmapped address 0x{addr:x} at pc 0x{pc:x}")
            }
            SimError::MemoryLimit { pc, mb } => write!(
                f,
                "guest memory limit of {mb} MiB exceeded at pc 0x{pc:x}; raise it with -s sim.max_guest_mem_mb=N (0 = no limit)"
            ),
            SimError::Load(s) => write!(f, "load error: {s}"),
            SimError::Config(s) => write!(f, "config error: {s}"),
            SimError::Asm(s) => write!(f, "assembler error: {s}"),
            SimError::Other(s) => f.write_str(s),
            SimError::Component { unit, pc, message } => {
                write!(f, "custom unit `{unit}` failed at pc 0x{pc:x}: {message}")
            }
        }
    }
}

impl SimError {
    /// The pc of the instruction the error is about, when it names one.
    pub fn pc(&self) -> Option<Addr> {
        match self {
            SimError::IllegalInstruction { pc, .. }
            | SimError::Unsupported { pc, .. }
            | SimError::MemoryFault { pc, .. }
            | SimError::MemoryLimit { pc, .. }
            | SimError::Component { pc, .. } => Some(*pc),
            _ => None,
        }
    }
}

impl std::error::Error for SimError {}

// Size guards: these records sit on the hottest paths.
const _: () = assert!(std::mem::size_of::<MicroOp>() == 72);

pub type SimResult<T> = Result<T, SimError>;
