//! SPIR-V to SIMT translator for OpenCL kernels.
//!
//! The translator reads a SPIR-V module (as produced by clang for OpenCL C),
//! lowers one kernel entry point to SIMT assembly text and returns it. The
//! text is then assembled by the normal [`super::asm`] assembler, so the
//! reconvergence analysis, listings and every timing feature apply exactly
//! as for hand-written `.simt` kernels.
//!
//! Pipeline:
//! 1. parse the module (types, constants, variables, functions);
//! 2. lower the kernel's basic blocks to an IR over virtual registers
//!    (SSA values; vectors are split into components; `OpPhi` becomes
//!    copies on the incoming edges);
//! 3. compute liveness and allocate physical registers with linear scan,
//!    so the register count (and therefore occupancy) stays realistic;
//! 4. print SIMT assembly with one label per basic block.
//!
//! Supported subset: see `examples/gpu/opencl/README.md`. Notable limits:
//! the device address space is 32-bit, so 64-bit integers (sizes, indices)
//! are computed on their low 32 bits; `double`, images, generic pointers,
//! private arrays and non-inlined function calls are rejected with a clear
//! message.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use crate::types::{SimError, SimResult};

fn err(msg: impl Into<String>) -> SimError {
    SimError::Asm(format!("SPIR-V: {}", msg.into()))
}

// ------------------------------------------------------------- opcodes
mod op {
    pub const UNDEF: u16 = 1;
    pub const NAME: u16 = 5;
    pub const LINE: u16 = 8;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const ENTRY_POINT: u16 = 15;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const CONSTANT_NULL: u16 = 46;
    pub const SPEC_CONSTANT_TRUE: u16 = 48;
    pub const SPEC_CONSTANT_FALSE: u16 = 49;
    pub const SPEC_CONSTANT: u16 = 50;
    pub const SPEC_CONSTANT_COMPOSITE: u16 = 51;
    pub const SPEC_CONSTANT_OP: u16 = 52;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const FUNCTION_CALL: u16 = 57;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
    pub const PTR_ACCESS_CHAIN: u16 = 67;
    pub const IN_BOUNDS_PTR_ACCESS_CHAIN: u16 = 70;
    pub const DECORATE: u16 = 71;
    pub const VECTOR_EXTRACT_DYNAMIC: u16 = 77;
    pub const VECTOR_SHUFFLE: u16 = 79;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const COMPOSITE_INSERT: u16 = 82;
    pub const COPY_OBJECT: u16 = 83;
    pub const CONVERT_F_TO_U: u16 = 109;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const CONVERT_U_TO_F: u16 = 112;
    pub const U_CONVERT: u16 = 113;
    pub const S_CONVERT: u16 = 114;
    pub const F_CONVERT: u16 = 115;
    pub const CONVERT_PTR_TO_U: u16 = 117;
    pub const SAT_CONVERT_S_TO_U: u16 = 118;
    pub const SAT_CONVERT_U_TO_S: u16 = 119;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const PTR_CAST_TO_GENERIC: u16 = 121;
    pub const GENERIC_CAST_TO_PTR: u16 = 122;
    pub const GENERIC_CAST_TO_PTR_EXPLICIT: u16 = 123;
    pub const BITCAST: u16 = 124;
    pub const S_NEGATE: u16 = 126;
    pub const F_NEGATE: u16 = 127;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const F_SUB: u16 = 131;
    pub const I_MUL: u16 = 132;
    pub const F_MUL: u16 = 133;
    pub const U_DIV: u16 = 134;
    pub const S_DIV: u16 = 135;
    pub const F_DIV: u16 = 136;
    pub const U_MOD: u16 = 137;
    pub const S_REM: u16 = 138;
    pub const S_MOD: u16 = 139;
    pub const F_REM: u16 = 140;
    pub const F_MOD: u16 = 141;
    pub const VECTOR_TIMES_SCALAR: u16 = 142;
    pub const IS_NAN: u16 = 156;
    pub const ORDERED: u16 = 162;
    pub const UNORDERED: u16 = 163;
    pub const LOGICAL_EQUAL: u16 = 164;
    pub const LOGICAL_OR: u16 = 166;
    pub const LOGICAL_AND: u16 = 167;
    pub const LOGICAL_NOT: u16 = 168;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const MEMORY_BARRIER: u16 = 225;
    pub const ATOMIC_LOAD: u16 = 227;
    pub const ATOMIC_STORE: u16 = 228;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const ATOMIC_COMPARE_EXCHANGE_WEAK: u16 = 231;
    pub const ATOMIC_I_INCREMENT: u16 = 232;
    pub const ATOMIC_I_DECREMENT: u16 = 233;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const ATOMIC_I_SUB: u16 = 235;
    pub const ATOMIC_S_MIN: u16 = 236;
    pub const ATOMIC_U_MIN: u16 = 237;
    pub const ATOMIC_S_MAX: u16 = 238;
    pub const ATOMIC_U_MAX: u16 = 239;
    pub const ATOMIC_AND: u16 = 240;
    pub const ATOMIC_OR: u16 = 241;
    pub const ATOMIC_XOR: u16 = 242;
    pub const PHI: u16 = 245;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const SWITCH: u16 = 251;
    pub const KILL: u16 = 252;
    pub const RETURN: u16 = 253;
    pub const RETURN_VALUE: u16 = 254;
    pub const UNREACHABLE: u16 = 255;
    pub const LIFETIME_START: u16 = 256;
    pub const LIFETIME_STOP: u16 = 257;
    pub const GROUP_ALL: u16 = 261;
    pub const GROUP_ANY: u16 = 262;
    pub const GROUP_BROADCAST: u16 = 263;
    pub const GROUP_I_ADD: u16 = 264;
    pub const GROUP_F_ADD: u16 = 265;
    pub const GROUP_F_MIN: u16 = 266;
    pub const GROUP_U_MIN: u16 = 267;
    pub const GROUP_S_MIN: u16 = 268;
    pub const GROUP_F_MAX: u16 = 269;
    pub const GROUP_U_MAX: u16 = 270;
    pub const GROUP_S_MAX: u16 = 271;
    pub const NO_LINE: u16 = 317;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    pub const GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
    pub const GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
    pub const GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
    pub const ATOMIC_F_ADD_EXT: u16 = 6035;
}

/// Opcodes in function bodies that have no result type / result id.
fn no_result(o: u16) -> bool {
    matches!(
        o,
        op::STORE
            | op::BRANCH
            | op::BRANCH_CONDITIONAL
            | op::SWITCH
            | op::RETURN
            | op::RETURN_VALUE
            | op::UNREACHABLE
            | op::KILL
            | op::CONTROL_BARRIER
            | op::MEMORY_BARRIER
            | op::LINE
            | op::NO_LINE
            | op::SELECTION_MERGE
            | op::LOOP_MERGE
            | op::ATOMIC_STORE
            | op::LIFETIME_START
            | op::LIFETIME_STOP
            | 63
            | 64
    )
}

fn op_name(o: u16) -> String {
    let n = match o {
        op::UNDEF => "OpUndef",
        op::EXT_INST => "OpExtInst",
        op::FUNCTION_CALL => "OpFunctionCall",
        op::VARIABLE => "OpVariable",
        op::LOAD => "OpLoad",
        op::STORE => "OpStore",
        op::VECTOR_EXTRACT_DYNAMIC => "OpVectorExtractDynamic",
        op::S_MOD => "OpSMod",
        op::F_REM => "OpFRem",
        op::F_MOD => "OpFMod",
        op::F_CONVERT => "OpFConvert",
        63 => "OpCopyMemory",
        64 => "OpCopyMemorySized",
        _ => "",
    };
    if n.is_empty() {
        format!("opcode {o}")
    } else {
        n.to_string()
    }
}

// --------------------------------------------------------------- module
#[derive(Clone, Debug)]
enum Type {
    Void,
    Bool,
    Int(u32),
    Float(u32),
    Vector(u32, u32),
    Array(u32, u32),
    Struct(Vec<u32>),
    /// (storage class, pointee type)
    Pointer(u32, u32),
    Function,
    Other,
}

const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_CROSS_WORKGROUP: u32 = 5;
const SC_FUNCTION: u32 = 7;
const SC_GENERIC: u32 = 8;

const DEC_BUILTIN: u32 = 11;
const DEC_SATURATED_CONVERSION: u32 = 28;
const DEC_FP_ROUNDING_MODE: u32 = 39;

const BI_NUM_WORKGROUPS: u32 = 24;
const BI_WORKGROUP_SIZE: u32 = 25;
const BI_WORKGROUP_ID: u32 = 26;
const BI_LOCAL_INVOCATION_ID: u32 = 27;
const BI_GLOBAL_INVOCATION_ID: u32 = 28;
const BI_LOCAL_INVOCATION_INDEX: u32 = 29;
const BI_GLOBAL_SIZE: u32 = 31;
const BI_ENQUEUED_WORKGROUP_SIZE: u32 = 32;
const BI_GLOBAL_OFFSET: u32 = 33;
const BI_SUBGROUP_SIZE: u32 = 36;
const BI_SUBGROUP_MAX_SIZE: u32 = 37;
const BI_NUM_SUBGROUPS: u32 = 38;
const BI_NUM_ENQUEUED_SUBGROUPS: u32 = 39;
const BI_SUBGROUP_ID: u32 = 40;
const BI_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
/// Not a SPIR-V built-in: the work-group's linear size, cached with them.
const BI_LOCAL_LINEAR_SIZE: u32 = u32::MAX;

/// SPIR-V execution / memory scope of a sub-group.
const SCOPE_SUBGROUP: u64 = 3;
/// SPIR-V execution scope of a work-group.
const SCOPE_WORKGROUP: u64 = 2;
/// Memory semantics bit: order global (cross-work-group) memory.
const SEM_CROSS_WORKGROUP_MEMORY: u64 = 0x200;
/// OpenCL `CLK_GLOBAL_MEM_FENCE`.
const CLK_GLOBAL_MEM_FENCE: u64 = 0x02;

#[derive(Clone, Debug)]
enum Const {
    Scalar(u64),
    Bool(bool),
    Composite(Vec<u32>),
    Null,
}

#[derive(Clone, Debug)]
struct Inst {
    op: u16,
    w: Vec<u32>,
    line: Option<u32>,
}

#[derive(Clone, Debug, Default)]
struct Func {
    params: Vec<(u32, u32)>,
    blocks: Vec<(u32, Vec<Inst>)>,
}

#[derive(Default)]
struct Module {
    names: HashMap<u32, String>,
    builtins: HashMap<u32, u32>,
    types: HashMap<u32, Type>,
    consts: HashMap<u32, Const>,
    /// Module-scope variables: id -> pointer type.
    gvars: HashMap<u32, u32>,
    /// Result type of every result id.
    rtypes: HashMap<u32, u32>,
    funcs: HashMap<u32, Func>,
    entries: Vec<(u32, String)>,
    ext_ocl: HashSet<u32>,
    undefs: HashSet<u32>,
    /// Results decorated SaturatedConversion (`convert_T_sat`).
    sat: HashSet<u32>,
    /// FPRoundingMode decorations (`convert_T_rte` ...): id -> mode.
    fprm: HashMap<u32, u32>,
}

fn read_string(words: &[u32]) -> (String, usize) {
    let mut bytes = Vec::new();
    for (i, w) in words.iter().enumerate() {
        for k in 0..4 {
            let b = (w >> (8 * k)) as u8;
            if b == 0 {
                return (String::from_utf8_lossy(&bytes).into_owned(), i + 1);
            }
            bytes.push(b);
        }
    }
    (String::from_utf8_lossy(&bytes).into_owned(), words.len())
}

/// Evaluate an OpSpecConstantOp at load time. `None` means the result is
/// undefined (an operand is OpUndef, so any value is correct).
fn fold_spec_op(m: &Module, rty: u32, opc: u16, args: &[u32]) -> SimResult<Option<Const>> {
    const NOT: u16 = 200;
    let unsupported = || err(format!("OpSpecConstantOp {} is not supported", op_name(opc)));
    if args.is_empty() {
        return Err(unsupported());
    }
    if args.iter().any(|a| m.undefs.contains(a)) {
        return Ok(None);
    }
    if opc == op::BITCAST {
        // Same size, same bits.
        return m.consts.get(&args[0]).cloned().map(Some).ok_or_else(unsupported);
    }
    let width = |t: u32| match m.types.get(&t) {
        Some(Type::Int(w)) => Some(*w),
        _ => None,
    };
    let scalar = |id: u32| match m.consts.get(&id) {
        Some(Const::Scalar(v)) => Some(*v),
        Some(Const::Null) => Some(0),
        _ => None,
    };
    let sext = |v: u64, w: u32| if w >= 64 { v as i64 } else { ((v << (64 - w)) as i64) >> (64 - w) };
    let Some(rw) = width(rty) else { return Err(unsupported()) };
    let mask = if rw >= 64 { u64::MAX } else { (1u64 << rw) - 1 };
    let a = scalar(args[0]).ok_or_else(unsupported)?;
    let v = match opc {
        op::U_CONVERT => a,
        op::S_CONVERT => {
            let aw = m.rtypes.get(&args[0]).and_then(|t| width(*t)).ok_or_else(unsupported)?;
            sext(a, aw) as u64
        }
        op::S_NEGATE => a.wrapping_neg(),
        NOT => !a,
        _ => {
            let b = args.get(1).and_then(|&b| scalar(b)).ok_or_else(unsupported)?;
            let (sa, sb) = (sext(a & mask, rw), sext(b & mask, rw));
            let sh = (b & mask) as u32;
            match opc {
                op::I_ADD => a.wrapping_add(b),
                op::I_SUB => a.wrapping_sub(b),
                op::I_MUL => a.wrapping_mul(b),
                op::U_DIV | op::U_MOD | op::S_DIV | op::S_REM if b & mask == 0 => {
                    return Err(err("OpSpecConstantOp divides by zero"));
                }
                op::U_DIV => (a & mask) / (b & mask),
                op::U_MOD => (a & mask) % (b & mask),
                op::S_DIV => sa.wrapping_div(sb) as u64,
                op::S_REM => sa.wrapping_rem(sb) as u64,
                op::SHIFT_LEFT_LOGICAL if sh < rw => a << sh,
                op::SHIFT_RIGHT_LOGICAL if sh < rw => (a & mask) >> sh,
                op::SHIFT_RIGHT_ARITHMETIC if sh < rw => (sa >> sh) as u64,
                // Shifting by the width or more is undefined.
                op::SHIFT_LEFT_LOGICAL | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_RIGHT_ARITHMETIC => return Ok(None),
                op::BITWISE_OR => a | b,
                op::BITWISE_XOR => a ^ b,
                op::BITWISE_AND => a & b,
                _ => return Err(unsupported()),
            }
        }
    };
    Ok(Some(Const::Scalar(v & mask)))
}

fn parse(bytes: &[u8]) -> SimResult<Module> {
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return Err(err("not a SPIR-V module (bad size)"));
    }
    let mut words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    if words[0] == 0x0302_2307 {
        for w in words.iter_mut() {
            *w = w.swap_bytes();
        }
    }
    if words[0] != 0x0723_0203 {
        return Err(err("not a SPIR-V module (bad magic number)"));
    }
    let mut m = Module::default();
    let mut i = 5;
    let mut cur_fn: Option<(u32, Func)> = None;
    let mut line: Option<u32> = None;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let o = (words[i] & 0xffff) as u16;
        if wc == 0 || i + wc > words.len() {
            return Err(err("truncated instruction stream"));
        }
        let w = &words[i + 1..i + wc];
        i += wc;
        match o {
            op::NAME => {
                m.names.insert(w[0], read_string(&w[1..]).0);
            }
            op::LINE => line = Some(w[1]),
            op::NO_LINE => line = None,
            op::EXT_INST_IMPORT => {
                if read_string(&w[1..]).0 == "OpenCL.std" {
                    m.ext_ocl.insert(w[0]);
                }
            }
            op::ENTRY_POINT => {
                let (name, _) = read_string(&w[2..]);
                m.entries.push((w[1], name));
            }
            op::DECORATE => {
                if w.len() >= 3 && w[1] == DEC_BUILTIN {
                    m.builtins.insert(w[0], w[2]);
                }
                if w.len() >= 2 && w[1] == DEC_SATURATED_CONVERSION {
                    m.sat.insert(w[0]);
                }
                if w.len() >= 3 && w[1] == DEC_FP_ROUNDING_MODE {
                    m.fprm.insert(w[0], w[2]);
                }
            }
            op::TYPE_VOID => {
                m.types.insert(w[0], Type::Void);
            }
            op::TYPE_BOOL => {
                m.types.insert(w[0], Type::Bool);
            }
            op::TYPE_INT => {
                m.types.insert(w[0], Type::Int(w[1]));
            }
            op::TYPE_FLOAT => {
                m.types.insert(w[0], Type::Float(w[1]));
            }
            op::TYPE_VECTOR => {
                m.types.insert(w[0], Type::Vector(w[1], w[2]));
            }
            op::TYPE_ARRAY => {
                m.types.insert(w[0], Type::Array(w[1], w[2]));
            }
            op::TYPE_STRUCT => {
                m.types.insert(w[0], Type::Struct(w[1..].to_vec()));
            }
            op::TYPE_POINTER => {
                m.types.insert(w[0], Type::Pointer(w[1], w[2]));
            }
            op::TYPE_FUNCTION => {
                m.types.insert(w[0], Type::Function);
            }
            24..=27 | 29 | 31 | 34..=39 => {
                m.types.insert(w[0], Type::Other);
            }
            op::CONSTANT_TRUE | op::CONSTANT_FALSE | op::SPEC_CONSTANT_TRUE | op::SPEC_CONSTANT_FALSE => {
                m.rtypes.insert(w[1], w[0]);
                m.consts.insert(w[1], Const::Bool(o == op::CONSTANT_TRUE || o == op::SPEC_CONSTANT_TRUE));
            }
            // OpenCL has no specialization, so spec constants take their
            // default values. Newer clangs emit OpSpecConstantOp for constant
            // expressions they leave unfolded (such as a bitcast of undef).
            op::SPEC_CONSTANT_OP => {
                m.rtypes.insert(w[1], w[0]);
                match fold_spec_op(&m, w[0], w[2] as u16, &w[3..])? {
                    Some(c) => {
                        m.consts.insert(w[1], c);
                    }
                    None => {
                        m.undefs.insert(w[1]);
                    }
                }
            }
            op::CONSTANT | op::SPEC_CONSTANT => {
                m.rtypes.insert(w[1], w[0]);
                let lo = w[2] as u64;
                let hi = w.get(3).copied().unwrap_or(0) as u64;
                m.consts.insert(w[1], Const::Scalar(lo | (hi << 32)));
            }
            op::CONSTANT_COMPOSITE | op::SPEC_CONSTANT_COMPOSITE => {
                m.rtypes.insert(w[1], w[0]);
                m.consts.insert(w[1], Const::Composite(w[2..].to_vec()));
            }
            op::CONSTANT_NULL => {
                m.rtypes.insert(w[1], w[0]);
                m.consts.insert(w[1], Const::Null);
            }
            op::FUNCTION => {
                m.rtypes.insert(w[1], w[0]);
                cur_fn = Some((w[1], Func::default()));
            }
            op::FUNCTION_PARAMETER => {
                m.rtypes.insert(w[1], w[0]);
                if let Some((_, f)) = cur_fn.as_mut() {
                    f.params.push((w[1], w[0]));
                }
            }
            op::FUNCTION_END => {
                if let Some((id, f)) = cur_fn.take() {
                    m.funcs.insert(id, f);
                }
            }
            op::LABEL => {
                if let Some((_, f)) = cur_fn.as_mut() {
                    f.blocks.push((w[0], Vec::new()));
                }
            }
            op::VARIABLE if cur_fn.is_none() => {
                m.rtypes.insert(w[1], w[0]);
                m.gvars.insert(w[1], w[0]);
            }
            op::UNDEF if cur_fn.is_none() => {
                m.rtypes.insert(w[1], w[0]);
                m.undefs.insert(w[1]);
            }
            _ => {
                if let Some((_, f)) = cur_fn.as_mut() {
                    if !no_result(o) && w.len() >= 2 {
                        m.rtypes.insert(w[1], w[0]);
                    }
                    if let Some((_, b)) = f.blocks.last_mut() {
                        b.push(Inst { op: o, w: w.to_vec(), line });
                    }
                }
            }
        }
    }
    Ok(m)
}

/// Names of the kernel entry points of a SPIR-V module.
pub fn entry_points(bytes: &[u8]) -> SimResult<Vec<String>> {
    Ok(parse(bytes)?.entries.into_iter().map(|e| e.1).collect())
}

// ------------------------------------------------------------------- IR
#[derive(Clone, Debug, PartialEq)]
enum Opnd {
    V(u32),
    Imm(u32),
    S(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Space {
    Global,
    Shared,
}

#[derive(Clone, Debug)]
enum Val {
    /// Scalar (one component) or vector components.
    C(Vec<Opnd>),
    /// Pointer: base + byte offset in a state space.
    Addr(Opnd, i32, Space),
    /// 64-bit value equal to low32(v) << c, with c >= 32.
    Shl64(Opnd, u32),
    /// A loaded built-in vector (work-item id, sizes...).
    Builtin(u32),
    /// The exact 64-bit product of two 32-bit values `a * b` (sign- or
    /// zero-extended). A right shift by a constant reads the high half
    /// (`mul.hi`); every other use takes the low half (`mul.lo`).
    Wide { a: Opnd, b: Opnd, signed: bool },
    /// A comparison emitted at its single use (`setp` into p7); the flag
    /// negates the result (ordered "not equal" is the negation of `equ`).
    Cmp(String, Opnd, Opnd, bool),
}

#[derive(Clone, Debug)]
enum Arg {
    D(u32),
    U(Opnd),
    M(Opnd, i32),
    R(String),
}

#[derive(Clone, Debug)]
struct Ins {
    op: String,
    args: Vec<Arg>,
    guard: Option<String>,
}

#[derive(Clone, Debug)]
enum Term {
    None,
    Br(u32),
    /// `pre` computes p7; branch to `t` when p7 is true.
    Cond {
        pre: Vec<Ins>,
        t: u32,
        f: u32,
    },
    Switch {
        sel: Opnd,
        cases: Vec<(u32, u32)>,
        default: u32,
    },
    Exit,
}

#[derive(Clone, Debug)]
struct Bb {
    label: u32,
    insts: Vec<Ins>,
    term: Term,
    /// (destination vreg, incoming (pred label, source))
    phis: Vec<(u32, Vec<(u32, Opnd)>)>,
}

impl Term {
    fn succs(&self) -> Vec<u32> {
        match self {
            Term::Br(t) => vec![*t],
            Term::Cond { t, f, .. } => {
                if t == f {
                    vec![*t]
                } else {
                    vec![*t, *f]
                }
            }
            Term::Switch { cases, default, .. } => {
                let mut v = vec![*default];
                for (_, l) in cases {
                    if !v.contains(l) {
                        v.push(*l);
                    }
                }
                v
            }
            _ => vec![],
        }
    }
}

fn ins(op: impl Into<String>, args: Vec<Arg>) -> Ins {
    Ins { op: op.into(), args, guard: None }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Sk {
    I(u32),
    F,
    B,
    P,
}

const P7: &str = "p7";

/// (block index, destination vregs per component, incoming (value id, pred label))
type PendingPhi = (usize, Vec<u32>, Vec<(u32, u32)>);

struct Tr<'m> {
    m: &'m Module,
    vals: HashMap<u32, Val>,
    nv: u32,
    blocks: Vec<Bb>,
    bidx: HashMap<u32, usize>,
    cur: usize,
    entry_extra: Vec<Ins>,
    builtin_cache: HashMap<(u32, u32), u32>,
    shared_off: HashMap<u32, u32>,
    shared_size: u32,
    /// 64-bit values known to be the extension of their low 32 bits:
    /// id -> sign-extended (true) or zero-extended (false).
    ext64: HashMap<u32, bool>,
    /// id -> uses (block label, opcode, word position)
    uses: HashMap<u32, Vec<(u32, u16, usize)>>,
    pending_phis: Vec<PendingPhi>,
    line: Option<u32>,
    params_desc: Vec<String>,
}

impl<'m> Tr<'m> {
    fn e(&self, msg: impl Into<String>) -> SimError {
        match self.line {
            Some(l) => err(format!("{} (source line {l})", msg.into())),
            None => err(msg),
        }
    }

    fn ty(&self, t: u32) -> SimResult<&Type> {
        self.m.types.get(&t).ok_or_else(|| err(format!("unknown type %{t}")))
    }

    fn rty(&self, id: u32) -> SimResult<u32> {
        self.m.rtypes.get(&id).copied().ok_or_else(|| err(format!("value %{id} has no type")))
    }

    /// Scalar kind of a scalar/vector type.
    fn sk(&self, t: u32) -> SimResult<Sk> {
        Ok(match self.ty(t)? {
            Type::Bool => Sk::B,
            Type::Int(w) => Sk::I(*w),
            Type::Float(32) => Sk::F,
            Type::Float(w) => {
                return Err(
                    self.e(format!("{w}-bit floating point is not supported (only float); double needs cl_khr_fp64"))
                )
            }
            Type::Vector(e, _) => return self.sk(*e),
            Type::Pointer(..) => Sk::P,
            other => return Err(self.e(format!("unsupported value type {other:?}"))),
        })
    }

    fn ncomp(&self, t: u32) -> SimResult<usize> {
        Ok(match self.ty(t)? {
            Type::Vector(_, n) => *n as usize,
            _ => 1,
        })
    }

    fn space_of_ptr_type(&self, t: u32) -> SimResult<Space> {
        match self.ty(t)? {
            Type::Pointer(SC_CROSS_WORKGROUP, _) => Ok(Space::Global),
            Type::Pointer(SC_WORKGROUP, _) => Ok(Space::Shared),
            Type::Pointer(SC_FUNCTION, _) => {
                Err(self.e("private (per-work-item) arrays are not supported; use __local memory or registers"))
            }
            Type::Pointer(SC_GENERIC, _) => {
                Err(self.e("generic address space pointers are not supported; use __global or __local"))
            }
            Type::Pointer(SC_UNIFORM_CONSTANT, _) => {
                Err(self.e("__constant program-scope data is not supported; pass it as a __global buffer"))
            }
            Type::Pointer(sc, _) => Err(self.e(format!("unsupported pointer storage class {sc}"))),
            _ => Err(self.e("expected a pointer type")),
        }
    }

    fn size_of(&self, t: u32) -> SimResult<u32> {
        Ok(match self.ty(t)? {
            Type::Bool => 1,
            Type::Int(w) | Type::Float(w) => (*w).div_ceil(8),
            Type::Vector(e, n) => self.size_of(*e)? * if *n == 3 { 4 } else { *n },
            Type::Array(e, len) => {
                let n = match self.m.consts.get(len) {
                    Some(Const::Scalar(v)) => *v as u32,
                    _ => return Err(err("array length is not a constant")),
                };
                self.size_of(*e)? * n
            }
            Type::Struct(ms) => {
                let mut off: u32 = 0;
                let mut al: u32 = 1;
                for mt in ms.clone() {
                    let a = self.align_of(mt)?;
                    al = al.max(a);
                    off = off.div_ceil(a) * a + self.size_of(mt)?;
                }
                off.div_ceil(al) * al
            }
            Type::Pointer(..) => 8,
            _ => return Err(err("type has no size")),
        })
    }

    fn align_of(&self, t: u32) -> SimResult<u32> {
        Ok(match self.ty(t)? {
            Type::Array(e, _) => self.align_of(*e)?,
            Type::Struct(ms) => {
                let mut a = 1;
                for mt in ms.clone() {
                    a = a.max(self.align_of(mt)?);
                }
                a
            }
            _ => self.size_of(t)?.max(1),
        })
    }

    fn struct_member_offset(&self, ms: &[u32], k: usize) -> SimResult<u32> {
        let mut off: u32 = 0;
        for (i, mt) in ms.iter().enumerate() {
            let a = self.align_of(*mt)?;
            off = off.div_ceil(a) * a;
            if i == k {
                return Ok(off);
            }
            off += self.size_of(*mt)?;
        }
        Err(err("struct member index out of range"))
    }

    fn nv(&mut self) -> u32 {
        self.nv += 1;
        self.nv - 1
    }

    fn emit(&mut self, i: Ins) {
        let c = self.cur;
        self.blocks[c].insts.push(i);
    }

    fn const_u64(&self, id: u32) -> Option<u64> {
        match self.m.consts.get(&id) {
            Some(Const::Scalar(v)) => Some(*v),
            Some(Const::Null) => Some(0),
            Some(Const::Bool(b)) => Some(*b as u64),
            _ => None,
        }
    }

    /// The value of an id (constants and module variables included).
    fn get(&mut self, id: u32) -> SimResult<Val> {
        if let Some(v) = self.vals.get(&id) {
            return Ok(v.clone());
        }
        if let Some(c) = self.m.consts.get(&id).cloned() {
            let t = self.rty(id)?;
            return Ok(match c {
                Const::Scalar(v) => Val::C(vec![Opnd::Imm(v as u32)]),
                Const::Bool(b) => Val::C(vec![Opnd::Imm(b as u32)]),
                Const::Null => {
                    if let Type::Pointer(..) = self.ty(t)? {
                        Val::Addr(Opnd::Imm(0), 0, Space::Global)
                    } else {
                        Val::C(vec![Opnd::Imm(0); self.ncomp(t)?])
                    }
                }
                Const::Composite(parts) => {
                    let mut out = Vec::new();
                    for p in parts {
                        out.extend(self.comps(p)?);
                    }
                    Val::C(out)
                }
            });
        }
        if self.m.undefs.contains(&id) {
            let t = self.rty(id)?;
            return Ok(Val::C(vec![Opnd::Imm(0); self.ncomp(t)?]));
        }
        if let Some(&off) = self.shared_off.get(&id) {
            return Ok(Val::Addr(Opnd::Imm(off), 0, Space::Shared));
        }
        if self.m.gvars.contains_key(&id) {
            return Err(self.e(format!(
                "program-scope variable `{}` is not supported",
                self.m.names.get(&id).cloned().unwrap_or_else(|| format!("%{id}"))
            )));
        }
        Err(self.e(format!("value %{id} used before its definition")))
    }

    /// Materialize a scalar value as a simple operand.
    fn mat(&mut self, v: &Val) -> SimResult<Opnd> {
        Ok(match v {
            Val::C(c) => {
                if c.len() != 1 {
                    return Err(self.e("vector value used where a scalar is expected"));
                }
                c[0].clone()
            }
            Val::Addr(b, 0, _) => b.clone(),
            Val::Addr(Opnd::Imm(b), off, _) => Opnd::Imm(b.wrapping_add(*off as u32)),
            Val::Addr(b, off, _) => {
                let d = self.nv();
                self.emit(ins("add.u32", vec![Arg::D(d), Arg::U(b.clone()), Arg::U(Opnd::Imm(*off as u32))]));
                Opnd::V(d)
            }
            Val::Shl64(..) => Opnd::Imm(0),
            Val::Wide { a, b, .. } => self.bin("mul.u32", a.clone(), b.clone()),
            Val::Builtin(_) => return Err(self.e("a built-in vector cannot be used directly")),
            Val::Cmp(setp, a, b, neg) => {
                let d = self.nv();
                self.emit(ins(setp.clone(), vec![Arg::R(P7.into()), Arg::U(a.clone()), Arg::U(b.clone())]));
                let (t, f) = if *neg { (0, 1) } else { (1, 0) };
                self.emit(ins(
                    "selp.u32",
                    vec![Arg::D(d), Arg::U(Opnd::Imm(t)), Arg::U(Opnd::Imm(f)), Arg::R(P7.into())],
                ));
                Opnd::V(d)
            }
        })
    }

    fn opnd(&mut self, id: u32) -> SimResult<Opnd> {
        let v = self.get(id)?;
        self.mat(&v)
    }

    /// Components of a scalar or vector value.
    fn comps(&mut self, id: u32) -> SimResult<Vec<Opnd>> {
        match self.get(id)? {
            Val::C(c) => Ok(c),
            v => Ok(vec![self.mat(&v)?]),
        }
    }

    /// An operand that may be used as an instruction source in a register
    /// position that does not accept special registers (memory bases).
    fn reg_or_imm(&mut self, o: Opnd) -> Opnd {
        match o {
            Opnd::S(_) => {
                let d = self.nv();
                self.emit(ins("mov.u32", vec![Arg::D(d), Arg::U(o)]));
                Opnd::V(d)
            }
            x => x,
        }
    }

    /// Zero/sign-extend a narrow integer to 32 bits.
    fn norm(&mut self, o: Opnd, w: u32, signed: bool) -> Opnd {
        if w >= 32 {
            return o;
        }
        if let Opnd::Imm(v) = o {
            let m = (1u64 << w) - 1;
            let x = v as u64 & m;
            let x = if signed && x >> (w - 1) == 1 { (x | !m) as u32 } else { x as u32 };
            return Opnd::Imm(x);
        }
        let d = self.nv();
        let st = format!("{}{w}", if signed { "s" } else { "u" });
        self.emit(ins(format!("cvt.{}.{st}", if signed { "s32" } else { "u32" }), vec![Arg::D(d), Arg::U(o)]));
        Opnd::V(d)
    }

    /// Saturating integer conversion of a `from`-bit value to `to` bits.
    fn saturate(&mut self, o: Opnd, from: u32, signed: bool, to: u32, dst_signed: bool) -> Opnd {
        // 64-bit sources are computed on their low 32 bits.
        let fw = from.min(32);
        let x = self.norm(o, fw, signed);
        let range = |w: u32, s: bool| -> (i128, i128) {
            if s {
                (-(1i128 << (w - 1)), (1i128 << (w - 1)) - 1)
            } else {
                (0, (1i128 << w) - 1)
            }
        };
        let (lo, hi) = range(to, dst_signed);
        let (smin, smax) = range(fw, signed);
        let mut x = x;
        if smin < lo {
            // Only a signed source goes below the range (lo is 0 or negative).
            x = self.bin("max.s32", x, Opnd::Imm(lo as i32 as u32));
        }
        if smax > hi {
            // After the max a signed source is >= lo; with lo == 0 an
            // unsigned min is right for both signednesses.
            let mn = if signed && lo < 0 { "min.s32" } else { "min.u32" };
            x = self.bin(mn, x, Opnd::Imm(hi as u32));
        }
        x
    }

    fn addr(&mut self, id: u32) -> SimResult<(Opnd, i32, Space)> {
        match self.get(id)? {
            Val::Addr(b, off, sp) => {
                let b = self.reg_or_imm(b);
                Ok((b, off, sp))
            }
            Val::C(c) if c.len() == 1 => {
                let sp = self.space_of_ptr_type(self.rty(id)?)?;
                let b = self.reg_or_imm(c[0].clone());
                Ok((b, 0, sp))
            }
            _ => Err(self.e("expected a pointer")),
        }
    }

    fn mem_arg(b: &Opnd, off: i32) -> Arg {
        match b {
            Opnd::Imm(x) => Arg::M(Opnd::Imm(x.wrapping_add(off as u32)), 0),
            other => Arg::M(other.clone(), off),
        }
    }

    fn ld_suffix(&self, t: u32) -> SimResult<&'static str> {
        Ok(match self.ty(t)? {
            Type::Bool | Type::Int(8) => "u8",
            Type::Int(16) => "u16",
            Type::Int(32) => "u32",
            Type::Float(32) => "f32",
            Type::Int(64) => {
                return Err(self.e("64-bit memory accesses (long, size_t, pointers in memory) are not supported"))
            }
            Type::Pointer(..) => return Err(self.e("loading or storing pointers is not supported")),
            other => return Err(self.e(format!("unsupported memory access type {other:?}"))),
        })
    }

    fn space_str(sp: Space) -> &'static str {
        match sp {
            Space::Global => "global",
            Space::Shared => "shared",
        }
    }

    // ------------------------------------------------------- lowering
    fn lower_fn(&mut self, f: &Func) -> SimResult<()> {
        // Use counts for deciding which comparisons can be deferred.
        for (label, insts) in &f.blocks {
            for inst in insts {
                let start = if no_result(inst.op) { 0 } else { 2 };
                for (k, w) in inst.w.iter().enumerate().skip(start) {
                    self.uses.entry(*w).or_default().push((*label, inst.op, k));
                }
            }
        }
        for (i, (label, _)) in f.blocks.iter().enumerate() {
            self.bidx.insert(*label, i);
            self.blocks.push(Bb { label: *label, insts: vec![], term: Term::None, phis: vec![] });
        }
        // Kernel parameters.
        self.cur = 0;
        for (k, (pid, pty)) in f.params.iter().enumerate() {
            let used = self.uses.contains_key(pid);
            let ty = self.ty(*pty)?.clone();
            let desc = match &ty {
                Type::Pointer(SC_CROSS_WORKGROUP, _) => format!("[{k}] __global pointer (buffer address)"),
                Type::Pointer(SC_WORKGROUP, _) => {
                    return Err(err(format!(
                        "kernel argument {k}: __local pointer arguments are not supported; declare the __local array inside the kernel"
                    )))
                }
                Type::Pointer(..) => return Err(err(format!("kernel argument {k}: unsupported pointer type"))),
                Type::Int(64) => format!("[{k}] long (low 32 bits)"),
                Type::Int(_) | Type::Float(32) | Type::Bool => format!("[{k}] {}", self.type_name(*pty)),
                _ => return Err(err(format!("kernel argument {k}: unsupported type (vectors/structs by value)"))),
            };
            self.params_desc.push(desc);
            if !used {
                continue;
            }
            let d = self.nv();
            self.entry_extra.push(ins("ld.param", vec![Arg::D(d), Arg::R(format!("[{k}]"))]));
            let v = match ty {
                Type::Pointer(..) => Val::Addr(Opnd::V(d), 0, Space::Global),
                _ => Val::C(vec![Opnd::V(d)]),
            };
            self.vals.insert(*pid, v);
        }
        for (i, (_, insts)) in f.blocks.iter().enumerate() {
            self.cur = i;
            for inst in insts {
                self.line = inst.line;
                self.lower(inst)?;
            }
        }
        // Resolve phi sources (they may come from later blocks).
        for (b, dsts, incoming) in std::mem::take(&mut self.pending_phis) {
            let mut srcs: Vec<Vec<(u32, Opnd)>> = vec![vec![]; dsts.len()];
            for (src, pred) in incoming {
                let pi = *self.bidx.get(&pred).ok_or_else(|| err("phi refers to an unknown block"))?;
                let saved = self.cur;
                self.cur = pi;
                let v = self.get(src)?;
                let cs = match v {
                    Val::C(c) => c,
                    other => vec![self.mat(&other)?],
                };
                self.cur = saved;
                for (k, c) in cs.into_iter().enumerate().take(dsts.len()) {
                    srcs[k].push((pred, c));
                }
            }
            for (k, d) in dsts.iter().enumerate() {
                self.blocks[b].phis.push((*d, srcs[k].clone()));
            }
        }
        let extra = std::mem::take(&mut self.entry_extra);
        let entry = &mut self.blocks[0].insts;
        let rest = std::mem::take(entry);
        *entry = extra;
        entry.extend(rest);
        Ok(())
    }

    fn type_name(&self, t: u32) -> String {
        match self.m.types.get(&t) {
            Some(Type::Int(8)) => "char".into(),
            Some(Type::Int(16)) => "short".into(),
            Some(Type::Int(32)) => "int".into(),
            Some(Type::Int(64)) => "long".into(),
            Some(Type::Float(32)) => "float".into(),
            Some(Type::Bool) => "bool".into(),
            Some(Type::Vector(e, n)) => format!("{}{n}", self.type_name(*e)),
            _ => "?".into(),
        }
    }

    fn set(&mut self, id: u32, v: Val) {
        self.vals.insert(id, v);
    }

    fn defer_ok(&self, id: u32, block: u32) -> bool {
        match self.uses.get(&id) {
            Some(u) if u.len() == 1 => {
                let (b, o, pos) = u[0];
                b == block && ((o == op::BRANCH_CONDITIONAL && pos == 0) || (o == op::SELECT && pos == 2))
            }
            _ => false,
        }
    }

    fn lower(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let block = self.blocks[self.cur].label;
        match i.op {
            op::LINE | op::NO_LINE | op::SELECTION_MERGE | op::LOOP_MERGE | op::LIFETIME_START | op::LIFETIME_STOP => {}
            op::UNDEF => {
                let n = self.ncomp(w[0])?;
                self.set(w[1], Val::C(vec![Opnd::Imm(0); n]));
            }
            op::VARIABLE => {
                return Err(self.e("private (per-work-item) arrays or variables in memory are not supported; \
                     use registers (scalars), or __local memory"))
            }
            op::PHI => {
                let n = self.ncomp(w[0])?;
                let ptr = matches!(self.ty(w[0])?, Type::Pointer(..));
                let dsts: Vec<u32> = (0..n).map(|_| self.nv()).collect();
                let v = if ptr {
                    Val::Addr(Opnd::V(dsts[0]), 0, self.space_of_ptr_type(w[0])?)
                } else {
                    Val::C(dsts.iter().map(|d| Opnd::V(*d)).collect())
                };
                self.set(w[1], v);
                let incoming = w[2..].chunks(2).map(|p| (p[0], p[1])).collect();
                self.pending_phis.push((self.cur, dsts, incoming));
            }
            op::COPY_OBJECT => {
                let v = self.get(w[2])?;
                self.set(w[1], v);
            }
            op::LOAD => {
                if let Some(&b) = self.m.builtins.get(&w[2]) {
                    // Vector built-ins (ids, sizes) are read per component;
                    // scalar ones (sub-group values) at once.
                    let v = if matches!(self.ty(w[0])?, Type::Vector(..)) {
                        Val::Builtin(b)
                    } else {
                        Val::C(vec![self.builtin(b, 0)?])
                    };
                    self.set(w[1], v);
                    return Ok(());
                }
                let (b, off, sp) = self.addr(w[2])?;
                let n = self.ncomp(w[0])?;
                let et = match self.ty(w[0])? {
                    Type::Vector(e, _) => *e,
                    _ => w[0],
                };
                let suf = self.ld_suffix(et)?;
                let es = self.size_of(et)? as i32;
                let mut out = Vec::new();
                for k in 0..n {
                    let d = self.nv();
                    self.emit(ins(
                        format!("ld.{}.{suf}", Self::space_str(sp)),
                        vec![Arg::D(d), Self::mem_arg(&b, off + k as i32 * es)],
                    ));
                    out.push(Opnd::V(d));
                }
                self.set(w[1], Val::C(out));
            }
            op::STORE => {
                let (b, off, sp) = self.addr(w[0])?;
                let vt = self.rty(w[1])?;
                let et = match self.ty(vt)? {
                    Type::Vector(e, _) => *e,
                    _ => vt,
                };
                let suf = self.ld_suffix(et)?;
                let es = self.size_of(et)? as i32;
                let cs = self.comps(w[1])?;
                for (k, c) in cs.into_iter().enumerate() {
                    self.emit(ins(
                        format!("st.{}.{suf}", Self::space_str(sp)),
                        vec![Self::mem_arg(&b, off + k as i32 * es), Arg::U(c)],
                    ));
                }
            }
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN | op::PTR_ACCESS_CHAIN | op::IN_BOUNDS_PTR_ACCESS_CHAIN => {
                self.access_chain(i)?;
            }
            op::BITCAST | op::PTR_CAST_TO_GENERIC | op::GENERIC_CAST_TO_PTR | op::GENERIC_CAST_TO_PTR_EXPLICIT => {
                let src = self.get(w[2])?;
                let rt = self.ty(w[0])?.clone();
                let v = match (rt, src) {
                    (Type::Pointer(..), Val::Addr(b, o, sp)) => Val::Addr(b, o, sp),
                    (Type::Pointer(..), v) => {
                        let o = self.mat(&v)?;
                        let sp = self.space_of_ptr_type(w[0])?;
                        Val::Addr(o, 0, sp)
                    }
                    (_, Val::Addr(..)) => {
                        return Err(self.e("bitcasting a pointer to a non-pointer type is not supported"));
                    }
                    (_, v @ Val::C(_)) => {
                        let n = self.ncomp(w[0])?;
                        let cs = match &v {
                            Val::C(c) => c.clone(),
                            _ => unreachable!(),
                        };
                        if cs.len() != n {
                            return Err(
                                self.e("bitcasts that change the number of vector components are not supported")
                            );
                        }
                        v
                    }
                    (_, v) => v,
                };
                self.set(w[1], v);
            }
            op::CONVERT_PTR_TO_U => {
                let o = self.opnd(w[2])?;
                self.set(w[1], Val::C(vec![o]));
            }
            op::CONVERT_U_TO_PTR => {
                let o = self.opnd(w[2])?;
                let sp = self.space_of_ptr_type(w[0])?;
                self.set(w[1], Val::Addr(o, 0, sp));
            }
            op::SAT_CONVERT_S_TO_U | op::SAT_CONVERT_U_TO_S => {
                // clang's SPIR-V backend emits these for `convert_T_sat`
                // between integer types by destination signedness alone
                // (convert_char_sat(int) becomes OpSatConvertUToS), so the
                // source signedness is lost and the result could be wrong.
                return Err(self
                    .e("saturating integer-to-integer conversions (convert_T_sat on an integer) are not supported; \
                     clamp explicitly with min/max/clamp"));
            }
            op::U_CONVERT | op::S_CONVERT => {
                let st = self.rty(w[2])?;
                let from = match self.sk(st)? {
                    Sk::I(w) => w,
                    _ => 32,
                };
                let to = match self.sk(w[0])? {
                    Sk::I(w) => w,
                    _ => 32,
                };
                // A SaturatedConversion decoration (as other SPIR-V producers
                // write `convert_T_sat`) clamps to the destination range.
                let signed = i.op == op::S_CONVERT;
                let sat = self.m.sat.contains(&w[1]);
                if to == 64 && from <= 32 {
                    self.ext64.insert(w[1], signed);
                }
                let cs = self.comps(w[2])?;
                let mut out = vec![];
                for c in cs {
                    let v = if sat {
                        self.saturate(c, from, signed, to, signed)
                    } else if to > from {
                        self.norm(c, from, signed)
                    } else {
                        c
                    };
                    out.push(v);
                }
                self.set(w[1], Val::C(out));
            }
            op::F_CONVERT => {
                let v = self.get(w[2])?;
                self.sk(w[0])?;
                self.set(w[1], v);
            }
            op::CONVERT_F_TO_U | op::CONVERT_F_TO_S => {
                let u = if i.op == op::CONVERT_F_TO_U { "u" } else { "s" };
                let dw = match self.sk(w[0])? {
                    Sk::I(b) => b,
                    _ => 32,
                };
                // `convert_T_sat` clamps to the destination type (cvt saturates
                // to its own type); `convert_T_rte/rtz/rtp/rtn` round.
                let dt = if self.m.sat.contains(&w[1]) && dw < 32 { format!("{u}{dw}") } else { format!("{u}32") };
                let rnd = match self.m.fprm.get(&w[1]) {
                    None => "",
                    Some(0) => ".rni",
                    Some(1) => ".rzi",
                    Some(2) => ".rpi",
                    Some(3) => ".rmi",
                    Some(m) => return Err(self.e(format!("unknown FP rounding mode {m}"))),
                };
                let cs = self.comps(w[2])?;
                let mut out = vec![];
                for c in cs {
                    let d = self.nv();
                    self.emit(ins(format!("cvt{rnd}.{dt}.f32"), vec![Arg::D(d), Arg::U(c)]));
                    out.push(Opnd::V(d));
                }
                self.set(w[1], Val::C(out));
            }
            op::CONVERT_S_TO_F | op::CONVERT_U_TO_F => {
                if matches!(self.m.fprm.get(&w[1]), Some(m) if *m != 0) {
                    return Err(self.e(
                        "integer-to-float conversions only support round to nearest (convert_float or convert_float_rte)",
                    ));
                }
                let sw = match self.sk(self.rty(w[2])?)? {
                    Sk::I(w) => w.min(32),
                    _ => 32,
                };
                let s = if i.op == op::CONVERT_S_TO_F { "s" } else { "u" };
                let cs = self.comps(w[2])?;
                let mut out = vec![];
                for c in cs {
                    let d = self.nv();
                    self.emit(ins(format!("cvt.f32.{s}{sw}"), vec![Arg::D(d), Arg::U(c)]));
                    out.push(Opnd::V(d));
                }
                self.set(w[1], Val::C(out));
            }
            op::S_NEGATE | op::F_NEGATE | op::NOT => {
                let cs = self.comps(w[2])?;
                let mut out = vec![];
                for c in cs {
                    let d = self.nv();
                    let (o, args) = match i.op {
                        op::S_NEGATE => ("sub.u32", vec![Arg::D(d), Arg::U(Opnd::Imm(0)), Arg::U(c)]),
                        op::F_NEGATE => ("neg.f32", vec![Arg::D(d), Arg::U(c)]),
                        _ => ("not.u32", vec![Arg::D(d), Arg::U(c)]),
                    };
                    self.emit(ins(o, args));
                    out.push(Opnd::V(d));
                }
                self.set(w[1], Val::C(out));
            }
            op::I_ADD..=op::F_MOD | op::SHIFT_RIGHT_LOGICAL..=op::BITWISE_AND => self.binary(i)?,
            op::VECTOR_TIMES_SCALAR => {
                let v = self.comps(w[2])?;
                let s = self.comps(w[3])?[0].clone();
                let mut out = vec![];
                for c in v {
                    let d = self.nv();
                    self.emit(ins("mul.f32", vec![Arg::D(d), Arg::U(c), Arg::U(s.clone())]));
                    out.push(Opnd::V(d));
                }
                self.set(w[1], Val::C(out));
            }
            op::IS_NAN => {
                let cs = self.comps(w[2])?;
                let mut out = vec![];
                for c in cs {
                    let d = self.nv();
                    self.emit(ins("setp.ne.f32", vec![Arg::R(P7.into()), Arg::U(c.clone()), Arg::U(c)]));
                    self.emit(ins(
                        "selp.u32",
                        vec![Arg::D(d), Arg::U(Opnd::Imm(1)), Arg::U(Opnd::Imm(0)), Arg::R(P7.into())],
                    ));
                    out.push(Opnd::V(d));
                }
                self.set(w[1], Val::C(out));
            }
            op::LOGICAL_EQUAL..=op::LOGICAL_NOT => {
                let a = self.comps(w[2])?;
                let b = if i.op == op::LOGICAL_NOT { vec![Opnd::Imm(1); a.len()] } else { self.comps(w[3])? };
                let mut out = vec![];
                for (x, y) in a.into_iter().zip(b) {
                    let d = self.nv();
                    let o = match i.op {
                        op::LOGICAL_OR => "or.u32",
                        op::LOGICAL_AND => "and.u32",
                        _ => "xor.u32",
                    };
                    self.emit(ins(o, vec![Arg::D(d), Arg::U(x), Arg::U(y)]));
                    if i.op == op::LOGICAL_EQUAL {
                        let e = self.nv();
                        self.emit(ins("xor.u32", vec![Arg::D(e), Arg::U(Opnd::V(d)), Arg::U(Opnd::Imm(1))]));
                        out.push(Opnd::V(e));
                    } else {
                        out.push(Opnd::V(d));
                    }
                }
                self.set(w[1], Val::C(out));
            }
            op::I_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL | op::ORDERED | op::UNORDERED => self.compare(i, block)?,
            op::SELECT => self.select(i)?,
            op::COMPOSITE_CONSTRUCT => {
                let mut out = vec![];
                for p in &w[2..] {
                    out.extend(self.comps(*p)?);
                }
                self.set(w[1], Val::C(out));
            }
            op::COMPOSITE_EXTRACT => {
                let src = self.get(w[2])?;
                if w.len() != 4 {
                    return Err(self.e("nested composite extraction is not supported"));
                }
                let k = w[3];
                let v = match src {
                    Val::Builtin(b) => {
                        // Work-item ids and sizes are 32-bit values, zero-extended.
                        self.ext64.insert(w[1], false);
                        Val::C(vec![self.builtin(b, k)?])
                    }
                    Val::C(c) => {
                        Val::C(vec![c.get(k as usize).cloned().ok_or_else(|| self.e("component out of range"))?])
                    }
                    _ => return Err(self.e("composite extraction from a non-vector value")),
                };
                self.set(w[1], v);
            }
            op::COMPOSITE_INSERT => {
                let obj = self.comps(w[2])?[0].clone();
                let mut c = self.comps(w[3])?;
                let k = *w.get(4).ok_or_else(|| self.e("bad OpCompositeInsert"))? as usize;
                if k >= c.len() {
                    return Err(self.e("component out of range"));
                }
                c[k] = obj;
                self.set(w[1], Val::C(c));
            }
            op::VECTOR_SHUFFLE => {
                let mut all = self.comps(w[2])?;
                all.extend(self.comps(w[3])?);
                let out = w[4..]
                    .iter()
                    .map(|&k| if k == u32::MAX { Opnd::Imm(0) } else { all[k as usize].clone() })
                    .collect();
                self.set(w[1], Val::C(out));
            }
            op::VECTOR_EXTRACT_DYNAMIC => match self.const_u64(w[3]) {
                Some(k) => {
                    let c = self.comps(w[2])?;
                    let v = c.get(k as usize).cloned().ok_or_else(|| self.e("component out of range"))?;
                    self.set(w[1], Val::C(vec![v]));
                }
                None => return Err(self.e("dynamic vector component indexing is not supported")),
            },
            op::EXT_INST => self.ext_inst(i)?,
            op::CONTROL_BARRIER => {
                // Execution scope sub-group: sub_group_barrier as other SPIR-V
                // producers write it.
                if self.const_u64(w[0]) == Some(SCOPE_SUBGROUP) {
                    let global = self.const_u64(w[2]).is_none_or(|m| m & SEM_CROSS_WORKGROUP_MEMORY != 0);
                    self.subgroup_barrier(global);
                } else {
                    self.emit(ins("bar.sync", vec![]));
                }
            }
            op::GROUP_ALL..=op::GROUP_S_MAX | op::GROUP_NON_UNIFORM_SHUFFLE..=op::GROUP_NON_UNIFORM_SHUFFLE_DOWN => {
                self.group(i)?
            }
            op::MEMORY_BARRIER => self.emit(ins("membar", vec![])),
            op::ATOMIC_LOAD => {
                let (b, off, sp) = self.addr(w[2])?;
                let suf = self.ld_suffix(w[0])?;
                let d = self.nv();
                self.emit(ins(format!("ld.{}.{suf}", Self::space_str(sp)), vec![Arg::D(d), Self::mem_arg(&b, off)]));
                self.set(w[1], Val::C(vec![Opnd::V(d)]));
            }
            op::ATOMIC_STORE => {
                let (b, off, sp) = self.addr(w[0])?;
                let t = self.rty(w[3])?;
                let suf = self.ld_suffix(t)?;
                let v = self.opnd(w[3])?;
                self.emit(ins(format!("st.{}.{suf}", Self::space_str(sp)), vec![Self::mem_arg(&b, off), Arg::U(v)]));
            }
            op::ATOMIC_EXCHANGE..=op::ATOMIC_XOR | op::ATOMIC_F_ADD_EXT => self.atomic(i)?,
            op::FUNCTION_CALL => self.call(i)?,
            op::BRANCH => self.blocks[self.cur].term = Term::Br(w[0]),
            op::BRANCH_CONDITIONAL => {
                let c = self.get(w[0])?;
                let term = match c {
                    Val::C(ref cs) if matches!(cs.first(), Some(Opnd::Imm(_))) => {
                        let Opnd::Imm(b) = cs[0] else { unreachable!() };
                        Term::Br(if b != 0 { w[1] } else { w[2] })
                    }
                    Val::Cmp(setp, a, b, neg) => Term::Cond {
                        pre: vec![ins(setp, vec![Arg::R(P7.into()), Arg::U(a), Arg::U(b)])],
                        t: if neg { w[2] } else { w[1] },
                        f: if neg { w[1] } else { w[2] },
                    },
                    other => {
                        let o = self.mat(&other)?;
                        Term::Cond {
                            pre: vec![ins("setp.ne.u32", vec![Arg::R(P7.into()), Arg::U(o), Arg::U(Opnd::Imm(0))])],
                            t: w[1],
                            f: w[2],
                        }
                    }
                };
                self.blocks[self.cur].term = term;
            }
            op::SWITCH => {
                let sel = self.opnd(w[0])?;
                let sw = match self.sk(self.rty(w[0])?)? {
                    Sk::I(w) => w,
                    _ => 32,
                };
                let sel = self.norm(sel, sw, false);
                let step = if sw > 32 { 3 } else { 2 };
                let cases = w[2..].chunks(step).map(|c| (c[0], c[step - 1])).collect();
                self.blocks[self.cur].term = Term::Switch { sel, cases, default: w[1] };
            }
            op::RETURN | op::RETURN_VALUE | op::UNREACHABLE | op::KILL => self.blocks[self.cur].term = Term::Exit,
            o => return Err(self.e(format!("unsupported SPIR-V instruction {}", op_name(o)))),
        }
        Ok(())
    }

    fn builtin(&mut self, b: u32, dim: u32) -> SimResult<Opnd> {
        let d = ["x", "y", "z"].get(dim as usize).copied().ok_or_else(|| self.e("built-in dimension out of range"))?;
        let sreg = |p: &str| -> &'static str {
            match (p, d) {
                ("tid", "x") => "%tid.x",
                ("tid", "y") => "%tid.y",
                ("tid", "z") => "%tid.z",
                ("ntid", "x") => "%ntid.x",
                ("ntid", "y") => "%ntid.y",
                ("ntid", "z") => "%ntid.z",
                ("ctaid", "x") => "%ctaid.x",
                ("ctaid", "y") => "%ctaid.y",
                ("ctaid", "z") => "%ctaid.z",
                ("nctaid", "x") => "%nctaid.x",
                ("nctaid", "y") => "%nctaid.y",
                _ => "%nctaid.z",
            }
        };
        Ok(match b {
            BI_LOCAL_INVOCATION_ID => Opnd::S(sreg("tid")),
            BI_WORKGROUP_ID => Opnd::S(sreg("ctaid")),
            BI_WORKGROUP_SIZE | BI_ENQUEUED_WORKGROUP_SIZE => Opnd::S(sreg("ntid")),
            BI_NUM_WORKGROUPS => Opnd::S(sreg("nctaid")),
            BI_GLOBAL_OFFSET => Opnd::Imm(0),
            BI_SUBGROUP_LOCAL_INVOCATION_ID => Opnd::S("%laneid"),
            BI_SUBGROUP_SIZE
            | BI_SUBGROUP_MAX_SIZE
            | BI_NUM_SUBGROUPS
            | BI_NUM_ENQUEUED_SUBGROUPS
            | BI_SUBGROUP_ID
            | BI_LOCAL_INVOCATION_INDEX => self.subgroup_value(b),
            BI_GLOBAL_INVOCATION_ID | BI_GLOBAL_SIZE => {
                if let Some(v) = self.builtin_cache.get(&(b, dim)) {
                    return Ok(Opnd::V(*v));
                }
                let v = self.nv();
                let i = if b == BI_GLOBAL_INVOCATION_ID {
                    ins(
                        "mad.lo.u32",
                        vec![
                            Arg::D(v),
                            Arg::U(Opnd::S(sreg("ctaid"))),
                            Arg::U(Opnd::S(sreg("ntid"))),
                            Arg::U(Opnd::S(sreg("tid"))),
                        ],
                    )
                } else {
                    ins("mul.u32", vec![Arg::D(v), Arg::U(Opnd::S(sreg("ntid"))), Arg::U(Opnd::S(sreg("nctaid")))])
                };
                // Computed once in the entry block (it dominates every use).
                self.entry_extra.push(i);
                self.builtin_cache.insert((b, dim), v);
                Opnd::V(v)
            }
            other => return Err(self.e(format!("unsupported work-item built-in (SPIR-V BuiltIn {other})"))),
        })
    }

    /// `op d, srcs...` appended to the entry block (it dominates every use).
    fn entry_op(&mut self, op: &str, srcs: Vec<Opnd>) -> Opnd {
        let d = self.nv();
        let mut args = vec![Arg::D(d)];
        args.extend(srcs.into_iter().map(Arg::U));
        self.entry_extra.push(ins(op, args));
        Opnd::V(d)
    }

    /// Work-group and sub-group values derived from the work-item id, each
    /// computed once in the entry block. Work-items are numbered linearly
    /// (x fastest) and sub-group `s` holds work-items `s * SG size` up to
    /// `(s + 1) * SG size - 1`, so the last sub-group of a work-group whose
    /// size is not a multiple of the SG size is partial.
    fn subgroup_value(&mut self, b: u32) -> Opnd {
        // Work-groups are uniform: as many enqueued sub-groups as sub-groups.
        let b = if b == BI_NUM_ENQUEUED_SUBGROUPS { BI_NUM_SUBGROUPS } else { b };
        if let Some(v) = self.builtin_cache.get(&(b, 0)) {
            return Opnd::V(*v);
        }
        let ws = Opnd::S("%warpsize");
        let r = match b {
            BI_LOCAL_INVOCATION_INDEX => {
                // tid.x + ntid.x * (tid.y + ntid.y * tid.z)
                let t = self.entry_op("mad.lo.u32", vec![Opnd::S("%ntid.y"), Opnd::S("%tid.z"), Opnd::S("%tid.y")]);
                self.entry_op("mad.lo.u32", vec![Opnd::S("%ntid.x"), t, Opnd::S("%tid.x")])
            }
            BI_LOCAL_LINEAR_SIZE => {
                let t = self.entry_op("mul.u32", vec![Opnd::S("%ntid.x"), Opnd::S("%ntid.y")]);
                self.entry_op("mul.u32", vec![t, Opnd::S("%ntid.z")])
            }
            BI_SUBGROUP_ID => {
                let lin = self.subgroup_value(BI_LOCAL_INVOCATION_INDEX);
                self.entry_op("div.u32", vec![lin, ws])
            }
            BI_NUM_SUBGROUPS => {
                // ceil(work-group size / SG size)
                let n = self.subgroup_value(BI_LOCAL_LINEAR_SIZE);
                let t = self.entry_op("add.u32", vec![n, ws.clone()]);
                let t = self.entry_op("sub.u32", vec![t, Opnd::Imm(1)]);
                self.entry_op("div.u32", vec![t, ws])
            }
            BI_SUBGROUP_SIZE => {
                // min(SG size, work-items from this sub-group's first one to
                // the end of the work-group); the first is linear id - lane.
                let lin = self.subgroup_value(BI_LOCAL_INVOCATION_INDEX);
                let n = self.subgroup_value(BI_LOCAL_LINEAR_SIZE);
                let first = self.entry_op("sub.u32", vec![lin, Opnd::S("%laneid")]);
                let left = self.entry_op("sub.u32", vec![n, first]);
                self.entry_op("min.u32", vec![left, ws])
            }
            _ => {
                // BI_SUBGROUP_MAX_SIZE: the size of sub-group 0.
                let n = self.subgroup_value(BI_LOCAL_LINEAR_SIZE);
                self.entry_op("min.u32", vec![n, ws])
            }
        };
        if let Opnd::V(v) = r {
            self.builtin_cache.insert((b, 0), v);
        }
        r
    }

    fn access_chain(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let base_ty = self.rty(w[2])?;
        let pointee = match self.ty(base_ty)? {
            Type::Pointer(_, p) => *p,
            _ => return Err(self.e("access chain on a non-pointer")),
        };
        let (mut b, mut off, sp) = self.addr(w[2])?;
        let ptr_form = matches!(i.op, op::PTR_ACCESS_CHAIN | op::IN_BOUNDS_PTR_ACCESS_CHAIN);
        let mut cur_ty = pointee;
        for (k, &idx_id) in w[3..].iter().enumerate() {
            let (stride, next_ty, member) = if ptr_form && k == 0 {
                (self.size_of(pointee)?, pointee, None)
            } else {
                match self.ty(cur_ty)?.clone() {
                    Type::Array(e, _) | Type::Vector(e, _) => (self.size_of(e)?, e, None),
                    Type::Struct(ms) => {
                        let mi =
                            self.const_u64(idx_id).ok_or_else(|| self.e("struct index must be constant"))? as usize;
                        let mo = self.struct_member_offset(&ms, mi)?;
                        (0, ms[mi], Some(mo))
                    }
                    _ => return Err(self.e("cannot index into this type")),
                }
            };
            if let Some(mo) = member {
                off += mo as i32;
            } else if let Some(c) = self.const_u64(idx_id) {
                off = off.wrapping_add((c as i64 as i32).wrapping_mul(stride as i32));
            } else {
                let idx = self.get(idx_id)?;
                let idx = self.mat(&idx)?;
                if let Opnd::Imm(base) = b {
                    // Constant base (shared memory): fold it into the offset.
                    off = off.wrapping_add(base as i32);
                    b = if stride == 1 {
                        self.reg_or_imm(idx)
                    } else if stride.is_power_of_two() {
                        self.bin("shl.u32", idx, Opnd::Imm(stride.trailing_zeros()))
                    } else {
                        self.bin("mul.u32", idx, Opnd::Imm(stride))
                    };
                } else {
                    let nb = self.nv();
                    if stride == 1 {
                        self.emit(ins("add.u32", vec![Arg::D(nb), Arg::U(idx), Arg::U(b.clone())]));
                    } else {
                        self.emit(ins(
                            "mad.lo.u32",
                            vec![Arg::D(nb), Arg::U(idx), Arg::U(Opnd::Imm(stride)), Arg::U(b.clone())],
                        ));
                    }
                    b = Opnd::V(nb);
                }
            }
            cur_ty = next_ty;
        }
        let rsp = self.space_of_ptr_type(w[0]).unwrap_or(sp);
        self.set(w[1], Val::Addr(b, off, rsp));
        Ok(())
    }

    fn binary(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let sk = self.sk(w[0])?;
        let o = i.op;
        // 64-bit shift tracking (clang emits sign-extension as shl/sar by 32).
        if sk == Sk::I(64) {
            if let Some(v) = self.binary64(i)? {
                self.set(w[1], v);
                return Ok(());
            }
        }
        let a = self.comps(w[2])?;
        let b = self.comps(w[3])?;
        if a.len() != b.len() {
            return Err(self.e("operand component counts differ"));
        }
        let iw = match sk {
            Sk::I(n) => n,
            _ => 32,
        };
        let mut out = vec![];
        for (x, y) in a.into_iter().zip(b) {
            let d = self.nv();
            let (mn, x, y) = match (o, sk) {
                (op::F_ADD, _) => ("add.f32", x, y),
                (op::F_SUB, _) => ("sub.f32", x, y),
                (op::F_MUL, _) => ("mul.f32", x, y),
                (op::F_DIV, _) => ("div.f32", x, y),
                (op::F_REM, _) => {
                    let r = self.frem(x, y);
                    out.push(r);
                    continue;
                }
                (op::F_MOD, _) => {
                    // The remainder takes the sign of y: add y when a nonzero
                    // remainder has the opposite sign.
                    let r = self.frem(x, y.clone());
                    let ry = self.bin("xor.u32", r.clone(), y.clone());
                    let differ = self.bin("shr.u32", ry, Opnd::Imm(31));
                    self.emit(ins("setp.ne.f32", vec![Arg::R(P7.into()), Arg::U(r.clone()), Arg::U(Opnd::Imm(0))]));
                    let fix = self.nv();
                    self.emit(ins(
                        "selp.u32",
                        vec![Arg::D(fix), Arg::U(differ), Arg::U(Opnd::Imm(0)), Arg::R(P7.into())],
                    ));
                    let r1 = self.bin("add.f32", r.clone(), y);
                    self.emit(ins("setp.ne.u32", vec![Arg::R(P7.into()), Arg::U(Opnd::V(fix)), Arg::U(Opnd::Imm(0))]));
                    self.emit(ins("selp.f32", vec![Arg::D(d), Arg::U(r1), Arg::U(r), Arg::R(P7.into())]));
                    out.push(Opnd::V(d));
                    continue;
                }
                (op::I_ADD, _) => ("add.u32", x, y),
                (op::I_SUB, _) => ("sub.u32", x, y),
                (op::I_MUL, _) => ("mul.u32", x, y),
                (op::BITWISE_AND, _) => ("and.u32", x, y),
                (op::BITWISE_OR, _) => ("or.u32", x, y),
                (op::BITWISE_XOR, _) => ("xor.u32", x, y),
                (op::SHIFT_LEFT_LOGICAL, _) => ("shl.u32", x, y),
                (op::SHIFT_RIGHT_LOGICAL, _) => ("shr.u32", self.norm(x, iw, false), y),
                (op::SHIFT_RIGHT_ARITHMETIC, _) => ("shr.s32", self.norm(x, iw, true), y),
                (op::U_DIV, _) => ("div.u32", self.norm(x, iw, false), self.norm(y, iw, false)),
                (op::S_DIV, _) => ("div.s32", self.norm(x, iw, true), self.norm(y, iw, true)),
                (op::U_MOD, _) => ("rem.u32", self.norm(x, iw, false), self.norm(y, iw, false)),
                (op::S_REM, _) => ("rem.s32", self.norm(x, iw, true), self.norm(y, iw, true)),
                (op::S_MOD, _) => return Err(self.e("OpSMod (floored modulo) is not supported; use %")),
                (o, _) => return Err(self.e(format!("unsupported arithmetic opcode {o}"))),
            };
            self.emit(ins(mn, vec![Arg::D(d), Arg::U(x), Arg::U(y)]));
            out.push(Opnd::V(d));
        }
        // `x & 0xffffffff` on 64 bits (how clang writes zext(trunc(x))) is a
        // zero-extended 32-bit value.
        if sk == Sk::I(64)
            && o == op::BITWISE_AND
            && [w[2], w[3]].iter().any(|&v| matches!(self.const_u64(v), Some(c) if c <= u32::MAX as u64))
        {
            self.ext64.insert(w[1], false);
        }
        self.set(w[1], Val::C(out));
        Ok(())
    }

    /// 64-bit integer cases that need more than low-32-bit arithmetic.
    fn binary64(&mut self, i: &Inst) -> SimResult<Option<Val>> {
        let w = &i.w;
        let a = self.get(w[2])?;
        let kb = self.const_u64(w[3]);
        Ok(match (i.op, &a, kb) {
            (op::SHIFT_LEFT_LOGICAL, Val::Shl64(v, c), Some(k)) if c + k as u32 <= 63 => {
                Some(Val::Shl64(v.clone(), c + k as u32))
            }
            (op::SHIFT_LEFT_LOGICAL, _, Some(k)) if (32..64).contains(&k) => {
                let v = self.mat(&a)?;
                Some(Val::Shl64(v, k as u32))
            }
            (op::SHIFT_RIGHT_ARITHMETIC | op::SHIFT_RIGHT_LOGICAL, Val::Wide { a: x, b: y, signed }, Some(k))
                if k < 64 =>
            {
                let k = k as u32;
                let arith = i.op == op::SHIFT_RIGHT_ARITHMETIC;
                if k == 0 {
                    Some(Val::C(vec![self.bin("mul.u32", x.clone(), y.clone())]))
                } else {
                    let hi = self.bin(if *signed { "mul.hi.s32" } else { "mul.hi.u32" }, x.clone(), y.clone());
                    let r = if k == 32 {
                        hi
                    } else if k > 32 {
                        self.bin(if arith { "shr.s32" } else { "shr.u32" }, hi, Opnd::Imm(k - 32))
                    } else {
                        let lo = self.bin("mul.u32", x.clone(), y.clone());
                        let l = self.bin("shr.u32", lo, Opnd::Imm(k));
                        let h = self.bin("shl.u32", hi, Opnd::Imm(32 - k));
                        self.bin("or.u32", l, h)
                    };
                    Some(Val::C(vec![r]))
                }
            }
            (op::SHIFT_RIGHT_ARITHMETIC | op::SHIFT_RIGHT_LOGICAL, Val::Shl64(v, c), Some(k)) => {
                let (c, k) = (*c as u64, k);
                if k <= c {
                    let s = c - k;
                    if s >= 32 {
                        Some(Val::Shl64(v.clone(), s as u32))
                    } else if s == 0 {
                        Some(Val::C(vec![v.clone()]))
                    } else {
                        let d = self.nv();
                        self.emit(ins("shl.u32", vec![Arg::D(d), Arg::U(v.clone()), Arg::U(Opnd::Imm(s as u32))]));
                        Some(Val::C(vec![Opnd::V(d)]))
                    }
                } else {
                    // k > c >= 32: the result comes from v's bits.
                    let mut t = v.clone();
                    if c > 32 {
                        let d = self.nv();
                        self.emit(ins("shl.u32", vec![Arg::D(d), Arg::U(t), Arg::U(Opnd::Imm((c - 32) as u32))]));
                        t = Opnd::V(d);
                    }
                    let sh = (k - 32).min(31) as u32;
                    let mn = if i.op == op::SHIFT_RIGHT_ARITHMETIC { "shr.s32" } else { "shr.u32" };
                    let d = self.nv();
                    self.emit(ins(mn, vec![Arg::D(d), Arg::U(t), Arg::U(Opnd::Imm(sh))]));
                    Some(Val::C(vec![Opnd::V(d)]))
                }
            }
            (op::SHIFT_RIGHT_ARITHMETIC | op::SHIFT_RIGHT_LOGICAL, _, Some(k)) if k >= 32 => {
                // Assumes the value is the sign/zero extension of its low 32 bits.
                let v = self.mat(&a)?;
                let d = self.nv();
                if i.op == op::SHIFT_RIGHT_ARITHMETIC {
                    self.emit(ins("shr.s32", vec![Arg::D(d), Arg::U(v), Arg::U(Opnd::Imm(31))]));
                    Some(Val::C(vec![Opnd::V(d)]))
                } else {
                    Some(Val::C(vec![Opnd::Imm(0)]))
                }
            }
            (op::I_ADD | op::I_SUB, Val::Shl64(v, c), Some(kv)) if kv & ((1u64 << c) - 1) == 0 => {
                let k = (kv >> c) as u32;
                let d = self.nv();
                let mn = if i.op == op::I_ADD { "add.u32" } else { "sub.u32" };
                self.emit(ins(mn, vec![Arg::D(d), Arg::U(v.clone()), Arg::U(Opnd::Imm(k))]));
                Some(Val::Shl64(Opnd::V(d), *c))
            }
            (op::I_ADD | op::I_SUB, Val::Shl64(v, c), None) => match self.get(w[3])? {
                Val::Shl64(v2, c2) if c2 == *c => {
                    let d = self.nv();
                    let mn = if i.op == op::I_ADD { "add.u32" } else { "sub.u32" };
                    self.emit(ins(mn, vec![Arg::D(d), Arg::U(v.clone()), Arg::U(v2)]));
                    Some(Val::Shl64(Opnd::V(d), *c))
                }
                _ => None,
            },
            (op::I_MUL, Val::Shl64(v, c), Some(k)) => {
                let d = self.nv();
                self.emit(ins("mul.u32", vec![Arg::D(d), Arg::U(v.clone()), Arg::U(Opnd::Imm(k as u32))]));
                Some(Val::Shl64(Opnd::V(d), *c))
            }
            (op::I_MUL, Val::C(_), Some(k)) if k != 0 && k & 0xffff_ffff == 0 => {
                // x * (m << 32), how clang folds a sign extension into a
                // multiply (`(long)(int)(gid * m) << 2` becomes
                // `ashr(gid * (m << 32), 30)`): the low half is 0.
                let v = self.mat(&a)?;
                let d = self.nv();
                self.emit(ins("mul.u32", vec![Arg::D(d), Arg::U(v), Arg::U(Opnd::Imm((k >> 32) as u32))]));
                Some(Val::Shl64(Opnd::V(d), 32))
            }
            (op::I_MUL, Val::C(_), _) => {
                // The product of two 32-bit extensions: keep its operands so a
                // later right shift can read the exact high half.
                match (self.ext32(w[2])?, self.ext32(w[3])?) {
                    (Some((x, sx)), Some((y, sy))) => {
                        let signed = match (sx, sy) {
                            (Some(p), Some(q)) if p == q => Some(p),
                            (Some(p), None) | (None, Some(p)) => Some(p),
                            (None, None) => Some(false),
                            _ => None,
                        };
                        signed.map(|signed| Val::Wide { a: x, b: y, signed })
                    }
                    _ => None,
                }
            }
            _ => None,
        })
    }

    /// A 64-bit value that is the sign- or zero-extension of a 32-bit one:
    /// (low 32 bits, Some(signed)), or None as the signedness for a constant
    /// that reads the same both ways.
    fn ext32(&mut self, id: u32) -> SimResult<Option<(Opnd, Option<bool>)>> {
        if let Some(c) = self.const_u64(id) {
            let s = c as i64;
            let kind = if (0..1 << 31).contains(&s) {
                None
            } else if (1 << 31..1 << 32).contains(&s) {
                Some(false)
            } else if (-(1 << 31)..0).contains(&s) {
                Some(true)
            } else {
                return Ok(None);
            };
            return Ok(Some((Opnd::Imm(c as u32), kind)));
        }
        match self.ext64.get(&id).copied() {
            Some(signed) => match self.get(id)? {
                Val::C(c) if c.len() == 1 => Ok(Some((c[0].clone(), Some(signed)))),
                _ => Ok(None),
            },
            None => Ok(None),
        }
    }

    fn cmp_mnemonic(&self, o: u16, sk: Sk) -> SimResult<(String, bool, bool)> {
        // (setp mnemonic, operands signed, negate the result). Ordered float
        // comparisons are false when an operand is NaN, unordered ones true;
        // the SIMT `ne` is unordered, so ordered "not equal" is `!equ`.
        let (c, signed, f) = match o {
            170 => ("eq", false, false),
            171 => ("ne", false, false),
            172 => ("gt", false, false),
            173 => ("gt", true, false),
            174 => ("ge", false, false),
            175 => ("ge", true, false),
            176 => ("lt", false, false),
            177 => ("lt", true, false),
            178 => ("le", false, false),
            179 => ("le", true, false),
            180 => ("eq", true, true),
            181 => ("equ", true, true),
            182 => ("equ", true, true),
            183 => ("ne", true, true),
            184 => ("lt", true, true),
            185 => ("ltu", true, true),
            186 => ("gt", true, true),
            187 => ("gtu", true, true),
            188 => ("le", true, true),
            189 => ("leu", true, true),
            190 => ("ge", true, true),
            191 => ("geu", true, true),
            op::ORDERED => ("num", true, true),
            op::UNORDERED => ("nan", true, true),
            _ => return Err(self.e(format!("unsupported comparison opcode {o}"))),
        };
        let negate = o == 182;
        let ty = if f {
            "f32"
        } else if signed {
            "s32"
        } else {
            "u32"
        };
        if f != (sk == Sk::F) && sk != Sk::B {
            return Err(self.e("comparison type mismatch"));
        }
        Ok((format!("setp.{c}.{ty}"), signed, negate))
    }

    fn compare(&mut self, i: &Inst, block: u32) -> SimResult<()> {
        let w = &i.w;
        let st = self.rty(w[2])?;
        let sk = self.sk(st)?;
        let (mn, signed, neg) = self.cmp_mnemonic(i.op, sk)?;
        let iw = match sk {
            Sk::I(n) => n,
            _ => 32,
        };
        let a = self.comps(w[2])?;
        let b = self.comps(w[3])?;
        let scalar = a.len() == 1;
        if scalar && self.defer_ok(w[1], block) {
            let x = self.norm(a[0].clone(), iw, signed);
            let y = self.norm(b[0].clone(), iw, signed);
            self.set(w[1], Val::Cmp(mn, x, y, neg));
            return Ok(());
        }
        let mut out = vec![];
        for (x, y) in a.into_iter().zip(b) {
            let x = self.norm(x, iw, signed);
            let y = self.norm(y, iw, signed);
            let d = self.nv();
            self.emit(ins(mn.clone(), vec![Arg::R(P7.into()), Arg::U(x), Arg::U(y)]));
            let (t, f) = if neg { (0, 1) } else { (1, 0) };
            self.emit(ins("selp.u32", vec![Arg::D(d), Arg::U(Opnd::Imm(t)), Arg::U(Opnd::Imm(f)), Arg::R(P7.into())]));
            out.push(Opnd::V(d));
        }
        self.set(w[1], Val::C(out));
        Ok(())
    }

    fn sel_suffix(&self, t: u32) -> SimResult<&'static str> {
        Ok(match self.sk(t)? {
            Sk::F => "f32",
            _ => "u32",
        })
    }

    fn select(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let rt = w[0];
        let is_ptr = matches!(self.ty(rt)?, Type::Pointer(..));
        let suf = self.sel_suffix(rt)?;
        let cond = self.get(w[2])?;
        let a = if is_ptr { vec![self.opnd(w[3])?] } else { self.comps(w[3])? };
        let b = if is_ptr { vec![self.opnd(w[4])?] } else { self.comps(w[4])? };
        let vector_cond = matches!(&cond, Val::C(cs) if cs.len() > 1);
        let mut out = vec![];
        if !vector_cond {
            if let Val::C(cs) = &cond {
                if let Opnd::Imm(v) = cs[0] {
                    let pick = if v != 0 { a } else { b };
                    let val =
                        if is_ptr { Val::Addr(pick[0].clone(), 0, self.space_of_ptr_type(rt)?) } else { Val::C(pick) };
                    self.set(w[1], val);
                    return Ok(());
                }
            }
        }
        let mut pred = if vector_cond { P7 } else { self.set_p7(cond.clone())? };
        let conds = if let Val::C(cs) = &cond { cs.clone() } else { vec![] };
        for (k, (x, y)) in a.into_iter().zip(b).enumerate() {
            if vector_cond {
                pred = self.set_p7(Val::C(vec![conds[k].clone()]))?;
            }
            let d = self.nv();
            self.emit(ins(format!("selp.{suf}"), vec![Arg::D(d), Arg::U(x), Arg::U(y), Arg::R(pred.into())]));
            out.push(Opnd::V(d));
        }
        let v = if is_ptr { Val::Addr(out[0].clone(), 0, self.space_of_ptr_type(rt)?) } else { Val::C(out) };
        self.set(w[1], v);
        Ok(())
    }

    /// Compute a boolean value into predicate p7. Returns the predicate
    /// operand that holds the value (`p7` or `!p7`).
    fn set_p7(&mut self, c: Val) -> SimResult<&'static str> {
        match c {
            Val::Cmp(setp, p, q, neg) => {
                self.emit(ins(setp, vec![Arg::R(P7.into()), Arg::U(p), Arg::U(q)]));
                return Ok(if neg { "!p7" } else { P7 });
            }
            other => {
                let o = self.mat(&other)?;
                self.emit(ins("setp.ne.u32", vec![Arg::R(P7.into()), Arg::U(o), Arg::U(Opnd::Imm(0))]));
            }
        }
        Ok(P7)
    }

    fn un(&mut self, mn: &str, x: Opnd) -> Opnd {
        let d = self.nv();
        self.emit(ins(mn, vec![Arg::D(d), Arg::U(x)]));
        Opnd::V(d)
    }

    fn bin(&mut self, mn: &str, x: Opnd, y: Opnd) -> Opnd {
        let d = self.nv();
        self.emit(ins(mn, vec![Arg::D(d), Arg::U(x), Arg::U(y)]));
        Opnd::V(d)
    }

    fn tri(&mut self, mn: &str, x: Opnd, y: Opnd, z: Opnd) -> Opnd {
        let d = self.nv();
        self.emit(ins(mn, vec![Arg::D(d), Arg::U(x), Arg::U(y), Arg::U(z)]));
        Opnd::V(d)
    }

    /// OpenCL `pow`: |x|^y through the SFU (ex2/lg2), with the sign and the
    /// special cases of a negative base: an odd integer exponent keeps the
    /// sign, a non-integer one gives NaN; pow(x, 0) and pow(1, y) are 1.
    fn pow(&mut self, x: Opnd, y: Opnd) -> Opnd {
        let f = |v: f32| Opnd::Imm(v.to_bits());
        let p7 = || Arg::R(P7.into());
        let ax = self.un("abs.f32", x.clone());
        let l = self.un("lg2.f32", ax);
        let t = self.bin("mul.f32", l, y.clone());
        let r = self.un("ex2.f32", t);
        // y is an integer (NaN counts as not)?
        let yi = self.un("cvt.rzi.f32.f32", y.clone());
        self.emit(ins("setp.neu.f32", vec![p7(), Arg::U(yi), Arg::U(y.clone())]));
        let nonint = self.nv();
        self.emit(ins("selp.u32", vec![Arg::D(nonint), Arg::U(Opnd::Imm(1)), Arg::U(Opnd::Imm(0)), p7()]));
        // ...and odd? (every float >= 2^24 is even)
        let yh = self.bin("mul.f32", y.clone(), f(0.5));
        let th = self.un("cvt.rzi.f32.f32", yh.clone());
        self.emit(ins("setp.ne.f32", vec![p7(), Arg::U(th), Arg::U(yh)]));
        let odd = self.nv();
        self.emit(ins("selp.u32", vec![Arg::D(odd), Arg::U(Opnd::Imm(1)), Arg::U(Opnd::Imm(0)), p7()]));
        // Odd integer exponent: the result takes the sign of x.
        let isint = self.bin("xor.u32", Opnd::V(nonint), Opnd::Imm(1));
        let oddint = self.bin("and.u32", Opnd::V(odd), isint);
        let mask = self.bin("sub.u32", Opnd::Imm(0), oddint);
        let sx = self.bin("and.u32", x.clone(), Opnd::Imm(0x8000_0000));
        let sbit = self.bin("and.u32", sx, mask);
        let r = self.bin("or.u32", r, sbit);
        // Negative base with a non-integer exponent: NaN.
        self.emit(ins("setp.lt.f32", vec![p7(), Arg::U(x.clone()), Arg::U(f(0.0))]));
        let r1 = self.nv();
        self.emit(ins("selp.u32", vec![Arg::D(r1), Arg::U(Opnd::V(nonint)), Arg::U(Opnd::Imm(0)), p7()]));
        self.emit(ins("setp.ne.u32", vec![p7(), Arg::U(Opnd::V(r1)), Arg::U(Opnd::Imm(0))]));
        let r2 = self.nv();
        self.emit(ins("selp.f32", vec![Arg::D(r2), Arg::U(f(f32::NAN)), Arg::U(r), p7()]));
        // pow(x, +-0) = 1 and pow(1, y) = 1, even for NaN.
        self.emit(ins("setp.eq.f32", vec![p7(), Arg::U(y), Arg::U(f(0.0))]));
        let r3 = self.nv();
        self.emit(ins("selp.f32", vec![Arg::D(r3), Arg::U(f(1.0)), Arg::U(Opnd::V(r2)), p7()]));
        self.emit(ins("setp.eq.f32", vec![p7(), Arg::U(x), Arg::U(f(1.0))]));
        let r4 = self.nv();
        self.emit(ins("selp.f32", vec![Arg::D(r4), Arg::U(f(1.0)), Arg::U(Opnd::V(r3)), p7()]));
        Opnd::V(r4)
    }

    /// Floating-point remainder with the sign of `x` (OpenCL `fmod`, OpFRem).
    /// The residual x - trunc(x / y) * y is computed with one fma and then
    /// corrected by one |y| if the quotient was rounded up; the result is
    /// exact while |x / y| < 2^24.
    fn frem(&mut self, x: Opnd, y: Opnd) -> Opnd {
        let p7 = || Arg::R(P7.into());
        let q = self.bin("div.f32", x.clone(), y.clone());
        let t = self.un("cvt.rzi.f32.f32", q);
        let nt = self.un("neg.f32", t);
        let r = self.tri("fma.f32", nt, y.clone(), x.clone());
        let ay = self.un("abs.f32", y);
        let sx = self.bin("and.u32", x.clone(), Opnd::Imm(0x8000_0000));
        let say = self.bin("or.u32", ay.clone(), sx.clone());
        // r nonzero with the opposite sign of x: add copysign(|y|, x).
        let xr = self.bin("xor.u32", r.clone(), x);
        let differ = self.bin("shr.u32", xr, Opnd::Imm(31));
        self.emit(ins("setp.ne.f32", vec![p7(), Arg::U(r.clone()), Arg::U(Opnd::Imm(0))]));
        let fix = self.nv();
        self.emit(ins("selp.u32", vec![Arg::D(fix), Arg::U(differ), Arg::U(Opnd::Imm(0)), p7()]));
        let r1 = self.bin("add.f32", r.clone(), say.clone());
        self.emit(ins("setp.ne.u32", vec![p7(), Arg::U(Opnd::V(fix)), Arg::U(Opnd::Imm(0))]));
        let r2 = self.nv();
        self.emit(ins("selp.f32", vec![Arg::D(r2), Arg::U(r1), Arg::U(r), p7()]));
        // A zero result has the sign of x.
        self.emit(ins("setp.eq.f32", vec![p7(), Arg::U(Opnd::V(r2)), Arg::U(Opnd::Imm(0))]));
        let r3 = self.nv();
        self.emit(ins("selp.u32", vec![Arg::D(r3), Arg::U(sx), Arg::U(Opnd::V(r2)), p7()]));
        Opnd::V(r3)
    }

    fn ext_inst(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        if !self.m.ext_ocl.contains(&w[2]) {
            return Err(self.e("only the OpenCL.std extended instruction set is supported"));
        }
        let num = w[3];
        let n = self.ncomp(w[0])?;
        // Integer built-ins see narrow operands (char, short) normalized to
        // 32 bits: sign-extended for the signed forms, zero-extended otherwise.
        let int_sign = match num {
            141 | 142 | 149 | 156 | 158 | 160 => Some(true),
            150 | 151 | 152 | 157 | 159 | 161 | 166 | 202 | 203 => Some(false),
            _ => None,
        };
        let iw = match w.get(4) {
            Some(&a0) => match self.sk(self.rty(a0)?)? {
                Sk::I(b) => b,
                _ => 32,
            },
            None => 32,
        };
        if iw > 32 && matches!(num, 160 | 203 | 151 | 152 | 161 | 166) {
            return Err(self.e(format!("{} on 64-bit integers is not supported", ocl_name(num))));
        }
        let mut args: Vec<Vec<Opnd>> = vec![];
        for a in &w[4..] {
            let mut c = self.comps(*a)?;
            if let Some(signed) = int_sign {
                c = c.into_iter().map(|x| self.norm(x, iw, signed)).collect();
            }
            if c.len() == 1 && n > 1 {
                c = vec![c[0].clone(); n];
            }
            args.push(c);
        }
        let need = |k: usize, me: &Self| -> SimResult<()> {
            if args.len() < k {
                Err(me.e("missing built-in argument"))
            } else {
                Ok(())
            }
        };
        let f = |v: f32| Opnd::Imm(v.to_bits());
        let mut out = vec![];
        for c in 0..n {
            let a = |k: usize| args.get(k).map(|v| v[c].clone()).unwrap_or(Opnd::Imm(0));
            let r = match num {
                61 | 79 | 93 => {
                    need(1, self)?;
                    self.un("sqrt.f32", a(0))
                }
                56 | 77 | 91 => {
                    need(1, self)?;
                    self.un("rsqrt.f32", a(0))
                }
                23 => self.un("abs.f32", a(0)),
                28 | 98 => self.bin("min.f32", a(0), a(1)),
                27 | 97 => self.bin("max.f32", a(0), a(1)),
                57 | 78 | 92 => self.un("sin.f32", a(0)),
                14 | 67 | 81 => self.un("cos.f32", a(0)),
                62 | 80 | 94 => {
                    let s = self.un("sin.f32", a(0));
                    let co = self.un("cos.f32", a(0));
                    self.bin("div.f32", s, co)
                }
                20 | 70 | 84 => self.un("ex2.f32", a(0)),
                38 | 73 | 87 => self.un("lg2.f32", a(0)),
                19 | 69 | 83 => {
                    let t = self.bin("mul.f32", a(0), f(std::f32::consts::LOG2_E));
                    self.un("ex2.f32", t)
                }
                21 | 71 | 85 => {
                    let t = self.bin("mul.f32", a(0), f(std::f32::consts::LOG2_10));
                    self.un("ex2.f32", t)
                }
                37 | 72 | 86 => {
                    let t = self.un("lg2.f32", a(0));
                    self.bin("mul.f32", t, f(std::f32::consts::LN_2))
                }
                39 | 74 | 88 => {
                    let t = self.un("lg2.f32", a(0));
                    self.bin("mul.f32", t, f(std::f32::consts::LOG10_2))
                }
                48 => self.pow(a(0), a(1)),
                49 => {
                    let y = self.un("cvt.rn.f32.s32", a(1));
                    self.pow(a(0), y)
                }
                50 | 75 | 89 => {
                    let l = self.un("lg2.f32", a(0));
                    let t = self.bin("mul.f32", l, a(1));
                    self.un("ex2.f32", t)
                }
                26 | 42 => self.tri("fma.f32", a(0), a(1), a(2)),
                25 => self.un("cvt.rmi.f32.f32", a(0)),
                12 => self.un("cvt.rpi.f32.f32", a(0)),
                66 => self.un("cvt.rzi.f32.f32", a(0)),
                53 => self.un("cvt.rni.f32.f32", a(0)),
                55 => {
                    // Round half away from zero: trunc(x), plus copysign(1, x)
                    // when the dropped fraction is at least one half (x - trunc(x)
                    // is exact). floor(|x| + 0.5) would round 0.49999997 and
                    // odd integers above 2^23 up.
                    let x = a(0);
                    let t = self.un("cvt.rzi.f32.f32", x.clone());
                    let d = self.bin("sub.f32", x.clone(), t.clone());
                    let ad = self.un("abs.f32", d);
                    let sx = self.bin("and.u32", x, Opnd::Imm(0x8000_0000));
                    let one = self.bin("or.u32", sx, f(1.0));
                    let up = self.bin("add.f32", t.clone(), one);
                    self.emit(ins("setp.ge.f32", vec![Arg::R(P7.into()), Arg::U(ad), Arg::U(f(0.5))]));
                    let r = self.nv();
                    self.emit(ins("selp.f32", vec![Arg::D(r), Arg::U(up), Arg::U(t), Arg::R(P7.into())]));
                    Opnd::V(r)
                }
                76 | 90 => self.un("rcp.f32", a(0)),
                68 | 82 => self.bin("div.f32", a(0), a(1)),
                95 => {
                    let t = self.bin("max.f32", a(0), a(1));
                    self.bin("min.f32", t, a(2))
                }
                99 => {
                    let dlt = self.bin("sub.f32", a(1), a(0));
                    self.tri("fma.f32", dlt, a(2), a(0))
                }
                13 => {
                    let m = self.bin("and.u32", a(0), Opnd::Imm(0x7fff_ffff));
                    let s = self.bin("and.u32", a(1), Opnd::Imm(0x8000_0000));
                    self.bin("or.u32", m, s)
                }
                29 => self.frem(a(0), a(1)),
                141 => self.un("abs.s32", a(0)),
                201 => a(0),
                156 => self.bin("max.s32", a(0), a(1)),
                157 => self.bin("max.u32", a(0), a(1)),
                158 => self.bin("min.s32", a(0), a(1)),
                159 => self.bin("min.u32", a(0), a(1)),
                149 => {
                    let t = self.bin("max.s32", a(0), a(1));
                    self.bin("min.s32", t, a(2))
                }
                150 => {
                    let t = self.bin("max.u32", a(0), a(1));
                    self.bin("min.u32", t, a(2))
                }
                166 => self.un("popc.b32", a(0)),
                151 => {
                    // On the zero-extended value: minus the bits the narrow
                    // type does not have.
                    let z = self.un("clz.b32", a(0));
                    if iw < 32 {
                        self.bin("sub.u32", z, Opnd::Imm(32 - iw))
                    } else {
                        z
                    }
                }
                152 => {
                    // clz of the bit-reversed value; a narrow zero gives its
                    // width (the bit just above the type stops the count).
                    let mut x = a(0);
                    if iw < 32 {
                        x = self.bin("or.u32", x, Opnd::Imm(1 << iw));
                    }
                    let r = self.un("brev.b32", x);
                    self.un("clz.b32", r)
                }
                161 => {
                    // (x << n) | (x >> (width - n)) with n = amount mod width,
                    // on the zero-extended value; the right shift count is
                    // taken mod width too, so n == 0 gives x | x.
                    let m = Opnd::Imm(iw - 1);
                    match a(1) {
                        Opnd::Imm(k) if k & (iw - 1) == 0 => a(0),
                        Opnd::Imm(k) => {
                            let hi = self.bin("shl.u32", a(0), Opnd::Imm(k & (iw - 1)));
                            let lo = self.bin("shr.u32", a(0), Opnd::Imm(iw - (k & (iw - 1))));
                            self.bin("or.u32", hi, lo)
                        }
                        k => {
                            let n = self.bin("and.u32", k, m.clone());
                            let hi = self.bin("shl.u32", a(0), n.clone());
                            let neg = self.bin("sub.u32", Opnd::Imm(0), n);
                            let rn = self.bin("and.u32", neg, m);
                            let lo = self.bin("shr.u32", a(0), rn);
                            self.bin("or.u32", hi, lo)
                        }
                    }
                }
                160 | 203 if iw < 32 => {
                    // The full product of normalized narrow operands fits in
                    // 32 bits; its high half is a shift away.
                    let p = self.bin("mul.lo.u32", a(0), a(1));
                    self.bin(if num == 160 { "shr.s32" } else { "shr.u32" }, p, Opnd::Imm(iw))
                }
                160 => self.bin("mul.hi.s32", a(0), a(1)),
                203 => self.bin("mul.hi.u32", a(0), a(1)),
                167 | 168 => self.tri("mad.lo.u32", a(0), a(1), a(2)),
                169 | 170 => self.bin("mul.u32", a(0), a(1)),
                142 | 202 => {
                    // max - min: |a - b| does not fit the signed type.
                    let t = if num == 142 { "s32" } else { "u32" };
                    let hi = self.bin(&format!("max.{t}"), a(0), a(1));
                    let lo = self.bin(&format!("min.{t}"), a(0), a(1));
                    self.bin("sub.u32", hi, lo)
                }
                other => {
                    return Err(
                        self.e(format!("OpenCL built-in function #{other} ({}) is not supported", ocl_name(other)))
                    )
                }
            };
            out.push(r);
        }
        self.set(w[1], Val::C(out));
        Ok(())
    }

    fn atomic_op(&mut self, ptr: u32, rt: u32, opname: &str, ty: &str, vals: Vec<Opnd>) -> SimResult<Opnd> {
        let (b, off, sp) = self.addr(ptr)?;
        let _ = rt;
        let d = self.nv();
        let mut args = vec![Arg::D(d), Self::mem_arg(&b, off)];
        args.extend(vals.into_iter().map(Arg::U));
        self.emit(ins(format!("atom.{}.{opname}.{ty}", Self::space_str(sp)), args));
        Ok(Opnd::V(d))
    }

    fn atomic(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let rt = w[0];
        let sk = self.sk(rt)?;
        if !matches!(sk, Sk::I(32) | Sk::F) {
            return Err(self.e("atomics are only supported on 32-bit int, uint and float"));
        }
        let fl = sk == Sk::F;
        let ty = if fl { "f32" } else { "u32" };
        let p = w[2];
        let r = match i.op {
            op::ATOMIC_I_INCREMENT => self.atomic_op(p, rt, "add", "u32", vec![Opnd::Imm(1)])?,
            op::ATOMIC_I_DECREMENT => self.atomic_op(p, rt, "add", "u32", vec![Opnd::Imm(u32::MAX)])?,
            op::ATOMIC_COMPARE_EXCHANGE | op::ATOMIC_COMPARE_EXCHANGE_WEAK => {
                let val = self.opnd(w[6])?;
                let cmp = self.opnd(w[7])?;
                self.atomic_op(p, rt, "cas", "u32", vec![cmp, val])?
            }
            _ => {
                let v = self.opnd(w[5])?;
                let (name, t) = match i.op {
                    op::ATOMIC_EXCHANGE => ("exch", ty),
                    op::ATOMIC_I_ADD => ("add", "u32"),
                    op::ATOMIC_F_ADD_EXT => ("add", "f32"),
                    op::ATOMIC_I_SUB => {
                        let n = self.bin("sub.u32", Opnd::Imm(0), v);
                        let r = self.atomic_op(p, rt, "add", "u32", vec![n])?;
                        self.set(w[1], Val::C(vec![r]));
                        return Ok(());
                    }
                    op::ATOMIC_S_MIN => ("min", "s32"),
                    op::ATOMIC_U_MIN => ("min", "u32"),
                    op::ATOMIC_S_MAX => ("max", "s32"),
                    op::ATOMIC_U_MAX => ("max", "u32"),
                    op::ATOMIC_AND => ("and", "u32"),
                    op::ATOMIC_OR => ("or", "u32"),
                    op::ATOMIC_XOR => ("xor", "u32"),
                    o => return Err(self.e(format!("unsupported atomic opcode {o}"))),
                };
                self.atomic_op(p, rt, name, t, vec![v])?
            }
        };
        self.set(w[1], Val::C(vec![r]));
        Ok(())
    }

    /// A register operand (shuffle sources must be registers).
    fn in_reg(&mut self, o: Opnd) -> Opnd {
        match o {
            Opnd::V(_) => o,
            other => self.un("mov.u32", other),
        }
    }

    /// `sub_group_barrier`. The lanes of a sub-group run in lockstep under
    /// SIMT, but not under the ITS and MIMD execution models, so the barrier
    /// is a sub-group collective (a vote whose result is unused): under MIMD
    /// a thread waits there for the other threads of its sub-group. Local
    /// memory needs no fence (a CU's sub-groups see its accesses in order);
    /// a global fence adds `membar`.
    fn subgroup_barrier(&mut self, global: bool) {
        if global {
            self.emit(ins("membar", vec![]));
        }
        self.emit(ins("vote.any.pred", vec![Arg::R(P7.into()), Arg::R(P7.into())]));
    }

    /// The value type of a sub-group function: a scalar 32-bit int or float.
    fn group_type(&self, t: u32) -> SimResult<Sk> {
        let sk = self.sk(t)?;
        if !matches!(sk, Sk::F | Sk::I(32)) || self.ncomp(t)? != 1 {
            return Err(self.e(format!(
                "sub-group functions on `{}` are not supported; they work on int, uint and float \
                 (cast 64-bit values such as size_t to int or uint)",
                self.type_name(t)
            )));
        }
        Ok(sk)
    }

    /// SPIR-V group instructions (clang's lowering of the cl_khr_subgroups,
    /// cl_khr_subgroup_shuffle and cl_khr_subgroup_shuffle_relative
    /// functions) at sub-group scope.
    fn group(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        match self.const_u64(w[2]) {
            Some(SCOPE_SUBGROUP) => {}
            Some(SCOPE_WORKGROUP) => {
                return Err(self
                    .e("work-group collective functions (work_group_broadcast, work_group_reduce_*, ...) are not \
                     supported; use the sub-group functions with __local memory and barrier()"))
            }
            _ => return Err(self.e("group instructions are only supported at sub-group scope")),
        }
        let r = match i.op {
            op::GROUP_ALL | op::GROUP_ANY => {
                let c = self.get(w[3])?;
                let p = self.set_p7(c)?;
                let mode = if i.op == op::GROUP_ANY { "vote.any.pred" } else { "vote.all.pred" };
                self.emit(ins(mode, vec![Arg::R(P7.into()), Arg::R(p.into())]));
                let d = self.nv();
                self.emit(ins(
                    "selp.u32",
                    vec![Arg::D(d), Arg::U(Opnd::Imm(1)), Arg::U(Opnd::Imm(0)), Arg::R(P7.into())],
                ));
                Opnd::V(d)
            }
            op::GROUP_BROADCAST | op::GROUP_NON_UNIFORM_SHUFFLE..=op::GROUP_NON_UNIFORM_SHUFFLE_DOWN => {
                self.group_type(w[0])?;
                let mode = match i.op {
                    op::GROUP_BROADCAST | op::GROUP_NON_UNIFORM_SHUFFLE => "idx",
                    op::GROUP_NON_UNIFORM_SHUFFLE_XOR => "bfly",
                    op::GROUP_NON_UNIFORM_SHUFFLE_UP => "up",
                    _ => "down",
                };
                let lane = self.comps(w[4])?;
                if lane.len() != 1 {
                    return Err(self.e("sub-group broadcast takes a scalar sub-group local id"));
                }
                let v = self.opnd(w[3])?;
                let v = self.in_reg(v);
                self.bin(&format!("shfl.{mode}.b32"), v, lane[0].clone())
            }
            _ => {
                let sk = self.group_type(w[0])?;
                let (aop, ty) = match i.op {
                    op::GROUP_I_ADD => ("add", "u32"),
                    op::GROUP_F_ADD => ("add", "f32"),
                    op::GROUP_F_MIN => ("min", "f32"),
                    op::GROUP_U_MIN => ("min", "u32"),
                    op::GROUP_S_MIN => ("min", "s32"),
                    op::GROUP_F_MAX => ("max", "f32"),
                    op::GROUP_U_MAX => ("max", "u32"),
                    _ => ("max", "s32"),
                };
                if (ty == "f32") != (sk == Sk::F) {
                    return Err(self.e("group operation type mismatch"));
                }
                let base = match w[3] {
                    0 => "sgreduce",
                    1 => "sgscan",
                    2 => "sgscan.excl",
                    g => return Err(self.e(format!("group operation {g} (clustered or partitioned) is not supported"))),
                };
                let v = self.opnd(w[4])?;
                self.un(&format!("{base}.{aop}.{ty}"), v)
            }
        };
        self.set(w[1], Val::C(vec![r]));
        Ok(())
    }

    /// Calls to built-in functions that clang did not lower to SPIR-V
    /// instructions (some atomics, `sub_group_barrier`). User functions must
    /// be inlined.
    fn call(&mut self, i: &Inst) -> SimResult<()> {
        let w = &i.w;
        let callee = w[2];
        let name = self.m.names.get(&callee).cloned().unwrap_or_else(|| format!("%{callee}"));
        let has_body = self.m.funcs.get(&callee).map(|f| !f.blocks.is_empty()).unwrap_or(false);
        let base = demangle(&name);
        if has_body {
            return Err(self.e(format!(
                "call to `{base}` was not inlined; kernels must not call other kernels or non-inlinable functions"
            )));
        }
        if base == "sub_group_barrier" {
            // sub_group_barrier(flags [, scope]): a global fence orders global
            // memory too (an unknown flags value counts as one).
            let global = self.const_u64(w[3]).is_none_or(|f| f & CLK_GLOBAL_MEM_FENCE != 0);
            self.subgroup_barrier(global);
            return Ok(());
        }
        let suffix = name.chars().last().unwrap_or('i');
        let ty = match suffix {
            'i' => "s32",
            'j' => "u32",
            'f' => "f32",
            _ if base.starts_with("atom") => {
                return Err(self
                    .e(format!("`{base}` on this type is not supported: atomics work on 32-bit int, uint and float")))
            }
            _ => "s32",
        };
        let args = &w[3..];
        let r = match base.as_str() {
            "atomic_add" | "atom_add" => {
                let v = self.opnd(args[1])?;
                self.atomic_op(args[0], w[0], "add", if ty == "f32" { "f32" } else { "u32" }, vec![v])?
            }
            "atomic_sub" | "atom_sub" => {
                let v = self.opnd(args[1])?;
                let n = self.bin("sub.u32", Opnd::Imm(0), v);
                self.atomic_op(args[0], w[0], "add", "u32", vec![n])?
            }
            "atomic_inc" | "atom_inc" => self.atomic_op(args[0], w[0], "add", "u32", vec![Opnd::Imm(1)])?,
            "atomic_dec" | "atom_dec" => self.atomic_op(args[0], w[0], "add", "u32", vec![Opnd::Imm(u32::MAX)])?,
            "atomic_min" | "atom_min" => {
                let v = self.opnd(args[1])?;
                self.atomic_op(args[0], w[0], "min", ty, vec![v])?
            }
            "atomic_max" | "atom_max" => {
                let v = self.opnd(args[1])?;
                self.atomic_op(args[0], w[0], "max", ty, vec![v])?
            }
            "atomic_xchg" | "atom_xchg" => {
                let v = self.opnd(args[1])?;
                self.atomic_op(args[0], w[0], "exch", if ty == "f32" { "f32" } else { "u32" }, vec![v])?
            }
            "atomic_and" | "atom_and" | "atomic_or" | "atom_or" | "atomic_xor" | "atom_xor" => {
                let v = self.opnd(args[1])?;
                let o = base.trim_start_matches("atomic_").trim_start_matches("atom_").to_string();
                self.atomic_op(args[0], w[0], &o, "u32", vec![v])?
            }
            "atomic_cmpxchg" | "atom_cmpxchg" => {
                let c = self.opnd(args[1])?;
                let v = self.opnd(args[2])?;
                self.atomic_op(args[0], w[0], "cas", "u32", vec![c, v])?
            }
            other => {
                return Err(self.e(format!("call to unsupported built-in function `{other}`")));
            }
        };
        self.set(w[1], Val::C(vec![r]));
        Ok(())
    }
}

/// Base name of an Itanium-mangled OpenCL builtin (`_Z10atomic_minPU3AS1Vii` -> `atomic_min`).
fn demangle(s: &str) -> String {
    if let Some(rest) = s.strip_prefix("_Z") {
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<usize>() {
            let start = digits.len();
            if rest.len() >= start + n {
                return rest[start..start + n].to_string();
            }
        }
    }
    s.to_string()
}

fn ocl_name(n: u32) -> &'static str {
    match n {
        0 => "acos",
        3 => "asin",
        6 => "atan",
        7 => "atan2",
        11 => "cbrt",
        15 => "cosh",
        18 => "erf",
        22 => "expm1",
        30 => "fract",
        32 => "hypot",
        34 => "ldexp",
        40 => "log1p",
        51 => "remainder",
        59 => "sinh",
        63 => "tanh",
        143 => "add_sat",
        151 => "clz",
        152 => "ctz",
        161 => "rotate",
        162 => "sub_sat",
        166 => "popcount",
        184 => "printf",
        _ => "see the OpenCL.std specification",
    }
}

// --------------------------------------------------- liveness & alloc
struct Layout {
    order: Vec<usize>,
    /// For each block (index): (start, term use position, end).
    pos: HashMap<usize, (u32, u32, u32)>,
}

fn inst_uses(i: &Ins) -> impl Iterator<Item = u32> + '_ {
    i.args.iter().filter_map(|a| match a {
        Arg::U(Opnd::V(v)) | Arg::M(Opnd::V(v), _) => Some(*v),
        _ => None,
    })
}

fn inst_defs(i: &Ins) -> impl Iterator<Item = u32> + '_ {
    i.args.iter().filter_map(|a| match a {
        Arg::D(v) => Some(*v),
        _ => None,
    })
}

fn term_insts(t: &Term) -> &[Ins] {
    match t {
        Term::Cond { pre, .. } => pre,
        _ => &[],
    }
}

fn term_uses(t: &Term) -> Vec<u32> {
    let mut v: Vec<u32> = term_insts(t).iter().flat_map(|i| inst_uses(i).collect::<Vec<_>>()).collect();
    if let Term::Switch { sel: Opnd::V(x), .. } = t {
        v.push(*x);
    }
    v
}

impl<'m> Tr<'m> {
    fn layout(&self) -> SimResult<Layout> {
        // Reverse post-order from the entry block.
        let n = self.blocks.len();
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        seen[0] = true;
        while let Some((b, k)) = stack.pop() {
            let succs = self.blocks[b].term.succs();
            if k < succs.len() {
                stack.push((b, k + 1));
                let s = *self.bidx.get(&succs[k]).ok_or_else(|| err("branch to an unknown block"))?;
                if !seen[s] {
                    seen[s] = true;
                    stack.push((s, 0));
                }
            } else {
                post.push(b);
            }
        }
        post.reverse();
        let mut pos = HashMap::new();
        let mut p = 0u32;
        for &b in &post {
            let bb = &self.blocks[b];
            let start = p;
            p += 2 * bb.insts.len() as u32 + 2 * term_insts(&bb.term).len() as u32;
            let tu = p;
            p += 2;
            pos.insert(b, (start, tu, tu + 1));
        }
        Ok(Layout { order: post, pos })
    }

    /// Linear-scan register allocation over live-interval hulls.
    fn allocate(&self, lay: &Layout) -> SimResult<(HashMap<u32, u32>, u32)> {
        let nb = self.blocks.len();
        let mut uses: Vec<HashSet<u32>> = vec![HashSet::new(); nb];
        let mut defs: Vec<HashSet<u32>> = vec![HashSet::new(); nb];
        for &b in &lay.order {
            let bb = &self.blocks[b];
            for (d, _) in &bb.phis {
                defs[b].insert(*d);
            }
            let all: Vec<&Ins> = bb.insts.iter().chain(term_insts(&bb.term)).collect();
            for i in all {
                for u in inst_uses(i) {
                    if !defs[b].contains(&u) {
                        uses[b].insert(u);
                    }
                }
                for d in inst_defs(i) {
                    defs[b].insert(d);
                }
            }
            if let Term::Switch { sel: Opnd::V(x), .. } = &bb.term {
                if !defs[b].contains(x) {
                    uses[b].insert(*x);
                }
            }
        }
        // Edge uses: phi sources per (pred, succ).
        let mut edge_uses: HashMap<(u32, usize), Vec<u32>> = HashMap::new();
        for &b in &lay.order {
            for (_, srcs) in &self.blocks[b].phis {
                for (pred, o) in srcs {
                    if let Opnd::V(v) = o {
                        edge_uses.entry((*pred, b)).or_default().push(*v);
                    }
                }
            }
        }
        let mut live_in: Vec<HashSet<u32>> = vec![HashSet::new(); nb];
        let mut live_out: Vec<HashSet<u32>> = vec![HashSet::new(); nb];
        let mut changed = true;
        while changed {
            changed = false;
            for &b in lay.order.iter().rev() {
                let mut out: HashSet<u32> = HashSet::new();
                for s in self.blocks[b].term.succs() {
                    let si = self.bidx[&s];
                    out.extend(live_in[si].iter().copied());
                    if let Some(e) = edge_uses.get(&(self.blocks[b].label, si)) {
                        out.extend(e.iter().copied());
                    }
                }
                let mut inn: HashSet<u32> = uses[b].clone();
                for v in &out {
                    if !defs[b].contains(v) {
                        inn.insert(*v);
                    }
                }
                if out != live_out[b] || inn != live_in[b] {
                    live_out[b] = out;
                    live_in[b] = inn;
                    changed = true;
                }
            }
        }
        let mut iv: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut ext = |v: u32, p: u32| {
            let e = iv.entry(v).or_insert((p, p));
            e.0 = e.0.min(p);
            e.1 = e.1.max(p);
        };
        for &b in &lay.order {
            let (start, tu, end) = lay.pos[&b];
            let bb = &self.blocks[b];
            let mut p = start;
            for i in bb.insts.iter().chain(term_insts(&bb.term)) {
                for u in inst_uses(i) {
                    ext(u, p);
                }
                for d in inst_defs(i) {
                    ext(d, p + 1);
                }
                p += 2;
            }
            for u in term_uses(&bb.term) {
                ext(u, tu);
            }
            for v in &live_in[b] {
                ext(*v, start);
            }
            for v in &live_out[b] {
                ext(*v, end);
            }
            for (d, srcs) in &bb.phis {
                ext(*d, start);
                for (pred, o) in srcs {
                    if let Some(&pi) = self.bidx.get(pred) {
                        if let Some(&(_, ptu, pend)) = lay.pos.get(&pi) {
                            ext(*d, pend);
                            if let Opnd::V(v) = o {
                                ext(*v, ptu);
                            }
                        }
                    }
                }
            }
        }
        let mut ivs: Vec<(u32, u32, u32)> = iv.into_iter().map(|(v, (s, e))| (s, e, v)).collect();
        ivs.sort();
        let mut active: Vec<(u32, u32)> = Vec::new(); // (end, reg)
        let mut free: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        let mut next_reg = 0u32;
        let mut map = HashMap::new();
        for (s, e, v) in ivs {
            active.retain(|&(end, r)| {
                if end < s {
                    free.insert(r);
                    false
                } else {
                    true
                }
            });
            let r = match free.iter().next().copied() {
                Some(r) => {
                    free.remove(&r);
                    r
                }
                None => {
                    next_reg += 1;
                    next_reg - 1
                }
            };
            map.insert(v, r);
            active.push((e, r));
        }
        if next_reg > 250 {
            return Err(err(format!(
                "kernel needs {next_reg} registers per work-item; the SIMT ISA has 256 (simplify the kernel)"
            )));
        }
        Ok((map, next_reg))
    }

    fn emit_text(&self, name: &str) -> SimResult<String> {
        let lay = self.layout()?;
        let (regs, nregs) = self.allocate(&lay)?;
        let scratch = nregs; // phi-cycle temporary
        let label_of: HashMap<u32, String> =
            lay.order.iter().enumerate().map(|(k, &b)| (self.blocks[b].label, format!("BB{k}"))).collect();
        let r = |v: u32| -> String { format!("r{}", regs.get(&v).copied().unwrap_or(0)) };
        let fmt_imm = |x: u32, float: bool| -> String {
            if float {
                format!("0f{x:08X}")
            } else {
                format!("{}", x as i32)
            }
        };
        let fmt_op = |o: &Opnd, float: bool| -> String {
            match o {
                Opnd::V(v) => r(*v),
                Opnd::Imm(x) => fmt_imm(*x, float),
                Opnd::S(s) => s.to_string(),
            }
        };
        let fmt_ins = |i: &Ins| -> String {
            // Immediate format follows the operand type: cvt's source type,
            // otherwise the instruction type.
            let parts: Vec<&str> = i.op.split('.').collect();
            let float = if parts[0] == "cvt" { parts.last() == Some(&"f32") } else { parts.contains(&"f32") };
            let args: Vec<String> = i
                .args
                .iter()
                .map(|a| match a {
                    Arg::D(v) => r(*v),
                    Arg::U(o) => fmt_op(o, float),
                    Arg::M(Opnd::Imm(x), _) => format!("[{}]", *x as i32),
                    Arg::M(b, off) => {
                        let base = fmt_op(b, false);
                        if *off == 0 {
                            format!("[{base}]")
                        } else if *off > 0 {
                            format!("[{base}+{off}]")
                        } else {
                            format!("[{base}{off}]")
                        }
                    }
                    Arg::R(s) => s.clone(),
                })
                .collect();
            let g = i.guard.as_ref().map(|g| format!("{g} ")).unwrap_or_default();
            if args.is_empty() {
                format!("    {g}{}", i.op)
            } else {
                format!("    {g}{} {}", i.op, args.join(", "))
            }
        };
        // Parallel copies for the edge pred -> succ.
        let copies = |pred_label: u32, succ: usize| -> Vec<String> {
            let mut moves: Vec<(u32, String, Option<u32>)> = vec![]; // (dst reg, src text, src reg)
            for (d, srcs) in &self.blocks[succ].phis {
                if let Some((_, o)) = srcs.iter().find(|(p, _)| *p == pred_label) {
                    let dr = regs.get(d).copied().unwrap_or(0);
                    let (txt, sr) = match o {
                        Opnd::V(v) => {
                            let x = regs.get(v).copied().unwrap_or(0);
                            (format!("r{x}"), Some(x))
                        }
                        other => (fmt_op(other, false), None),
                    };
                    if sr != Some(dr) {
                        moves.push((dr, txt, sr));
                    }
                }
            }
            let mut out = vec![];
            while !moves.is_empty() {
                let pos = moves.iter().position(|(d, _, _)| !moves.iter().any(|(_, _, s)| *s == Some(*d)));
                match pos {
                    Some(k) => {
                        let (d, t, _) = moves.remove(k);
                        out.push(format!("    mov.b32 r{d}, {t}"));
                    }
                    None => {
                        // A cycle: save one source to the scratch register.
                        let (_, _, s) = moves[0].clone();
                        let s = s.unwrap();
                        out.push(format!("    mov.b32 r{scratch}, r{s}"));
                        for m in moves.iter_mut() {
                            if m.2 == Some(s) {
                                m.1 = format!("r{scratch}");
                                m.2 = None;
                            }
                        }
                    }
                }
            }
            out
        };
        let mut body = String::new();
        let mut edges: Vec<(String, Vec<String>, String)> = vec![];
        let mut edge_n = 0;
        for (k, &b) in lay.order.iter().enumerate() {
            let bb = &self.blocks[b];
            let next = lay.order.get(k + 1).map(|&n| self.blocks[n].label);
            let _ = writeln!(body, "{}:", label_of[&bb.label]);
            for i in &bb.insts {
                let _ = writeln!(body, "{}", fmt_ins(i));
            }
            let succs = bb.term.succs();
            // Target label for an edge, creating an edge block for phi copies.
            let mut target = |s: u32, multi: bool| -> String {
                let si = self.bidx[&s];
                let cps = copies(bb.label, si);
                if multi && !cps.is_empty() {
                    let l = format!("EDGE{edge_n}");
                    edge_n += 1;
                    edges.push((l.clone(), cps, label_of[&s].clone()));
                    l
                } else {
                    label_of[&s].clone()
                }
            };
            match &bb.term {
                Term::Br(t) => {
                    for c in copies(bb.label, self.bidx[t]) {
                        let _ = writeln!(body, "{c}");
                    }
                    if next != Some(*t) {
                        let _ = writeln!(body, "    bra {}", label_of[t]);
                    }
                }
                Term::Cond { pre, t, f } => {
                    if succs.len() == 1 {
                        for c in copies(bb.label, self.bidx[t]) {
                            let _ = writeln!(body, "{c}");
                        }
                        if next != Some(*t) {
                            let _ = writeln!(body, "    bra {}", label_of[t]);
                        }
                    } else {
                        for i in pre {
                            let _ = writeln!(body, "{}", fmt_ins(i));
                        }
                        let tl = target(*t, true);
                        let fl = target(*f, true);
                        let f_next = next == Some(*f) && fl == label_of[f];
                        let t_next = next == Some(*t) && tl == label_of[t];
                        if f_next {
                            let _ = writeln!(body, "    @p7 bra {tl}");
                        } else if t_next {
                            let _ = writeln!(body, "    @!p7 bra {fl}");
                        } else {
                            let _ = writeln!(body, "    @p7 bra {tl}");
                            let _ = writeln!(body, "    bra {fl}");
                        }
                    }
                }
                Term::Switch { sel, cases, default } => {
                    let multi = succs.len() > 1;
                    for (lit, l) in cases {
                        let tl = target(*l, multi);
                        let _ = writeln!(body, "    setp.eq.u32 p7, {}, {}", fmt_op(sel, false), *lit as i32);
                        let _ = writeln!(body, "    @p7 bra {tl}");
                    }
                    let dl = target(*default, multi);
                    let _ = writeln!(body, "    bra {dl}");
                }
                Term::Exit | Term::None => {
                    let _ = writeln!(body, "    exit");
                }
            }
        }
        for (l, cps, t) in &edges {
            let _ = writeln!(body, "{l}:");
            for c in cps {
                let _ = writeln!(body, "{c}");
            }
            let _ = writeln!(body, "    bra {t}");
        }
        let mut out = String::new();
        let _ = writeln!(out, "// Generated by simpipe from SPIR-V (OpenCL C kernel `{name}`).");
        let _ = writeln!(out, "// Parameters (ld.param index):");
        for p in &self.params_desc {
            let _ = writeln!(out, "//   {p}");
        }
        let _ = writeln!(out, ".kernel {name}");
        if self.shared_size > 0 {
            let _ = writeln!(out, ".shared {}", self.shared_size);
        }
        out.push_str(&body);
        Ok(out)
    }
}

/// Translate kernel `name` (or the first kernel) of a SPIR-V module to SIMT
/// assembly text.
pub fn to_simt(bytes: &[u8], name: Option<&str>) -> SimResult<String> {
    let m = parse(bytes)?;
    if m.entries.is_empty() {
        return Err(err("module has no kernel entry points"));
    }
    let (fid, kname) = match name {
        Some(n) => m.entries.iter().find(|e| e.1 == n).cloned().ok_or_else(|| {
            err(format!(
                "kernel `{n}` not found; available: {}",
                m.entries.iter().map(|e| e.1.as_str()).collect::<Vec<_>>().join(", ")
            ))
        })?,
        None => m.entries[0].clone(),
    };
    let f = m.funcs.get(&fid).cloned().ok_or_else(|| err("entry point has no body"))?;
    if f.blocks.is_empty() {
        return Err(err("entry point has no body"));
    }
    let mut t = Tr {
        m: &m,
        vals: HashMap::new(),
        nv: 0,
        blocks: vec![],
        bidx: HashMap::new(),
        cur: 0,
        entry_extra: vec![],
        builtin_cache: HashMap::new(),
        shared_off: HashMap::new(),
        shared_size: 0,
        ext64: HashMap::new(),
        uses: HashMap::new(),
        pending_phis: vec![],
        line: None,
        params_desc: vec![],
    };
    // __local variables (module-scope Workgroup variables) used by this kernel.
    let mut used: HashSet<u32> = HashSet::new();
    for (_, insts) in &f.blocks {
        for i in insts {
            used.extend(i.w.iter().copied());
        }
    }
    let mut locals: Vec<u32> = m.gvars.keys().copied().filter(|g| used.contains(g)).collect();
    locals.sort();
    for g in locals {
        let pt = m.gvars[&g];
        if let Some(Type::Pointer(sc, pointee)) = m.types.get(&pt) {
            match *sc {
                SC_WORKGROUP => {
                    let size = t.size_of(*pointee)?;
                    let al = t.align_of(*pointee)?.max(4);
                    let off = t.shared_size.div_ceil(al) * al;
                    t.shared_off.insert(g, off);
                    t.shared_size = off + size;
                }
                SC_INPUT => {}
                _ => {}
            }
        }
    }
    t.lower_fn(&f)?;
    t.emit_text(&kname)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demangles_builtin_names() {
        assert_eq!(demangle("_Z10atomic_minPU3AS1Vii"), "atomic_min");
        assert_eq!(demangle("_Z11atomic_xchgPU3AS1Vii"), "atomic_xchg");
        assert_eq!(demangle("plain"), "plain");
    }

    #[test]
    fn spec_constant_ops_fold_at_load_time() {
        let mut m = Module::default();
        m.types.insert(1, Type::Int(32));
        m.types.insert(2, Type::Int(16));
        m.consts.insert(10, Const::Scalar(7));
        m.consts.insert(11, Const::Scalar(0xffff_fffe)); // -2 as a 32-bit int
        m.consts.insert(12, Const::Scalar(0x8000)); // -32768 as a 16-bit int
        m.rtypes.insert(12, 2);
        m.consts.insert(13, Const::Scalar(0));
        m.undefs.insert(20);
        let fold = |opc: u16, args: &[u32]| fold_spec_op(&m, 1, opc, args);
        let val = |r: SimResult<Option<Const>>| match r {
            Ok(Some(Const::Scalar(v))) => Some(v),
            _ => None,
        };
        // An operation on undef is undef; a bitcast keeps the bits.
        assert!(matches!(fold(op::BITCAST, &[20]), Ok(None)));
        assert!(matches!(fold(op::I_ADD, &[10, 20]), Ok(None)));
        assert_eq!(val(fold(op::BITCAST, &[10])), Some(7));
        assert_eq!(val(fold(op::I_ADD, &[10, 11])), Some(5));
        assert_eq!(val(fold(op::I_SUB, &[10, 11])), Some(9));
        assert_eq!(val(fold(op::S_DIV, &[11, 10])), Some(0)); // -2 / 7 truncates to 0
        assert_eq!(val(fold(op::U_DIV, &[11, 10])), Some(0xffff_fffe / 7));
        assert_eq!(val(fold(op::SHIFT_RIGHT_ARITHMETIC, &[11, 10])), Some(0xffff_ffff));
        assert_eq!(val(fold(op::S_CONVERT, &[12])), Some(0xffff_8000));
        assert_eq!(val(fold(op::U_CONVERT, &[12])), Some(0x8000));
        assert!(fold(op::SHIFT_LEFT_LOGICAL, &[10, 10 + 100]).is_err()); // unknown operand
        assert!(fold(op::U_DIV, &[10, 13]).is_err());
        assert!(fold(op::F_ADD, &[10, 10]).is_err());
    }

    #[test]
    fn translates_spec_constant_ops_from_clang_21() {
        // clang 21 (Ubuntu 26.04) compiled testdata/spec_constant_op.cl, a
        // kernel from the OpenCL fuzz test, with OpSpecConstantOp Bitcast of
        // OpUndef in two vector constants.
        let spv = include_bytes!("testdata/spec_constant_op.spv");
        let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(words.iter().any(|w| w & 0xffff == op::SPEC_CONSTANT_OP as u32));
        let simt = to_simt(spv, Some("k0")).expect("translates");
        assert!(simt.contains("k0"));
    }

    #[test]
    fn rejects_garbage() {
        assert!(to_simt(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], None).is_err());
    }
}
