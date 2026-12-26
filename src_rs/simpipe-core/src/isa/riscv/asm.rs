//! A two-pass RISC-V (RV64GC subset, 32-bit encodings) assembler.
//!
//! Supports labels (including numeric local labels `1:` / `1b` / `1f`),
//! sections (`.text`, `.data`, `.rodata`, `.bss`), data directives, `.equ`,
//! `%hi/%lo/%pcrel_hi/%pcrel_lo` relocations and the standard
//! pseudo-instructions (`li`, `la`, `mv`, `call`, `ret`, `beqz`, ...).
//! It allows simulating hand-written programs without any cross toolchain.

use std::collections::HashMap;

use super::decode::{Op, RegFile};
use super::disasm::mnemonic;
use crate::loader::{LoadedImage, Symbol};
use crate::mem::GuestMemory;
use crate::types::{Isa, SimError, SimResult};

pub const TEXT_BASE: u64 = 0x1_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fmt {
    R,
    R1,
    I,
    Is6,
    Is5,
    L,
    S,
    B,
    U,
    J,
    N,
    Csr,
    CsrI,
    Amo,
    Lr,
    Fr,
    Fr4,
    F1,
    /// Zicbom/Zicboz: `cbo.x (rs1)`; the operation is in `f7`.
    Cbo,
    /// Zicbop: `prefetch.x off(rs1)` (offset a multiple of 32); the
    /// selector is in `rs2`.
    Pref,
}

#[derive(Clone, Copy, Debug)]
struct Enc {
    op: Op,
    fmt: Fmt,
    opcode: u32,
    f3: u32,
    f7: u32,
    rs2: u32,
    /// For FP ops: whether f3 is a rounding mode (assembler may override).
    rm: bool,
}

const fn e(op: Op, fmt: Fmt, opcode: u32, f3: u32, f7: u32, rs2: u32, rm: bool) -> Enc {
    Enc { op, fmt, opcode, f3, f7, rs2, rm }
}

#[rustfmt::skip]
const TABLE: &[Enc] = {
    use Op::*;
    use Fmt::*;
    &[
        e(LUI, U, 0x37, 0, 0, 0, false), e(AUIPC, U, 0x17, 0, 0, 0, false),
        e(JAL, J, 0x6f, 0, 0, 0, false), e(JALR, I, 0x67, 0, 0, 0, false),
        e(BEQ, B, 0x63, 0, 0, 0, false), e(BNE, B, 0x63, 1, 0, 0, false), e(BLT, B, 0x63, 4, 0, 0, false),
        e(BGE, B, 0x63, 5, 0, 0, false), e(BLTU, B, 0x63, 6, 0, 0, false), e(BGEU, B, 0x63, 7, 0, 0, false),
        e(LB, L, 0x03, 0, 0, 0, false), e(LH, L, 0x03, 1, 0, 0, false), e(LW, L, 0x03, 2, 0, 0, false),
        e(LD, L, 0x03, 3, 0, 0, false), e(LBU, L, 0x03, 4, 0, 0, false), e(LHU, L, 0x03, 5, 0, 0, false),
        e(LWU, L, 0x03, 6, 0, 0, false),
        e(SB, S, 0x23, 0, 0, 0, false), e(SH, S, 0x23, 1, 0, 0, false), e(SW, S, 0x23, 2, 0, 0, false),
        e(SD, S, 0x23, 3, 0, 0, false),
        e(ADDI, I, 0x13, 0, 0, 0, false), e(SLTI, I, 0x13, 2, 0, 0, false), e(SLTIU, I, 0x13, 3, 0, 0, false),
        e(XORI, I, 0x13, 4, 0, 0, false), e(ORI, I, 0x13, 6, 0, 0, false), e(ANDI, I, 0x13, 7, 0, 0, false),
        e(SLLI, Is6, 0x13, 1, 0x00, 0, false), e(SRLI, Is6, 0x13, 5, 0x00, 0, false),
        e(SRAI, Is6, 0x13, 5, 0x10, 0, false), e(RORI, Is6, 0x13, 5, 0x18, 0, false),
        e(SLLI_UW, Is6, 0x1b, 1, 0x02, 0, false),
        e(ADDIW, I, 0x1b, 0, 0, 0, false),
        e(SLLIW, Is5, 0x1b, 1, 0x00, 0, false), e(SRLIW, Is5, 0x1b, 5, 0x00, 0, false),
        e(SRAIW, Is5, 0x1b, 5, 0x20, 0, false), e(RORIW, Is5, 0x1b, 5, 0x30, 0, false),
        e(ADD, R, 0x33, 0, 0x00, 0, false), e(SUB, R, 0x33, 0, 0x20, 0, false), e(SLL, R, 0x33, 1, 0, 0, false),
        e(SLT, R, 0x33, 2, 0, 0, false), e(SLTU, R, 0x33, 3, 0, 0, false), e(XOR, R, 0x33, 4, 0, 0, false),
        e(SRL, R, 0x33, 5, 0, 0, false), e(SRA, R, 0x33, 5, 0x20, 0, false), e(OR, R, 0x33, 6, 0, 0, false),
        e(AND, R, 0x33, 7, 0, 0, false),
        e(MUL, R, 0x33, 0, 1, 0, false), e(MULH, R, 0x33, 1, 1, 0, false), e(MULHSU, R, 0x33, 2, 1, 0, false),
        e(MULHU, R, 0x33, 3, 1, 0, false), e(DIV, R, 0x33, 4, 1, 0, false), e(DIVU, R, 0x33, 5, 1, 0, false),
        e(REM, R, 0x33, 6, 1, 0, false), e(REMU, R, 0x33, 7, 1, 0, false),
        e(SH1ADD, R, 0x33, 2, 0x10, 0, false), e(SH2ADD, R, 0x33, 4, 0x10, 0, false),
        e(SH3ADD, R, 0x33, 6, 0x10, 0, false), e(ANDN, R, 0x33, 7, 0x20, 0, false),
        e(ORN, R, 0x33, 6, 0x20, 0, false), e(XNOR, R, 0x33, 4, 0x20, 0, false),
        e(MAX, R, 0x33, 6, 5, 0, false), e(MAXU, R, 0x33, 7, 5, 0, false), e(MIN, R, 0x33, 4, 5, 0, false),
        e(MINU, R, 0x33, 5, 5, 0, false), e(ROL, R, 0x33, 1, 0x30, 0, false), e(ROR, R, 0x33, 5, 0x30, 0, false),
        e(CZERO_EQZ, R, 0x33, 5, 7, 0, false), e(CZERO_NEZ, R, 0x33, 7, 7, 0, false),
        e(ADDW, R, 0x3b, 0, 0, 0, false), e(SUBW, R, 0x3b, 0, 0x20, 0, false), e(SLLW, R, 0x3b, 1, 0, 0, false),
        e(SRLW, R, 0x3b, 5, 0, 0, false), e(SRAW, R, 0x3b, 5, 0x20, 0, false),
        e(MULW, R, 0x3b, 0, 1, 0, false), e(DIVW, R, 0x3b, 4, 1, 0, false), e(DIVUW, R, 0x3b, 5, 1, 0, false),
        e(REMW, R, 0x3b, 6, 1, 0, false), e(REMUW, R, 0x3b, 7, 1, 0, false),
        e(ADD_UW, R, 0x3b, 0, 4, 0, false), e(SH1ADD_UW, R, 0x3b, 2, 0x10, 0, false),
        e(SH2ADD_UW, R, 0x3b, 4, 0x10, 0, false), e(SH3ADD_UW, R, 0x3b, 6, 0x10, 0, false),
        e(ROLW, R, 0x3b, 1, 0x30, 0, false), e(RORW, R, 0x3b, 5, 0x30, 0, false),
        e(ZEXT_H, R1, 0x3b, 4, 0x04, 0, false),
        e(CLZ, R1, 0x13, 1, 0x30, 0, false), e(CTZ, R1, 0x13, 1, 0x30, 1, false),
        e(CPOP, R1, 0x13, 1, 0x30, 2, false), e(SEXT_B, R1, 0x13, 1, 0x30, 4, false),
        e(SEXT_H, R1, 0x13, 1, 0x30, 5, false),
        e(CLZW, R1, 0x1b, 1, 0x30, 0, false), e(CTZW, R1, 0x1b, 1, 0x30, 1, false),
        e(CPOPW, R1, 0x1b, 1, 0x30, 2, false),
        e(ORC_B, R1, 0x13, 5, 0x14, 7, false), e(REV8, R1, 0x13, 5, 0x35, 0x18, false),
        e(FENCE, N, 0x0ff0_000f, 0, 0, 0, false), e(FENCE_I, N, 0x0000_100f, 0, 0, 0, false),
        e(ECALL, N, 0x0000_0073, 0, 0, 0, false), e(EBREAK, N, 0x0010_0073, 0, 0, 0, false),
        e(CSRRW, Csr, 0x73, 1, 0, 0, false), e(CSRRS, Csr, 0x73, 2, 0, 0, false),
        e(CSRRC, Csr, 0x73, 3, 0, 0, false), e(CSRRWI, CsrI, 0x73, 5, 0, 0, false),
        e(CSRRSI, CsrI, 0x73, 6, 0, 0, false), e(CSRRCI, CsrI, 0x73, 7, 0, 0, false),
        e(LR_W, Lr, 0x2f, 2, 0x02, 0, false), e(SC_W, Amo, 0x2f, 2, 0x03, 0, false),
        e(AMOSWAP_W, Amo, 0x2f, 2, 0x01, 0, false), e(AMOADD_W, Amo, 0x2f, 2, 0x00, 0, false),
        e(AMOXOR_W, Amo, 0x2f, 2, 0x04, 0, false), e(AMOAND_W, Amo, 0x2f, 2, 0x0c, 0, false),
        e(AMOOR_W, Amo, 0x2f, 2, 0x08, 0, false), e(AMOMIN_W, Amo, 0x2f, 2, 0x10, 0, false),
        e(AMOMAX_W, Amo, 0x2f, 2, 0x14, 0, false), e(AMOMINU_W, Amo, 0x2f, 2, 0x18, 0, false),
        e(AMOMAXU_W, Amo, 0x2f, 2, 0x1c, 0, false),
        e(LR_D, Lr, 0x2f, 3, 0x02, 0, false), e(SC_D, Amo, 0x2f, 3, 0x03, 0, false),
        e(AMOSWAP_D, Amo, 0x2f, 3, 0x01, 0, false), e(AMOADD_D, Amo, 0x2f, 3, 0x00, 0, false),
        e(AMOXOR_D, Amo, 0x2f, 3, 0x04, 0, false), e(AMOAND_D, Amo, 0x2f, 3, 0x0c, 0, false),
        e(AMOOR_D, Amo, 0x2f, 3, 0x08, 0, false), e(AMOMIN_D, Amo, 0x2f, 3, 0x10, 0, false),
        e(AMOMAX_D, Amo, 0x2f, 3, 0x14, 0, false), e(AMOMINU_D, Amo, 0x2f, 3, 0x18, 0, false),
        e(AMOMAXU_D, Amo, 0x2f, 3, 0x1c, 0, false),
        e(FLW, L, 0x07, 2, 0, 0, false), e(FLD, L, 0x07, 3, 0, 0, false),
        e(FSW, S, 0x27, 2, 0, 0, false), e(FSD, S, 0x27, 3, 0, 0, false),
        e(FMADD_S, Fr4, 0x43, 7, 0, 0, true), e(FMSUB_S, Fr4, 0x47, 7, 0, 0, true),
        e(FNMSUB_S, Fr4, 0x4b, 7, 0, 0, true), e(FNMADD_S, Fr4, 0x4f, 7, 0, 0, true),
        e(FMADD_D, Fr4, 0x43, 7, 1, 0, true), e(FMSUB_D, Fr4, 0x47, 7, 1, 0, true),
        e(FNMSUB_D, Fr4, 0x4b, 7, 1, 0, true), e(FNMADD_D, Fr4, 0x4f, 7, 1, 0, true),
        e(FADD_S, Fr, 0x53, 7, 0x00, 0, true), e(FSUB_S, Fr, 0x53, 7, 0x04, 0, true),
        e(FMUL_S, Fr, 0x53, 7, 0x08, 0, true), e(FDIV_S, Fr, 0x53, 7, 0x0c, 0, true),
        e(FADD_D, Fr, 0x53, 7, 0x01, 0, true), e(FSUB_D, Fr, 0x53, 7, 0x05, 0, true),
        e(FMUL_D, Fr, 0x53, 7, 0x09, 0, true), e(FDIV_D, Fr, 0x53, 7, 0x0d, 0, true),
        e(FSGNJ_S, Fr, 0x53, 0, 0x10, 0, false), e(FSGNJN_S, Fr, 0x53, 1, 0x10, 0, false),
        e(FSGNJX_S, Fr, 0x53, 2, 0x10, 0, false), e(FSGNJ_D, Fr, 0x53, 0, 0x11, 0, false),
        e(FSGNJN_D, Fr, 0x53, 1, 0x11, 0, false), e(FSGNJX_D, Fr, 0x53, 2, 0x11, 0, false),
        e(FMIN_S, Fr, 0x53, 0, 0x14, 0, false), e(FMAX_S, Fr, 0x53, 1, 0x14, 0, false),
        e(FMIN_D, Fr, 0x53, 0, 0x15, 0, false), e(FMAX_D, Fr, 0x53, 1, 0x15, 0, false),
        e(FEQ_S, Fr, 0x53, 2, 0x50, 0, false), e(FLT_S, Fr, 0x53, 1, 0x50, 0, false),
        e(FLE_S, Fr, 0x53, 0, 0x50, 0, false), e(FEQ_D, Fr, 0x53, 2, 0x51, 0, false),
        e(FLT_D, Fr, 0x53, 1, 0x51, 0, false), e(FLE_D, Fr, 0x53, 0, 0x51, 0, false),
        e(FSQRT_S, F1, 0x53, 7, 0x2c, 0, true), e(FSQRT_D, F1, 0x53, 7, 0x2d, 0, true),
        e(FCVT_W_S, F1, 0x53, 7, 0x60, 0, true), e(FCVT_WU_S, F1, 0x53, 7, 0x60, 1, true),
        e(FCVT_L_S, F1, 0x53, 7, 0x60, 2, true), e(FCVT_LU_S, F1, 0x53, 7, 0x60, 3, true),
        e(FCVT_W_D, F1, 0x53, 7, 0x61, 0, true), e(FCVT_WU_D, F1, 0x53, 7, 0x61, 1, true),
        e(FCVT_L_D, F1, 0x53, 7, 0x61, 2, true), e(FCVT_LU_D, F1, 0x53, 7, 0x61, 3, true),
        e(FCVT_S_W, F1, 0x53, 7, 0x68, 0, true), e(FCVT_S_WU, F1, 0x53, 7, 0x68, 1, true),
        e(FCVT_S_L, F1, 0x53, 7, 0x68, 2, true), e(FCVT_S_LU, F1, 0x53, 7, 0x68, 3, true),
        // Exact conversions (fcvt.d.w, fcvt.d.wu, fcvt.d.s) never round: rne
        // by default, as GNU as encodes them.
        e(FCVT_D_W, F1, 0x53, 0, 0x69, 0, true), e(FCVT_D_WU, F1, 0x53, 0, 0x69, 1, true),
        e(FCVT_D_L, F1, 0x53, 7, 0x69, 2, true), e(FCVT_D_LU, F1, 0x53, 7, 0x69, 3, true),
        e(FCVT_S_D, F1, 0x53, 7, 0x20, 1, true), e(FCVT_D_S, F1, 0x53, 0, 0x21, 0, true),
        e(FMV_X_W, F1, 0x53, 0, 0x70, 0, false), e(FCLASS_S, F1, 0x53, 1, 0x70, 0, false),
        e(FMV_X_D, F1, 0x53, 0, 0x71, 0, false), e(FCLASS_D, F1, 0x53, 1, 0x71, 0, false),
        e(FMV_W_X, F1, 0x53, 0, 0x78, 0, false), e(FMV_D_X, F1, 0x53, 0, 0x79, 0, false),
        // Zbs, Zbc
        e(BCLR, R, 0x33, 1, 0x24, 0, false), e(BEXT, R, 0x33, 5, 0x24, 0, false),
        e(BINV, R, 0x33, 1, 0x34, 0, false), e(BSET, R, 0x33, 1, 0x14, 0, false),
        e(BCLRI, Is6, 0x13, 1, 0x12, 0, false), e(BEXTI, Is6, 0x13, 5, 0x12, 0, false),
        e(BINVI, Is6, 0x13, 1, 0x1a, 0, false), e(BSETI, Is6, 0x13, 1, 0x0a, 0, false),
        e(CLMUL, R, 0x33, 1, 5, 0, false), e(CLMULR, R, 0x33, 2, 5, 0, false), e(CLMULH, R, 0x33, 3, 5, 0, false),
        // Zfh
        e(FLH, L, 0x07, 1, 0, 0, false), e(FSH, S, 0x27, 1, 0, 0, false),
        e(FMADD_H, Fr4, 0x43, 7, 2, 0, true), e(FMSUB_H, Fr4, 0x47, 7, 2, 0, true),
        e(FNMSUB_H, Fr4, 0x4b, 7, 2, 0, true), e(FNMADD_H, Fr4, 0x4f, 7, 2, 0, true),
        e(FADD_H, Fr, 0x53, 7, 0x02, 0, true), e(FSUB_H, Fr, 0x53, 7, 0x06, 0, true),
        e(FMUL_H, Fr, 0x53, 7, 0x0a, 0, true), e(FDIV_H, Fr, 0x53, 7, 0x0e, 0, true),
        e(FSGNJ_H, Fr, 0x53, 0, 0x12, 0, false), e(FSGNJN_H, Fr, 0x53, 1, 0x12, 0, false),
        e(FSGNJX_H, Fr, 0x53, 2, 0x12, 0, false),
        e(FMIN_H, Fr, 0x53, 0, 0x16, 0, false), e(FMAX_H, Fr, 0x53, 1, 0x16, 0, false),
        e(FEQ_H, Fr, 0x53, 2, 0x52, 0, false), e(FLT_H, Fr, 0x53, 1, 0x52, 0, false),
        e(FLE_H, Fr, 0x53, 0, 0x52, 0, false),
        e(FSQRT_H, F1, 0x53, 7, 0x2e, 0, true),
        e(FCVT_W_H, F1, 0x53, 7, 0x62, 0, true), e(FCVT_WU_H, F1, 0x53, 7, 0x62, 1, true),
        e(FCVT_L_H, F1, 0x53, 7, 0x62, 2, true), e(FCVT_LU_H, F1, 0x53, 7, 0x62, 3, true),
        e(FCVT_H_W, F1, 0x53, 7, 0x6a, 0, true), e(FCVT_H_WU, F1, 0x53, 7, 0x6a, 1, true),
        e(FCVT_H_L, F1, 0x53, 7, 0x6a, 2, true), e(FCVT_H_LU, F1, 0x53, 7, 0x6a, 3, true),
        // Widening conversions are exact: rne by default, as GNU as encodes them.
        e(FCVT_S_H, F1, 0x53, 0, 0x20, 2, true), e(FCVT_H_S, F1, 0x53, 7, 0x22, 0, true),
        e(FCVT_D_H, F1, 0x53, 0, 0x21, 2, true), e(FCVT_H_D, F1, 0x53, 7, 0x22, 1, true),
        e(FMV_X_H, F1, 0x53, 0, 0x72, 0, false), e(FCLASS_H, F1, 0x53, 1, 0x72, 0, false),
        e(FMV_H_X, F1, 0x53, 0, 0x7a, 0, false),
        // Zicbom, Zicboz, Zicbop
        e(CBO_INVAL, Cbo, 0x0f, 2, 0, 0, false), e(CBO_CLEAN, Cbo, 0x0f, 2, 1, 0, false),
        e(CBO_FLUSH, Cbo, 0x0f, 2, 2, 0, false), e(CBO_ZERO, Cbo, 0x0f, 2, 4, 0, false),
        e(PREFETCH_I, Pref, 0x13, 6, 0, 0, false), e(PREFETCH_R, Pref, 0x13, 6, 0, 1, false),
        e(PREFETCH_W, Pref, 0x13, 6, 0, 3, false),
    ]
};

fn enc_map() -> HashMap<String, Enc> {
    let mut m = HashMap::new();
    for en in TABLE {
        m.insert(mnemonic(en.op), *en);
    }
    // Common aliases.
    m.insert("fmv.x.s".into(), *TABLE.iter().find(|e| e.op == Op::FMV_X_W).unwrap());
    m.insert("fmv.s.x".into(), *TABLE.iter().find(|e| e.op == Op::FMV_W_X).unwrap());
    m.insert("fmv.x.h".into(), *TABLE.iter().find(|e| e.op == Op::FMV_X_H).unwrap());
    m.insert("zext.w".into(), Enc { fmt: Fmt::R, ..*TABLE.iter().find(|e| e.op == Op::ADD_UW).unwrap() });
    m
}

pub fn parse_xreg(s: &str) -> Option<u8> {
    let s = s.trim();
    if let Some(n) = s.strip_prefix('x') {
        if let Ok(v) = n.parse::<u8>() {
            if v < 32 {
                return Some(v);
            }
        }
    }
    if s == "fp" {
        return Some(8);
    }
    super::ABI_NAMES.iter().position(|&n| n == s).map(|p| p as u8)
}

pub fn parse_freg(s: &str) -> Option<u8> {
    let s = s.trim();
    if let Some(n) = s.strip_prefix('f') {
        if let Ok(v) = n.parse::<u8>() {
            if v < 32 {
                return Some(v);
            }
        }
    }
    super::FABI_NAMES.iter().position(|&n| n == s).map(|p| p as u8)
}

fn parse_rm(s: &str) -> Option<u32> {
    Some(match s.trim() {
        "rne" => 0,
        "rtz" => 1,
        "rdn" => 2,
        "rup" => 3,
        "rmm" => 4,
        "dyn" => 7,
        _ => return None,
    })
}

/// FENCE ordering set (`iorw` letters, or `0`) as the 4-bit pred/succ field.
fn fence_set(s: &str, line: usize) -> SimResult<u32> {
    let s = s.trim();
    if s == "0" {
        return Ok(0);
    }
    let mut v = 0;
    for c in s.chars() {
        let bit = match c {
            'i' => 8,
            'o' => 4,
            'r' => 2,
            'w' => 1,
            _ => return Err(err(line, format!("bad fence ordering set `{s}`"))),
        };
        if v & bit != 0 {
            return Err(err(line, format!("bad fence ordering set `{s}`")));
        }
        v |= bit;
    }
    Ok(v)
}

fn csr_num(s: &str) -> Option<u32> {
    Some(match s.trim() {
        "fflags" => 1,
        "frm" => 2,
        "fcsr" => 3,
        "cycle" => 0xc00,
        "time" => 0xc01,
        "instret" => 0xc02,
        // Machine-mode CSRs (they trap in user mode, but assemble).
        "mvendorid" => 0xf11,
        "marchid" => 0xf12,
        "mimpid" => 0xf13,
        "mhartid" => 0xf14,
        "mstatus" => 0x300,
        "misa" => 0x301,
        "mie" => 0x304,
        "mtvec" => 0x305,
        "mscratch" => 0x340,
        "mepc" => 0x341,
        "mcause" => 0x342,
        "mtval" => 0x343,
        "mip" => 0x344,
        "mcycle" => 0xb00,
        "minstret" => 0xb02,
        "vstart" => 0x008,
        "vxsat" => 0x009,
        "vxrm" => 0x00a,
        "vcsr" => 0x00f,
        "vl" => 0xc20,
        "vtype" => 0xc21,
        "vlenb" => 0xc22,
        other => return parse_int(other).filter(|v| (0..=0xfff).contains(v)).map(|v| v as u32),
    })
}

fn parse_int(s: &str) -> Option<i64> {
    let s = s.trim();
    let (neg, body) = match s.strip_prefix('-') {
        Some(b) => (true, b.trim()),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    let v = if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        u64::from_str_radix(&h.replace('_', ""), 16).ok()? as i64
    } else if let Some(b) = body.strip_prefix("0b") {
        u64::from_str_radix(&b.replace('_', ""), 2).ok()? as i64
    } else if body.len() >= 3 && body.starts_with('\'') && body.ends_with('\'') {
        let inner = &body[1..body.len() - 1];
        match inner {
            "\\n" => 10,
            "\\t" => 9,
            "\\0" => 0,
            "\\\\" => 92,
            _ => inner.chars().next()? as i64,
        }
    } else {
        body.replace('_', "").parse::<u64>().ok()? as i64
    };
    Some(if neg { v.wrapping_neg() } else { v })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
enum Sec {
    Text,
    Data,
    Rodata,
    Bss,
}

struct Stmt {
    line: usize,
    sec: Sec,
    offset: u64,
    kind: StmtKind,
}

enum StmtKind {
    Inst {
        mnem: String,
        ops: Vec<String>,
        /// Bytes reserved in pass 1.
        size: u64,
    },
    Data {
        size: u8,
        exprs: Vec<String>,
    },
    Bytes(Vec<u8>),
    Zero(u64),
    /// Alignment padding of the given size.
    Align(u64),
}

/// Result of assembling a program.
#[derive(Clone, Debug)]
pub struct Program {
    pub sections: Vec<(u64, Vec<u8>, bool)>, // (addr, bytes, executable)
    pub symbols: HashMap<String, u64>,
    pub entry: u64,
    pub end: u64,
}

impl Program {
    /// Load the program into memory and produce a loader image.
    pub fn load(&self, mem: &mut GuestMemory) -> LoadedImage {
        let mut text_ranges = vec![];
        for (addr, bytes, exec) in &self.sections {
            mem.load_segment(*addr, bytes, bytes.len() as u64);
            if *exec {
                text_ranges.push((*addr, *addr + bytes.len() as u64));
            }
        }
        LoadedImage {
            isa: Isa::Riscv,
            entry: self.entry,
            phdr_addr: 0,
            phnum: 0,
            phentsize: 56,
            brk: (self.end + 0xffff) & !0xfff,
            symbols: self
                .symbols
                .iter()
                .map(|(n, &a)| Symbol { name: n.clone(), addr: a, size: 0, is_func: false })
                .collect(),
            text_ranges,
            tohost: self.symbols.get("tohost").copied(),
        }
    }

    pub fn text(&self) -> &[u8] {
        self.sections.iter().find(|s| s.2).map(|s| s.1.as_slice()).unwrap_or(&[])
    }
}

struct Asm {
    enc: HashMap<String, Enc>,
    equ: HashMap<String, i64>,
    labels: HashMap<String, (Sec, u64)>,
    numeric: Vec<(String, usize, Sec, u64)>, // (num, stmt idx, sec, offset)
    bases: HashMap<Sec, u64>,
    pcrel: HashMap<u64, i64>,
}

fn err(line: usize, msg: impl Into<String>) -> SimError {
    SimError::Asm(format!("line {line}: {}", msg.into()))
}

/// Split operands on commas that are not inside parentheses or quotes.
fn split_ops(s: &str) -> Vec<String> {
    let mut out = vec![];
    let mut depth = 0;
    let mut cur = String::new();
    let mut in_str = false;
    for c in s.chars() {
        match c {
            '"' => {
                in_str = !in_str;
                cur.push(c)
            }
            '(' if !in_str => {
                depth += 1;
                cur.push(c)
            }
            ')' if !in_str => {
                depth -= 1;
                cur.push(c)
            }
            ',' if depth == 0 && !in_str => {
                out.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn strip_comment(l: &str) -> &str {
    let mut in_str = false;
    for (i, c) in l.char_indices() {
        match c {
            '"' => in_str = !in_str,
            '#' if !in_str => return &l[..i],
            '/' if !in_str && l[i..].starts_with("//") => return &l[..i],
            ';' if !in_str => return &l[..i],
            _ => {}
        }
    }
    l
}

fn parse_string(s: &str, line: usize) -> SimResult<Vec<u8>> {
    let s = s.trim();
    if !(s.starts_with('"') && s.ends_with('"') && s.len() >= 2) {
        return Err(err(line, format!("expected string literal, got `{s}`")));
    }
    let mut out = vec![];
    let mut chars = s[1..s.len() - 1].chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push(b'\n'),
                Some('t') => out.push(b'\t'),
                Some('r') => out.push(b'\r'),
                Some('0') => out.push(0),
                Some('\\') => out.push(b'\\'),
                Some('"') => out.push(b'"'),
                Some(o) => out.push(o as u8),
                None => {}
            }
        } else {
            let mut b = [0u8; 4];
            out.extend_from_slice(c.encode_utf8(&mut b).as_bytes());
        }
    }
    Ok(out)
}

fn fits_signed(v: i64, bits: u32) -> bool {
    let min = -(1i64 << (bits - 1));
    let max = (1i64 << (bits - 1)) - 1;
    v >= min && v <= max
}

#[inline]
fn sext12(v: i64) -> i64 {
    (v << 52) >> 52
}

/// Expand `li rd, imm` into a minimal instruction sequence (LLVM algorithm).
pub fn li_seq(rd: u8, v: i64) -> Vec<u32> {
    let mut out = vec![];
    li_rec(rd, v, &mut out);
    out
}

fn enc_i(opcode: u32, f3: u32, rd: u8, rs1: u8, imm: i64) -> u32 {
    ((imm as u32 & 0xfff) << 20) | ((rs1 as u32) << 15) | (f3 << 12) | ((rd as u32) << 7) | opcode
}
fn enc_u(opcode: u32, rd: u8, imm20: u32) -> u32 {
    ((imm20 & 0xfffff) << 12) | ((rd as u32) << 7) | opcode
}

fn li_rec(rd: u8, v: i64, out: &mut Vec<u32>) {
    if fits_signed(v, 12) {
        out.push(enc_i(0x13, 0, rd, 0, v));
        return;
    }
    if fits_signed(v, 32) {
        let hi = ((v + 0x800) >> 12) as u32 & 0xfffff;
        let lo = sext12(v);
        out.push(enc_u(0x37, rd, hi));
        if lo != 0 {
            out.push(enc_i(0x1b, 0, rd, rd, lo)); // addiw
        }
        return;
    }
    let lo12 = sext12(v);
    let hi52 = (v as u64).wrapping_add(0x800) >> 12;
    let shift = 12 + hi52.trailing_zeros();
    let hi = ((hi52 >> (shift - 12)) << (shift)) as i64 >> shift; // sign-extend from (64 - shift) bits
    li_rec(rd, hi, out);
    out.push(enc_i(0x13, 1, rd, rd, shift as i64)); // slli
    if lo12 != 0 {
        out.push(enc_i(0x13, 0, rd, rd, lo12));
    }
}

impl Asm {
    fn label_addr(&self, name: &str) -> Option<u64> {
        self.labels.get(name).map(|(s, o)| self.bases.get(s).copied().unwrap_or(0) + o)
    }

    fn numeric_ref(&self, name: &str, stmt: usize) -> Option<u64> {
        let (num, dir) = name.split_at(name.len() - 1);
        if num.is_empty() || !num.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        // A label defined just before statement `idx` (on its own line or
        // in front of it, as in `1: j 1b`) is behind statement `idx`.
        let pick = match dir {
            "f" => self.numeric.iter().find(|(n, idx, _, _)| n == num && *idx > stmt),
            "b" => self.numeric.iter().rev().find(|(n, idx, _, _)| n == num && *idx <= stmt),
            _ => None,
        }?;
        Some(self.bases.get(&pick.2).copied().unwrap_or(0) + pick.3)
    }

    /// Evaluate an expression: integers, symbols, `a+b`, `a-b`, %hi/%lo.
    fn eval(&self, s: &str, pc: u64, stmt: usize, line: usize, final_pass: bool) -> SimResult<i64> {
        let s = s.trim();
        if let Some(v) = parse_int(s) {
            return Ok(v);
        }
        for (pfx, kind) in [("%hi(", 0), ("%lo(", 1), ("%pcrel_hi(", 2), ("%pcrel_lo(", 3)] {
            if let Some(inner) = s.strip_prefix(pfx) {
                let inner = inner.strip_suffix(')').ok_or_else(|| err(line, "missing `)`"))?;
                let v = self.eval(inner, pc, stmt, line, final_pass)?;
                return Ok(match kind {
                    0 => ((v + 0x800) >> 12) & 0xfffff,
                    1 => sext12(v),
                    2 => ((v - pc as i64 + 0x800) >> 12) & 0xfffff,
                    _ => {
                        // `v` is the address of the auipc label: recover its target.
                        if !final_pass {
                            return Ok(0);
                        }
                        let target = self.pcrel_target(v as u64).ok_or_else(|| {
                            err(line, "%pcrel_lo must reference the label of an auipc with %pcrel_hi")
                        })?;
                        sext12(target - v)
                    }
                });
            }
        }
        // Binary operators outside parentheses: split at the rightmost `+`/`-`
        // first (lowest precedence, left-associative), then at `*`. A sign
        // that follows another operator or `(` is unary, not a split point.
        let bytes = s.as_bytes();
        for ops in [&b"+-"[..], &b"*"[..]] {
            let mut depth = 0;
            for i in (1..bytes.len()).rev() {
                match bytes[i] {
                    b')' => depth += 1,
                    b'(' => depth -= 1,
                    c if depth == 0 && ops.contains(&c) => {
                        let prev = s[..i].trim_end().bytes().last();
                        if c != b'*' && matches!(prev, None | Some(b'+' | b'-' | b'*' | b'(')) {
                            continue;
                        }
                        let l = self.eval(&s[..i], pc, stmt, line, final_pass)?;
                        let r = self.eval(&s[i + 1..], pc, stmt, line, final_pass)?;
                        return Ok(match c {
                            b'+' => l.wrapping_add(r),
                            b'-' => l.wrapping_sub(r),
                            _ => l.wrapping_mul(r),
                        });
                    }
                    _ => {}
                }
            }
        }
        if let Some(rest) = s.strip_prefix('-') {
            return Ok(self.eval(rest, pc, stmt, line, final_pass)?.wrapping_neg());
        }
        if s.starts_with('(') && s.ends_with(')') {
            return self.eval(&s[1..s.len() - 1], pc, stmt, line, final_pass);
        }
        if let Some(&v) = self.equ.get(s) {
            return Ok(v);
        }
        if let Some(a) = self.label_addr(s) {
            return Ok(a as i64);
        }
        if let Some(a) = self.numeric_ref(s, stmt) {
            return Ok(a as i64);
        }
        if final_pass {
            Err(err(line, format!("undefined symbol `{s}`")))
        } else {
            Ok(0)
        }
    }

    fn pcrel_target(&self, auipc_addr: u64) -> Option<i64> {
        self.pcrel.get(&auipc_addr).copied()
    }
}

/// Size in bytes of an instruction statement (pass 1).
fn inst_size(asm: &Asm, mnem: &str, ops: &[String], line: usize) -> SimResult<u64> {
    Ok(match mnem {
        "li" => {
            if ops.len() != 2 {
                return Err(err(line, "li expects 2 operands"));
            }
            let v = asm
                .eval(&ops[1], 0, 0, line, true)
                .map_err(|_| err(line, "li needs a constant (use `la` for addresses)"))?;
            4 * li_seq(1, v).len() as u64
        }
        "la" | "lla" | "call" | "tail" => 8,
        "vmsge.vx" | "vmsgeu.vx" => 4 * super::vasm::multi_len(mnem, ops) as u64,
        _ => 4,
    })
}

pub fn assemble(src: &str) -> SimResult<Program> {
    let mut asm = Asm {
        enc: enc_map(),
        equ: HashMap::new(),
        labels: HashMap::new(),
        numeric: vec![],
        bases: HashMap::new(),
        pcrel: HashMap::new(),
    };
    let mut stmts: Vec<Stmt> = vec![];
    // `.equ`/`.set` definitions in order: (name, expression, statement, line).
    let mut equs: Vec<(String, String, usize, usize)> = vec![];
    let mut sec = Sec::Text;
    let mut offs: HashMap<Sec, u64> = HashMap::new();

    // ---------------------------------------------------------- pass 1
    for (ln, raw) in src.lines().enumerate() {
        let line = ln + 1;
        let mut l = strip_comment(raw).trim();
        // Labels (possibly several on one line).
        while let Some(colon) = l.find(':') {
            let name = l[..colon].trim();
            if name.is_empty() || name.contains(char::is_whitespace) || name.contains('"') || name.contains('(') {
                break;
            }
            let off = *offs.get(&sec).unwrap_or(&0);
            if name.chars().all(|c| c.is_ascii_digit()) {
                asm.numeric.push((name.to_string(), stmts.len(), sec, off));
            } else {
                if asm.labels.contains_key(name) {
                    return Err(err(line, format!("duplicate label `{name}`")));
                }
                asm.labels.insert(name.to_string(), (sec, off));
            }
            l = l[colon + 1..].trim();
        }
        if l.is_empty() {
            continue;
        }
        let (head, rest) = match l.find(char::is_whitespace) {
            Some(p) => (&l[..p], l[p..].trim()),
            None => (l, ""),
        };
        let head_lc = head.to_lowercase();
        let off = offs.entry(sec).or_insert(0);
        if let Some(d) = head_lc.strip_prefix('.') {
            let ops = split_ops(rest);
            let mut push = |kind: StmtKind, size: u64, off: &mut u64| {
                stmts.push(Stmt { line, sec, offset: *off, kind });
                *off += size;
            };
            match d {
                "text" => sec = Sec::Text,
                "data" => sec = Sec::Data,
                "rodata" => sec = Sec::Rodata,
                "bss" => sec = Sec::Bss,
                "section" => {
                    let n = ops.first().map(|s| s.as_str()).unwrap_or("");
                    sec = if n.starts_with(".text") {
                        Sec::Text
                    } else if n.starts_with(".rodata") {
                        Sec::Rodata
                    } else if n.starts_with(".bss") || n.starts_with(".sbss") {
                        Sec::Bss
                    } else {
                        Sec::Data
                    };
                }
                "globl" | "global" | "type" | "size" | "file" | "ident" | "option" | "attribute" | "local" | "weak"
                | "p2alignl" | "cfi_startproc" | "cfi_endproc" | "addrsig" | "addrsig_sym" => {}
                "equ" | "set" => {
                    if ops.len() != 2 {
                        return Err(err(line, ".equ expects name, value"));
                    }
                    let v = asm.eval(&ops[1], 0, stmts.len(), line, true)?;
                    asm.equ.insert(ops[0].clone(), v);
                    equs.push((ops[0].clone(), ops[1].clone(), stmts.len(), line));
                }
                "align" | "p2align" | "balign" => {
                    let n =
                        asm.eval(ops.first().ok_or_else(|| err(line, "missing alignment"))?, 0, 0, line, true)? as u64;
                    let a = if d == "balign" { n.max(1) } else { 1u64 << n.min(16) };
                    let pad = (a - (*off % a)) % a;
                    push(StmtKind::Align(pad), pad, off);
                }
                "byte" | "half" | "short" | "2byte" | "word" | "long" | "4byte" | "dword" | "quad" | "8byte" => {
                    let size: u8 = match d {
                        "byte" => 1,
                        "half" | "short" | "2byte" => 2,
                        "word" | "long" | "4byte" => 4,
                        _ => 8,
                    };
                    let n = ops.len() as u64;
                    push(StmtKind::Data { size, exprs: ops }, n * size as u64, off);
                }
                "zero" | "space" | "skip" => {
                    let n = asm.eval(ops.first().ok_or_else(|| err(line, "missing size"))?, 0, 0, line, true)? as u64;
                    push(StmtKind::Zero(n), n, off);
                }
                "string" | "asciz" | "ascii" => {
                    let mut bytes = vec![];
                    for o in &ops {
                        bytes.extend(parse_string(o, line)?);
                        if d != "ascii" {
                            bytes.push(0);
                        }
                    }
                    let n = bytes.len() as u64;
                    push(StmtKind::Bytes(bytes), n, off);
                }
                "float" | "double" => {
                    let mut bytes = vec![];
                    for o in &ops {
                        let bad = |_| err(line, format!("bad float `{o}`"));
                        // Parse in the target precision: f64 then f32 would round twice.
                        if d == "float" {
                            bytes.extend(o.trim().parse::<f32>().map_err(bad)?.to_le_bytes());
                        } else {
                            bytes.extend(o.trim().parse::<f64>().map_err(bad)?.to_le_bytes());
                        }
                    }
                    let n = bytes.len() as u64;
                    push(StmtKind::Bytes(bytes), n, off);
                }
                // `.insn r OPCODE, FUNCT3, FUNCT7, RD, RS1, RS2` (R-type only).
                "insn" => push(StmtKind::Inst { mnem: ".insn".into(), ops, size: 4 }, 4, off),
                other => return Err(err(line, format!("unknown directive `.{other}`"))),
            }
            continue;
        }
        if sec != Sec::Text {
            // Instructions are allowed in any section, but warn-free.
        }
        let ops = split_ops(rest);
        let size = inst_size(&asm, &head_lc, &ops, line)?;
        // Keep text 4-byte aligned for instructions.
        stmts.push(Stmt { line, sec, offset: *off, kind: StmtKind::Inst { mnem: head_lc, ops, size } });
        *off += size;
    }

    // Section layout.
    let text_size = *offs.get(&Sec::Text).unwrap_or(&0);
    let mut cur = TEXT_BASE;
    asm.bases.insert(Sec::Text, cur);
    cur = (cur + text_size + 0xfff) & !0xfff;
    for s in [Sec::Rodata, Sec::Data, Sec::Bss] {
        cur = (cur + 0xf) & !0xf;
        asm.bases.insert(s, cur);
        cur += *offs.get(&s).unwrap_or(&0);
    }
    let end = cur;

    // ---------------------------------------------------------- pass 2
    // Symbols defined from labels get their final addresses now that the
    // sections are placed (pass 1 only knew offsets within a section).
    for (name, expr, idx, line) in &equs {
        let v = asm.eval(expr, 0, *idx, *line, true)?;
        asm.equ.insert(name.clone(), v);
    }
    let mut bufs: HashMap<Sec, Vec<u8>> = HashMap::new();
    // Pre-compute %pcrel_hi targets (auipc address -> symbol address).
    for (idx, st) in stmts.iter().enumerate() {
        if let StmtKind::Inst { mnem, ops, .. } = &st.kind {
            if mnem == "auipc" && ops.len() == 2 && ops[1].trim().starts_with("%pcrel_hi(") {
                let pc = asm.bases[&st.sec] + st.offset;
                let inner = ops[1].trim().trim_start_matches("%pcrel_hi(").trim_end_matches(')');
                let v = asm.eval(inner, pc, idx, st.line, true)?;
                asm.pcrel.insert(pc, v);
            }
        }
    }
    for (idx, st) in stmts.iter().enumerate() {
        let base = asm.bases[&st.sec];
        let pc = base + st.offset;
        let buf = bufs.entry(st.sec).or_default();
        if buf.len() < st.offset as usize {
            buf.resize(st.offset as usize, 0);
        }
        match &st.kind {
            StmtKind::Align(pad) if st.sec == Sec::Text => {
                // Code may fall through the padding: fill it with nops
                // (c.nop for a 2-byte gap), as GNU as does.
                let (mut p, end) = (st.offset, st.offset + pad);
                while p < end {
                    if p % 4 == 0 && end - p >= 4 {
                        buf.extend_from_slice(&enc_i(0x13, 0, 0, 0, 0).to_le_bytes());
                        p += 4;
                    } else if p % 2 == 0 && end - p >= 2 {
                        buf.extend_from_slice(&1u16.to_le_bytes());
                        p += 2;
                    } else {
                        buf.push(0);
                        p += 1;
                    }
                }
            }
            StmtKind::Align(_) => {}
            StmtKind::Zero(n) => buf.extend(std::iter::repeat_n(0u8, *n as usize)),
            StmtKind::Bytes(b) => buf.extend_from_slice(b),
            StmtKind::Data { size, exprs } => {
                for ex in exprs {
                    let v = asm.eval(ex, pc, idx, st.line, true)? as u64;
                    buf.extend_from_slice(&v.to_le_bytes()[..*size as usize]);
                }
            }
            StmtKind::Inst { mnem, ops, size } => {
                let words = encode(&asm, mnem, ops, pc, idx, st.line)?;
                // Pass 1 sized `li` before the section addresses were known:
                // an operand that depends on them (a label) may need more
                // instructions than were reserved.
                if 4 * words.len() as u64 != *size {
                    return Err(err(st.line, "li needs a constant (use `la` for addresses)"));
                }
                for w in words {
                    buf.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
    }
    let mut sections = vec![];
    for (s, exec) in [(Sec::Text, true), (Sec::Rodata, false), (Sec::Data, false), (Sec::Bss, false)] {
        let size = *offs.get(&s).unwrap_or(&0) as usize;
        if size == 0 {
            continue;
        }
        let mut b = bufs.remove(&s).unwrap_or_default();
        b.resize(size, 0);
        sections.push((asm.bases[&s], b, exec));
    }
    let mut symbols: HashMap<String, u64> = HashMap::new();
    for name in asm.labels.keys() {
        symbols.insert(name.clone(), asm.label_addr(name).unwrap());
    }
    let entry = symbols.get("_start").or_else(|| symbols.get("main")).copied().unwrap_or(TEXT_BASE);
    Ok(Program { sections, symbols, entry, end })
}

/// Major opcode of the custom-0 space (`.insn r CUSTOM_0, ...`).
pub const CUSTOM_0: u32 = 0x0b;

/// An R-type word.
fn enc_r(opcode: u32, f3: u32, f7: u32, rd: u8, rs1: u8, rs2: u8) -> u32 {
    (f7 << 25) | ((rs2 as u32) << 20) | ((rs1 as u32) << 15) | (f3 << 12) | ((rd as u32) << 7) | opcode
}

/// `.insn r ...` and the custom-unit instructions `cx.<slot>.<func> rd, rs1,
/// rs2`, `cx.setarg.<slot> rs1, n` and `cx.fence.<slot>`.
fn encode_custom(asm: &Asm, mnem: &str, ops: &[String], pc: u64, stmt: usize, line: usize) -> SimResult<Vec<u32>> {
    use super::decode::{CX_FENCE, CX_MAX_FUNC, CX_SETARG};
    let ev = |s: &str| asm.eval(s, pc, stmt, line, true);
    let field = |s: &str, what: &str, max: i64| -> SimResult<u32> {
        let v = ev(s)?;
        if !(0..=max).contains(&v) {
            return Err(err(line, format!("{what} must be 0..={max} (got {v})")));
        }
        Ok(v as u32)
    };
    let need = |n: usize| -> SimResult<()> {
        if ops.len() != n {
            Err(err(line, format!("`{mnem}` expects {n} operands, got {}", ops.len())))
        } else {
            Ok(())
        }
    };
    if mnem == ".insn" {
        let (fmt, opcode) =
            ops.first().map(|s| s.trim()).unwrap_or("").split_once(char::is_whitespace).unwrap_or(("", ""));
        if !fmt.eq_ignore_ascii_case("r") {
            return Err(err(line, "only `.insn r OPCODE, FUNCT3, FUNCT7, RD, RS1, RS2` is supported"));
        }
        need(6)?;
        let opcode = match opcode.trim() {
            o if o.eq_ignore_ascii_case("custom_0") => CUSTOM_0,
            o => field(o, "the opcode", 0x7f)?,
        };
        if opcode & 3 != 3 {
            return Err(err(line, format!("opcode 0x{opcode:x} is not a 32-bit opcode (low bits must be 11)")));
        }
        let f3 = field(&ops[1], "funct3", 7)?;
        let f7 = field(&ops[2], "funct7", 0x7f)?;
        let (rd, rs1, rs2) = (reg_x(&ops[3], line)?, reg_x(&ops[4], line)?, reg_x(&ops[5], line)?);
        return Ok(vec![enc_r(opcode, f3, f7, rd, rs1, rs2)]);
    }
    let parts: Vec<&str> = mnem.split('.').collect();
    let slot = |s: &str| -> SimResult<u32> {
        match s.parse::<u32>() {
            Ok(v) if v <= 3 => Ok(v),
            _ => Err(err(line, format!("`{mnem}`: the slot must be 0..=3"))),
        }
    };
    match parts.as_slice() {
        ["cx", "fence", s] => {
            need(0)?;
            Ok(vec![enc_r(CUSTOM_0, slot(s)?, CX_FENCE as u32, 0, 0, 0)])
        }
        ["cx", "setarg", s] => {
            need(2)?;
            let n = field(&ops[1], "the argument register", 7)?;
            Ok(vec![enc_r(CUSTOM_0, slot(s)?, CX_SETARG as u32, 0, reg_x(&ops[0], line)?, n as u8)])
        }
        ["cx", s, f] => {
            need(3)?;
            let func = match f.parse::<u32>() {
                Ok(v) if v <= CX_MAX_FUNC as u32 => v,
                _ => return Err(err(line, format!("`{mnem}`: the function must be 0..={CX_MAX_FUNC}"))),
            };
            let (rd, rs1, rs2) = (reg_x(&ops[0], line)?, reg_x(&ops[1], line)?, reg_x(&ops[2], line)?);
            Ok(vec![enc_r(CUSTOM_0, slot(s)?, func, rd, rs1, rs2)])
        }
        _ => Err(err(
            line,
            format!("unknown instruction `{mnem}` (custom-unit forms: cx.SLOT.FUNC, cx.setarg.SLOT, cx.fence.SLOT)"),
        )),
    }
}

fn reg_x(s: &str, line: usize) -> SimResult<u8> {
    parse_xreg(s).ok_or_else(|| err(line, format!("expected integer register, got `{s}`")))
}
fn reg_f(s: &str, line: usize) -> SimResult<u8> {
    parse_freg(s).ok_or_else(|| err(line, format!("expected FP register, got `{s}`")))
}
fn reg_by(file: RegFile, s: &str, line: usize) -> SimResult<u8> {
    match file {
        RegFile::F => reg_f(s, line),
        _ => reg_x(s, line),
    }
}

/// Parse `imm(reg)` or `(reg)`.
fn mem_operand(s: &str, line: usize) -> SimResult<(&str, u8)> {
    let s = s.trim();
    let open = s.rfind('(').ok_or_else(|| err(line, format!("expected memory operand imm(reg), got `{s}`")))?;
    let close = s.rfind(')').ok_or_else(|| err(line, "missing `)`"))?;
    let reg = reg_x(&s[open + 1..close], line)?;
    Ok((s[..open].trim(), reg))
}

fn r_type(en: &Enc, rd: u8, rs1: u8, rs2: u8) -> u32 {
    (en.f7 << 25) | ((rs2 as u32) << 20) | ((rs1 as u32) << 15) | (en.f3 << 12) | ((rd as u32) << 7) | en.opcode
}

fn s_type(opcode: u32, f3: u32, rs1: u8, rs2: u8, imm: i64) -> u32 {
    let i = imm as u32;
    (((i >> 5) & 0x7f) << 25) | ((rs2 as u32) << 20) | ((rs1 as u32) << 15) | (f3 << 12) | ((i & 0x1f) << 7) | opcode
}

fn b_type(f3: u32, rs1: u8, rs2: u8, off: i64, line: usize) -> SimResult<u32> {
    if !fits_signed(off, 13) || off & 1 != 0 {
        return Err(err(line, format!("branch target out of range ({off} bytes)")));
    }
    let i = off as u32;
    Ok((((i >> 12) & 1) << 31)
        | (((i >> 5) & 0x3f) << 25)
        | ((rs2 as u32) << 20)
        | ((rs1 as u32) << 15)
        | (f3 << 12)
        | (((i >> 1) & 0xf) << 8)
        | (((i >> 11) & 1) << 7)
        | 0x63)
}

fn j_type(rd: u8, off: i64, line: usize) -> SimResult<u32> {
    if !fits_signed(off, 21) || off & 1 != 0 {
        return Err(err(line, format!("jump target out of range ({off} bytes)")));
    }
    let i = off as u32;
    Ok((((i >> 20) & 1) << 31)
        | (((i >> 1) & 0x3ff) << 21)
        | (((i >> 11) & 1) << 20)
        | (((i >> 12) & 0xff) << 12)
        | ((rd as u32) << 7)
        | 0x6f)
}

fn encode(asm: &Asm, mnem: &str, ops: &[String], pc: u64, stmt: usize, line: usize) -> SimResult<Vec<u32>> {
    let ev = |s: &str| asm.eval(s, pc, stmt, line, true);
    let need = |n: usize| -> SimResult<()> {
        if ops.len() != n {
            Err(err(line, format!("`{mnem}` expects {n} operands, got {}", ops.len())))
        } else {
            Ok(())
        }
    };
    let enc = |name: &str| asm.enc.get(name).copied().unwrap();
    if mnem == ".insn" || mnem.starts_with("cx.") {
        return encode_custom(asm, mnem, ops, pc, stmt, line);
    }
    // ------------------------------------------------ pseudo-instructions
    match mnem {
        "nop" => {
            need(0)?;
            return Ok(vec![enc_i(0x13, 0, 0, 0, 0)]);
        }
        "fence" => {
            // `fence` alone is `fence iorw, iorw`.
            let (pred, succ) = match ops.len() {
                0 => (0xf, 0xf),
                2 => (fence_set(&ops[0], line)?, fence_set(&ops[1], line)?),
                n => return Err(err(line, format!("`fence` expects 0 or 2 operands, got {n}"))),
            };
            return Ok(vec![(pred << 24) | (succ << 20) | 0x0f]);
        }
        "fence.tso" => {
            need(0)?;
            return Ok(vec![(0b1000 << 28) | (0b0011 << 24) | (0b0011 << 20) | 0x0f]);
        }
        "pause" => {
            need(0)?;
            return Ok(vec![(0b0001 << 24) | 0x0f]); // fence w, 0
        }
        "li" => {
            need(2)?;
            return Ok(li_seq(reg_x(&ops[0], line)?, ev(&ops[1])?));
        }
        "la" | "lla" => {
            need(2)?;
            let rd = reg_x(&ops[0], line)?;
            let off = ev(&ops[1])? - pc as i64;
            let hi = ((off + 0x800) >> 12) as u32;
            return Ok(vec![enc_u(0x17, rd, hi), enc_i(0x13, 0, rd, rd, sext12(off))]);
        }
        "call" | "tail" => {
            need(1)?;
            let off = ev(&ops[0])? - pc as i64;
            let hi = ((off + 0x800) >> 12) as u32;
            let (tmp, link) = if mnem == "call" { (1, 1) } else { (6, 0) };
            return Ok(vec![enc_u(0x17, tmp, hi), enc_i(0x67, 0, link, tmp, sext12(off))]);
        }
        "mv" => {
            need(2)?;
            return Ok(vec![enc_i(0x13, 0, reg_x(&ops[0], line)?, reg_x(&ops[1], line)?, 0)]);
        }
        "not" => {
            need(2)?;
            return Ok(vec![enc_i(0x13, 4, reg_x(&ops[0], line)?, reg_x(&ops[1], line)?, -1)]);
        }
        "neg" | "negw" => {
            need(2)?;
            let en = enc(if mnem == "neg" { "sub" } else { "subw" });
            return Ok(vec![r_type(&en, reg_x(&ops[0], line)?, 0, reg_x(&ops[1], line)?)]);
        }
        "zext.b" => {
            need(2)?;
            return Ok(vec![enc_i(0x13, 7, reg_x(&ops[0], line)?, reg_x(&ops[1], line)?, 255)]);
        }
        "sgt" | "sgtu" => {
            need(3)?;
            let en = enc(if mnem == "sgt" { "slt" } else { "sltu" });
            return Ok(vec![r_type(&en, reg_x(&ops[0], line)?, reg_x(&ops[2], line)?, reg_x(&ops[1], line)?)]);
        }
        "unimp" => {
            need(0)?;
            return Ok(vec![0xc000_1073]); // csrrw zero, cycle, zero
        }
        "sext.w" => {
            need(2)?;
            return Ok(vec![enc_i(0x1b, 0, reg_x(&ops[0], line)?, reg_x(&ops[1], line)?, 0)]);
        }
        "seqz" => {
            need(2)?;
            return Ok(vec![enc_i(0x13, 3, reg_x(&ops[0], line)?, reg_x(&ops[1], line)?, 1)]);
        }
        "snez" => {
            need(2)?;
            return Ok(vec![r_type(&enc("sltu"), reg_x(&ops[0], line)?, 0, reg_x(&ops[1], line)?)]);
        }
        "sltz" => {
            need(2)?;
            return Ok(vec![r_type(&enc("slt"), reg_x(&ops[0], line)?, reg_x(&ops[1], line)?, 0)]);
        }
        "sgtz" => {
            need(2)?;
            return Ok(vec![r_type(&enc("slt"), reg_x(&ops[0], line)?, 0, reg_x(&ops[1], line)?)]);
        }
        "beqz" | "bnez" | "blez" | "bgez" | "bltz" | "bgtz" => {
            need(2)?;
            let r = reg_x(&ops[0], line)?;
            let off = ev(&ops[1])? - pc as i64;
            let (f3, a, b) = match mnem {
                "beqz" => (0, r, 0),
                "bnez" => (1, r, 0),
                "blez" => (5, 0, r),
                "bgez" => (5, r, 0),
                "bltz" => (4, r, 0),
                _ => (4, 0, r),
            };
            return Ok(vec![b_type(f3, a, b, off, line)?]);
        }
        "bgt" | "ble" | "bgtu" | "bleu" => {
            need(3)?;
            let (a, b) = (reg_x(&ops[0], line)?, reg_x(&ops[1], line)?);
            let off = ev(&ops[2])? - pc as i64;
            let f3 = match mnem {
                "bgt" => 4,
                "ble" => 5,
                "bgtu" => 6,
                _ => 7,
            };
            return Ok(vec![b_type(f3, b, a, off, line)?]);
        }
        "j" => {
            need(1)?;
            return Ok(vec![j_type(0, ev(&ops[0])? - pc as i64, line)?]);
        }
        "jal" if ops.len() == 1 => return Ok(vec![j_type(1, ev(&ops[0])? - pc as i64, line)?]),
        "jr" => {
            need(1)?;
            return Ok(vec![enc_i(0x67, 0, 0, reg_x(&ops[0], line)?, 0)]);
        }
        "jalr" if ops.len() == 1 => return Ok(vec![enc_i(0x67, 0, 1, reg_x(&ops[0], line)?, 0)]),
        "ret" => {
            need(0)?;
            return Ok(vec![enc_i(0x67, 0, 0, 1, 0)]);
        }
        "fgt.s" | "fgt.d" | "fgt.h" | "fge.s" | "fge.d" | "fge.h" => {
            // fgt a, b is flt b, a; fge a, b is fle b, a.
            need(3)?;
            let base = if mnem.starts_with("fgt") { "flt" } else { "fle" };
            let en = enc(&format!("{base}{}", &mnem[3..]));
            return Ok(vec![r_type(&en, reg_x(&ops[0], line)?, reg_f(&ops[2], line)?, reg_f(&ops[1], line)?)]);
        }
        "frflags" | "frrm" | "frcsr" => {
            need(1)?;
            let c = match mnem {
                "frflags" => 1,
                "frrm" => 2,
                _ => 3,
            };
            return Ok(vec![(c << 20) | (2 << 12) | ((reg_x(&ops[0], line)? as u32) << 7) | 0x73]);
        }
        "fsflags" | "fsrm" | "fscsr" | "fsflagsi" | "fsrmi" => {
            // fsflags [rd,] rs: csrrw rd, fflags, rs (rd = zero when omitted);
            // the `i` forms take a 5-bit immediate (csrrwi).
            if ops.is_empty() || ops.len() > 2 {
                return Err(err(line, format!("`{mnem}` expects 1 or 2 operands, got {}", ops.len())));
            }
            let c = match mnem.trim_end_matches('i') {
                "fsflags" => 1,
                "fsrm" => 2,
                _ => 3,
            };
            let rd = if ops.len() == 2 { reg_x(&ops[0], line)? } else { 0 } as u32;
            let src = &ops[ops.len() - 1];
            let (f3, field) = if mnem.ends_with('i') {
                let v = ev(src)?;
                if !(0..32).contains(&v) {
                    return Err(err(line, format!("CSR immediate {v} out of range [0, 31]")));
                }
                (5, v as u32)
            } else {
                (1, reg_x(src, line)? as u32)
            };
            return Ok(vec![(c << 20) | (field << 15) | (f3 << 12) | (rd << 7) | 0x73]);
        }
        "fmv.h" | "fabs.h" | "fneg.h" | "fmv.s" | "fmv.d" | "fabs.s" | "fabs.d" | "fneg.s" | "fneg.d" => {
            need(2)?;
            let (d, s) = (reg_f(&ops[0], line)?, reg_f(&ops[1], line)?);
            let sfx = &mnem[mnem.len() - 1..];
            let base = match &mnem[..mnem.len() - 2] {
                "fmv" => "fsgnj",
                "fabs" => "fsgnjx",
                _ => "fsgnjn",
            };
            return Ok(vec![r_type(&enc(&format!("{base}.{sfx}")), d, s, s)]);
        }
        "csrr" => {
            need(2)?;
            let c = csr_num(&ops[1]).ok_or_else(|| err(line, "bad CSR"))?;
            return Ok(vec![(c << 20) | (2 << 12) | ((reg_x(&ops[0], line)? as u32) << 7) | 0x73]);
        }
        "csrw" | "csrs" | "csrc" => {
            need(2)?;
            let c = csr_num(&ops[0]).ok_or_else(|| err(line, "bad CSR"))?;
            let f3 = match mnem {
                "csrw" => 1,
                "csrs" => 2,
                _ => 3,
            };
            return Ok(vec![(c << 20) | ((reg_x(&ops[1], line)? as u32) << 15) | (f3 << 12) | 0x73]);
        }
        "csrwi" | "csrsi" | "csrci" => {
            need(2)?;
            let c = csr_num(&ops[0]).ok_or_else(|| err(line, "bad CSR"))?;
            let v = ev(&ops[1])?;
            if !(0..32).contains(&v) {
                return Err(err(line, format!("CSR immediate {v} out of range [0, 31]")));
            }
            let f3 = match mnem {
                "csrwi" => 5,
                "csrsi" => 6,
                _ => 7,
            };
            return Ok(vec![(c << 20) | ((v as u32) << 15) | (f3 << 12) | 0x73]);
        }
        "rdcycle" | "rdinstret" | "rdtime" => {
            need(1)?;
            let c = match mnem {
                "rdcycle" => 0xc00,
                "rdtime" => 0xc01,
                _ => 0xc02,
            };
            return Ok(vec![(c << 20) | (2 << 12) | ((reg_x(&ops[0], line)? as u32) << 7) | 0x73]);
        }
        _ => {}
    }
    // ------------------------------------------------ real instructions
    let (base, aqrl) = if let Some(b) = mnem.strip_suffix(".aqrl") {
        (b, 3u32)
    } else if let Some(b) = mnem.strip_suffix(".aq") {
        (b, 2)
    } else if let Some(b) = mnem.strip_suffix(".rl") {
        (b, 1)
    } else {
        (mnem, 0)
    };
    if let Some(ws) = super::vasm::encode_multi(mnem, ops, line, &ev) {
        return ws;
    }
    if let Some(w) = super::vasm::encode(mnem, ops, line, &ev) {
        return Ok(vec![w?]);
    }
    let en = *asm.enc.get(base).ok_or_else(|| err(line, format!("unknown instruction `{mnem}`")))?;
    let (fd, f1, f2, _f3) = en.op.reg_files();
    let w = match en.fmt {
        Fmt::R => {
            if base == "zext.w" {
                need(2)?;
                r_type(&en, reg_x(&ops[0], line)?, reg_x(&ops[1], line)?, 0)
            } else {
                need(3)?;
                r_type(&en, reg_x(&ops[0], line)?, reg_x(&ops[1], line)?, reg_x(&ops[2], line)?)
            }
        }
        Fmt::R1 => {
            need(2)?;
            let e2 = Enc { f7: en.f7, ..en };
            r_type(&e2, reg_x(&ops[0], line)?, reg_x(&ops[1], line)?, en.rs2 as u8)
        }
        Fmt::I => {
            if en.op == Op::JALR && ops.len() == 2 {
                let (imm, rs1) = mem_operand(&ops[1], line)?;
                let imm = if imm.is_empty() { 0 } else { ev(imm)? };
                enc_i(0x67, 0, reg_x(&ops[0], line)?, rs1, imm)
            } else {
                need(3)?;
                let imm = ev(&ops[2])?;
                if !fits_signed(imm, 12) {
                    return Err(err(line, format!("immediate {imm} does not fit in 12 bits")));
                }
                enc_i(en.opcode, en.f3, reg_x(&ops[0], line)?, reg_x(&ops[1], line)?, imm)
            }
        }
        Fmt::Is6 | Fmt::Is5 => {
            need(3)?;
            let sh = ev(&ops[2])?;
            let max = if en.fmt == Fmt::Is6 { 63 } else { 31 };
            if !(0..=max).contains(&sh) {
                return Err(err(line, format!("shift amount {sh} out of range")));
            }
            let upper = if en.fmt == Fmt::Is6 { en.f7 << 26 } else { en.f7 << 25 };
            upper
                | ((sh as u32) << 20)
                | ((reg_x(&ops[1], line)? as u32) << 15)
                | (en.f3 << 12)
                | ((reg_x(&ops[0], line)? as u32) << 7)
                | en.opcode
        }
        Fmt::L => {
            need(2)?;
            let rd = reg_by(fd, &ops[0], line)?;
            let (imm, rs1) = mem_operand(&ops[1], line)?;
            let imm = if imm.is_empty() { 0 } else { ev(imm)? };
            if !fits_signed(imm, 12) {
                return Err(err(line, format!("offset {imm} does not fit in 12 bits")));
            }
            enc_i(en.opcode, en.f3, rd, rs1, imm)
        }
        Fmt::S => {
            need(2)?;
            let rs2 = reg_by(f2, &ops[0], line)?;
            let (imm, rs1) = mem_operand(&ops[1], line)?;
            let imm = if imm.is_empty() { 0 } else { ev(imm)? };
            if !fits_signed(imm, 12) {
                return Err(err(line, format!("offset {imm} does not fit in 12 bits")));
            }
            s_type(en.opcode, en.f3, rs1, rs2, imm)
        }
        Fmt::B => {
            need(3)?;
            b_type(en.f3, reg_x(&ops[0], line)?, reg_x(&ops[1], line)?, ev(&ops[2])? - pc as i64, line)?
        }
        Fmt::U => {
            need(2)?;
            let v = ev(&ops[1])?;
            if !(0..=0xfffff).contains(&v) {
                return Err(err(line, format!("immediate {v} does not fit in 20 bits (use %hi/%pcrel_hi)")));
            }
            enc_u(en.opcode, reg_x(&ops[0], line)?, v as u32)
        }
        Fmt::J => {
            need(2)?;
            j_type(reg_x(&ops[0], line)?, ev(&ops[1])? - pc as i64, line)?
        }
        Fmt::N => {
            need(0)?;
            en.opcode
        }
        Fmt::Csr | Fmt::CsrI => {
            need(3)?;
            let c = csr_num(&ops[1]).ok_or_else(|| err(line, format!("bad CSR `{}`", ops[1])))?;
            let src = if en.fmt == Fmt::Csr {
                reg_x(&ops[2], line)? as u32
            } else {
                let v = ev(&ops[2])?;
                if !(0..32).contains(&v) {
                    return Err(err(line, format!("CSR immediate {v} out of range [0, 31]")));
                }
                v as u32
            };
            (c << 20) | (src << 15) | (en.f3 << 12) | ((reg_x(&ops[0], line)? as u32) << 7) | 0x73
        }
        Fmt::Lr => {
            need(2)?;
            let (_, rs1) = mem_operand(&ops[1], line)?;
            (en.f7 << 27)
                | (aqrl << 25)
                | ((rs1 as u32) << 15)
                | (en.f3 << 12)
                | ((reg_x(&ops[0], line)? as u32) << 7)
                | 0x2f
        }
        Fmt::Amo => {
            need(3)?;
            let (_, rs1) = mem_operand(&ops[2], line)?;
            (en.f7 << 27)
                | (aqrl << 25)
                | ((reg_x(&ops[1], line)? as u32) << 20)
                | ((rs1 as u32) << 15)
                | (en.f3 << 12)
                | ((reg_x(&ops[0], line)? as u32) << 7)
                | 0x2f
        }
        Fmt::Fr => {
            if ops.len() != 3 && !(en.rm && ops.len() == 4) {
                return Err(err(line, format!("`{mnem}` expects 3 operands")));
            }
            let f3 = if en.rm && ops.len() == 4 {
                parse_rm(&ops[3]).ok_or_else(|| err(line, "bad rounding mode"))?
            } else {
                en.f3
            };
            let e2 = Enc { f3, ..en };
            r_type(&e2, reg_by(fd, &ops[0], line)?, reg_by(f1, &ops[1], line)?, reg_by(f2, &ops[2], line)?)
        }
        Fmt::Fr4 => {
            if ops.len() != 4 && ops.len() != 5 {
                return Err(err(line, format!("`{mnem}` expects 4 operands")));
            }
            let f3 = if ops.len() == 5 { parse_rm(&ops[4]).ok_or_else(|| err(line, "bad rounding mode"))? } else { 7 };
            ((reg_f(&ops[3], line)? as u32) << 27)
                | (en.f7 << 25)
                | ((reg_f(&ops[2], line)? as u32) << 20)
                | ((reg_f(&ops[1], line)? as u32) << 15)
                | (f3 << 12)
                | ((reg_f(&ops[0], line)? as u32) << 7)
                | en.opcode
        }
        Fmt::Cbo => {
            need(1)?;
            let (off, rs1) = mem_operand(&ops[0], line)?;
            if !off.is_empty() && ev(off)? != 0 {
                return Err(err(line, "cache-block operations take no offset"));
            }
            (en.f7 << 20) | ((rs1 as u32) << 15) | (en.f3 << 12) | en.opcode
        }
        Fmt::Pref => {
            need(1)?;
            let (off, rs1) = mem_operand(&ops[0], line)?;
            let off = if off.is_empty() { 0 } else { ev(off)? };
            if !fits_signed(off, 12) || off & 31 != 0 {
                return Err(err(line, format!("prefetch offset {off} must be a multiple of 32 in [-2048, 2016]")));
            }
            (((off as u32) & 0xfe0) << 20) | (en.rs2 << 20) | ((rs1 as u32) << 15) | (en.f3 << 12) | en.opcode
        }
        Fmt::F1 => {
            if ops.len() != 2 && !(en.rm && ops.len() == 3) {
                return Err(err(line, format!("`{mnem}` expects 2 operands")));
            }
            let f3 = if en.rm && ops.len() == 3 {
                parse_rm(&ops[2]).ok_or_else(|| err(line, "bad rounding mode"))?
            } else {
                en.f3
            };
            let e2 = Enc { f3, ..en };
            r_type(&e2, reg_by(fd, &ops[0], line)?, reg_by(f1, &ops[1], line)?, en.rs2 as u8)
        }
    };
    Ok(vec![w])
}

#[cfg(test)]
mod tests {
    use super::super::decode::decode32;
    use super::*;

    #[test]
    fn table_roundtrip() {
        // Every table entry must decode back to its own opcode.
        for en in TABLE {
            let w = match en.fmt {
                Fmt::N => en.opcode,
                Fmt::Fr4 => (3 << 27) | (en.f7 << 25) | (2 << 20) | (1 << 15) | (en.f3 << 12) | (5 << 7) | en.opcode,
                Fmt::Is6 => (en.f7 << 26) | (3 << 20) | (1 << 15) | (en.f3 << 12) | (5 << 7) | en.opcode,
                Fmt::Is5 => (en.f7 << 25) | (3 << 20) | (1 << 15) | (en.f3 << 12) | (5 << 7) | en.opcode,
                Fmt::Lr | Fmt::Amo => {
                    (en.f7 << 27)
                        | ((if en.fmt == Fmt::Lr { 0 } else { 2 }) << 20)
                        | (1 << 15)
                        | (en.f3 << 12)
                        | (5 << 7)
                        | en.opcode
                }
                Fmt::R1 | Fmt::F1 => (en.f7 << 25) | (en.rs2 << 20) | (1 << 15) | (en.f3 << 12) | (5 << 7) | en.opcode,
                Fmt::Cbo => (en.f7 << 20) | (1 << 15) | (en.f3 << 12) | en.opcode,
                Fmt::Pref => (2 << 25) | (en.rs2 << 20) | (1 << 15) | (en.f3 << 12) | en.opcode,
                _ => (en.f7 << 25) | (2 << 20) | (1 << 15) | (en.f3 << 12) | (5 << 7) | en.opcode,
            };
            let d = decode32(w);
            assert_eq!(d.op, en.op, "encoding 0x{w:08x} for {:?}", en.op);
        }
    }

    /// Text words of an assembled program.
    fn words(src: &str) -> Vec<u32> {
        let p = assemble(src).unwrap_or_else(|e| panic!("{src}: {e}"));
        p.text().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    #[test]
    fn expressions() {
        let li = |e: &str| decode32(words(&format!("li a0, {e}"))[0]).imm;
        // `*` binds tighter than `+`/`-`, which associate to the left.
        assert_eq!(li("1+2*3"), 7);
        assert_eq!(li("2*3+1"), 7);
        assert_eq!(li("10-2-3"), 5);
        assert_eq!(li("2*-3"), -6);
        assert_eq!(li("-(2+3)*2"), -10);
        assert_eq!(li("- 4 + 1"), -3);
        // An `e` before `+`/`-` is part of a number or a name, not an exponent.
        assert_eq!(li("0x1e+2"), 32);
        assert_eq!(li("0x1E-0x1e"), 0);
        // Symbols ending in `e`, with an offset.
        let p = assemble("la a0, line+4\n.data\nline: .word 1, 2").unwrap();
        let w = words("la a0, line+4\n.data\nline: .word 1, 2");
        let target = TEXT_BASE as i64 + decode32(w[0]).imm + decode32(w[1]).imm;
        assert_eq!(target as u64, p.symbols["line"] + 4);
        assert_eq!(decode32(words(".equ base, 16\nli a0, base-1")[0]).imm, 15);
    }

    #[test]
    fn numeric_local_labels() {
        // `1b` includes a label on the same line; `1f` never does.
        let w = words("nop\n1: j 1b\n2:\naddi a0, a0, 1\nbnez a0, 2b\n1: j 1f\n1: nop");
        assert_eq!(decode32(w[1]).imm, 0); // j 1b: itself
        assert_eq!(decode32(w[3]).imm, -4); // bnez 2b
        assert_eq!(decode32(w[4]).imm, 4); // j 1f: the next `1:`
        let w = words("j 1f\n1: j 1b\n1: nop");
        assert_eq!((decode32(w[0]).imm, decode32(w[1]).imm), (4, 0));
    }

    #[test]
    fn float_directive_rounds_once() {
        // Just above 1 + 2^-24 (the midpoint between 1 and the next float):
        // rounding to f64 first would land on the midpoint and then tie to 1.0.
        let p = assemble(".data\nx: .float 1.00000005960464477539062500001\n.double 0.1").unwrap();
        let d = &p.sections[0].1;
        assert_eq!(u32::from_le_bytes(d[0..4].try_into().unwrap()), 0x3f80_0001);
        assert_eq!(f64::from_le_bytes(d[4..12].try_into().unwrap()), 0.1);
    }

    #[test]
    fn text_alignment_is_padded_with_nops() {
        let w = words("li a0, 3\n.align 4\nloop: addi a0, a0, -1\nbnez a0, loop\nebreak");
        assert_eq!(&w[1..4], &[0x13; 3]);
        // Execution falls through the padding into the loop.
        let p = assemble("li a0, 3\n.align 4\nloop: addi a0, a0, -1\nbnez a0, loop\nebreak").unwrap();
        let mut mem = GuestMemory::new();
        let img = p.load(&mut mem);
        let mut fe = super::super::RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
        crate::isa::run_functional(&mut fe, 100).unwrap();
        assert_eq!(fe.x[10], 0);
        // A 2-byte gap gets a c.nop; data sections stay zero-filled.
        let p = assemble(".byte 1, 2\n.balign 4\nnop\n.data\n.byte 7\n.align 3\n.byte 8").unwrap();
        assert_eq!(&p.text()[..4], &[1, 2, 1, 0]);
        assert_eq!(&p.sections[1].1[..9], &[7, 0, 0, 0, 0, 0, 0, 0, 8]);
    }

    #[test]
    fn label_operands_get_final_addresses() {
        // `li` of a label: pass 1 reserved one instruction for the offset 4,
        // the address 0x10004 needs two; this used to overwrite the next
        // statements and drop the last one.
        let e = assemble("_start: nop\nfoo: nop\nli a0, foo\nli a7, 93\necall").unwrap_err();
        assert!(e.to_string().contains("li needs a constant"), "{e}");
        // Label differences are constants.
        let w = words("start: nop\nnop\nend: li a0, end - start\nebreak");
        assert_eq!((w.len(), decode32(w[2]).imm), (4, 8));
        // A symbol defined from a label is that label's address.
        let src = "_start:\nfoo: nop\n.equ X, foo\n.set Y, X + 8\nla a1, X\nla a2, Y\n.data\n.dword X, Y";
        let p = assemble(src).unwrap();
        let w = words(src);
        let la = |k: usize| {
            (TEXT_BASE as i64 + 4 * (1 + 2 * k as i64) + decode32(w[1 + 2 * k]).imm + decode32(w[2 + 2 * k]).imm) as u64
        };
        assert_eq!((la(0), la(1)), (TEXT_BASE, TEXT_BASE + 8));
        let d = &p.sections[1].1;
        assert_eq!(u64::from_le_bytes(d[0..8].try_into().unwrap()), TEXT_BASE);
        assert_eq!(u64::from_le_bytes(d[8..16].try_into().unwrap()), TEXT_BASE + 8);
        assert_eq!(decode32(words(".equ N, 3\n.equ M, N * 2\nli a0, M")[0]).imm, 6);
    }

    #[test]
    fn expressions_match_a_reference_evaluator() {
        // Random trees of + - * (unary minus, parentheses, decimal and hex
        // literals) printed with the parentheses precedence requires.
        fn gen(x: &mut u64, depth: u32) -> (String, i64, u8) {
            *x ^= *x << 13;
            *x ^= *x >> 7;
            *x ^= *x << 17;
            let r = *x;
            if depth == 0 || r.is_multiple_of(5) {
                let v = ((r >> 8) % 1000) as i64;
                let sp = if r & 0x10 != 0 { " " } else { "" };
                let t = if r & 0x20 != 0 { format!("{sp}0x{v:x}{sp}") } else { format!("{sp}{v}{sp}") };
                return (t, v, 3);
            }
            if r % 5 == 1 {
                let (t, v, p) = gen(x, depth - 1);
                let t = if p < 3 { format!("({t})") } else { t };
                return (format!("-{t}"), v.wrapping_neg(), 3);
            }
            let (lt, lv, lp) = gen(x, depth - 1);
            let (rt, rv, rp) = gen(x, depth - 1);
            let (op, prec, v) = match (r >> 4) % 3 {
                0 => ('+', 1, lv.wrapping_add(rv)),
                1 => ('-', 1, lv.wrapping_sub(rv)),
                _ => ('*', 2, lv.wrapping_mul(rv)),
            };
            let lt = if lp < prec { format!("({lt})") } else { lt };
            let rt = if rp <= prec { format!("({rt})") } else { rt };
            (format!("{lt}{op}{rt}"), v, prec)
        }
        let mut x = 0x1234_5678_9abc_def1u64;
        for _ in 0..3000 {
            let (t, v, _) = gen(&mut x, 4);
            let p = assemble(&format!(".data\n.dword {t}")).unwrap_or_else(|e| panic!("{t}: {e}"));
            assert_eq!(i64::from_le_bytes(p.sections[0].1[..8].try_into().unwrap()), v, "{t}");
        }
    }

    #[test]
    fn operand_range_errors() {
        for bad in [
            "lui a0, 0x100000",
            "lui a0, -1",
            "auipc a0, 0x123456",
            "csrrwi a0, fcsr, 32",
            "csrr a0, 0x1000",
            "ret a0",
            "nop 1",
        ] {
            assert!(assemble(bad).is_err(), "{bad}");
        }
        assert_eq!(
            words("lui a0, 0xfffff\ncsrrwi a0, fcsr, 31\ncsrr a1, 0xc00"),
            [0xffff_f537, 0x003f_d573, 0xc000_25f3]
        );
    }

    #[test]
    fn li_values() {
        for v in [
            0i64,
            1,
            -1,
            2047,
            -2048,
            2048,
            0x7fff_ffff,
            -0x8000_0000,
            0x1234_5678_9abc_def0,
            i64::MIN,
            i64::MAX,
            0xffff_ffff,
        ] {
            let p = assemble(&format!("li a0, {v}\nebreak")).unwrap();
            let mut mem = GuestMemory::new();
            let img = p.load(&mut mem);
            let mut fe = super::super::RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
            crate::isa::run_functional(&mut fe, 100).unwrap();
            assert_eq!(fe.x[10] as i64, v, "li {v}");
        }
    }

    #[test]
    fn standard_pseudo_instructions_match_gnu_as() {
        // Encodings as GNU as produces them.
        let cases: &[(&str, u32)] = &[
            ("fcvt.d.w fa0, a0", 0xd205_0553), // exact: rm = rne, not dyn
            ("fcvt.d.wu fa0, a0", 0xd215_0553),
            ("fcvt.d.s fa0, fa1", 0x4205_8553),
            ("fcvt.d.w fa0, a0, rtz", 0xd205_1553),
            ("zext.b a0, a1", 0x0ff5_f513),
            ("frflags a0", 0x0010_2573),
            ("fsflags a1", 0x0015_9073),
            ("fsflags a0, a1", 0x0015_9573),
            ("frrm a0", 0x0020_2573),
            ("fsrm a1", 0x0025_9073),
            ("frcsr a0", 0x0030_2573),
            ("fscsr a1", 0x0035_9073),
            ("fscsr a0, a1", 0x0035_9573),
            ("fsrmi 3", 0x0021_d073),
            ("fsflagsi a0, 1", 0x0010_d573),
            ("fgt.s a0, fa1, fa2", 0xa0b6_1553),
            ("fge.d a0, fa1, fa2", 0xa2b6_0553),
            ("sgt a0, a1, a2", 0x00b6_2533),
            ("sgtu a0, a1, a2", 0x00b6_3533),
            ("unimp", 0xc000_1073),
            ("csrr a0, mcycle", 0xb000_2573),
        ];
        for &(src, want) in cases {
            assert_eq!(words(src), [want], "{src}: got {:#010x}", words(src)[0]);
        }
        // fgt/fge compute what they say.
        let p = assemble(
            "li t0, 2\nfcvt.d.w fa1, t0\nli t0, 1\nfcvt.d.w fa2, t0\nfgt.d a0, fa1, fa2\nfge.d a1, fa2, fa1\n\
             li t0, 0x1ff\nzext.b a2, t0\nfsflagsi 5\nfrflags a3\nebreak",
        )
        .unwrap();
        let mut mem = GuestMemory::new();
        let img = p.load(&mut mem);
        let mut fe = super::super::RiscvFrontend::new(mem, &img, &[], &[]).unwrap();
        crate::isa::run_functional(&mut fe, 100).unwrap();
        assert_eq!((fe.x[10], fe.x[11], fe.x[12], fe.x[13]), (1, 0, 0xff, 5));
        assert!(assemble("fsrmi 32").is_err());
    }
}
