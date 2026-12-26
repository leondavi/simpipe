//! RV64GCV (+Zba, Zbb, Zbs, Zbc, Zicond, Zfh, Zicbom, Zicboz, Zicbop,
//! Zihintpause, Zcb) instruction decoder. Compressed instructions are
//! expanded into their 32-bit equivalents so the executor and timing models
//! see a single uniform representation. Vector instructions decode to a few
//! coarse opcodes; the vector unit decodes their fields from the raw word.

#![allow(clippy::upper_case_acronyms)]

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum Op {
    Illegal,
    // RV64I
    LUI,
    AUIPC,
    JAL,
    JALR,
    BEQ,
    BNE,
    BLT,
    BGE,
    BLTU,
    BGEU,
    LB,
    LH,
    LW,
    LD,
    LBU,
    LHU,
    LWU,
    SB,
    SH,
    SW,
    SD,
    ADDI,
    SLTI,
    SLTIU,
    XORI,
    ORI,
    ANDI,
    SLLI,
    SRLI,
    SRAI,
    ADD,
    SUB,
    SLL,
    SLT,
    SLTU,
    XOR,
    SRL,
    SRA,
    OR,
    AND,
    ADDIW,
    SLLIW,
    SRLIW,
    SRAIW,
    ADDW,
    SUBW,
    SLLW,
    SRLW,
    SRAW,
    FENCE,
    FENCE_I,
    ECALL,
    EBREAK,
    CSRRW,
    CSRRS,
    CSRRC,
    CSRRWI,
    CSRRSI,
    CSRRCI,
    // M
    MUL,
    MULH,
    MULHSU,
    MULHU,
    DIV,
    DIVU,
    REM,
    REMU,
    MULW,
    DIVW,
    DIVUW,
    REMW,
    REMUW,
    // A
    LR_W,
    SC_W,
    AMOSWAP_W,
    AMOADD_W,
    AMOXOR_W,
    AMOAND_W,
    AMOOR_W,
    AMOMIN_W,
    AMOMAX_W,
    AMOMINU_W,
    AMOMAXU_W,
    LR_D,
    SC_D,
    AMOSWAP_D,
    AMOADD_D,
    AMOXOR_D,
    AMOAND_D,
    AMOOR_D,
    AMOMIN_D,
    AMOMAX_D,
    AMOMINU_D,
    AMOMAXU_D,
    // F
    FLW,
    FSW,
    FMADD_S,
    FMSUB_S,
    FNMSUB_S,
    FNMADD_S,
    FADD_S,
    FSUB_S,
    FMUL_S,
    FDIV_S,
    FSQRT_S,
    FSGNJ_S,
    FSGNJN_S,
    FSGNJX_S,
    FMIN_S,
    FMAX_S,
    FCVT_W_S,
    FCVT_WU_S,
    FCVT_L_S,
    FCVT_LU_S,
    FMV_X_W,
    FEQ_S,
    FLT_S,
    FLE_S,
    FCLASS_S,
    FCVT_S_W,
    FCVT_S_WU,
    FCVT_S_L,
    FCVT_S_LU,
    FMV_W_X,
    // D
    FLD,
    FSD,
    FMADD_D,
    FMSUB_D,
    FNMSUB_D,
    FNMADD_D,
    FADD_D,
    FSUB_D,
    FMUL_D,
    FDIV_D,
    FSQRT_D,
    FSGNJ_D,
    FSGNJN_D,
    FSGNJX_D,
    FMIN_D,
    FMAX_D,
    FCVT_S_D,
    FCVT_D_S,
    FCVT_W_D,
    FCVT_WU_D,
    FCVT_L_D,
    FCVT_LU_D,
    FMV_X_D,
    FEQ_D,
    FLT_D,
    FLE_D,
    FCLASS_D,
    FCVT_D_W,
    FCVT_D_WU,
    FCVT_D_L,
    FCVT_D_LU,
    FMV_D_X,
    // Zba
    SH1ADD,
    SH2ADD,
    SH3ADD,
    ADD_UW,
    SH1ADD_UW,
    SH2ADD_UW,
    SH3ADD_UW,
    SLLI_UW,
    // Zbb
    ANDN,
    ORN,
    XNOR,
    CLZ,
    CTZ,
    CPOP,
    CLZW,
    CTZW,
    CPOPW,
    MAX,
    MAXU,
    MIN,
    MINU,
    SEXT_B,
    SEXT_H,
    ZEXT_H,
    ROL,
    ROR,
    RORI,
    ROLW,
    RORW,
    RORIW,
    ORC_B,
    REV8,
    // Zicond
    CZERO_EQZ,
    CZERO_NEZ,
    // Zbs
    BCLR,
    BCLRI,
    BEXT,
    BEXTI,
    BINV,
    BINVI,
    BSET,
    BSETI,
    // Zbc
    CLMUL,
    CLMULR,
    CLMULH,
    // Zfh (Zfhmin: FLH, FSH, FMV_X_H, FMV_H_X, FCVT_S_H, FCVT_H_S, FCVT_D_H, FCVT_H_D)
    FLH,
    FSH,
    FMADD_H,
    FMSUB_H,
    FNMSUB_H,
    FNMADD_H,
    FADD_H,
    FSUB_H,
    FMUL_H,
    FDIV_H,
    FSQRT_H,
    FSGNJ_H,
    FSGNJN_H,
    FSGNJX_H,
    FMIN_H,
    FMAX_H,
    FCVT_S_H,
    FCVT_H_S,
    FCVT_D_H,
    FCVT_H_D,
    FCVT_W_H,
    FCVT_WU_H,
    FCVT_L_H,
    FCVT_LU_H,
    FCVT_H_W,
    FCVT_H_WU,
    FCVT_H_L,
    FCVT_H_LU,
    FMV_X_H,
    FMV_H_X,
    FEQ_H,
    FLT_H,
    FLE_H,
    FCLASS_H,
    // Zicbom / Zicboz / Zicbop
    CBO_INVAL,
    CBO_CLEAN,
    CBO_FLUSH,
    CBO_ZERO,
    PREFETCH_I,
    PREFETCH_R,
    PREFETCH_W,
    // Zihintpause
    PAUSE,
    // V: configuration, loads/stores and OP-V arithmetic. The operation
    // itself is decoded from `raw` by the vector unit (see `vector.rs`).
    VSETVLI,
    VSETIVLI,
    VSETVL,
    VLOAD,
    VSTORE,
    VARITH,
    // Custom-0 (major opcode 0x0b): the custom-unit instruction `cx`. funct3
    // (slot, 0..=3) stays in `rm` and funct7 in `imm`: 0..=123 call function
    // funct7 of the slot's unit, 126 is `cx.fence`, 127 `cx.setarg`.
    Cx,
}

/// `cx` funct7 of `cx.fence.<slot>`.
pub const CX_FENCE: u8 = 126;
/// `cx` funct7 of `cx.setarg.<slot>`.
pub const CX_SETARG: u8 = 127;
/// Highest `cx` funct7 that calls the unit (124 and 125 are reserved).
pub const CX_MAX_FUNC: u8 = 123;

/// Register file of an operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegFile {
    None,
    X,
    F,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inst {
    pub op: Op,
    pub rd: u8,
    pub rs1: u8,
    pub rs2: u8,
    pub rs3: u8,
    /// Rounding mode field (FP) or aq/rl bits (atomics).
    pub rm: u8,
    pub imm: i64,
    /// Instruction length in bytes (2 or 4).
    pub len: u8,
    pub raw: u32,
}

impl Inst {
    pub const ILLEGAL: Inst = Inst { op: Op::Illegal, rd: 0, rs1: 0, rs2: 0, rs3: 0, rm: 0, imm: 0, len: 4, raw: 0 };
    #[inline]
    pub fn csr(&self) -> u16 {
        (self.imm as u64 & 0xfff) as u16
    }
}

#[inline]
fn bits(x: u32, hi: u32, lo: u32) -> u32 {
    (x >> lo) & ((1u32 << (hi - lo + 1)) - 1)
}
#[inline]
fn sext(x: u64, width: u32) -> i64 {
    let s = 64 - width;
    ((x << s) as i64) >> s
}

fn imm_i(r: u32) -> i64 {
    (r as i32 >> 20) as i64
}
fn imm_s(r: u32) -> i64 {
    sext(((bits(r, 31, 25) << 5) | bits(r, 11, 7)) as u64, 12)
}
fn imm_b(r: u32) -> i64 {
    let v = (bits(r, 31, 31) << 12) | (bits(r, 7, 7) << 11) | (bits(r, 30, 25) << 5) | (bits(r, 11, 8) << 1);
    sext(v as u64, 13)
}
fn imm_u(r: u32) -> i64 {
    (r & 0xffff_f000) as i32 as i64
}
fn imm_j(r: u32) -> i64 {
    let v = (bits(r, 31, 31) << 20) | (bits(r, 19, 12) << 12) | (bits(r, 20, 20) << 11) | (bits(r, 30, 21) << 1);
    sext(v as u64, 21)
}

/// Decode a 32-bit instruction word.
pub fn decode32(r: u32) -> Inst {
    let opcode = r & 0x7f;
    let rd = bits(r, 11, 7) as u8;
    let rs1 = bits(r, 19, 15) as u8;
    let rs2 = bits(r, 24, 20) as u8;
    let rs3 = bits(r, 31, 27) as u8;
    let f3 = bits(r, 14, 12);
    let f7 = bits(r, 31, 25);
    let mut i = Inst { op: Op::Illegal, rd, rs1, rs2, rs3, rm: f3 as u8, imm: 0, len: 4, raw: r };
    use Op::*;
    i.op = match opcode {
        0x37 => {
            i.imm = imm_u(r);
            LUI
        }
        0x17 => {
            i.imm = imm_u(r);
            AUIPC
        }
        0x6f => {
            i.imm = imm_j(r);
            JAL
        }
        0x67 if f3 == 0 => {
            i.imm = imm_i(r);
            JALR
        }
        0x63 => {
            i.imm = imm_b(r);
            match f3 {
                0 => BEQ,
                1 => BNE,
                4 => BLT,
                5 => BGE,
                6 => BLTU,
                7 => BGEU,
                _ => Illegal,
            }
        }
        0x03 => {
            i.imm = imm_i(r);
            match f3 {
                0 => LB,
                1 => LH,
                2 => LW,
                3 => LD,
                4 => LBU,
                5 => LHU,
                6 => LWU,
                _ => Illegal,
            }
        }
        0x23 => {
            i.imm = imm_s(r);
            match f3 {
                0 => SB,
                1 => SH,
                2 => SW,
                3 => SD,
                _ => Illegal,
            }
        }
        0x13 => {
            i.imm = imm_i(r);
            let shamt = bits(r, 25, 20) as i64;
            let f6 = bits(r, 31, 26);
            match f3 {
                0 => ADDI,
                2 => SLTI,
                3 => SLTIU,
                4 => XORI,
                // Zicbop: ori x0 with rs2-field 0/1/3 is prefetch.i/r/w; the
                // offset is imm[11:5] << 5.
                6 if rd == 0 && matches!(rs2, 0 | 1 | 3) => {
                    i.imm &= !0x1f;
                    [PREFETCH_I, PREFETCH_R, Illegal, PREFETCH_W][rs2 as usize]
                }
                6 => ORI,
                7 => ANDI,
                1 => {
                    i.imm = shamt;
                    match (f6, rs2) {
                        (0x00, _) => SLLI,
                        (0x18, 0) if bits(r, 25, 25) == 0 => CLZ,
                        (0x18, 1) if bits(r, 25, 25) == 0 => CTZ,
                        (0x18, 2) if bits(r, 25, 25) == 0 => CPOP,
                        (0x18, 4) if bits(r, 25, 25) == 0 => SEXT_B,
                        (0x18, 5) if bits(r, 25, 25) == 0 => SEXT_H,
                        (0x12, _) => BCLRI,
                        (0x1a, _) => BINVI,
                        (0x0a, _) => BSETI,
                        _ => Illegal,
                    }
                }
                5 => {
                    i.imm = shamt;
                    match f6 {
                        0x00 => SRLI,
                        0x10 => SRAI,
                        0x18 => RORI,
                        0x0a if bits(r, 25, 20) == 0x07 => ORC_B,
                        0x1a if bits(r, 25, 20) == 0x38 => REV8,
                        0x12 => BEXTI,
                        _ => Illegal,
                    }
                }
                _ => Illegal,
            }
        }
        0x1b => {
            i.imm = imm_i(r);
            let shamt = bits(r, 24, 20) as i64;
            match (f3, f7) {
                (0, _) => ADDIW,
                (1, 0x00) => {
                    i.imm = shamt;
                    SLLIW
                }
                (1, 0x04) | (1, 0x05) => {
                    i.imm = bits(r, 25, 20) as i64;
                    SLLI_UW
                }
                (1, 0x30) => match rs2 {
                    0 => CLZW,
                    1 => CTZW,
                    2 => CPOPW,
                    _ => Illegal,
                },
                (5, 0x00) => {
                    i.imm = shamt;
                    SRLIW
                }
                (5, 0x20) => {
                    i.imm = shamt;
                    SRAIW
                }
                (5, 0x30) => {
                    i.imm = shamt;
                    RORIW
                }
                _ => Illegal,
            }
        }
        0x33 => match (f7, f3) {
            (0x00, 0) => ADD,
            (0x20, 0) => SUB,
            (0x00, 1) => SLL,
            (0x00, 2) => SLT,
            (0x00, 3) => SLTU,
            (0x00, 4) => XOR,
            (0x00, 5) => SRL,
            (0x20, 5) => SRA,
            (0x00, 6) => OR,
            (0x00, 7) => AND,
            (0x01, 0) => MUL,
            (0x01, 1) => MULH,
            (0x01, 2) => MULHSU,
            (0x01, 3) => MULHU,
            (0x01, 4) => DIV,
            (0x01, 5) => DIVU,
            (0x01, 6) => REM,
            (0x01, 7) => REMU,
            (0x10, 2) => SH1ADD,
            (0x10, 4) => SH2ADD,
            (0x10, 6) => SH3ADD,
            (0x20, 7) => ANDN,
            (0x20, 6) => ORN,
            (0x20, 4) => XNOR,
            (0x05, 6) => MAX,
            (0x05, 7) => MAXU,
            (0x05, 4) => MIN,
            (0x05, 5) => MINU,
            (0x30, 1) => ROL,
            (0x30, 5) => ROR,
            (0x07, 5) => CZERO_EQZ,
            (0x07, 7) => CZERO_NEZ,
            (0x24, 1) => BCLR,
            (0x24, 5) => BEXT,
            (0x34, 1) => BINV,
            (0x14, 1) => BSET,
            (0x05, 1) => CLMUL,
            (0x05, 2) => CLMULR,
            (0x05, 3) => CLMULH,
            _ => Illegal,
        },
        0x3b => match (f7, f3) {
            (0x00, 0) => ADDW,
            (0x20, 0) => SUBW,
            (0x00, 1) => SLLW,
            (0x00, 5) => SRLW,
            (0x20, 5) => SRAW,
            (0x01, 0) => MULW,
            (0x01, 4) => DIVW,
            (0x01, 5) => DIVUW,
            (0x01, 6) => REMW,
            (0x01, 7) => REMUW,
            (0x04, 0) => ADD_UW,
            (0x10, 2) => SH1ADD_UW,
            (0x10, 4) => SH2ADD_UW,
            (0x10, 6) => SH3ADD_UW,
            (0x04, 4) if rs2 == 0 => ZEXT_H,
            (0x30, 1) => ROLW,
            (0x30, 5) => RORW,
            _ => Illegal,
        },
        0x0f => match f3 {
            // fence w, 0 is Zihintpause `pause`.
            0 if r == 0x0100_000f => PAUSE,
            0 => FENCE,
            1 => FENCE_I,
            2 if rd == 0 => match r >> 20 {
                0 => CBO_INVAL,
                1 => CBO_CLEAN,
                2 => CBO_FLUSH,
                4 => CBO_ZERO,
                _ => Illegal,
            },
            _ => Illegal,
        },
        0x73 => {
            i.imm = (r >> 20) as i64;
            match f3 {
                0 => match r {
                    0x0000_0073 => ECALL,
                    0x0010_0073 => EBREAK,
                    _ => Illegal,
                },
                1 => CSRRW,
                2 => CSRRS,
                3 => CSRRC,
                5 => CSRRWI,
                6 => CSRRSI,
                7 => CSRRCI,
                _ => Illegal,
            }
        }
        0x2f => {
            let f5 = bits(r, 31, 27);
            i.rm = bits(r, 26, 25) as u8;
            match (f3, f5) {
                (2, 0x02) if rs2 == 0 => LR_W,
                (2, 0x03) => SC_W,
                (2, 0x01) => AMOSWAP_W,
                (2, 0x00) => AMOADD_W,
                (2, 0x04) => AMOXOR_W,
                (2, 0x0c) => AMOAND_W,
                (2, 0x08) => AMOOR_W,
                (2, 0x10) => AMOMIN_W,
                (2, 0x14) => AMOMAX_W,
                (2, 0x18) => AMOMINU_W,
                (2, 0x1c) => AMOMAXU_W,
                (3, 0x02) if rs2 == 0 => LR_D,
                (3, 0x03) => SC_D,
                (3, 0x01) => AMOSWAP_D,
                (3, 0x00) => AMOADD_D,
                (3, 0x04) => AMOXOR_D,
                (3, 0x0c) => AMOAND_D,
                (3, 0x08) => AMOOR_D,
                (3, 0x10) => AMOMIN_D,
                (3, 0x14) => AMOMAX_D,
                (3, 0x18) => AMOMINU_D,
                (3, 0x1c) => AMOMAXU_D,
                _ => Illegal,
            }
        }
        0x07 => {
            i.imm = imm_i(r);
            match f3 {
                1 => FLH,
                2 => FLW,
                3 => FLD,
                0 | 5 | 6 | 7 => VLOAD,
                _ => Illegal,
            }
        }
        0x27 => {
            i.imm = imm_s(r);
            match f3 {
                1 => FSH,
                2 => FSW,
                3 => FSD,
                0 | 5 | 6 | 7 => VSTORE,
                _ => Illegal,
            }
        }
        0x43 | 0x47 | 0x4b | 0x4f => {
            let fmt = bits(r, 26, 25);
            match (opcode, fmt) {
                (0x43, 0) => FMADD_S,
                (0x47, 0) => FMSUB_S,
                (0x4b, 0) => FNMSUB_S,
                (0x4f, 0) => FNMADD_S,
                (0x43, 1) => FMADD_D,
                (0x47, 1) => FMSUB_D,
                (0x4b, 1) => FNMSUB_D,
                (0x4f, 1) => FNMADD_D,
                (0x43, 2) => FMADD_H,
                (0x47, 2) => FMSUB_H,
                (0x4b, 2) => FNMSUB_H,
                (0x4f, 2) => FNMADD_H,
                _ => Illegal,
            }
        }
        0x0b if f3 < 4 && (f7 <= CX_MAX_FUNC as u32 || f7 >= CX_FENCE as u32) => {
            i.imm = f7 as i64;
            Cx
        }
        0x53 => decode_fp(r, f7, f3, rs2),
        0x57 => match f3 {
            7 if r >> 31 == 0 => VSETVLI,
            7 if r >> 30 == 3 => VSETIVLI,
            7 if r >> 25 == 0x40 => VSETVL,
            7 => Illegal,
            _ => VARITH,
        },
        _ => Illegal,
    };
    i
}

fn decode_fp(_r: u32, f7: u32, f3: u32, rs2: u8) -> Op {
    use Op::*;
    match f7 {
        0x00 => FADD_S,
        0x04 => FSUB_S,
        0x08 => FMUL_S,
        0x0c => FDIV_S,
        0x2c if rs2 == 0 => FSQRT_S,
        0x10 => match f3 {
            0 => FSGNJ_S,
            1 => FSGNJN_S,
            2 => FSGNJX_S,
            _ => Illegal,
        },
        0x14 => match f3 {
            0 => FMIN_S,
            1 => FMAX_S,
            _ => Illegal,
        },
        0x60 => match rs2 {
            0 => FCVT_W_S,
            1 => FCVT_WU_S,
            2 => FCVT_L_S,
            3 => FCVT_LU_S,
            _ => Illegal,
        },
        0x70 => match f3 {
            0 if rs2 == 0 => FMV_X_W,
            1 if rs2 == 0 => FCLASS_S,
            _ => Illegal,
        },
        0x50 => match f3 {
            2 => FEQ_S,
            1 => FLT_S,
            0 => FLE_S,
            _ => Illegal,
        },
        0x68 => match rs2 {
            0 => FCVT_S_W,
            1 => FCVT_S_WU,
            2 => FCVT_S_L,
            3 => FCVT_S_LU,
            _ => Illegal,
        },
        0x78 if rs2 == 0 && f3 == 0 => FMV_W_X,
        0x01 => FADD_D,
        0x05 => FSUB_D,
        0x09 => FMUL_D,
        0x0d => FDIV_D,
        0x2d if rs2 == 0 => FSQRT_D,
        0x11 => match f3 {
            0 => FSGNJ_D,
            1 => FSGNJN_D,
            2 => FSGNJX_D,
            _ => Illegal,
        },
        0x15 => match f3 {
            0 => FMIN_D,
            1 => FMAX_D,
            _ => Illegal,
        },
        0x20 if rs2 == 1 => FCVT_S_D,
        0x21 if rs2 == 0 => FCVT_D_S,
        0x61 => match rs2 {
            0 => FCVT_W_D,
            1 => FCVT_WU_D,
            2 => FCVT_L_D,
            3 => FCVT_LU_D,
            _ => Illegal,
        },
        0x71 => match f3 {
            0 if rs2 == 0 => FMV_X_D,
            1 if rs2 == 0 => FCLASS_D,
            _ => Illegal,
        },
        0x51 => match f3 {
            2 => FEQ_D,
            1 => FLT_D,
            0 => FLE_D,
            _ => Illegal,
        },
        0x69 => match rs2 {
            0 => FCVT_D_W,
            1 => FCVT_D_WU,
            2 => FCVT_D_L,
            3 => FCVT_D_LU,
            _ => Illegal,
        },
        0x79 if rs2 == 0 && f3 == 0 => FMV_D_X,
        0x02 => FADD_H,
        0x06 => FSUB_H,
        0x0a => FMUL_H,
        0x0e => FDIV_H,
        0x2e if rs2 == 0 => FSQRT_H,
        0x12 => match f3 {
            0 => FSGNJ_H,
            1 => FSGNJN_H,
            2 => FSGNJX_H,
            _ => Illegal,
        },
        0x16 => match f3 {
            0 => FMIN_H,
            1 => FMAX_H,
            _ => Illegal,
        },
        0x20 if rs2 == 2 => FCVT_S_H,
        0x21 if rs2 == 2 => FCVT_D_H,
        0x22 if rs2 == 0 => FCVT_H_S,
        0x22 if rs2 == 1 => FCVT_H_D,
        0x62 => match rs2 {
            0 => FCVT_W_H,
            1 => FCVT_WU_H,
            2 => FCVT_L_H,
            3 => FCVT_LU_H,
            _ => Illegal,
        },
        0x6a => match rs2 {
            0 => FCVT_H_W,
            1 => FCVT_H_WU,
            2 => FCVT_H_L,
            3 => FCVT_H_LU,
            _ => Illegal,
        },
        0x72 => match f3 {
            0 if rs2 == 0 => FMV_X_H,
            1 if rs2 == 0 => FCLASS_H,
            _ => Illegal,
        },
        0x52 => match f3 {
            2 => FEQ_H,
            1 => FLT_H,
            0 => FLE_H,
            _ => Illegal,
        },
        0x7a if rs2 == 0 && f3 == 0 => FMV_H_X,
        _ => Illegal,
    }
}

/// Decode a 16-bit compressed instruction by expansion.
pub fn decode16(h: u16) -> Inst {
    let r = h as u32;
    let op = r & 3;
    let f3 = bits(r, 15, 13);
    let mk = |op: Op, rd: u32, rs1: u32, rs2: u32, imm: i64| Inst {
        op,
        rd: rd as u8,
        rs1: rs1 as u8,
        rs2: rs2 as u8,
        rs3: 0,
        rm: 0,
        imm,
        len: 2,
        raw: r,
    };
    let rdp = bits(r, 4, 2) + 8; // rd' / rs2'
    let rs1p = bits(r, 9, 7) + 8; // rs1' / rd'
    let rd = bits(r, 11, 7);
    let rs2 = bits(r, 6, 2);
    use Op::*;
    let ill = Inst { len: 2, raw: r, ..Inst::ILLEGAL };
    match (op, f3) {
        (0, 0) => {
            // C.ADDI4SPN
            let imm = (bits(r, 10, 7) << 6) | (bits(r, 12, 11) << 4) | (bits(r, 5, 5) << 3) | (bits(r, 6, 6) << 2);
            if imm == 0 {
                return ill;
            }
            mk(ADDI, rdp, 2, 0, imm as i64)
        }
        (0, 1) => mk(FLD, rdp, rs1p, 0, ((bits(r, 6, 5) << 6) | (bits(r, 12, 10) << 3)) as i64),
        (0, 2) => mk(LW, rdp, rs1p, 0, ((bits(r, 5, 5) << 6) | (bits(r, 12, 10) << 3) | (bits(r, 6, 6) << 2)) as i64),
        (0, 3) => mk(LD, rdp, rs1p, 0, ((bits(r, 6, 5) << 6) | (bits(r, 12, 10) << 3)) as i64),
        // Zcb byte/halfword loads and stores.
        (0, 4) => {
            let uimm_b = ((bits(r, 5, 5) << 1) | bits(r, 6, 6)) as i64;
            let uimm_h = (bits(r, 5, 5) << 1) as i64;
            match (bits(r, 12, 10), bits(r, 6, 6)) {
                (0, _) => mk(LBU, rdp, rs1p, 0, uimm_b),
                (1, 0) => mk(LHU, rdp, rs1p, 0, uimm_h),
                (1, _) => mk(LH, rdp, rs1p, 0, uimm_h),
                (2, _) => mk(SB, 0, rs1p, rdp, uimm_b),
                (3, 0) => mk(SH, 0, rs1p, rdp, uimm_h),
                _ => ill,
            }
        }
        (0, 5) => mk(FSD, 0, rs1p, rdp, ((bits(r, 6, 5) << 6) | (bits(r, 12, 10) << 3)) as i64),
        (0, 6) => mk(SW, 0, rs1p, rdp, ((bits(r, 5, 5) << 6) | (bits(r, 12, 10) << 3) | (bits(r, 6, 6) << 2)) as i64),
        (0, 7) => mk(SD, 0, rs1p, rdp, ((bits(r, 6, 5) << 6) | (bits(r, 12, 10) << 3)) as i64),
        (1, 0) => {
            let imm = sext(((bits(r, 12, 12) << 5) | bits(r, 6, 2)) as u64, 6);
            mk(ADDI, rd, rd, 0, imm) // C.NOP / C.ADDI
        }
        (1, 1) => {
            if rd == 0 {
                return ill;
            }
            let imm = sext(((bits(r, 12, 12) << 5) | bits(r, 6, 2)) as u64, 6);
            mk(ADDIW, rd, rd, 0, imm)
        }
        (1, 2) => {
            let imm = sext(((bits(r, 12, 12) << 5) | bits(r, 6, 2)) as u64, 6);
            mk(ADDI, rd, 0, 0, imm) // C.LI
        }
        (1, 3) => {
            if rd == 2 {
                let imm = (bits(r, 12, 12) << 9)
                    | (bits(r, 4, 3) << 7)
                    | (bits(r, 5, 5) << 6)
                    | (bits(r, 2, 2) << 5)
                    | (bits(r, 6, 6) << 4);
                let imm = sext(imm as u64, 10);
                if imm == 0 {
                    return ill;
                }
                mk(ADDI, 2, 2, 0, imm) // C.ADDI16SP
            } else {
                let imm = sext(((bits(r, 12, 12) << 17) | (bits(r, 6, 2) << 12)) as u64, 18);
                if imm == 0 {
                    return ill;
                }
                mk(LUI, rd, 0, 0, imm)
            }
        }
        (1, 4) => {
            let f2 = bits(r, 11, 10);
            let shamt = ((bits(r, 12, 12) << 5) | bits(r, 6, 2)) as i64;
            match f2 {
                0 => mk(SRLI, rs1p, rs1p, 0, shamt),
                1 => mk(SRAI, rs1p, rs1p, 0, shamt),
                2 => mk(ANDI, rs1p, rs1p, 0, sext(shamt as u64, 6)),
                _ => {
                    let sub = (bits(r, 12, 12) << 2) | bits(r, 6, 5);
                    let o = match sub {
                        0 => SUB,
                        1 => XOR,
                        2 => OR,
                        3 => AND,
                        4 => SUBW,
                        5 => ADDW,
                        // Zcb c.mul.
                        6 => MUL,
                        // Zcb unary operations on rd'.
                        _ => {
                            return match bits(r, 4, 2) {
                                0 => mk(ANDI, rs1p, rs1p, 0, 0xff),
                                // (imm as the 32-bit forms decode it; unused)
                                1 => mk(SEXT_B, rs1p, rs1p, 0, 4),
                                2 => mk(ZEXT_H, rs1p, rs1p, 0, 0),
                                3 => mk(SEXT_H, rs1p, rs1p, 0, 5),
                                4 => mk(ADD_UW, rs1p, rs1p, 0, 0),
                                5 => mk(XORI, rs1p, rs1p, 0, -1),
                                _ => ill,
                            };
                        }
                    };
                    mk(o, rs1p, rs1p, rdp, 0)
                }
            }
        }
        (1, 5) => {
            let imm = (bits(r, 12, 12) << 11)
                | (bits(r, 8, 8) << 10)
                | (bits(r, 10, 9) << 8)
                | (bits(r, 6, 6) << 7)
                | (bits(r, 7, 7) << 6)
                | (bits(r, 2, 2) << 5)
                | (bits(r, 11, 11) << 4)
                | (bits(r, 5, 3) << 1);
            mk(JAL, 0, 0, 0, sext(imm as u64, 12))
        }
        (1, 6) | (1, 7) => {
            let imm = (bits(r, 12, 12) << 8)
                | (bits(r, 6, 5) << 6)
                | (bits(r, 2, 2) << 5)
                | (bits(r, 11, 10) << 3)
                | (bits(r, 4, 3) << 1);
            mk(if f3 == 6 { BEQ } else { BNE }, 0, rs1p, 0, sext(imm as u64, 9))
        }
        (2, 0) => mk(SLLI, rd, rd, 0, ((bits(r, 12, 12) << 5) | bits(r, 6, 2)) as i64),
        (2, 1) => mk(FLD, rd, 2, 0, ((bits(r, 4, 2) << 6) | (bits(r, 12, 12) << 5) | (bits(r, 6, 5) << 3)) as i64),
        (2, 2) => {
            if rd == 0 {
                return ill;
            }
            mk(LW, rd, 2, 0, ((bits(r, 3, 2) << 6) | (bits(r, 12, 12) << 5) | (bits(r, 6, 4) << 2)) as i64)
        }
        (2, 3) => {
            if rd == 0 {
                return ill;
            }
            mk(LD, rd, 2, 0, ((bits(r, 4, 2) << 6) | (bits(r, 12, 12) << 5) | (bits(r, 6, 5) << 3)) as i64)
        }
        (2, 4) => {
            let b12 = bits(r, 12, 12);
            match (b12, rd, rs2) {
                (0, 0, 0) => ill,                     // C.JR with rs1 = x0: reserved
                (0, _, 0) => mk(JALR, 0, rd, 0, 0),   // C.JR
                (0, _, _) => mk(ADD, rd, 0, rs2, 0),  // C.MV (rd = x0: HINT, a no-op)
                (1, 0, 0) => mk(EBREAK, 0, 0, 0, 0),  // C.EBREAK
                (1, _, 0) => mk(JALR, 1, rd, 0, 0),   // C.JALR
                (1, _, _) => mk(ADD, rd, rd, rs2, 0), // C.ADD
                _ => ill,
            }
        }
        (2, 5) => mk(FSD, 0, 2, rs2, ((bits(r, 9, 7) << 6) | (bits(r, 12, 10) << 3)) as i64),
        (2, 6) => mk(SW, 0, 2, rs2, ((bits(r, 8, 7) << 6) | (bits(r, 12, 9) << 2)) as i64),
        (2, 7) => mk(SD, 0, 2, rs2, ((bits(r, 9, 7) << 6) | (bits(r, 12, 10) << 3)) as i64),
        _ => ill,
    }
}

/// Decode from the first 32 bits at the PC.
#[inline]
pub fn decode(word: u32) -> Inst {
    if word & 3 == 3 {
        decode32(word)
    } else {
        decode16(word as u16)
    }
}

impl Op {
    /// Register files of (rd, rs1, rs2, rs3).
    pub fn reg_files(self) -> (RegFile, RegFile, RegFile, RegFile) {
        use Op::*;
        use RegFile::{None as N, F, X};
        match self {
            Illegal | FENCE | FENCE_I | ECALL | EBREAK | PAUSE => (N, N, N, N),
            // Vector instructions: operands depend on vtype (see vector.rs).
            VSETVLI | VSETIVLI | VSETVL | VLOAD | VSTORE | VARITH => (N, N, N, N),
            CBO_INVAL | CBO_CLEAN | CBO_FLUSH | CBO_ZERO | PREFETCH_I | PREFETCH_R | PREFETCH_W => (N, X, N, N),
            LUI | AUIPC | JAL => (X, N, N, N),
            JALR => (X, X, N, N),
            BEQ | BNE | BLT | BGE | BLTU | BGEU => (N, X, X, N),
            LB | LH | LW | LD | LBU | LHU | LWU => (X, X, N, N),
            SB | SH | SW | SD => (N, X, X, N),
            ADDI | SLTI | SLTIU | XORI | ORI | ANDI | SLLI | SRLI | SRAI | ADDIW | SLLIW | SRLIW | SRAIW | SLLI_UW
            | CLZ | CTZ | CPOP | CLZW | CTZW | CPOPW | SEXT_B | SEXT_H | ZEXT_H | RORI | RORIW | ORC_B | REV8
            | BCLRI | BEXTI | BINVI | BSETI => (X, X, N, N),
            CSRRW | CSRRS | CSRRC => (X, X, N, N),
            CSRRWI | CSRRSI | CSRRCI => (X, N, N, N),
            LR_W | LR_D => (X, X, N, N),
            FLW | FLD | FLH => (F, X, N, N),
            FSW | FSD | FSH => (N, X, F, N),
            FMADD_H | FMSUB_H | FNMSUB_H | FNMADD_H => (F, F, F, F),
            FADD_H | FSUB_H | FMUL_H | FDIV_H | FSGNJ_H | FSGNJN_H | FSGNJX_H | FMIN_H | FMAX_H => (F, F, F, N),
            FSQRT_H | FCVT_S_H | FCVT_H_S | FCVT_D_H | FCVT_H_D => (F, F, N, N),
            FCVT_W_H | FCVT_WU_H | FCVT_L_H | FCVT_LU_H | FMV_X_H | FCLASS_H => (X, F, N, N),
            FEQ_H | FLT_H | FLE_H => (X, F, F, N),
            FCVT_H_W | FCVT_H_WU | FCVT_H_L | FCVT_H_LU | FMV_H_X => (F, X, N, N),
            FMADD_S | FMSUB_S | FNMSUB_S | FNMADD_S | FMADD_D | FMSUB_D | FNMSUB_D | FNMADD_D => (F, F, F, F),
            FADD_S | FSUB_S | FMUL_S | FDIV_S | FSGNJ_S | FSGNJN_S | FSGNJX_S | FMIN_S | FMAX_S | FADD_D | FSUB_D
            | FMUL_D | FDIV_D | FSGNJ_D | FSGNJN_D | FSGNJX_D | FMIN_D | FMAX_D => (F, F, F, N),
            FSQRT_S | FSQRT_D | FCVT_S_D | FCVT_D_S => (F, F, N, N),
            FCVT_W_S | FCVT_WU_S | FCVT_L_S | FCVT_LU_S | FMV_X_W | FCLASS_S | FCVT_W_D | FCVT_WU_D | FCVT_L_D
            | FCVT_LU_D | FMV_X_D | FCLASS_D => (X, F, N, N),
            FEQ_S | FLT_S | FLE_S | FEQ_D | FLT_D | FLE_D => (X, F, F, N),
            FCVT_S_W | FCVT_S_WU | FCVT_S_L | FCVT_S_LU | FMV_W_X | FCVT_D_W | FCVT_D_WU | FCVT_D_L | FCVT_D_LU
            | FMV_D_X => (F, X, N, N),
            // Everything else: R-type integer (incl. AMOs, SC, M, Zba, Zbb, Zicond).
            _ => (X, X, X, N),
        }
    }

    pub fn is_load(self) -> bool {
        use Op::*;
        matches!(self, LB | LH | LW | LD | LBU | LHU | LWU | FLW | FLD | FLH | LR_W | LR_D)
    }
    pub fn is_store(self) -> bool {
        use Op::*;
        matches!(self, SB | SH | SW | SD | FSW | FSD | FSH | SC_W | SC_D)
    }
    /// A vector instruction (configuration, memory or arithmetic).
    pub fn is_vector(self) -> bool {
        use Op::*;
        matches!(self, VSETVLI | VSETIVLI | VSETVL | VLOAD | VSTORE | VARITH)
    }
    pub fn is_amo(self) -> bool {
        use Op::*;
        matches!(
            self,
            AMOSWAP_W
                | AMOADD_W
                | AMOXOR_W
                | AMOAND_W
                | AMOOR_W
                | AMOMIN_W
                | AMOMAX_W
                | AMOMINU_W
                | AMOMAXU_W
                | AMOSWAP_D
                | AMOADD_D
                | AMOXOR_D
                | AMOAND_D
                | AMOOR_D
                | AMOMIN_D
                | AMOMAX_D
                | AMOMINU_D
                | AMOMAXU_D
        )
    }
    pub fn mem_size(self) -> u8 {
        use Op::*;
        match self {
            LB | LBU | SB => 1,
            LH | LHU | SH | FLH | FSH => 2,
            LW | LWU | SW | FLW | FSW | LR_W | SC_W => 4,
            LD | SD | FLD | FSD | LR_D | SC_D => 8,
            AMOSWAP_W | AMOADD_W | AMOXOR_W | AMOAND_W | AMOOR_W | AMOMIN_W | AMOMAX_W | AMOMINU_W | AMOMAXU_W => 4,
            AMOSWAP_D | AMOADD_D | AMOXOR_D | AMOAND_D | AMOOR_D | AMOMIN_D | AMOMAX_D | AMOMINU_D | AMOMAXU_D => 8,
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn basic_decode() {
        // addi a0, zero, 42
        let i = decode(0x02a0_0513);
        assert_eq!(i.op, Op::ADDI);
        assert_eq!((i.rd, i.rs1, i.imm), (10, 0, 42));
        // c.li a0, 5  => 0x4515
        let c = decode(0x4515);
        assert_eq!(c.op, Op::ADDI);
        assert_eq!((c.rd, c.rs1, c.imm, c.len), (10, 0, 5, 2));
        // c.ret => 0x8082 (jalr x0, 0(ra))
        let r = decode(0x8082);
        assert_eq!((r.op, r.rd, r.rs1), (Op::JALR, 0, 1));
        // beq a0, a1, -8 => 0xfeb50ce3
        let b = decode(0xfeb5_0ce3);
        assert_eq!((b.op, b.imm), (Op::BEQ, -8));
    }

    /// Scatter the instruction bits `(inst bit, value bit)` of `h` into a value.
    fn gather(h: u32, map: &[(u32, u32)]) -> u32 {
        map.iter().fold(0, |acc, &(ib, vb)| acc | (((h >> ib) & 1) << vb))
    }

    /// Independent RV64C expansion written from the spec's opcode tables
    /// (None: reserved). HINTs expand to their base instruction.
    fn expand(h: u32) -> Option<u32> {
        let r = |f7: u32, rs2: u32, rs1: u32, f3: u32, rd: u32, op: u32| {
            (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op
        };
        let i = |imm: i64, rs1: u32, f3: u32, rd: u32, op: u32| r(0, 0, rs1, f3, rd, op) | ((imm as u32 & 0xfff) << 20);
        let s = |imm: i64, rs2: u32, rs1: u32, f3: u32, op: u32| {
            let v = imm as u32;
            r((v >> 5) & 0x7f, rs2, rs1, f3, v & 0x1f, op)
        };
        let sx = |v: u32, w: u32| ((v as i64) << (64 - w)) >> (64 - w);
        let (rd, rs2, f3) = ((h >> 7) & 31, (h >> 2) & 31, (h >> 13) & 7);
        let (rdp, rs1p) = (((h >> 2) & 7) + 8, ((h >> 7) & 7) + 8);
        let ci = gather(h, &[(2, 0), (3, 1), (4, 2), (5, 3), (6, 4), (12, 5)]);
        let ud = gather(h, &[(10, 3), (11, 4), (12, 5), (5, 6), (6, 7)]) as i64;
        let uw = gather(h, &[(6, 2), (10, 3), (11, 4), (12, 5), (5, 6)]) as i64;
        let sp_d = gather(h, &[(5, 3), (6, 4), (12, 5), (2, 6), (3, 7), (4, 8)]) as i64;
        let ss_d = gather(h, &[(10, 3), (11, 4), (12, 5), (7, 6), (8, 7), (9, 8)]) as i64;
        Some(match (h & 3, f3) {
            (0, 0) => match gather(h, &[(6, 2), (5, 3), (11, 4), (12, 5), (7, 6), (8, 7), (9, 8), (10, 9)]) {
                0 => return None,
                imm => i(imm as i64, 2, 0, rdp, 0x13),
            },
            (0, 1) => i(ud, rs1p, 3, rdp, 0x07),
            (0, 2) => i(uw, rs1p, 2, rdp, 0x03),
            (0, 3) => i(ud, rs1p, 3, rdp, 0x03),
            (0, 5) => s(ud, rdp, rs1p, 3, 0x27),
            (0, 6) => s(uw, rdp, rs1p, 2, 0x23),
            (0, 7) => s(ud, rdp, rs1p, 3, 0x23),
            // Zcb: c.lbu, c.lhu, c.lh, c.sb, c.sh.
            (0, 4) => {
                let ub = gather(h, &[(6, 0), (5, 1)]) as i64;
                let uh = gather(h, &[(5, 1)]) as i64;
                match ((h >> 10) & 7, (h >> 6) & 1) {
                    (0, _) => i(ub, rs1p, 4, rdp, 0x03),
                    (1, 0) => i(uh, rs1p, 5, rdp, 0x03),
                    (1, _) => i(uh, rs1p, 1, rdp, 0x03),
                    (2, _) => s(ub, rdp, rs1p, 0, 0x23),
                    (3, 0) => s(uh, rdp, rs1p, 1, 0x23),
                    _ => return None,
                }
            }
            (1, 0) => i(sx(ci, 6), rd, 0, rd, 0x13),
            (1, 1) if rd != 0 => i(sx(ci, 6), rd, 0, rd, 0x1b),
            (1, 2) => i(sx(ci, 6), 0, 0, rd, 0x13),
            (1, 3) if rd == 2 => match sx(gather(h, &[(6, 4), (2, 5), (5, 6), (3, 7), (4, 8), (12, 9)]), 10) {
                0 => return None,
                imm => i(imm, 2, 0, 2, 0x13),
            },
            (1, 3) => match sx(gather(h, &[(2, 12), (3, 13), (4, 14), (5, 15), (6, 16), (12, 17)]), 18) {
                0 => return None,
                imm => (imm as u32 & 0xffff_f000) | (rd << 7) | 0x37,
            },
            (1, 4) => match ((h >> 10) & 3, (h >> 12) & 1, (h >> 5) & 3) {
                (0, ..) => i(ci as i64, rs1p, 5, rs1p, 0x13),
                (1, ..) => i(ci as i64 | 0x400, rs1p, 5, rs1p, 0x13),
                (2, ..) => i(sx(ci, 6), rs1p, 7, rs1p, 0x13),
                (_, 0, k) => r(if k == 0 { 0x20 } else { 0 }, rdp, rs1p, [0, 4, 6, 7][k as usize], rs1p, 0x33),
                (_, _, k @ (0 | 1)) => r(if k == 0 { 0x20 } else { 0 }, rdp, rs1p, 0, rs1p, 0x3b),
                // Zcb: c.mul and the unary group (zext.b, sext.b, zext.h, sext.h, zext.w, not).
                (_, _, 2) => r(1, rdp, rs1p, 0, rs1p, 0x33),
                _ => match (h >> 2) & 7 {
                    0 => i(0xff, rs1p, 7, rs1p, 0x13),
                    1 => r(0x30, 4, rs1p, 1, rs1p, 0x13),
                    2 => r(0x04, 0, rs1p, 4, rs1p, 0x3b),
                    3 => r(0x30, 5, rs1p, 1, rs1p, 0x13),
                    4 => r(0x04, 0, rs1p, 0, rs1p, 0x3b),
                    5 => i(-1, rs1p, 4, rs1p, 0x13),
                    _ => return None,
                },
            },
            (1, 5) => {
                let map = [(3, 1), (4, 2), (5, 3), (11, 4), (2, 5), (7, 6), (6, 7), (9, 8), (10, 9), (8, 10), (12, 11)];
                let v = sx(gather(h, &map), 12) as u32;
                (((v >> 20) & 1) << 31)
                    | (((v >> 1) & 0x3ff) << 21)
                    | (((v >> 11) & 1) << 20)
                    | (((v >> 12) & 0xff) << 12)
                    | 0x6f
            }
            (1, 6 | 7) => {
                let v = sx(gather(h, &[(3, 1), (4, 2), (10, 3), (11, 4), (2, 5), (5, 6), (6, 7), (12, 8)]), 9) as u32;
                let hi = (((v >> 12) & 1) << 6) | ((v >> 5) & 0x3f);
                r(hi, 0, rs1p, f3 - 6, (v & 0x1e) | ((v >> 11) & 1), 0x63)
            }
            (2, 0) => i(ci as i64, rd, 1, rd, 0x13),
            (2, 1) => i(sp_d, 2, 3, rd, 0x07),
            (2, 2) if rd != 0 => {
                i(gather(h, &[(4, 2), (5, 3), (6, 4), (12, 5), (2, 6), (3, 7)]) as i64, 2, 2, rd, 0x03)
            }
            (2, 3) if rd != 0 => i(sp_d, 2, 3, rd, 0x03),
            (2, 4) => match ((h >> 12) & 1, rd, rs2) {
                (0, 0, 0) => return None,
                (0, _, 0) => i(0, rd, 0, 0, 0x67),
                (0, ..) => r(0, rs2, 0, 0, rd, 0x33),
                (1, 0, 0) => 0x0010_0073,
                (1, _, 0) => i(0, rd, 0, 1, 0x67),
                _ => r(0, rs2, rd, 0, rd, 0x33),
            },
            (2, 5) => s(ss_d, rs2, 2, 3, 0x27),
            (2, 6) => s(gather(h, &[(9, 2), (10, 3), (11, 4), (12, 5), (7, 6), (8, 7)]) as i64, rs2, 2, 2, 0x23),
            (2, 7) => s(ss_d, rs2, 2, 3, 0x23),
            _ => return None,
        })
    }

    #[test]
    fn compressed_matches_expansion_exhaustively() {
        for h in (0u32..0x10000).filter(|h| h & 3 != 3) {
            let c = decode16(h as u16);
            match expand(h) {
                None => assert_eq!(c.op, Op::Illegal, "{h:#06x}"),
                Some(w) => {
                    let e = decode32(w);
                    let (fd, f1, f2, _) = e.op.reg_files();
                    assert!(e.op != Op::Illegal && c.op == e.op && c.len == 2, "{h:#06x}: {c:?} vs {e:?}");
                    assert!(fd == RegFile::None || c.rd == e.rd, "{h:#06x}: rd");
                    assert!(f1 == RegFile::None || c.rs1 == e.rs1, "{h:#06x}: rs1");
                    assert!(f2 == RegFile::None || c.rs2 == e.rs2, "{h:#06x}: rs2");
                    if (!matches!(fd, RegFile::X) || f2 == RegFile::None) && e.op != Op::EBREAK {
                        assert_eq!(c.imm, e.imm, "{h:#06x}: imm");
                    }
                }
            }
        }
    }
}
