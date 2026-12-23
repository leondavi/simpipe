//! RISC-V disassembler producing GNU-style syntax with ABI register names
//! and the common pseudo-instructions.

use super::decode::{Inst, Op, RegFile};
use super::{ABI_NAMES, FABI_NAMES};

fn x(r: u8) -> &'static str {
    ABI_NAMES[r as usize & 31]
}
fn f(r: u8) -> &'static str {
    FABI_NAMES[r as usize & 31]
}

pub fn mnemonic(op: Op) -> String {
    format!("{op:?}").to_lowercase().replace('_', ".")
}

fn csr_name(c: u16) -> String {
    match c {
        0x001 => "fflags".into(),
        0x002 => "frm".into(),
        0x003 => "fcsr".into(),
        0xc00 => "cycle".into(),
        0xc01 => "time".into(),
        0xc02 => "instret".into(),
        0xf14 => "mhartid".into(),
        _ => format!("0x{c:x}"),
    }
}

pub fn disasm(i: &Inst, pc: u64) -> String {
    use Op::*;
    let m = mnemonic(i.op);
    let tgt = pc.wrapping_add(i.imm as u64);
    match i.op {
        Illegal => format!(".word 0x{:08x}", i.raw),
        LUI | AUIPC => format!("{m} {}, 0x{:x}", x(i.rd), (i.imm as u64 >> 12) & 0xfffff),
        JAL if i.rd == 0 => format!("j 0x{tgt:x}"),
        JAL if i.rd == 1 => format!("jal 0x{tgt:x}"),
        JAL => format!("jal {}, 0x{tgt:x}", x(i.rd)),
        JALR if i.rd == 0 && i.rs1 == 1 && i.imm == 0 => "ret".into(),
        JALR if i.rd == 0 && i.imm == 0 => format!("jr {}", x(i.rs1)),
        JALR => format!("jalr {}, {}({})", x(i.rd), i.imm, x(i.rs1)),
        BEQ | BNE | BLT | BGE | BLTU | BGEU => {
            if i.rs2 == 0 && matches!(i.op, BEQ | BNE) {
                format!("{m}z {}, 0x{tgt:x}", x(i.rs1))
            } else {
                format!("{m} {}, {}, 0x{tgt:x}", x(i.rs1), x(i.rs2))
            }
        }
        LB | LH | LW | LD | LBU | LHU | LWU | LR_W | LR_D => {
            if i.op.mem_size() > 0 && !matches!(i.op, LR_W | LR_D) {
                format!("{m} {}, {}({})", x(i.rd), i.imm, x(i.rs1))
            } else {
                format!("{m} {}, ({})", x(i.rd), x(i.rs1))
            }
        }
        SB | SH | SW | SD => format!("{m} {}, {}({})", x(i.rs2), i.imm, x(i.rs1)),
        FLW | FLD => format!("{m} {}, {}({})", f(i.rd), i.imm, x(i.rs1)),
        FSW | FSD => format!("{m} {}, {}({})", f(i.rs2), i.imm, x(i.rs1)),
        ADDI if i.rd == 0 && i.rs1 == 0 && i.imm == 0 => "nop".into(),
        ADDI if i.rs1 == 0 => format!("li {}, {}", x(i.rd), i.imm),
        ADDI if i.imm == 0 => format!("mv {}, {}", x(i.rd), x(i.rs1)),
        ADDIW if i.imm == 0 => format!("sext.w {}, {}", x(i.rd), x(i.rs1)),
        XORI if i.imm == -1 => format!("not {}, {}", x(i.rd), x(i.rs1)),
        SUB if i.rs1 == 0 => format!("neg {}, {}", x(i.rd), x(i.rs2)),
        ECALL | EBREAK | FENCE | FENCE_I => m,
        CSRRS if i.rs1 == 0 => format!("csrr {}, {}", x(i.rd), csr_name(i.csr())),
        CSRRW if i.rd == 0 => format!("csrw {}, {}", csr_name(i.csr()), x(i.rs1)),
        CSRRW | CSRRS | CSRRC => format!("{m} {}, {}, {}", x(i.rd), csr_name(i.csr()), x(i.rs1)),
        CSRRWI | CSRRSI | CSRRCI => format!("{m} {}, {}, {}", x(i.rd), csr_name(i.csr()), i.rs1),
        op if op.is_amo() || matches!(op, SC_W | SC_D) => {
            format!("{m} {}, {}, ({})", x(i.rd), x(i.rs2), x(i.rs1))
        }
        _ => {
            let (fd, f1, f2, f3) = i.op.reg_files();
            let name = |rf: RegFile, r: u8| -> &'static str {
                match rf {
                    RegFile::F => f(r),
                    _ => x(r),
                }
            };
            let mut parts = vec![];
            if fd != RegFile::None {
                parts.push(name(fd, i.rd).to_string());
            }
            if f1 != RegFile::None {
                parts.push(name(f1, i.rs1).to_string());
            }
            if f2 != RegFile::None {
                parts.push(name(f2, i.rs2).to_string());
            }
            if f3 != RegFile::None {
                parts.push(name(f3, i.rs3).to_string());
            }
            let (_, _, f2b, _) = i.op.reg_files();
            let has_imm = f2b == RegFile::None
                && matches!(
                    i.op,
                    ADDI | SLTI
                        | SLTIU
                        | XORI
                        | ORI
                        | ANDI
                        | SLLI
                        | SRLI
                        | SRAI
                        | ADDIW
                        | SLLIW
                        | SRLIW
                        | SRAIW
                        | SLLI_UW
                        | RORI
                        | RORIW
                );
            if has_imm {
                parts.push(i.imm.to_string());
            }
            format!("{m} {}", parts.join(", "))
        }
    }
}
