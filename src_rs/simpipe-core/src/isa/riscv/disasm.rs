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
        0xf11 => "mvendorid".into(),
        0xf12 => "marchid".into(),
        0xf13 => "mimpid".into(),
        0xf14 => "mhartid".into(),
        0x300 => "mstatus".into(),
        0x301 => "misa".into(),
        0x304 => "mie".into(),
        0x305 => "mtvec".into(),
        0x340 => "mscratch".into(),
        0x341 => "mepc".into(),
        0x342 => "mcause".into(),
        0x343 => "mtval".into(),
        0x344 => "mip".into(),
        0xb00 => "mcycle".into(),
        0xb02 => "minstret".into(),
        0x008 => "vstart".into(),
        0x009 => "vxsat".into(),
        0x00a => "vxrm".into(),
        0x00f => "vcsr".into(),
        0xc20 => "vl".into(),
        0xc21 => "vtype".into(),
        0xc22 => "vlenb".into(),
        _ => format!("0x{c:x}"),
    }
}

/// FENCE ordering set as `iorw` letters (`0` when empty).
fn fence_set(v: u32) -> String {
    let s: String = "iorw".chars().enumerate().filter(|(k, _)| v & (8 >> k) != 0).map(|(_, c)| c).collect();
    if s.is_empty() {
        "0".into()
    } else {
        s
    }
}

fn rm_name(rm: u8) -> &'static str {
    ["rne", "rtz", "rdn", "rup", "rmm", "rm5", "rm6", "dyn"][rm as usize & 7]
}

pub fn disasm(i: &Inst, pc: u64) -> String {
    use Op::*;
    let mut m = mnemonic(i.op);
    // Acquire/release suffix of atomics (the aq/rl bits are kept in `rm`).
    if i.op.is_amo() || matches!(i.op, LR_W | LR_D | SC_W | SC_D) {
        m += ["", ".rl", ".aq", ".aqrl"][i.rm as usize & 3];
    }
    let tgt = pc.wrapping_add(i.imm as u64);
    match i.op {
        Illegal if i.len == 2 => format!(".half 0x{:04x}", i.raw),
        Illegal => format!(".word 0x{:08x}", i.raw),
        op if op.is_vector() => super::vasm::disasm(i),
        PAUSE => m,
        Cx => match i.imm as u8 {
            super::decode::CX_FENCE => format!("cx.fence.{}", i.rm),
            super::decode::CX_SETARG => format!("cx.setarg.{} {}, {}", i.rm, x(i.rs1), i.rs2),
            f => format!("cx.{}.{f} {}, {}, {}", i.rm, x(i.rd), x(i.rs1), x(i.rs2)),
        },
        CBO_INVAL | CBO_CLEAN | CBO_FLUSH | CBO_ZERO => format!("{m} ({})", x(i.rs1)),
        PREFETCH_I | PREFETCH_R | PREFETCH_W => format!("{m} {}({})", i.imm, x(i.rs1)),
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
        FLW | FLD | FLH => format!("{m} {}, {}({})", f(i.rd), i.imm, x(i.rs1)),
        FSW | FSD | FSH => format!("{m} {}, {}({})", f(i.rs2), i.imm, x(i.rs1)),
        ADDI if i.rd == 0 && i.rs1 == 0 && i.imm == 0 => "nop".into(),
        ADDI if i.rs1 == 0 => format!("li {}, {}", x(i.rd), i.imm),
        ADDI if i.imm == 0 => format!("mv {}, {}", x(i.rd), x(i.rs1)),
        ADDIW if i.imm == 0 => format!("sext.w {}, {}", x(i.rd), x(i.rs1)),
        XORI if i.imm == -1 => format!("not {}, {}", x(i.rd), x(i.rs1)),
        SUB if i.rs1 == 0 => format!("neg {}, {}", x(i.rd), x(i.rs2)),
        // c.mv expands to add rd, zero, rs2.
        ADD if i.len == 2 && i.rs1 == 0 => format!("mv {}, {}", x(i.rd), x(i.rs2)),
        FENCE => {
            let (fm, pred, succ) = (i.raw >> 28, (i.raw >> 24) & 0xf, (i.raw >> 20) & 0xf);
            match (fm, pred, succ) {
                (0b1000, 0b0011, 0b0011) => "fence.tso".into(),
                (0, 0b0001, 0) => "pause".into(),
                _ => format!("fence {}, {}", fence_set(pred), fence_set(succ)),
            }
        }
        ECALL | EBREAK | FENCE_I => m,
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
                        | BCLRI
                        | BEXTI
                        | BINVI
                        | BSETI
                );
            if has_imm {
                parts.push(i.imm.to_string());
            }
            // Static rounding mode (the dynamic mode is implied).
            if super::has_rm(i.op) && i.rm != 7 {
                parts.push(rm_name(i.rm).into());
            }
            format!("{m} {}", parts.join(", "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::asm::assemble;
    use super::super::decode::decode;
    use super::*;

    /// Assemble one instruction and return its encoding and disassembly.
    fn rt(src: &str) -> (u32, String) {
        let p = assemble(src).unwrap_or_else(|e| panic!("{src}: {e}"));
        let t = p.text();
        let w = u32::from_le_bytes([t[0], t[1], t[2], t[3]]);
        (w, disasm(&decode(w), super::super::asm::TEXT_BASE))
    }

    #[test]
    fn fence_encoding_and_disasm() {
        assert_eq!(rt("fence"), (0x0ff0_000f, "fence iorw, iorw".into()));
        assert_eq!(rt("fence r, rw"), (0x0230_000f, "fence r, rw".into()));
        assert_eq!(rt("fence rw, w"), (0x0310_000f, "fence rw, w".into()));
        assert_eq!(rt("fence iorw, 0"), (0x0f00_000f, "fence iorw, 0".into()));
        assert_eq!(rt("fence.tso"), (0x8330_000f, "fence.tso".into()));
        assert_eq!(rt("pause"), (0x0100_000f, "pause".into()));
        assert_eq!(rt("fence.i"), (0x0000_100f, "fence.i".into()));
        assert!(assemble("fence x, r").is_err());
        assert!(assemble("fence.i a0").is_err());
    }

    #[test]
    fn atomics_keep_ordering_bits() {
        assert_eq!(rt("amoadd.w.aqrl a0, a1, (a2)"), (0x06b6_252f, "amoadd.w.aqrl a0, a1, (a2)".into()));
        assert_eq!(rt("lr.d.aq a0, (a1)").1, "lr.d.aq a0, (a1)");
        assert_eq!(rt("sc.w.rl a0, a2, (a1)").1, "sc.w.rl a0, a2, (a1)");
        assert_eq!(rt("amoswap.d a0, a1, (a2)").1, "amoswap.d a0, a1, (a2)");
    }

    #[test]
    fn illegal_shows_its_own_width() {
        assert_eq!(disasm(&decode(0x0000), 0), ".half 0x0000");
        assert_eq!(disasm(&decode(0x0000_607f), 0), ".word 0x0000607f");
    }

    #[test]
    fn rounding_mode_shown() {
        assert_eq!(rt("fcvt.w.d a0, fa0, rtz").1, "fcvt.w.d a0, fa0, rtz");
        assert_eq!(rt("fadd.s fa0, fa1, fa2").1, "fadd.s fa0, fa1, fa2");
        assert_eq!(rt("fmadd.d fa0, fa1, fa2, fa3, rup").1, "fmadd.d fa0, fa1, fa2, fa3, rup");
    }
}
