//! RISC-V RV64GC (+Zba/Zbb/Zicond) functional frontend with Linux user-mode
//! emulation.

pub mod asm;
pub mod decode;
pub mod disasm;

use decode::{decode, Inst, Op, RegFile};

use crate::isa::{Frontend, RegValue};
use crate::loader::LoadedImage;
use crate::mem::GuestMemory;
use crate::syscall::{LinuxEnv, SysOutcome};
use crate::types::*;

pub const ABI_NAMES: [&str; 32] = [
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s2",
    "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
];
pub const FABI_NAMES: [&str; 32] = [
    "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7", "fs0", "fs1", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5",
    "fa6", "fa7", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7", "fs8", "fs9", "fs10", "fs11", "ft8", "ft9", "ft10", "ft11",
];

/// Unified-arch-register index of FP register `f`.
pub const FREG_BASE: u16 = 32;

const DCACHE_BITS: u32 = 14;
const DCACHE_SIZE: usize = 1 << DCACHE_BITS;

/// Decoded instruction plus a precomputed micro-op template.
#[derive(Clone, Copy)]
struct DEntry {
    tag: u64,
    inst: Inst,
    class: OpClass,
    srcs: [ArchReg; 3],
    dsts: [ArchReg; 2],
    serialize: bool,
}

const EMPTY_DENTRY: DEntry = DEntry {
    tag: u64::MAX,
    inst: Inst::ILLEGAL,
    class: OpClass::Nop,
    srcs: [REG_NONE; 3],
    dsts: [REG_NONE; 2],
    serialize: false,
};

pub fn op_class(op: Op) -> OpClass {
    use Op::*;
    match op {
        Illegal => OpClass::Nop,
        MUL | MULH | MULHSU | MULHU | MULW => OpClass::IntMul,
        DIV | DIVU | REM | REMU | DIVW | DIVUW | REMW | REMUW => OpClass::IntDiv,
        o if o.is_amo() => OpClass::Atomic,
        SC_W | SC_D => OpClass::Atomic,
        o if o.is_load() => OpClass::Load,
        o if o.is_store() => OpClass::Store,
        BEQ | BNE | BLT | BGE | BLTU | BGEU => OpClass::Branch,
        JAL | JALR => OpClass::Jump,
        FADD_S | FSUB_S | FADD_D | FSUB_D => OpClass::FpAdd,
        FMUL_S | FMUL_D => OpClass::FpMul,
        FMADD_S | FMSUB_S | FNMSUB_S | FNMADD_S | FMADD_D | FMSUB_D | FNMSUB_D | FNMADD_D => OpClass::FpFma,
        FDIV_S | FDIV_D => OpClass::FpDiv,
        FSQRT_S | FSQRT_D => OpClass::FpSqrt,
        FCVT_W_S | FCVT_WU_S | FCVT_L_S | FCVT_LU_S | FCVT_S_W | FCVT_S_WU | FCVT_S_L | FCVT_S_LU | FCVT_S_D
        | FCVT_D_S | FCVT_W_D | FCVT_WU_D | FCVT_L_D | FCVT_LU_D | FCVT_D_W | FCVT_D_WU | FCVT_D_L | FCVT_D_LU
        | FMV_X_W | FMV_W_X | FMV_X_D | FMV_D_X => OpClass::FpCvt,
        FSGNJ_S | FSGNJN_S | FSGNJX_S | FMIN_S | FMAX_S | FEQ_S | FLT_S | FLE_S | FCLASS_S | FSGNJ_D | FSGNJN_D
        | FSGNJX_D | FMIN_D | FMAX_D | FEQ_D | FLT_D | FLE_D | FCLASS_D => OpClass::FpMisc,
        CSRRW | CSRRS | CSRRC | CSRRWI | CSRRSI | CSRRCI | ECALL | EBREAK => OpClass::System,
        FENCE | FENCE_I => OpClass::Fence,
        _ => OpClass::IntAlu,
    }
}

fn reg_of(file: RegFile, r: u8) -> ArchReg {
    match file {
        RegFile::None => REG_NONE,
        RegFile::X if r == 0 => REG_NONE,
        RegFile::X => r as ArchReg,
        RegFile::F => FREG_BASE + r as ArchReg,
    }
}

fn make_entry(pc: u64, inst: Inst) -> DEntry {
    let (fd, f1, f2, f3) = inst.op.reg_files();
    let class = op_class(inst.op);
    let mut srcs = [reg_of(f1, inst.rs1), reg_of(f2, inst.rs2), reg_of(f3, inst.rs3)];
    // Dedupe sources (e.g. add a0, a1, a1).
    if srcs[1] == srcs[0] {
        srcs[1] = REG_NONE;
    }
    if srcs[2] == srcs[0] || srcs[2] == srcs[1] {
        srcs[2] = REG_NONE;
    }
    let dsts = [reg_of(fd, inst.rd), REG_NONE];
    let serialize = matches!(class, OpClass::System | OpClass::Fence);
    DEntry { tag: pc, inst, class, srcs, dsts, serialize }
}

/// Static micro-op template (class, registers) for a decoded instruction.
/// Memory and branch fields are left empty. Used by trace frontends.
pub fn uop_template(pc: Addr, inst: &Inst) -> MicroOp {
    let e = make_entry(pc, *inst);
    MicroOp {
        pc,
        class: e.class,
        inst_bytes: inst.len,
        serialize: e.serialize,
        srcs: e.srcs,
        dsts: e.dsts,
        ..Default::default()
    }
}

/// Branch kind of a jump instruction following the RISC-V hint convention.
pub fn jump_kind(inst: &Inst) -> BranchKind {
    let link = |r: u8| r == 1 || r == 5;
    if inst.op == Op::JAL {
        if link(inst.rd) {
            BranchKind::Call
        } else {
            BranchKind::Direct
        }
    } else if link(inst.rd) && link(inst.rs1) && inst.rd != inst.rs1 {
        // RISC-V RAS hint table: pop, then push (coroutine swap).
        BranchKind::ReturnCall
    } else if link(inst.rd) {
        BranchKind::IndirectCall
    } else if !link(inst.rd) && link(inst.rs1) {
        BranchKind::Return
    } else {
        BranchKind::Indirect
    }
}

// ---------------------------------------------------------------- FP helpers
const CNAN32: u32 = 0x7fc0_0000;
const CNAN64: u64 = 0x7ff8_0000_0000_0000;
const FLAG_NX: u32 = 1;
const FLAG_DZ: u32 = 8;
const FLAG_NV: u32 = 16;

#[inline]
fn unbox32(v: u64) -> f32 {
    if v >> 32 == 0xffff_ffff {
        f32::from_bits(v as u32)
    } else {
        f32::from_bits(CNAN32)
    }
}
#[inline]
fn box32_bits(b: u32) -> u64 {
    0xffff_ffff_0000_0000 | b as u64
}
#[inline]
fn box32(x: f32) -> u64 {
    box32_bits(if x.is_nan() { CNAN32 } else { x.to_bits() })
}
#[inline]
fn f64r(v: u64) -> f64 {
    f64::from_bits(v)
}
#[inline]
fn canon64(x: f64) -> u64 {
    if x.is_nan() {
        CNAN64
    } else {
        x.to_bits()
    }
}
#[inline]
fn is_snan32(x: f32) -> bool {
    x.is_nan() && (x.to_bits() & 0x0040_0000) == 0
}
#[inline]
fn is_snan64(x: f64) -> bool {
    x.is_nan() && (x.to_bits() & 0x0008_0000_0000_0000) == 0
}

fn fclass64(x: f64) -> u64 {
    let neg = x.is_sign_negative();
    if x.is_nan() {
        return if is_snan64(x) { 1 << 8 } else { 1 << 9 };
    }
    if x.is_infinite() {
        return if neg { 1 << 0 } else { 1 << 7 };
    }
    if x == 0.0 {
        return if neg { 1 << 3 } else { 1 << 4 };
    }
    if x.is_subnormal() {
        return if neg { 1 << 2 } else { 1 << 5 };
    }
    if neg {
        1 << 1
    } else {
        1 << 6
    }
}
fn fclass32(x: f32) -> u64 {
    if x.is_nan() {
        return if is_snan32(x) { 1 << 8 } else { 1 << 9 };
    }
    let neg = x.is_sign_negative();
    if x.is_infinite() {
        return if neg { 1 << 0 } else { 1 << 7 };
    }
    if x == 0.0 {
        return if neg { 1 << 3 } else { 1 << 4 };
    }
    if x.is_subnormal() {
        return if neg { 1 << 2 } else { 1 << 5 };
    }
    if neg {
        1 << 1
    } else {
        1 << 6
    }
}

#[inline]
fn round_rm(x: f64, rm: u8) -> f64 {
    match rm {
        1 => x.trunc(),
        2 => x.floor(),
        3 => x.ceil(),
        4 => x.round(),
        _ => x.round_ties_even(),
    }
}

/// Float -> integer conversion with RISC-V saturation semantics.
/// Returns (value, flags).
fn f2i(x: f64, rm: u8, signed: bool, bits: u32) -> (u64, u32) {
    let (min, max): (f64, f64) = match (signed, bits) {
        (true, 32) => (i32::MIN as f64, i32::MAX as f64),
        (false, 32) => (0.0, u32::MAX as f64),
        (true, _) => (i64::MIN as f64, 9_223_372_036_854_775_807.0),
        (false, _) => (0.0, 18_446_744_073_709_551_615.0),
    };
    let sat_max = |s: bool, b: u32| -> u64 {
        match (s, b) {
            (true, 32) => i32::MAX as i64 as u64,
            (false, 32) => u32::MAX as i32 as i64 as u64, // sign-extended
            (true, _) => i64::MAX as u64,
            (false, _) => u64::MAX,
        }
    };
    let sat_min = |s: bool, b: u32| -> u64 {
        match (s, b) {
            (true, 32) => i32::MIN as i64 as u64,
            (true, _) => i64::MIN as u64,
            (false, _) => 0,
        }
    };
    if x.is_nan() {
        return (sat_max(signed, bits), FLAG_NV);
    }
    let r = round_rm(x, rm);
    let nx = if r != x { FLAG_NX } else { 0 };
    if r < min {
        return (sat_min(signed, bits), FLAG_NV);
    }
    // i64::MAX as f64 rounds up to 2^63, so use >= for the 64-bit bounds.
    let too_big = if bits == 64 { r >= max } else { r > max };
    if too_big {
        return (sat_max(signed, bits), FLAG_NV);
    }
    let v = match (signed, bits) {
        (true, 32) => r as i32 as i64 as u64,
        (false, 32) => r as u32 as i32 as i64 as u64,
        (true, _) => r as i64 as u64,
        (false, _) => r as u64,
    };
    (v, nx)
}

fn fminmax64(a: f64, b: f64, is_max: bool) -> (u64, u32) {
    let nv = if is_snan64(a) || is_snan64(b) { FLAG_NV } else { 0 };
    let r = if a.is_nan() && b.is_nan() {
        CNAN64
    } else if a.is_nan() {
        b.to_bits()
    } else if b.is_nan() {
        a.to_bits()
    } else if a == 0.0 && b == 0.0 {
        let an = a.is_sign_negative();
        let bn = b.is_sign_negative();
        if is_max == (an && !bn) {
            b.to_bits()
        } else {
            a.to_bits()
        }
    } else if (a > b) == is_max {
        a.to_bits()
    } else {
        b.to_bits()
    };
    (r, nv)
}
fn fminmax32(a: f32, b: f32, is_max: bool) -> (u64, u32) {
    let nv = if is_snan32(a) || is_snan32(b) { FLAG_NV } else { 0 };
    let r = if a.is_nan() && b.is_nan() {
        CNAN32
    } else if a.is_nan() {
        b.to_bits()
    } else if b.is_nan() {
        a.to_bits()
    } else if a == 0.0 && b == 0.0 {
        let an = a.is_sign_negative();
        let bn = b.is_sign_negative();
        if is_max == (an && !bn) {
            b.to_bits()
        } else {
            a.to_bits()
        }
    } else if (a > b) == is_max {
        a.to_bits()
    } else {
        b.to_bits()
    };
    (box32_bits(r), nv)
}

/// Invalid-operation flag for arithmetic results (NaN produced from non-NaN inputs, or sNaN input).
#[inline]
fn nv_arith64(inputs: &[f64], r: f64) -> u32 {
    if inputs.iter().any(|&x| is_snan64(x)) || (r.is_nan() && !inputs.iter().any(|x| x.is_nan())) {
        FLAG_NV
    } else {
        0
    }
}
#[inline]
fn nv_arith32(inputs: &[f32], r: f32) -> u32 {
    if inputs.iter().any(|&x| is_snan32(x)) || (r.is_nan() && !inputs.iter().any(|x| x.is_nan())) {
        FLAG_NV
    } else {
        0
    }
}

// ----------------------------------------------------------------- frontend

pub struct RiscvFrontend {
    pub x: [u64; 32],
    pub f: [u64; 32],
    pub pc: u64,
    pub fcsr: u32,
    pub mem: GuestMemory,
    pub env: LinuxEnv,
    instret: u64,
    exit: Option<i64>,
    reservation: Option<u64>,
    tohost: Option<u64>,
    dcache: Box<[DEntry]>,
}

impl RiscvFrontend {
    /// Create a process from a loaded image (stack, auxv, brk).
    pub fn new(mut mem: GuestMemory, img: &LoadedImage, args: &[String], envs: &[String]) -> SimResult<Self> {
        let mut args = args.to_vec();
        if args.is_empty() {
            args.push("prog".into());
        }
        let sp = LinuxEnv::setup_stack(&mut mem, img, &args, envs);
        let mut fe = RiscvFrontend {
            x: [0; 32],
            f: [0; 32],
            pc: img.entry,
            fcsr: 0,
            env: LinuxEnv::new(img.brk),
            mem,
            instret: 0,
            exit: None,
            reservation: None,
            tohost: img.tohost,
            dcache: vec![EMPTY_DENTRY; DCACHE_SIZE].into_boxed_slice(),
        };
        fe.x[2] = sp;
        if let Some(gp) = img.lookup("__global_pointer$") {
            fe.x[3] = gp;
        }
        Ok(fe)
    }

    pub fn set_echo(&mut self, on: bool) {
        self.env.echo = on;
    }

    pub fn set_stdin(&mut self, data: Vec<u8>) {
        self.env.stdin = data;
    }

    #[inline(always)]
    fn fetch_entry(&mut self, pc: u64) -> DEntry {
        let slot = ((pc >> 1) as usize) & (DCACHE_SIZE - 1);
        let e = self.dcache[slot];
        if e.tag == pc {
            return e;
        }
        let word = self.mem.read_u32(pc);
        let e = make_entry(pc, decode(word));
        self.dcache[slot] = e;
        e
    }

    fn csr_read(&self, csr: u16) -> u64 {
        match csr {
            0x001 => (self.fcsr & 0x1f) as u64,
            0x002 => ((self.fcsr >> 5) & 7) as u64,
            0x003 => (self.fcsr & 0xff) as u64,
            0xc00 | 0xc01 | 0xc02 | 0xb00 | 0xb02 => self.instret,
            0xf11..=0xf14 => 0,
            0x301 => (2u64 << 62) | 0x112d, // misa: RV64 IMAFDC
            _ => 0,
        }
    }

    fn csr_write(&mut self, csr: u16, v: u64) {
        match csr {
            0x001 => self.fcsr = (self.fcsr & !0x1f) | (v as u32 & 0x1f),
            0x002 => self.fcsr = (self.fcsr & !0xe0) | ((v as u32 & 7) << 5),
            0x003 => self.fcsr = v as u32 & 0xff,
            _ => {}
        }
    }

    #[inline]
    fn frm(&self, rm: u8) -> u8 {
        if rm == 7 {
            ((self.fcsr >> 5) & 7) as u8
        } else {
            rm
        }
    }

    #[inline]
    fn store(&mut self, addr: u64, size: u8, v: u64) {
        self.mem.write_sized(addr, size, v);
        if let Some(r) = self.reservation {
            if r >> 3 == addr >> 3 {
                self.reservation = None;
            }
        }
        if Some(addr) == self.tohost && v != 0 && v & 1 == 1 {
            self.exit = Some((v >> 1) as i64);
        }
    }

    /// Execute one instruction. Returns (next_pc, mem_addr, taken).
    #[inline(always)]
    fn exec(&mut self, i: &Inst, pc: u64) -> SimResult<(u64, u64, bool)> {
        use Op::*;
        let x = &mut self.x;
        let rs1 = x[i.rs1 as usize];
        let rs2 = x[i.rs2 as usize];
        let imm = i.imm;
        let rd = i.rd as usize;
        let next = pc.wrapping_add(i.len as u64);
        let mut npc = next;
        let mut addr = 0u64;
        let mut taken = false;
        macro_rules! wr {
            ($v:expr) => {{
                let v: u64 = $v;
                self.x[rd] = v;
            }};
        }
        macro_rules! br {
            ($c:expr) => {{
                if $c {
                    npc = pc.wrapping_add(imm as u64);
                    taken = true;
                }
            }};
        }
        let sx32 = |v: u64| v as i32 as i64 as u64;
        match i.op {
            LUI => wr!(imm as u64),
            AUIPC => wr!(pc.wrapping_add(imm as u64)),
            JAL => {
                wr!(next);
                npc = pc.wrapping_add(imm as u64);
                taken = true;
            }
            JALR => {
                npc = rs1.wrapping_add(imm as u64) & !1;
                wr!(next);
                taken = true;
            }
            BEQ => br!(rs1 == rs2),
            BNE => br!(rs1 != rs2),
            BLT => br!((rs1 as i64) < (rs2 as i64)),
            BGE => br!((rs1 as i64) >= (rs2 as i64)),
            BLTU => br!(rs1 < rs2),
            BGEU => br!(rs1 >= rs2),
            LB | LH | LW | LD | LBU | LHU | LWU => {
                addr = rs1.wrapping_add(imm as u64);
                let v = match i.op {
                    LB => self.mem.read_u8(addr) as i8 as i64 as u64,
                    LH => self.mem.read_u16(addr) as i16 as i64 as u64,
                    LW => self.mem.read_u32(addr) as i32 as i64 as u64,
                    LD => self.mem.read_u64(addr),
                    LBU => self.mem.read_u8(addr) as u64,
                    LHU => self.mem.read_u16(addr) as u64,
                    _ => self.mem.read_u32(addr) as u64,
                };
                wr!(v);
            }
            SB | SH | SW | SD => {
                addr = rs1.wrapping_add(imm as u64);
                self.store(addr, i.op.mem_size(), rs2);
            }
            ADDI => wr!(rs1.wrapping_add(imm as u64)),
            SLTI => wr!(((rs1 as i64) < imm) as u64),
            SLTIU => wr!((rs1 < imm as u64) as u64),
            XORI => wr!(rs1 ^ imm as u64),
            ORI => wr!(rs1 | imm as u64),
            ANDI => wr!(rs1 & imm as u64),
            SLLI => wr!(rs1 << (imm & 63)),
            SRLI => wr!(rs1 >> (imm & 63)),
            SRAI => wr!(((rs1 as i64) >> (imm & 63)) as u64),
            ADD => wr!(rs1.wrapping_add(rs2)),
            SUB => wr!(rs1.wrapping_sub(rs2)),
            SLL => wr!(rs1 << (rs2 & 63)),
            SLT => wr!(((rs1 as i64) < (rs2 as i64)) as u64),
            SLTU => wr!((rs1 < rs2) as u64),
            XOR => wr!(rs1 ^ rs2),
            SRL => wr!(rs1 >> (rs2 & 63)),
            SRA => wr!(((rs1 as i64) >> (rs2 & 63)) as u64),
            OR => wr!(rs1 | rs2),
            AND => wr!(rs1 & rs2),
            ADDIW => wr!(sx32(rs1.wrapping_add(imm as u64))),
            SLLIW => wr!(sx32(((rs1 as u32) << (imm & 31)) as u64)),
            SRLIW => wr!(sx32(((rs1 as u32) >> (imm & 31)) as u64)),
            SRAIW => wr!(((rs1 as i32) >> (imm & 31)) as i64 as u64),
            ADDW => wr!(sx32(rs1.wrapping_add(rs2))),
            SUBW => wr!(sx32(rs1.wrapping_sub(rs2))),
            SLLW => wr!(sx32(((rs1 as u32) << (rs2 & 31)) as u64)),
            SRLW => wr!(sx32(((rs1 as u32) >> (rs2 & 31)) as u64)),
            SRAW => wr!(((rs1 as i32) >> (rs2 & 31)) as i64 as u64),
            FENCE => {}
            FENCE_I => self.dcache.fill(EMPTY_DENTRY),
            ECALL => {
                let a = [self.x[10], self.x[11], self.x[12], self.x[13], self.x[14], self.x[15]];
                match self.env.syscall(self.x[17], a, &mut self.mem, self.instret) {
                    SysOutcome::Ret(v) => self.x[10] = v as u64,
                    SysOutcome::Exit(c) => self.exit = Some(c),
                }
            }
            EBREAK => self.exit = Some(self.x[10] as i64),
            CSRRW | CSRRS | CSRRC | CSRRWI | CSRRSI | CSRRCI => {
                let csr = i.csr();
                let old = self.csr_read(csr);
                let src = if matches!(i.op, CSRRWI | CSRRSI | CSRRCI) { i.rs1 as u64 } else { rs1 };
                let (new, write) = match i.op {
                    CSRRW | CSRRWI => (src, true),
                    CSRRS | CSRRSI => (old | src, i.rs1 != 0),
                    _ => (old & !src, i.rs1 != 0),
                };
                if write {
                    self.csr_write(csr, new);
                }
                wr!(old);
            }
            MUL => wr!(rs1.wrapping_mul(rs2)),
            MULH => wr!(((rs1 as i64 as i128 * rs2 as i64 as i128) >> 64) as u64),
            MULHSU => wr!(((rs1 as i64 as i128 * rs2 as u128 as i128) >> 64) as u64),
            MULHU => wr!(((rs1 as u128 * rs2 as u128) >> 64) as u64),
            DIV => wr!(if rs2 == 0 { u64::MAX } else { (rs1 as i64).wrapping_div(rs2 as i64) as u64 }),
            DIVU => wr!(rs1.checked_div(rs2).unwrap_or(u64::MAX)),
            REM => wr!(if rs2 == 0 { rs1 } else { (rs1 as i64).wrapping_rem(rs2 as i64) as u64 }),
            REMU => wr!(if rs2 == 0 { rs1 } else { rs1 % rs2 }),
            MULW => wr!(sx32((rs1 as u32).wrapping_mul(rs2 as u32) as u64)),
            DIVW => {
                let (a, b) = (rs1 as i32, rs2 as i32);
                wr!(if b == 0 { u64::MAX } else { a.wrapping_div(b) as i64 as u64 })
            }
            DIVUW => {
                let (a, b) = (rs1 as u32, rs2 as u32);
                wr!(a.checked_div(b).map(|q| sx32(q as u64)).unwrap_or(u64::MAX))
            }
            REMW => {
                let (a, b) = (rs1 as i32, rs2 as i32);
                wr!(if b == 0 { a as i64 as u64 } else { a.wrapping_rem(b) as i64 as u64 })
            }
            REMUW => {
                let (a, b) = (rs1 as u32, rs2 as u32);
                wr!(if b == 0 { sx32(a as u64) } else { sx32((a % b) as u64) })
            }
            LR_W | LR_D => {
                addr = rs1;
                let v =
                    if i.op == LR_W { self.mem.read_u32(addr) as i32 as i64 as u64 } else { self.mem.read_u64(addr) };
                self.reservation = Some(addr);
                wr!(v);
            }
            SC_W | SC_D => {
                addr = rs1;
                if self.reservation == Some(addr) {
                    let size = i.op.mem_size();
                    self.store(addr, size, rs2);
                    wr!(0);
                } else {
                    wr!(1);
                }
                self.reservation = None;
            }
            op if op.is_amo() => {
                addr = rs1;
                let size = op.mem_size();
                let old =
                    if size == 4 { self.mem.read_u32(addr) as i32 as i64 as u64 } else { self.mem.read_u64(addr) };
                let (a, b) = if size == 4 { (old as i32 as i64, rs2 as i32 as i64) } else { (old as i64, rs2 as i64) };
                let (ua, ub) = if size == 4 { (old as u32 as u64, rs2 as u32 as u64) } else { (old, rs2) };
                let new = match op {
                    AMOSWAP_W | AMOSWAP_D => rs2,
                    AMOADD_W | AMOADD_D => old.wrapping_add(rs2),
                    AMOXOR_W | AMOXOR_D => old ^ rs2,
                    AMOAND_W | AMOAND_D => old & rs2,
                    AMOOR_W | AMOOR_D => old | rs2,
                    AMOMIN_W | AMOMIN_D => a.min(b) as u64,
                    AMOMAX_W | AMOMAX_D => a.max(b) as u64,
                    AMOMINU_W | AMOMINU_D => ua.min(ub),
                    _ => ua.max(ub),
                };
                self.store(addr, size, new);
                wr!(old);
            }
            // ---------------- Zba
            SH1ADD => wr!((rs1 << 1).wrapping_add(rs2)),
            SH2ADD => wr!((rs1 << 2).wrapping_add(rs2)),
            SH3ADD => wr!((rs1 << 3).wrapping_add(rs2)),
            ADD_UW => wr!((rs1 & 0xffff_ffff).wrapping_add(rs2)),
            SH1ADD_UW => wr!(((rs1 & 0xffff_ffff) << 1).wrapping_add(rs2)),
            SH2ADD_UW => wr!(((rs1 & 0xffff_ffff) << 2).wrapping_add(rs2)),
            SH3ADD_UW => wr!(((rs1 & 0xffff_ffff) << 3).wrapping_add(rs2)),
            SLLI_UW => wr!((rs1 & 0xffff_ffff) << (imm & 63)),
            // ---------------- Zbb
            ANDN => wr!(rs1 & !rs2),
            ORN => wr!(rs1 | !rs2),
            XNOR => wr!(!(rs1 ^ rs2)),
            CLZ => wr!(rs1.leading_zeros() as u64),
            CTZ => wr!(rs1.trailing_zeros() as u64),
            CPOP => wr!(rs1.count_ones() as u64),
            CLZW => wr!((rs1 as u32).leading_zeros() as u64),
            CTZW => wr!((rs1 as u32).trailing_zeros() as u64),
            CPOPW => wr!((rs1 as u32).count_ones() as u64),
            MAX => wr!((rs1 as i64).max(rs2 as i64) as u64),
            MAXU => wr!(rs1.max(rs2)),
            MIN => wr!((rs1 as i64).min(rs2 as i64) as u64),
            MINU => wr!(rs1.min(rs2)),
            SEXT_B => wr!(rs1 as i8 as i64 as u64),
            SEXT_H => wr!(rs1 as i16 as i64 as u64),
            ZEXT_H => wr!(rs1 & 0xffff),
            ROL => wr!(rs1.rotate_left((rs2 & 63) as u32)),
            ROR => wr!(rs1.rotate_right((rs2 & 63) as u32)),
            RORI => wr!(rs1.rotate_right((imm & 63) as u32)),
            ROLW => wr!(sx32((rs1 as u32).rotate_left((rs2 & 31) as u32) as u64)),
            RORW => wr!(sx32((rs1 as u32).rotate_right((rs2 & 31) as u32) as u64)),
            RORIW => wr!(sx32((rs1 as u32).rotate_right((imm & 31) as u32) as u64)),
            ORC_B => {
                let mut v = 0u64;
                for b in 0..8 {
                    if (rs1 >> (b * 8)) & 0xff != 0 {
                        v |= 0xff << (b * 8);
                    }
                }
                wr!(v)
            }
            REV8 => wr!(rs1.swap_bytes()),
            CZERO_EQZ => wr!(if rs2 == 0 { 0 } else { rs1 }),
            CZERO_NEZ => wr!(if rs2 != 0 { 0 } else { rs1 }),
            // ---------------- F / D
            FLW => {
                addr = rs1.wrapping_add(imm as u64);
                self.f[rd] = box32_bits(self.mem.read_u32(addr));
            }
            FLD => {
                addr = rs1.wrapping_add(imm as u64);
                self.f[rd] = self.mem.read_u64(addr);
            }
            FSW => {
                addr = rs1.wrapping_add(imm as u64);
                let v = self.f[i.rs2 as usize] as u32 as u64;
                self.store(addr, 4, v);
            }
            FSD => {
                addr = rs1.wrapping_add(imm as u64);
                let v = self.f[i.rs2 as usize];
                self.store(addr, 8, v);
            }
            _ => self.exec_fp(i)?,
        }
        self.x[0] = 0;
        let _ = (rs1, rs2);
        Ok((npc, addr, taken))
    }

    fn exec_fp(&mut self, i: &Inst) -> SimResult<()> {
        use Op::*;
        let rd = i.rd as usize;
        let fa = self.f[i.rs1 as usize];
        let fb = self.f[i.rs2 as usize];
        let fc = self.f[i.rs3 as usize];
        let xa = self.x[i.rs1 as usize];
        let (a32, b32, c32) = (unbox32(fa), unbox32(fb), unbox32(fc));
        let (a64, b64, c64) = (f64r(fa), f64r(fb), f64r(fc));
        let rm = self.frm(i.rm);
        let mut flags = 0u32;
        macro_rules! f32op {
            ($r:expr, [$($in:expr),*]) => {{
                let r: f32 = $r;
                flags |= nv_arith32(&[$($in),*], r);
                self.f[rd] = box32(r);
            }};
        }
        macro_rules! f64op {
            ($r:expr, [$($in:expr),*]) => {{
                let r: f64 = $r;
                flags |= nv_arith64(&[$($in),*], r);
                self.f[rd] = canon64(r);
            }};
        }
        macro_rules! xwr {
            ($v:expr) => {{
                let v: u64 = $v;
                if rd != 0 {
                    self.x[rd] = v;
                }
            }};
        }
        match i.op {
            FADD_S => f32op!(a32 + b32, [a32, b32]),
            FSUB_S => f32op!(a32 - b32, [a32, b32]),
            FMUL_S => f32op!(a32 * b32, [a32, b32]),
            FDIV_S => {
                if b32 == 0.0 && a32.is_finite() && a32 != 0.0 {
                    flags |= FLAG_DZ;
                }
                f32op!(a32 / b32, [a32, b32])
            }
            FSQRT_S => f32op!(a32.sqrt(), [a32]),
            FMADD_S => f32op!(a32.mul_add(b32, c32), [a32, b32, c32]),
            FMSUB_S => f32op!(a32.mul_add(b32, -c32), [a32, b32, c32]),
            FNMSUB_S => f32op!((-a32).mul_add(b32, c32), [a32, b32, c32]),
            FNMADD_S => f32op!((-a32).mul_add(b32, -c32), [a32, b32, c32]),
            FADD_D => f64op!(a64 + b64, [a64, b64]),
            FSUB_D => f64op!(a64 - b64, [a64, b64]),
            FMUL_D => f64op!(a64 * b64, [a64, b64]),
            FDIV_D => {
                if b64 == 0.0 && a64.is_finite() && a64 != 0.0 {
                    flags |= FLAG_DZ;
                }
                f64op!(a64 / b64, [a64, b64])
            }
            FSQRT_D => f64op!(a64.sqrt(), [a64]),
            FMADD_D => f64op!(a64.mul_add(b64, c64), [a64, b64, c64]),
            FMSUB_D => f64op!(a64.mul_add(b64, -c64), [a64, b64, c64]),
            FNMSUB_D => f64op!((-a64).mul_add(b64, c64), [a64, b64, c64]),
            FNMADD_D => f64op!((-a64).mul_add(b64, -c64), [a64, b64, c64]),
            FSGNJ_S | FSGNJN_S | FSGNJX_S => {
                let (ab, bb) = (a32.to_bits(), b32.to_bits());
                let s = match i.op {
                    FSGNJ_S => bb & 0x8000_0000,
                    FSGNJN_S => !bb & 0x8000_0000,
                    _ => (ab ^ bb) & 0x8000_0000,
                };
                self.f[rd] = box32_bits((ab & 0x7fff_ffff) | s);
            }
            FSGNJ_D | FSGNJN_D | FSGNJX_D => {
                let s = match i.op {
                    FSGNJ_D => fb & (1 << 63),
                    FSGNJN_D => !fb & (1 << 63),
                    _ => (fa ^ fb) & (1 << 63),
                };
                self.f[rd] = (fa & !(1 << 63)) | s;
            }
            FMIN_S | FMAX_S => {
                let (r, f) = fminmax32(a32, b32, i.op == FMAX_S);
                flags |= f;
                self.f[rd] = r;
            }
            FMIN_D | FMAX_D => {
                let (r, f) = fminmax64(a64, b64, i.op == FMAX_D);
                flags |= f;
                self.f[rd] = r;
            }
            FCVT_S_D => {
                flags |= if is_snan64(a64) { FLAG_NV } else { 0 };
                self.f[rd] = box32(a64 as f32);
            }
            FCVT_D_S => {
                flags |= if is_snan32(a32) { FLAG_NV } else { 0 };
                self.f[rd] = canon64(a32 as f64);
            }
            FCVT_W_S | FCVT_WU_S | FCVT_L_S | FCVT_LU_S | FCVT_W_D | FCVT_WU_D | FCVT_L_D | FCVT_LU_D => {
                let v = if matches!(i.op, FCVT_W_S | FCVT_WU_S | FCVT_L_S | FCVT_LU_S) { a32 as f64 } else { a64 };
                let (signed, bits) = match i.op {
                    FCVT_W_S | FCVT_W_D => (true, 32),
                    FCVT_WU_S | FCVT_WU_D => (false, 32),
                    FCVT_L_S | FCVT_L_D => (true, 64),
                    _ => (false, 64),
                };
                let (r, f) = f2i(v, rm, signed, bits);
                flags |= f;
                xwr!(r);
            }
            FCVT_S_W => self.f[rd] = box32(xa as i32 as f32),
            FCVT_S_WU => self.f[rd] = box32(xa as u32 as f32),
            FCVT_S_L => self.f[rd] = box32(xa as i64 as f32),
            FCVT_S_LU => self.f[rd] = box32(xa as f32),
            FCVT_D_W => self.f[rd] = (xa as i32 as f64).to_bits(),
            FCVT_D_WU => self.f[rd] = (xa as u32 as f64).to_bits(),
            FCVT_D_L => self.f[rd] = (xa as i64 as f64).to_bits(),
            FCVT_D_LU => self.f[rd] = (xa as f64).to_bits(),
            FMV_X_W => xwr!(fa as u32 as i32 as i64 as u64),
            FMV_X_D => xwr!(fa),
            FMV_W_X => self.f[rd] = box32_bits(xa as u32),
            FMV_D_X => self.f[rd] = xa,
            FEQ_S | FLT_S | FLE_S => {
                let any_nan = a32.is_nan() || b32.is_nan();
                if (i.op != FEQ_S && any_nan) || is_snan32(a32) || is_snan32(b32) {
                    flags |= FLAG_NV;
                }
                let r = match i.op {
                    FEQ_S => a32 == b32,
                    FLT_S => a32 < b32,
                    _ => a32 <= b32,
                };
                xwr!(r as u64);
            }
            FEQ_D | FLT_D | FLE_D => {
                let any_nan = a64.is_nan() || b64.is_nan();
                if (i.op != FEQ_D && any_nan) || is_snan64(a64) || is_snan64(b64) {
                    flags |= FLAG_NV;
                }
                let r = match i.op {
                    FEQ_D => a64 == b64,
                    FLT_D => a64 < b64,
                    _ => a64 <= b64,
                };
                xwr!(r as u64);
            }
            FCLASS_S => xwr!(fclass32(a32)),
            FCLASS_D => xwr!(fclass64(a64)),
            _ => return Err(SimError::IllegalInstruction { pc: self.pc, raw: i.raw as u64 }),
        }
        self.fcsr |= flags;
        Ok(())
    }
}

impl Frontend for RiscvFrontend {
    fn isa(&self) -> Isa {
        Isa::Riscv
    }

    #[inline]
    fn step(&mut self, out: &mut Vec<MicroOp>) -> SimResult<bool> {
        if self.exit.is_some() {
            return Ok(false);
        }
        let pc = self.pc;
        let e = self.fetch_entry(pc);
        if e.inst.op == Op::Illegal {
            return Err(SimError::IllegalInstruction { pc, raw: e.inst.raw as u64 });
        }
        let (npc, addr, taken) = self.exec(&e.inst, pc)?;
        let i = &e.inst;
        let mut u = MicroOp {
            pc,
            seq: self.instret,
            class: e.class,
            inst_bytes: i.len,
            uop_idx: 0,
            last_uop: true,
            serialize: e.serialize,
            srcs: e.srcs,
            dsts: e.dsts,
            mem: None,
            branch: None,
        };
        match e.class {
            OpClass::Load | OpClass::Store | OpClass::Atomic => {
                u.mem = Some(MemInfo { addr, size: i.op.mem_size() });
            }
            OpClass::Branch => {
                u.branch = Some(BranchInfo { kind: BranchKind::Cond, taken, target: pc.wrapping_add(i.imm as u64) });
            }
            OpClass::Jump => {
                u.branch = Some(BranchInfo { kind: jump_kind(i), taken: true, target: npc });
            }
            _ => {}
        }
        out.push(u);
        self.pc = npc;
        self.instret += 1;
        Ok(true)
    }

    fn exit_code(&self) -> Option<i64> {
        self.exit
    }
    fn pc(&self) -> Addr {
        self.pc
    }
    fn instret(&self) -> u64 {
        self.instret
    }
    fn disasm(&mut self, pc: Addr) -> (String, u8) {
        let word = self.mem.read_u32(pc);
        let inst = decode(word);
        (disasm::disasm(&inst, pc), inst.len)
    }
    fn output(&self) -> &[u8] {
        &self.env.stdout
    }
    fn regs(&self) -> Vec<RegValue> {
        let mut v: Vec<RegValue> = Vec::with_capacity(66);
        v.push(RegValue { name: "pc".into(), value: self.pc });
        for (n, r) in ABI_NAMES.iter().zip(self.x.iter()) {
            v.push(RegValue { name: n.to_string(), value: *r });
        }
        for (n, r) in FABI_NAMES.iter().zip(self.f.iter()) {
            v.push(RegValue { name: n.to_string(), value: *r });
        }
        v.push(RegValue { name: "fcsr".into(), value: self.fcsr as u64 });
        v
    }
    fn memory(&mut self) -> &mut GuestMemory {
        &mut self.mem
    }
    fn reg_name(&self, r: u16) -> String {
        if r < 32 {
            ABI_NAMES[r as usize].to_string()
        } else if r < 64 {
            FABI_NAMES[(r - 32) as usize].to_string()
        } else {
            format!("r{r}")
        }
    }
    fn roi_events(&self) -> &[(u64, bool)] {
        &self.env.roi_events
    }
}
