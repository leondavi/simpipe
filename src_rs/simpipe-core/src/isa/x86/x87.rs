//! x87 floating-point unit: register stack, control/status words and the
//! instruction set (arithmetic, loads/stores, comparisons, conversions,
//! constants and environment instructions; not the transcendentals).
//!
//! Arithmetic is exact ([`super::f80`]). The register stack is renamed at
//! decode: TOP is known functionally, so each ST(i) operand resolves to one
//! of eight architectural x87 registers (`REG_ST..REG_ST+7`). `fxch` swaps
//! the mapping instead of moving data, the way x86 cores eliminate it at
//! rename. The status and control words form one dependency register
//! (`REG_FPSW`): arithmetic reads it (rounding and precision control),
//! comparisons and control instructions write it.
//!
//! Unmasked exceptions behave like hardware up to delivery: the exception
//! summary bit is set and the next waiting x87 instruction stops the
//! simulation (#MF; signal delivery is not modelled).

use super::f80::{self, Class, Cmp, Env, F80};
use super::*;

/// x87 data registers (architectural slots 0..7).
pub const REG_ST: ArchReg = 48;
/// x87 status and control words.
pub const REG_FPSW: ArchReg = 56;

pub const FCW_RESET: u16 = 0x037f;
const STACK_FAULT: u16 = 1 << 6;
const ES: u16 = 1 << 7;
const C0: u16 = 1 << 8;
const C1: u16 = 1 << 9;
const C2: u16 = 1 << 10;
const C3: u16 = 1 << 14;
const BUSY: u16 = 1 << 15;
const TOP_MASK: u16 = 7 << 11;

/// x87 register file and control state.
#[derive(Clone, Debug)]
pub struct X87 {
    /// Register contents by architectural slot.
    st: [F80; 8],
    /// Physical register (R0..R7) -> architectural slot.
    slot: [u8; 8],
    top: u8,
    /// Empty bit per physical register.
    empty: u8,
    pub fcw: u16,
    /// Status word without the TOP field.
    fsw: u16,
    fip: u64,
    fdp: u64,
    fop: u16,
}

impl Default for X87 {
    fn default() -> Self {
        X87 {
            st: [F80::ZERO; 8],
            slot: [0, 1, 2, 3, 4, 5, 6, 7],
            top: 0,
            empty: 0xff,
            fcw: FCW_RESET,
            fsw: 0,
            fip: 0,
            fdp: 0,
            fop: 0,
        }
    }
}

impl X87 {
    /// Checkpoint state (see [`crate::checkpoint`]).
    pub(super) fn save_checkpoint(&self, e: &mut crate::checkpoint::Enc) {
        for r in &self.st {
            e.u16(r.se);
            e.u64(r.sig);
        }
        e.raw(&self.slot);
        e.u8(self.top);
        e.u8(self.empty);
        e.u16(self.fcw);
        e.u16(self.fsw);
        e.u64(self.fip);
        e.u64(self.fdp);
        e.u16(self.fop);
    }

    pub(super) fn restore_checkpoint(d: &mut crate::checkpoint::Dec) -> crate::types::SimResult<Self> {
        let mut st = [F80::ZERO; 8];
        for r in st.iter_mut() {
            r.se = d.u16()?;
            r.sig = d.u64()?;
        }
        let mut slot = [0u8; 8];
        slot.copy_from_slice(d.raw(8)?);
        if slot.iter().any(|&s| s > 7) {
            return Err(crate::types::SimError::Load("checkpoint: invalid x87 register map".into()));
        }
        Ok(X87 {
            st,
            slot,
            top: d.u8()? & 7,
            empty: d.u8()?,
            fcw: d.u16()?,
            fsw: d.u16()?,
            fip: d.u64()?,
            fdp: d.u64()?,
            fop: d.u16()?,
        })
    }
}

impl X87 {
    #[inline]
    fn phys(&self, i: u8) -> usize {
        ((self.top + i) & 7) as usize
    }
    /// Architectural register currently holding ST(i).
    #[inline]
    pub fn reg(&self, i: u8) -> ArchReg {
        REG_ST + self.slot[self.phys(i)] as ArchReg
    }
    #[inline]
    fn is_empty(&self, i: u8) -> bool {
        self.empty >> self.phys(i) & 1 != 0
    }
    /// ST(i), or `None` when the register is empty.
    #[inline]
    pub fn get(&self, i: u8) -> Option<F80> {
        if self.is_empty(i) {
            None
        } else {
            Some(self.st[self.slot[self.phys(i)] as usize])
        }
    }
    #[inline]
    fn set(&mut self, i: u8, v: F80) {
        let p = self.phys(i);
        self.st[self.slot[p] as usize] = v;
        self.empty &= !(1 << p);
    }
    #[inline]
    fn pop(&mut self) {
        self.empty |= 1 << self.phys(0);
        self.top = (self.top + 1) & 7;
    }
    /// Status word with TOP.
    pub fn status(&self) -> u16 {
        (self.fsw & !TOP_MASK) | ((self.top as u16) << 11)
    }
    fn set_status(&mut self, v: u16) {
        self.top = ((v >> 11) & 7) as u8;
        self.fsw = v & !TOP_MASK;
        self.update_summary();
    }
    fn set_control(&mut self, v: u16) {
        // Bit 6 reads as one; bits 13..15 are reserved.
        self.fcw = (v & 0x1f7f) | 0x40;
        self.update_summary();
    }
    /// ES and B follow the pending unmasked exceptions.
    fn update_summary(&mut self) {
        if self.fsw & !self.fcw & 0x3f != 0 {
            self.fsw |= ES | BUSY;
        } else {
            self.fsw &= !(ES | BUSY);
        }
    }
    fn env(&self) -> Env {
        let prec = match (self.fcw >> 8) & 3 {
            0 => 24,
            2 => 53,
            _ => 64,
        };
        Env::new(((self.fcw >> 10) & 3) as u8, prec)
    }
    fn rc(&self) -> u8 {
        ((self.fcw >> 10) & 3) as u8
    }
    /// Value of physical register R`k`.
    fn phys_value(&self, k: usize) -> F80 {
        self.st[self.slot[k] as usize]
    }
    /// Full tag word (two bits per physical register).
    pub fn tag_word(&self) -> u16 {
        let mut t = 0u16;
        for k in 0..8 {
            let tag = if self.empty >> k & 1 != 0 {
                3
            } else {
                match self.phys_value(k).class() {
                    Class::Normal => 0,
                    Class::Zero => 1,
                    _ => 2,
                }
            };
            t |= tag << (2 * k);
        }
        t
    }
    fn set_tag_word(&mut self, t: u16) {
        self.empty = 0;
        for k in 0..8 {
            if (t >> (2 * k)) & 3 == 3 {
                self.empty |= 1 << k;
            }
        }
    }
    fn reset(&mut self) {
        self.fcw = FCW_RESET;
        self.fsw = 0;
        self.top = 0;
        self.empty = 0xff;
        self.fip = 0;
        self.fdp = 0;
        self.fop = 0;
    }
    /// Accumulate exception flags (masked responses already applied).
    fn raise(&mut self, flags: u16) {
        self.fsw |= flags & 0x7f;
        self.update_summary();
    }
    fn set_cc(&mut self, c3: bool, c2: bool, c1: bool, c0: bool) {
        self.fsw &= !(C0 | C1 | C2 | C3);
        self.fsw |= (c3 as u16 * C3) | (c2 as u16 * C2) | (c1 as u16 * C1) | (c0 as u16 * C0);
    }
    fn set_c1(&mut self, c1: bool) {
        self.fsw = (self.fsw & !C1) | (c1 as u16 * C1);
    }
    /// Push `v`; a full stack signals overflow and pushes the indefinite.
    fn push(&mut self, v: F80) {
        self.top = (self.top + 7) & 7;
        if !self.is_empty(0) {
            self.raise(f80::IE | STACK_FAULT);
            self.set_c1(true);
            self.set(0, F80::INDEFINITE);
        } else {
            self.set(0, v);
        }
    }
    /// Stack underflow: invalid with stack fault, C1 = 0.
    fn underflow(&mut self) {
        self.raise(f80::IE | STACK_FAULT);
        self.set_c1(false);
    }
    /// Finish an operation: flags, and C1 = rounded up.
    fn done(&mut self, env: &Env) {
        self.raise(env.flags);
        self.set_c1(env.flags & f80::PE != 0 && env.c1);
    }
    /// Store the environment (protected-mode 32-bit layout, 28 bytes).
    fn env_bytes(&self) -> [u8; 28] {
        let mut b = [0u8; 28];
        let w = |b: &mut [u8; 28], off: usize, v: u32| b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        w(&mut b, 0, 0xffff_0000 | self.fcw as u32);
        w(&mut b, 4, 0xffff_0000 | self.status() as u32);
        w(&mut b, 8, 0xffff_0000 | self.tag_word() as u32);
        w(&mut b, 12, self.fip as u32);
        w(&mut b, 16, (self.fop as u32 & 0x7ff) << 16);
        w(&mut b, 20, self.fdp as u32);
        w(&mut b, 24, 0xffff_0000);
        b
    }
    fn load_env(&mut self, b: &[u8]) {
        let r = |off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
        self.fcw = (r(0) as u16 & 0x1f7f) | 0x40;
        self.set_status(r(4) as u16);
        self.set_tag_word(r(8) as u16);
        self.fip = r(12) as u64;
        self.fop = ((r(16) >> 16) & 0x7ff) as u16;
        self.fdp = r(20) as u64;
        self.update_summary();
    }
}

/// Memory operand size of an x87 instruction, or 0 for a register form.
/// `Err(None)` is an invalid encoding (#UD), `Err(Some(name))` a valid
/// instruction the model does not implement.
pub fn operand_size(esc: u8, modrm: u8, opsize: bool) -> Result<u8, Option<&'static str>> {
    let row = (modrm >> 3) & 7;
    if modrm >> 6 != 3 {
        let env = |full: u8| if opsize { Err(Some("16-bit FPU environment")) } else { Ok(full) };
        return match (esc, row) {
            (0, _) | (2, _) => Ok(4),
            (4, _) => Ok(8),
            (6, _) => Ok(2),
            (1, 0 | 2 | 3) => Ok(4),
            (1, 4 | 6) => env(28),
            (1, 5 | 7) => Ok(2),
            (3, 0..=3) => Ok(4),
            (3, 5 | 7) => Ok(10),
            (5, 0..=3) => Ok(8),
            (5, 4 | 6) => env(108),
            (5, 7) => Ok(2),
            (7, 0..=3) => Ok(2),
            (7, 4) => Err(Some("fbld")),
            (7, 6) => Err(Some("fbstp")),
            (7, 5 | 7) => Ok(8),
            _ => Err(None),
        };
    }
    let ok = match (esc, row) {
        (0 | 4, _) => true,
        (5, 0..=5) => true,
        (7, 0..=3 | 5 | 6) => true,
        (7, 4) => modrm == 0xe0,
        (1, 0 | 1 | 3) => true,
        (1, 2) => modrm == 0xd0,
        (1, 4) => matches!(modrm, 0xe0 | 0xe1 | 0xe4 | 0xe5),
        (1, 5) => modrm != 0xef,
        (1, 6 | 7) => {
            return match modrm {
                0xf0 => Err(Some("f2xm1 (transcendental)")),
                0xf1 => Err(Some("fyl2x (transcendental)")),
                0xf2 => Err(Some("fptan (transcendental)")),
                0xf3 => Err(Some("fpatan (transcendental)")),
                0xf9 => Err(Some("fyl2xp1 (transcendental)")),
                0xfb => Err(Some("fsincos (transcendental)")),
                0xfe => Err(Some("fsin (transcendental)")),
                0xff => Err(Some("fcos (transcendental)")),
                _ => Ok(0),
            }
        }
        (2, 0..=3) => true,
        (2, 5) => modrm == 0xe9,
        (3, 0..=3 | 5 | 6) => true,
        (3, 4) => matches!(modrm, 0xe0..=0xe4),
        (6, 3) => modrm == 0xd9,
        (6, _) => true,
        _ => false,
    };
    if ok {
        Ok(0)
    } else {
        Err(None)
    }
}

/// Intel-syntax disassembly of an x87 instruction (`mem` is the formatted
/// memory operand, if any).
pub fn disasm(esc: u8, modrm: u8, mem: &str) -> String {
    let row = ((modrm >> 3) & 7) as usize;
    let i = modrm & 7;
    const ARITH: [&str; 8] = ["fadd", "fmul", "fcom", "fcomp", "fsub", "fsubr", "fdiv", "fdivr"];
    const IARITH: [&str; 8] = ["fiadd", "fimul", "ficom", "ficomp", "fisub", "fisubr", "fidiv", "fidivr"];
    if modrm >> 6 != 3 {
        let name = match esc {
            0 | 4 => ARITH[row],
            2 | 6 => IARITH[row],
            1 => ["fld", "", "fst", "fstp", "fldenv", "fldcw", "fnstenv", "fnstcw"][row],
            3 => ["fild", "fisttp", "fist", "fistp", "", "fld", "", "fstp"][row],
            5 => ["fld", "fisttp", "fst", "fstp", "frstor", "", "fnsave", "fnstsw"][row],
            _ => ["fild", "fisttp", "fist", "fistp", "fbld", "fild", "fbstp", "fistp"][row],
        };
        return format!("{name} {mem}");
    }
    let st = |k: u8| if k == 0 { "st".to_string() } else { format!("st({k})") };
    match (esc, row) {
        (0, 2 | 3) => format!("{} {}", ARITH[row], st(i)),
        (0, _) => format!("{} st, {}", ARITH[row], st(i)),
        (1, 0) => format!("fld {}", st(i)),
        (1, 1) => format!("fxch {}", st(i)),
        (1, 2) => "fnop".into(),
        (1, 3) => format!("fstp1 {}", st(i)),
        (1, _) => match modrm {
            0xe0 => "fchs",
            0xe1 => "fabs",
            0xe4 => "ftst",
            0xe5 => "fxam",
            0xe8 => "fld1",
            0xe9 => "fldl2t",
            0xea => "fldl2e",
            0xeb => "fldpi",
            0xec => "fldlg2",
            0xed => "fldln2",
            0xee => "fldz",
            0xf0 => "f2xm1",
            0xf1 => "fyl2x",
            0xf2 => "fptan",
            0xf3 => "fpatan",
            0xf4 => "fxtract",
            0xf5 => "fprem1",
            0xf6 => "fdecstp",
            0xf7 => "fincstp",
            0xf8 => "fprem",
            0xf9 => "fyl2xp1",
            0xfa => "fsqrt",
            0xfb => "fsincos",
            0xfc => "frndint",
            0xfd => "fscale",
            0xfe => "fsin",
            0xff => "fcos",
            _ => "(bad)",
        }
        .into(),
        (2, 5) => "fucompp".into(),
        (2, _) => format!("{} st, {}", ["fcmovb", "fcmove", "fcmovbe", "fcmovu"][row & 3], st(i)),
        (3, 4) => ["fneni", "fndisi", "fnclex", "fninit", "fnsetpm", "", "", ""][i as usize].into(),
        (3, 5) => format!("fucomi st, {}", st(i)),
        (3, 6) => format!("fcomi st, {}", st(i)),
        (3, _) => format!("{} st, {}", ["fcmovnb", "fcmovne", "fcmovnbe", "fcmovnu"][row & 3], st(i)),
        (4, 2 | 3) => format!("{} {}", ARITH[row], st(i)),
        // DC/DE: E0 is fsubr and E8 fsub (the destination is st(i)).
        (4, _) => format!("{} {}, st", ["fadd", "fmul", "", "", "fsubr", "fsub", "fdivr", "fdiv"][row], st(i)),
        (5, _) => format!("{} {}", ["ffree", "fxch4", "fst", "fstp", "fucom", "fucomp", "", ""][row], st(i)),
        (6, 2) => format!("fcomp5 {}", st(i)),
        (6, 3) => "fcompp".into(),
        (6, _) => format!("{} {}, st", ["faddp", "fmulp", "", "", "fsubrp", "fsubp", "fdivrp", "fdivp"][row], st(i)),
        (7, 4) => "fnstsw ax".into(),
        (7, 5) => format!("fucomip st, {}", st(i)),
        (7, 6) => format!("fcomip st, {}", st(i)),
        _ => format!("{} {}", ["ffreep", "fxch7", "fstp8", "fstp9", "", "", "", ""][row], st(i)),
    }
}

/// `a op b` for the arithmetic rows (0 add, 1 mul, 4 a-b, 5 b-a, 6 a/b, 7 b/a).
fn arith(row: u8, a: F80, b: F80, env: &mut Env) -> F80 {
    match row {
        0 => f80::add(a, b, false, env),
        1 => f80::mul(a, b, env),
        4 => f80::add(a, b, true, env),
        5 => f80::add(b, a, true, env),
        6 => f80::div(a, b, env),
        _ => f80::div(b, a, env),
    }
}

fn arith_class(row: u8) -> OpClass {
    match row {
        1 => OpClass::FpMul,
        6 | 7 => OpClass::FpDiv,
        _ => OpClass::FpAdd,
    }
}

fn cmp_codes(c: Cmp) -> (bool, bool, bool) {
    // (C3/ZF, C2/PF, C0/CF)
    match c {
        Cmp::Greater => (false, false, false),
        Cmp::Less => (false, false, true),
        Cmp::Equal => (true, false, false),
        Cmp::Unordered => (true, true, true),
    }
}

/// Split an access of `size` bytes into (offset, size) pieces of 16, 8, 4,
/// 2 or 1 bytes.
fn pieces(size: usize) -> impl Iterator<Item = (u64, u8)> {
    let mut off = 0;
    std::iter::from_fn(move || {
        let left = size - off;
        if left == 0 {
            return None;
        }
        let n = [16, 8, 4, 2, 1].into_iter().find(|&n| n <= left).unwrap();
        let piece = (off as u64, n as u8);
        off += n;
        Some(piece)
    })
}

/// Bytes of the 512-byte fxsave area the processor writes (464..511 are
/// available to software).
const FXSAVE_WRITTEN: usize = 464;

const FLAG_NAMES: [&str; 6] = ["invalid", "denormal", "zero-divide", "overflow", "underflow", "precision"];

/// Instructions that do not check for pending exceptions.
fn non_waiting(esc: u8, modrm: u8) -> bool {
    let row = (modrm >> 3) & 7;
    if modrm >> 6 != 3 {
        matches!((esc, row), (1, 6 | 7) | (5, 6 | 7))
    } else {
        matches!(modrm, 0xe2 | 0xe3 if esc == 3) || (esc == 7 && modrm == 0xe0)
    }
}

impl X86Frontend {
    fn x87_mem(&self, i: &Inst) -> (MemRef, u64) {
        (*i.src.mem().expect("x87 memory operand"), self.cur_ea)
    }

    /// Load uops for `size` bytes of the memory operand, in naturally sized
    /// pieces of at most 16 bytes (`fld m80` is an 8-byte and a 2-byte load).
    fn x87_load(&self, e: &mut Emit, i: &Inst, size: usize, dst: ArchReg) {
        let (m, a) = self.x87_mem(i);
        let ar = addr_regs(&m);
        for (off, n) in pieces(size) {
            e.uop(OpClass::Load, &ar, &[dst]).mem = Some(MemInfo { addr: a.wrapping_add(off), size: n });
        }
    }

    /// Store uops for `size` bytes of the memory operand (pieces as for loads).
    fn x87_store(&self, e: &mut Emit, i: &Inst, size: usize, src: ArchReg) {
        let (m, a) = self.x87_mem(i);
        let ar = addr_regs(&m);
        for (off, n) in pieces(size) {
            e.uop(OpClass::Store, &[ar[0], ar[1], src], &[]).mem = Some(MemInfo { addr: a.wrapping_add(off), size: n });
        }
    }

    fn x87_fault(&self, pc: u64) -> SimError {
        let pending = self.fpu.fsw & !self.fpu.fcw & 0x3f;
        let names: Vec<&str> = (0..6).filter(|k| pending >> k & 1 != 0).map(|k| FLAG_NAMES[k]).collect();
        SimError::Other(format!(
            "x87 floating-point exception (#MF) at pc 0x{pc:x}: unmasked {} pending; signal delivery is not modelled",
            names.join(", ")
        ))
    }

    /// Read a memory floating-point or integer operand as an extended value.
    fn x87_read_operand(&mut self, esc: u8, ea: u64, env: &mut Env) -> F80 {
        let st0 = self.fpu.get(0).unwrap_or(F80::ZERO);
        match esc {
            0 => f80::operand_f32(self.mem.read_u32(ea), st0, env),
            4 => f80::operand_f64(self.mem.read_u64(ea), st0, env),
            2 => f80::from_int(self.mem.read_u32(ea) as i32 as i64),
            _ => f80::from_int(self.mem.read_u16(ea) as i16 as i64),
        }
    }

    pub(super) fn exec_x87(&mut self, i: &Inst, pc: u64, esc: u8, modrm: u8, e: &mut Emit) -> SimResult<()> {
        use OpClass::*;
        if self.fpu.fsw & ES != 0 && !non_waiting(esc, modrm) {
            return Err(self.x87_fault(pc));
        }
        let row = (modrm >> 3) & 7;
        let mem = modrm >> 6 != 3;
        let ea = self.cur_ea;
        let control =
            if mem { matches!((esc, row), (1, 4..=7) | (5, 4 | 6 | 7)) } else { row == 4 && (esc == 3 || esc == 7) };
        if !control {
            self.fpu.fip = pc;
            self.fpu.fop = (((esc as u16) << 8) | modrm as u16) & 0x7ff;
            self.fpu.fdp = if mem { ea } else { 0 };
        }
        let st0 = self.fpu.reg(0);
        if mem {
            match (esc, row) {
                // Arithmetic and comparisons with a memory operand.
                (0 | 2 | 4 | 6, _) => {
                    let mut env = self.fpu.env();
                    let b = self.x87_read_operand(esc, ea, &mut env);
                    let size = [4, 0, 4, 0, 8, 0, 2, 0][esc as usize];
                    self.x87_load(e, i, size, REG_TMP0);
                    let int = esc & 2 != 0;
                    if int {
                        e.uop(FpCvt, &[REG_TMP0], &[REG_TMP0]);
                    }
                    match row {
                        2 | 3 => {
                            match self.fpu.get(0) {
                                Some(a) => {
                                    let c = f80::compare(a, b, false, &mut env);
                                    let (z, p, c0) = cmp_codes(c);
                                    self.fpu.set_cc(z, p, false, c0);
                                    self.fpu.raise(env.flags);
                                }
                                None => {
                                    self.fpu.underflow();
                                    self.fpu.set_cc(true, true, false, true);
                                }
                            }
                            if row == 3 {
                                self.fpu.pop();
                            }
                            e.uop(FpAdd, &[st0, REG_TMP0], &[REG_FPSW]);
                        }
                        _ => {
                            match self.fpu.get(0) {
                                Some(a) => {
                                    let r = arith(row, a, b, &mut env);
                                    self.fpu.set(0, r);
                                    self.fpu.done(&env);
                                }
                                None => {
                                    self.fpu.underflow();
                                    self.fpu.set(0, F80::INDEFINITE);
                                }
                            }
                            e.uop(arith_class(row), &[st0, REG_TMP0, REG_FPSW], &[st0]);
                        }
                    }
                }
                // fld m32 / m64 / m80
                (1 | 5, 0) | (3, 5) => {
                    let mut env = self.fpu.env();
                    let (v, size) = match esc {
                        1 => (f80::from_f32(self.mem.read_u32(ea), &mut env), 4),
                        5 => (f80::from_f64(self.mem.read_u64(ea), &mut env), 8),
                        _ => {
                            let mut b = [0u8; 10];
                            self.mem.read_bytes(ea, &mut b);
                            (F80::from_bytes(&b), 10)
                        }
                    };
                    self.fpu.set_c1(false);
                    self.fpu.push(v);
                    self.fpu.raise(env.flags);
                    self.x87_load(e, i, size, self.fpu.reg(0));
                }
                // fild m16 / m32 / m64
                (7, 0) | (3, 0) | (7, 5) => {
                    let (v, size) = match (esc, row) {
                        (7, 0) => (self.mem.read_u16(ea) as i16 as i64, 2),
                        (3, 0) => (self.mem.read_u32(ea) as i32 as i64, 4),
                        _ => (self.mem.read_u64(ea) as i64, 8),
                    };
                    self.fpu.set_c1(false);
                    self.fpu.push(f80::from_int(v));
                    self.x87_load(e, i, size, REG_TMP0);
                    e.uop(FpCvt, &[REG_TMP0], &[self.fpu.reg(0)]);
                }
                // fst / fstp m32 / m64
                (1 | 5, 2 | 3) => {
                    let mut env = self.fpu.env();
                    let dbl = esc == 5;
                    match self.fpu.get(0) {
                        Some(v) => {
                            if dbl {
                                let bits = f80::to_f64(v, &mut env);
                                self.mem.write_u64(ea, bits);
                            } else {
                                let bits = f80::to_f32(v, &mut env);
                                self.mem.write_u32(ea, bits);
                            }
                            self.fpu.done(&env);
                        }
                        None => {
                            self.fpu.underflow();
                            if self.fpu.fcw & f80::IE != 0 {
                                if dbl {
                                    self.mem.write_u64(ea, 0xfff8_0000_0000_0000);
                                } else {
                                    self.mem.write_u32(ea, 0xffc0_0000);
                                }
                            }
                        }
                    }
                    if row == 3 {
                        self.fpu.pop();
                    }
                    e.uop(FpCvt, &[st0, REG_FPSW], &[REG_TMP0]);
                    self.x87_store(e, i, if dbl { 8 } else { 4 }, REG_TMP0);
                }
                // fstp m80
                (3, 7) => {
                    match self.fpu.get(0) {
                        Some(v) => {
                            self.fpu.set_c1(false);
                            self.mem.write_bytes(ea, &v.to_bytes());
                        }
                        None => {
                            self.fpu.underflow();
                            if self.fpu.fcw & f80::IE != 0 {
                                self.mem.write_bytes(ea, &F80::INDEFINITE.to_bytes());
                            }
                        }
                    }
                    self.fpu.pop();
                    self.x87_store(e, i, 10, st0);
                }
                // fist / fistp / fisttp m16 / m32 / m64
                (7, 1..=3) | (3, 1..=3) | (5, 1) | (7, 7) => {
                    let bytes: u8 = match (esc, row) {
                        (7, 7) | (5, 1) => 8,
                        (7, _) => 2,
                        _ => 4,
                    };
                    let truncate = row == 1;
                    let pop = row != 2;
                    let mut env = self.fpu.env();
                    let indefinite = 1u64 << (bytes as u32 * 8 - 1);
                    let r = match self.fpu.get(0) {
                        Some(v) => {
                            let rc = if truncate { 3 } else { self.fpu.rc() };
                            let r = f80::to_int(v, bytes as u32 * 8, rc, &mut env);
                            self.fpu.done(&env);
                            r.map(|x| x as u64 & mask(bytes))
                        }
                        None => {
                            self.fpu.underflow();
                            None
                        }
                    };
                    match r {
                        Some(x) => self.mem.write_sized(ea, bytes, x),
                        None if self.fpu.fcw & f80::IE != 0 => self.mem.write_sized(ea, bytes, indefinite),
                        None => {}
                    }
                    if pop {
                        self.fpu.pop();
                    }
                    e.uop(FpCvt, &[st0, REG_FPSW], &[REG_TMP0]);
                    self.x87_store(e, i, bytes as usize, REG_TMP0);
                }
                // fldcw
                (1, 5) => {
                    let v = self.mem.read_u16(ea);
                    self.fpu.set_control(v);
                    self.x87_load(e, i, 2, REG_FPSW);
                }
                // fnstcw
                (1, 7) => {
                    self.mem.write_u16(ea, self.fpu.fcw);
                    self.x87_store(e, i, 2, REG_FPSW);
                }
                // fnstsw m16
                (5, 7) => {
                    self.mem.write_u16(ea, self.fpu.status());
                    self.x87_store(e, i, 2, REG_FPSW);
                }
                // fnstenv
                (1, 6) => {
                    let b = self.fpu.env_bytes();
                    self.mem.write_bytes(ea, &b);
                    // fnstenv masks all exceptions after storing.
                    self.fpu.fcw |= 0x3f;
                    self.fpu.update_summary();
                    self.x87_store(e, i, 28, REG_FPSW);
                    e.uop(FpMisc, &[REG_FPSW], &[REG_FPSW]);
                }
                // fldenv
                (1, 4) => {
                    let mut b = [0u8; 28];
                    self.mem.read_bytes(ea, &mut b);
                    self.fpu.load_env(&b);
                    self.x87_load(e, i, 28, REG_FPSW);
                }
                // fnsave
                (5, 6) => {
                    let mut b = [0u8; 108];
                    b[..28].copy_from_slice(&self.fpu.env_bytes());
                    for k in 0..8u8 {
                        let v = self.fpu.phys_value(self.fpu.phys(k));
                        b[28 + 10 * k as usize..38 + 10 * k as usize].copy_from_slice(&v.to_bytes());
                    }
                    self.mem.write_bytes(ea, &b);
                    // The environment, then each register as an 8- and a
                    // 2-byte store of its renamed ST(k) (as `fstp m80`).
                    self.x87_store(e, i, 28, REG_FPSW);
                    let ar = addr_regs(&self.x87_mem(i).0);
                    for k in 0..8u8 {
                        let r = self.fpu.reg(k);
                        for (off, n) in pieces(10) {
                            let addr = ea.wrapping_add(28 + 10 * k as u64 + off);
                            e.uop(Store, &[ar[0], ar[1], r], &[]).mem = Some(MemInfo { addr, size: n });
                        }
                    }
                    self.fpu.reset();
                    e.uop(FpMisc, &[], &[REG_FPSW]);
                }
                // frstor
                (5, 4) => {
                    let mut b = [0u8; 108];
                    self.mem.read_bytes(ea, &mut b);
                    self.fpu.load_env(&b[..28]);
                    for k in 0..8u8 {
                        let off = 28 + 10 * k as usize;
                        let v = F80::from_bytes(b[off..off + 10].try_into().unwrap());
                        let p = self.fpu.phys(k);
                        self.fpu.st[self.fpu.slot[p] as usize] = v;
                    }
                    self.x87_load(e, i, 108, REG_TMP0);
                    self.x87_write_all(e);
                }
                _ => unreachable!("x87 encoding rejected by the decoder"),
            }
            return Ok(());
        }

        let k = modrm & 7;
        let sti = self.fpu.reg(k);
        match (esc, row) {
            // Arithmetic: st0 = st0 op st(i) (D8), st(i) = st0 op st(i) (DC, DE with pop).
            (0 | 4 | 6, 0 | 1 | 4..=7) => {
                let dst_i = if esc == 0 { 0 } else { k };
                let mut env = self.fpu.env();
                match (self.fpu.get(0), self.fpu.get(k)) {
                    (Some(a), Some(b)) => {
                        let r = arith(row, a, b, &mut env);
                        self.fpu.set(dst_i, r);
                        self.fpu.done(&env);
                    }
                    _ => {
                        self.fpu.underflow();
                        self.fpu.set(dst_i, F80::INDEFINITE);
                    }
                }
                let dst = if esc == 0 { st0 } else { sti };
                if esc == 6 {
                    self.fpu.pop();
                }
                e.uop(arith_class(row), &[st0, sti, REG_FPSW], &[dst]);
            }
            // fcom / fcomp (and aliases), fucom / fucomp, fcompp, fucompp.
            (0 | 4, 2 | 3) | (6, 2 | 3) | (5, 4 | 5) | (2, 5) => {
                let quiet = esc == 5 || esc == 2;
                let pops = match (esc, row) {
                    (6, 3) | (2, 5) => 2,
                    (6, 2) | (_, 3) | (5, 5) => 1,
                    _ => 0,
                };
                let mut env = self.fpu.env();
                match (self.fpu.get(0), self.fpu.get(k)) {
                    (Some(a), Some(b)) => {
                        let (z, p, c0) = cmp_codes(f80::compare(a, b, quiet, &mut env));
                        self.fpu.set_cc(z, p, false, c0);
                        self.fpu.raise(env.flags);
                    }
                    _ => {
                        self.fpu.underflow();
                        self.fpu.set_cc(true, true, false, true);
                    }
                }
                for _ in 0..pops {
                    self.fpu.pop();
                }
                e.uop(FpAdd, &[st0, sti], &[REG_FPSW]);
            }
            // fcomi / fucomi / fcomip / fucomip
            (3, 5 | 6) | (7, 5 | 6) => {
                let quiet = row == 5;
                let mut env = self.fpu.env();
                let (z, p, c) = match (self.fpu.get(0), self.fpu.get(k)) {
                    (Some(a), Some(b)) => {
                        let r = cmp_codes(f80::compare(a, b, quiet, &mut env));
                        self.fpu.raise(env.flags);
                        self.fpu.set_c1(false);
                        r
                    }
                    _ => {
                        self.fpu.underflow();
                        (true, true, true)
                    }
                };
                self.rflags &= !(ZF | PF | CF | OF | super::SF | AF);
                self.rflags |= (z as u64 * ZF) | (p as u64 * PF) | (c as u64 * CF);
                if esc == 7 {
                    self.fpu.pop();
                }
                e.uop(FpAdd, &[st0, sti], &[REG_RFLAGS]);
            }
            // fld st(i)
            (1, 0) => {
                let v = self.fpu.get(k);
                self.fpu.set_c1(false);
                match v {
                    Some(v) => self.fpu.push(v),
                    None => {
                        self.fpu.underflow();
                        self.fpu.push(F80::INDEFINITE);
                    }
                }
                e.uop(FpMisc, &[sti], &[self.fpu.reg(0)]);
            }
            // fxch (and aliases): renames, no data movement.
            (1, 1) | (5, 1) | (7, 1) => {
                let (a, b) = (self.fpu.get(0), self.fpu.get(k));
                self.fpu.set_c1(false);
                if a.is_none() || b.is_none() {
                    self.fpu.underflow();
                    if a.is_none() {
                        self.fpu.set(0, F80::INDEFINITE);
                    }
                    if b.is_none() {
                        self.fpu.set(k, F80::INDEFINITE);
                    }
                }
                let (p0, pk) = (self.fpu.phys(0), self.fpu.phys(k));
                self.fpu.slot.swap(p0, pk);
                e.uop(Nop, &[], &[]);
            }
            // fst / fstp st(i) (and the fstp1/fstp8/fstp9 aliases)
            (5, 2 | 3) | (1, 3) | (7, 2 | 3) => {
                let v = match self.fpu.get(0) {
                    Some(v) => {
                        self.fpu.set_c1(false);
                        v
                    }
                    None => {
                        self.fpu.underflow();
                        F80::INDEFINITE
                    }
                };
                self.fpu.set(k, v);
                if !(esc == 5 && row == 2) {
                    self.fpu.pop();
                }
                e.uop(FpMisc, &[st0], &[sti]);
            }
            // ffree / ffreep
            (5, 0) | (7, 0) => {
                self.fpu.empty |= 1 << self.fpu.phys(k);
                if esc == 7 {
                    self.fpu.pop();
                }
                e.uop(Nop, &[], &[]);
            }
            // fcmovcc
            (2, 0..=3) | (3, 0..=3) => {
                let f = self.rflags;
                let c = match row {
                    0 => f & CF != 0,
                    1 => f & ZF != 0,
                    2 => f & (CF | ZF) != 0,
                    _ => f & PF != 0,
                };
                let take = c != (esc == 3);
                match (self.fpu.get(0), self.fpu.get(k)) {
                    (Some(_), Some(b)) => {
                        self.fpu.set_c1(false);
                        if take {
                            self.fpu.set(0, b);
                        }
                    }
                    _ => {
                        self.fpu.underflow();
                        self.fpu.set(0, F80::INDEFINITE);
                    }
                }
                e.uop(FpMisc, &[st0, sti, REG_RFLAGS], &[st0]);
            }
            // fnstsw ax
            (7, 4) => {
                let v = self.fpu.status() as u64;
                self.gpr[0] = (self.gpr[0] & !0xffff) | v;
                e.uop(FpMisc, &[REG_FPSW, 0], &[0]);
            }
            // fnclex / fninit / legacy no-ops
            (3, 4) => {
                match modrm {
                    0xe2 => {
                        self.fpu.fsw &= !(0x7f | ES | BUSY);
                    }
                    0xe3 => self.fpu.reset(),
                    _ => {}
                }
                e.uop(FpMisc, &[], &[REG_FPSW]);
            }
            (1, 2) => {
                e.uop(Nop, &[], &[]);
            }
            (1, 4) => {
                // fchs, fabs, ftst, fxam
                let v = self.fpu.get(0);
                match modrm {
                    0xe0 | 0xe1 => {
                        match v {
                            Some(v) => {
                                self.fpu.set_c1(false);
                                self.fpu.set(0, if modrm == 0xe0 { v.negate() } else { v.abs() });
                            }
                            None => {
                                self.fpu.underflow();
                                self.fpu.set(0, F80::INDEFINITE);
                            }
                        }
                        e.uop(FpMisc, &[st0], &[st0]);
                    }
                    0xe4 => {
                        let mut env = self.fpu.env();
                        match v {
                            Some(a) => {
                                let (z, p, c0) = cmp_codes(f80::compare(a, F80::ZERO, false, &mut env));
                                self.fpu.set_cc(z, p, false, c0);
                                self.fpu.raise(env.flags);
                            }
                            None => {
                                self.fpu.underflow();
                                self.fpu.set_cc(true, true, false, true);
                            }
                        }
                        e.uop(FpAdd, &[st0], &[REG_FPSW]);
                    }
                    _ => {
                        // fxam: C3 C2 C0 class, C1 sign.
                        let raw = self.fpu.st[self.fpu.slot[self.fpu.phys(0)] as usize];
                        let (c3, c2, c0) = match v.map(|x| x.class()) {
                            None => (true, false, true),
                            Some(Class::Unsupported) => (false, false, false),
                            Some(Class::QNan | Class::SNan) => (false, false, true),
                            Some(Class::Normal) => (false, true, false),
                            Some(Class::Inf) => (false, true, true),
                            Some(Class::Zero) => (true, false, false),
                            Some(Class::Denormal) => (true, true, false),
                        };
                        self.fpu.set_cc(c3, c2, raw.sign(), c0);
                        e.uop(FpMisc, &[st0], &[REG_FPSW]);
                    }
                }
            }
            (1, 5) => {
                // Constants, rounded per RC.
                let rc = self.fpu.rc();
                let v = match modrm {
                    0xe8 => F80::ONE,
                    0xe9 => f80::constant(0x4000, 0xd49a_784b_cd1b_8afe, 0x492b_f6ff_4daf_db4c, rc),
                    0xea => f80::constant(0x3fff, 0xb8aa_3b29_5c17_f0bb, 0xbe87_fed0_691d_3e88, rc),
                    0xeb => f80::constant(0x4000, 0xc90f_daa2_2168_c234, 0xc4c6_628b_80dc_1cd1, rc),
                    0xec => f80::constant(0x3ffd, 0x9a20_9a84_fbcf_f798, 0x8f89_59ac_0b7c_9178, rc),
                    0xed => f80::constant(0x3ffe, 0xb172_17f7_d1cf_79ab, 0xc9e3_b398_03f2_f6af, rc),
                    _ => F80::ZERO,
                };
                self.fpu.set_c1(false);
                self.fpu.push(v);
                e.uop(FpMisc, &[], &[self.fpu.reg(0)]);
            }
            (1, 6 | 7) => match modrm {
                0xf6 | 0xf7 => {
                    self.fpu.top = if modrm == 0xf6 { (self.fpu.top + 7) & 7 } else { (self.fpu.top + 1) & 7 };
                    self.fpu.set_c1(false);
                    e.uop(Nop, &[], &[]);
                }
                0xf4 => {
                    // fxtract: ST0 <- exponent, then push the significand.
                    let mut env = self.fpu.env();
                    match self.fpu.get(0) {
                        Some(v) => {
                            let (ex, sig) = f80::xtract(v, &mut env);
                            self.fpu.set(0, ex);
                            self.fpu.push(sig);
                            self.fpu.raise(env.flags);
                        }
                        None => {
                            self.fpu.underflow();
                            self.fpu.set(0, F80::INDEFINITE);
                            self.fpu.push(F80::INDEFINITE);
                        }
                    }
                    e.uop(FpMisc, &[st0], &[st0, self.fpu.reg(0)]);
                }
                0xf5 | 0xf8 => {
                    // fprem1 / fprem
                    let st1 = self.fpu.reg(1);
                    let mut env = self.fpu.env();
                    match (self.fpu.get(0), self.fpu.get(1)) {
                        (Some(a), Some(b)) => {
                            let (r, q, complete) = f80::rem(a, b, modrm == 0xf5, &mut env);
                            self.fpu.set(0, r);
                            self.fpu.raise(env.flags);
                            if env.flags & f80::IE != 0 {
                                self.fpu.set_cc(false, false, false, false);
                            } else {
                                self.fpu.set_cc(q & 2 != 0, !complete, q & 1 != 0, q & 4 != 0);
                            }
                        }
                        _ => {
                            self.fpu.underflow();
                            self.fpu.set(0, F80::INDEFINITE);
                        }
                    }
                    e.uop(FpDiv, &[st0, st1, REG_FPSW], &[st0, REG_FPSW]);
                }
                0xfa | 0xfc => {
                    // fsqrt / frndint
                    let mut env = self.fpu.env();
                    match self.fpu.get(0) {
                        Some(a) => {
                            let r = if modrm == 0xfa { f80::sqrt(a, &mut env) } else { f80::round_int(a, &mut env) };
                            self.fpu.set(0, r);
                            self.fpu.done(&env);
                        }
                        None => {
                            self.fpu.underflow();
                            self.fpu.set(0, F80::INDEFINITE);
                        }
                    }
                    let class = if modrm == 0xfa { FpSqrt } else { FpCvt };
                    e.uop(class, &[st0, REG_FPSW], &[st0]);
                }
                _ => {
                    // fscale
                    let st1 = self.fpu.reg(1);
                    let mut env = self.fpu.env();
                    match (self.fpu.get(0), self.fpu.get(1)) {
                        (Some(a), Some(b)) => {
                            let r = f80::scale(a, b, &mut env);
                            self.fpu.set(0, r);
                            self.fpu.done(&env);
                        }
                        _ => {
                            self.fpu.underflow();
                            self.fpu.set(0, F80::INDEFINITE);
                        }
                    }
                    e.uop(FpMul, &[st0, st1, REG_FPSW], &[st0]);
                }
            },
            _ => unreachable!("x87 encoding rejected by the decoder"),
        }
        Ok(())
    }

    /// Uops that write every x87 register from a loaded temporary (frstor,
    /// fxrstor), so later readers depend on the restore.
    fn x87_write_all(&self, e: &mut Emit) {
        for k in (0..8).step_by(2) {
            e.uop(OpClass::FpMisc, &[REG_TMP0], &[REG_ST + k, REG_ST + k + 1]);
        }
        e.uop(OpClass::FpMisc, &[REG_TMP0], &[REG_FPSW]);
    }

    pub(super) fn exec_fwait(&mut self, pc: u64, e: &mut Emit) -> SimResult<()> {
        if self.fpu.fsw & ES != 0 {
            return Err(self.x87_fault(pc));
        }
        e.uop(OpClass::Nop, &[REG_FPSW], &[]);
        Ok(())
    }

    /// fxsave / fxrstor (512-byte legacy region: x87, MXCSR, XMM0..15).
    pub(super) fn exec_fxsave(&mut self, i: &Inst, pc: u64, store: bool, e: &mut Emit) -> SimResult<()> {
        let m = *i.dst.mem().or(i.src.mem()).expect("fxsave memory operand");
        let ea = self.cur_ea;
        if ea & 15 != 0 {
            return Err(SimError::Other(format!("x86 #GP: misaligned fxsave/fxrstor operand 0x{ea:x} at pc 0x{pc:x}")));
        }
        let wide = i.size2 == 8;
        let ar = addr_regs(&m);
        if store {
            let mut b = [0u8; 512];
            let f = &self.fpu;
            b[0..2].copy_from_slice(&f.fcw.to_le_bytes());
            b[2..4].copy_from_slice(&f.status().to_le_bytes());
            b[4] = !f.empty;
            b[6..8].copy_from_slice(&f.fop.to_le_bytes());
            if wide {
                b[8..16].copy_from_slice(&f.fip.to_le_bytes());
                b[16..24].copy_from_slice(&f.fdp.to_le_bytes());
            } else {
                b[8..12].copy_from_slice(&(f.fip as u32).to_le_bytes());
                b[16..20].copy_from_slice(&(f.fdp as u32).to_le_bytes());
            }
            b[24..28].copy_from_slice(&self.mxcsr.to_le_bytes());
            b[28..32].copy_from_slice(&MXCSR_MASK.to_le_bytes());
            for k in 0..8u8 {
                let v = f.phys_value(f.phys(k));
                let off = 32 + 16 * k as usize;
                b[off..off + 10].copy_from_slice(&v.to_bytes());
            }
            for (k, x) in self.xmm.iter().enumerate() {
                b[160 + 16 * k..176 + 16 * k].copy_from_slice(&x.to_le_bytes());
            }
            // Bytes 464..511 belong to software: fxsave does not write them.
            self.mem.write_bytes(ea, &b[..FXSAVE_WRITTEN]);
            for off in (0..FXSAVE_WRITTEN as u64).step_by(16) {
                let src = match off {
                    32..=159 => self.fpu.reg(((off - 32) / 16) as u8),
                    160..=415 => REG_XMM0 + ((off - 160) / 16) as ArchReg,
                    _ => REG_FPSW,
                };
                e.uop(OpClass::Store, &[ar[0], ar[1], src], &[]).mem =
                    Some(MemInfo { addr: ea.wrapping_add(off), size: 16 });
            }
        } else {
            let mut b = [0u8; 512];
            self.mem.read_bytes(ea, &mut b);
            let mx = u32::from_le_bytes(b[24..28].try_into().unwrap());
            if mx & !MXCSR_MASK != 0 {
                return Err(SimError::Other(format!("x86 #GP: reserved MXCSR bits {mx:#x} in fxrstor at pc 0x{pc:x}")));
            }
            self.set_mxcsr(mx, pc)?;
            let f = &mut self.fpu;
            f.fcw = (u16::from_le_bytes([b[0], b[1]]) & 0x1f7f) | 0x40;
            f.set_status(u16::from_le_bytes([b[2], b[3]]));
            f.empty = !b[4];
            f.fop = u16::from_le_bytes([b[6], b[7]]) & 0x7ff;
            if wide {
                f.fip = u64::from_le_bytes(b[8..16].try_into().unwrap());
                f.fdp = u64::from_le_bytes(b[16..24].try_into().unwrap());
            } else {
                f.fip = u32::from_le_bytes(b[8..12].try_into().unwrap()) as u64;
                f.fdp = u32::from_le_bytes(b[16..20].try_into().unwrap()) as u64;
            }
            for k in 0..8u8 {
                let off = 32 + 16 * k as usize;
                let v = F80::from_bytes(b[off..off + 10].try_into().unwrap());
                let p = f.phys(k);
                f.st[f.slot[p] as usize] = v;
            }
            f.update_summary();
            for (k, x) in self.xmm.iter_mut().enumerate() {
                *x = u128::from_le_bytes(b[160 + 16 * k..176 + 16 * k].try_into().unwrap());
            }
            for off in (0..512u64).step_by(16) {
                let dst = if (160..416).contains(&off) { REG_XMM0 + ((off - 160) / 16) as ArchReg } else { REG_TMP0 };
                e.uop(OpClass::Load, &ar, &[dst]).mem = Some(MemInfo { addr: ea.wrapping_add(off), size: 16 });
            }
            self.x87_write_all(e);
        }
        Ok(())
    }
}
