//! RISC-V vector arithmetic (OP-V: OPIVV/OPIVX/OPIVI, OPMVV/OPMVX,
//! OPFVV/OPFVF), element by element, with the timing plan of each
//! instruction (see `vuops.rs`).
//!
//! Every RVV 1.0 OP-V instruction is implemented except `vfrec7.v` and
//! `vfrsqrt7.v`, which stop the simulation with an "unsupported vector
//! instruction" error. Reductions run in element order (a legal order for
//! the unordered forms too).

use super::fpu::{self, Cmp, Fmt, FLAG_NV};
use super::vector::{nregs, overlap_ok, overlaps, xreg, VType};
use super::vuops::{Beats, Dst, Group, VPlan};
use super::{RiscvFrontend, FREG_BASE};
use crate::types::*;

/// Decoded fields of an OP-V instruction plus the vector configuration.
#[derive(Clone, Copy)]
struct Ctx {
    raw: u32,
    pc: u64,
    f3: u32,
    f6: u32,
    /// Unmasked (vm = 1).
    vm: bool,
    vd: u8,
    vs1: u8,
    vs2: u8,
    sew: u32,
    lmul: i32,
    vl: usize,
    vstart: usize,
    vlmax: usize,
}

impl Ctx {
    fn ill(&self) -> SimError {
        SimError::IllegalInstruction { pc: self.pc, raw: self.raw as u64 }
    }
    /// Registers in a group of `eew`-bit elements.
    fn regs(&self, eew: u32) -> u8 {
        nregs(self.emul(eew))
    }
    fn emul(&self, eew: u32) -> i32 {
        self.lmul + eew.trailing_zeros() as i32 - self.sew.trailing_zeros() as i32
    }
    fn group(&self, reg: u8, eew: u32) -> Group {
        Group::new(reg, self.regs(eew), eew)
    }
    /// `reg` is aligned for a group of `eew`-bit elements and EMUL is legal.
    fn aligned(&self, reg: u8, eew: u32) -> SimResult<()> {
        let e = self.emul(eew);
        if !(-3..=3).contains(&e) || !reg.is_multiple_of(nregs(e)) {
            return Err(self.ill());
        }
        Ok(())
    }
    /// A masked instruction may not write a group containing v0 (unless the
    /// result is a mask).
    fn v0_ok(&self) -> SimResult<()> {
        if !self.vm && self.vd == 0 {
            return Err(self.ill());
        }
        Ok(())
    }
    fn vstart0(&self) -> SimResult<()> {
        if self.vstart != 0 {
            return Err(self.ill());
        }
        Ok(())
    }
}

/// Second operand: a vector group (element `i` at `eew` bits) or a scalar.
#[derive(Clone, Copy)]
enum B {
    V(u8, u32),
    S(u64),
}

#[inline]
fn mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

#[inline]
fn sx(v: u64, bits: u32) -> i64 {
    let s = 64 - bits;
    ((v << s) as i64) >> s
}

/// Fixed-point rounding increment for dropping the low `d` bits of `v`
/// (two's complement bits; vxrm 0 rnu, 1 rne, 2 rdn, 3 rod).
#[inline]
fn rnd_inc(v: u128, d: u32, vxrm: u8) -> u128 {
    if d == 0 {
        return 0;
    }
    let bit = |k: u32| (v >> k) & 1;
    let low = |k: u32| k > 0 && v & ((1u128 << k) - 1) != 0; // bits [k-1:0] non-zero
    match vxrm {
        0 => bit(d - 1),
        1 => bit(d - 1) & ((low(d - 1) as u128) | bit(d)),
        2 => 0,
        _ => (bit(d) == 0 && low(d)) as u128,
    }
}

#[inline]
fn round_u(v: u128, d: u32, vxrm: u8) -> u128 {
    if d >= 128 {
        return 0;
    }
    (v >> d) + rnd_inc(v, d, vxrm)
}

#[inline]
fn round_s(v: i128, d: u32, vxrm: u8) -> i128 {
    (v >> d) + rnd_inc(v as u128, d, vxrm) as i128
}

/// Saturate a signed value to `bits`; sets `sat` if clipped.
#[inline]
fn sat_s(v: i128, bits: u32, sat: &mut bool) -> u64 {
    let max = (1i128 << (bits - 1)) - 1;
    let min = -(1i128 << (bits - 1));
    if v > max {
        *sat = true;
        max as u64
    } else if v < min {
        *sat = true;
        min as u64
    } else {
        v as u64
    }
}

#[inline]
fn sat_u(v: u128, bits: u32, sat: &mut bool) -> u64 {
    let max = mask(bits) as u128;
    if v > max {
        *sat = true;
        max as u64
    } else {
        v as u64
    }
}

impl B {
    #[inline]
    fn get(&self, v: &super::vector::VState, i: usize) -> u64 {
        match *self {
            B::V(r, eew) => v.get(r, i, eew),
            B::S(x) => x,
        }
    }
}

impl RiscvFrontend {
    /// Execute an OP-V arithmetic instruction.
    pub(super) fn exec_varith(&mut self, i: &super::decode::Inst, pc: u64) -> SimResult<()> {
        let raw = i.raw;
        if super::vector::opv_name(raw).is_none() {
            return Err(SimError::IllegalInstruction { pc, raw: raw as u64 });
        }
        let f3 = (raw >> 12) & 7;
        let f6 = raw >> 26;
        if f3 == 3 && f6 == 0b100111 {
            return self.vmv_nr(raw, pc);
        }
        let vt: VType = self.v.vtype().ok_or(SimError::IllegalInstruction { pc, raw: raw as u64 })?;
        let c = Ctx {
            raw,
            pc,
            f3,
            f6,
            vm: (raw >> 25) & 1 == 1,
            vd: ((raw >> 7) & 31) as u8,
            vs1: ((raw >> 15) & 31) as u8,
            vs2: ((raw >> 20) & 31) as u8,
            sew: vt.sew,
            lmul: vt.lmul,
            vl: self.v.vl as usize,
            vstart: self.v.vstart as usize,
            vlmax: vt.vlmax(self.v.vlenb),
        };
        match f3 {
            0 | 3 | 4 => self.opi(&c)?,
            2 | 6 => self.opm(&c)?,
            _ => self.opf(&c)?,
        }
        self.v.vstart = 0;
        Ok(())
    }

    // ---------------------------------------------------------- planning

    /// Beats over the driver group with the usual element range and mask.
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &mut self,
        c: &Ctx,
        class: OpClass,
        driver: Group,
        srcs: [Option<Group>; 3],
        scalar: ArchReg,
        dst: Dst,
        whole: Option<Group>,
    ) {
        if c.vstart >= c.vl {
            self.vplan = VPlan::Nop;
            return;
        }
        self.vplan = VPlan::Beats(Beats {
            class,
            driver,
            start: c.vstart as u32,
            end: c.vl as u32,
            srcs,
            whole,
            scalar,
            mask: !c.vm,
            dst,
            chain: false,
            keep_inactive: !c.vm && self.v.vtype & 0x80 == 0,
            keep_tail: self.v.vtype & 0x40 == 0,
        });
    }

    /// The scalar operand register of a .vx/.vf/.vi form.
    fn scalar_reg(c: &Ctx) -> ArchReg {
        match c.f3 {
            4 | 6 => xreg(c.vs1),
            5 => FREG_BASE + c.vs1 as ArchReg,
            _ => REG_NONE,
        }
    }

    /// Operand B of an integer instruction at `eew` bits: vs1, x[rs1] or the
    /// 5-bit immediate (sign-extended unless `uimm`).
    fn int_b(&self, c: &Ctx, eew: u32, uimm: bool) -> B {
        match c.f3 {
            0 | 2 => B::V(c.vs1, eew),
            4 | 6 => B::S(self.x[c.vs1 as usize] & mask(eew)),
            _ => {
                let v = if uimm { c.vs1 as u64 } else { sx(c.vs1 as u64, 5) as u64 };
                B::S(v & mask(eew))
            }
        }
    }

    /// The FP scalar operand f[rs1] at `sew` bits (improperly NaN-boxed
    /// values read as the canonical NaN).
    fn fp_scalar(&self, rs1: u8, sew: u32) -> u64 {
        let f = self.f[rs1 as usize];
        match sew {
            64 => f,
            32 if f >> 32 == 0xffff_ffff => f & 0xffff_ffff,
            32 => fpu::CNAN32 as u64,
            _ if f >> 16 == 0xffff_ffff_ffff => f & 0xffff,
            _ => fpu::CNAN16 as u64,
        }
    }

    /// Standard checks and plan for a same-width elementwise instruction.
    fn ew_setup(&mut self, c: &Ctx, class: OpClass, b_vec: bool) -> SimResult<()> {
        c.aligned(c.vd, c.sew)?;
        c.aligned(c.vs2, c.sew)?;
        if b_vec {
            c.aligned(c.vs1, c.sew)?;
        }
        c.v0_ok()?;
        let g = |r| c.group(r, c.sew);
        let s1 = if b_vec { Some(g(c.vs1)) } else { None };
        self.plan(c, class, g(c.vd), [Some(g(c.vs2)), s1, None], Self::scalar_reg(c), Dst::Group(g(c.vd)), None);
        Ok(())
    }

    /// vd[i] = f(vs2[i], b[i]) over the active elements at SEW.
    fn ew2(&mut self, c: &Ctx, b: B, mut f: impl FnMut(u64, u64) -> u64) {
        let sew = c.sew;
        for i in c.vstart..c.vl {
            if !c.vm && !self.v.mbit(0, i) {
                continue;
            }
            let a = self.v.get(c.vs2, i, sew);
            let bb = b.get(&self.v, i);
            self.v.set(c.vd, i, sew, f(a, bb));
        }
    }

    /// vd mask bit i = f(vs2[i], b[i], carry-in).
    fn ew_mask(&mut self, c: &Ctx, b: B, use_v0: bool, f: impl Fn(u64, u64, bool) -> bool) {
        let sew = c.sew;
        for i in c.vstart..c.vl {
            if !use_v0 && !c.vm && !self.v.mbit(0, i) {
                continue;
            }
            let cin = use_v0 && self.v.mbit(0, i);
            let a = self.v.get(c.vs2, i, sew);
            let bb = b.get(&self.v, i);
            let r = f(a, bb, cin);
            self.v.set_mbit(c.vd, i, r);
        }
    }

    // --------------------------------------------------------------- OPI

    fn opi(&mut self, c: &Ctx) -> SimResult<()> {
        let sew = c.sew;
        let m = mask(sew);
        let vv = c.f3 == 0;
        let shift_uimm = matches!(c.f6, 0b001100 | 0b001110 | 0b001111 | 0b100101 | 0b101000..=0b101111);
        let b = self.int_b(c, sew, shift_uimm);
        let xrm = self.v.vxrm;
        let sh = sew - 1;
        match c.f6 {
            // Same-width integer arithmetic.
            0b000000
            | 0b000010
            | 0b000011
            | 0b000100..=0b000111
            | 0b001001..=0b001011
            | 0b100101
            | 0b101000
            | 0b101001 => {
                self.ew_setup(c, OpClass::VecAlu, vv)?;
                match c.f6 {
                    0b000000 => self.ew2(c, b, |a, b| a.wrapping_add(b)),
                    0b000010 => self.ew2(c, b, |a, b| a.wrapping_sub(b)),
                    0b000011 => self.ew2(c, b, |a, b| b.wrapping_sub(a)),
                    0b000100 => self.ew2(c, b, |a, b| a.min(b)),
                    0b000101 => self.ew2(c, b, |a, b| if sx(a, sew) <= sx(b, sew) { a } else { b }),
                    0b000110 => self.ew2(c, b, |a, b| a.max(b)),
                    0b000111 => self.ew2(c, b, |a, b| if sx(a, sew) >= sx(b, sew) { a } else { b }),
                    0b001001 => self.ew2(c, b, |a, b| a & b),
                    0b001010 => self.ew2(c, b, |a, b| a | b),
                    0b001011 => self.ew2(c, b, |a, b| a ^ b),
                    0b100101 => self.ew2(c, b, |a, b| a << (b & sh as u64)),
                    0b101000 => self.ew2(c, b, |a, b| a >> (b & sh as u64)),
                    _ => self.ew2(c, b, |a, b| (sx(a, sew) >> (b & sh as u64)) as u64),
                }
            }
            // Saturating and fixed-point.
            0b100000..=0b100011 | 0b100111 | 0b101010 | 0b101011 => {
                let class = if c.f6 == 0b100111 { OpClass::VecMul } else { OpClass::VecAlu };
                self.ew_setup(c, class, vv)?;
                let mut sat = false;
                match c.f6 {
                    0b100000 => self.ew2(c, b, |a, b| sat_u(a as u128 + b as u128, sew, &mut sat)),
                    0b100001 => self.ew2(c, b, |a, b| sat_s(sx(a, sew) as i128 + sx(b, sew) as i128, sew, &mut sat)),
                    0b100010 => self.ew2(c, b, |a, b| {
                        if b > a {
                            sat = true;
                            0
                        } else {
                            a - b
                        }
                    }),
                    0b100011 => self.ew2(c, b, |a, b| sat_s(sx(a, sew) as i128 - sx(b, sew) as i128, sew, &mut sat)),
                    0b100111 => self.ew2(c, b, |a, b| {
                        let p = sx(a, sew) as i128 * sx(b, sew) as i128;
                        sat_s(round_s(p, sew - 1, xrm), sew, &mut sat)
                    }),
                    0b101010 => self.ew2(c, b, |a, b| round_u(a as u128, (b & sh as u64) as u32, xrm) as u64),
                    _ => self.ew2(c, b, |a, b| round_s(sx(a, sew) as i128, (b & sh as u64) as u32, xrm) as u64),
                }
                self.v.vxsat |= sat;
            }
            // Narrowing shifts and clips: vd (SEW) = vs2 (2*SEW) op b (SEW).
            0b101100..=0b101111 => {
                let w = 2 * sew;
                if w > 64 {
                    return Err(c.ill());
                }
                c.aligned(c.vd, sew)?;
                c.aligned(c.vs2, w)?;
                if vv {
                    c.aligned(c.vs1, sew)?;
                }
                c.v0_ok()?;
                let dg = (c.vd, c.regs(sew), sew);
                if !overlap_ok(dg, (c.vs2, c.regs(w), w), true) {
                    return Err(c.ill());
                }
                let mut sat = false;
                let wsh = (w - 1) as u64;
                for i in c.vstart..c.vl {
                    if !c.vm && !self.v.mbit(0, i) {
                        continue;
                    }
                    let a = self.v.get(c.vs2, i, w);
                    let s = (b.get(&self.v, i) & wsh) as u32;
                    let r = match c.f6 {
                        0b101100 => a >> s,
                        0b101101 => (sx(a, w) >> s) as u64,
                        0b101110 => sat_u(round_u(a as u128, s, xrm), sew, &mut sat),
                        _ => sat_s(round_s(sx(a, w) as i128, s, xrm), sew, &mut sat),
                    };
                    self.v.set(c.vd, i, sew, r);
                }
                self.v.vxsat |= sat;
                let s1 = vv.then(|| c.group(c.vs1, sew));
                let drv = c.group(c.vs2, w);
                self.plan(
                    c,
                    OpClass::VecAlu,
                    drv,
                    [Some(drv), s1, None],
                    Self::scalar_reg(c),
                    Dst::Group(c.group(c.vd, sew)),
                    None,
                );
            }
            // Compares.
            0b011000..=0b011111 => {
                c.aligned(c.vs2, sew)?;
                if vv {
                    c.aligned(c.vs1, sew)?;
                }
                self.mask_dst_ok(c, vv)?;
                let ss = |a: u64| sx(a, sew);
                match c.f6 {
                    0b011000 => self.ew_mask(c, b, false, |a, b, _| a == b),
                    0b011001 => self.ew_mask(c, b, false, |a, b, _| a != b),
                    0b011010 => self.ew_mask(c, b, false, |a, b, _| a < b),
                    0b011011 => self.ew_mask(c, b, false, |a, b, _| ss(a) < ss(b)),
                    0b011100 => self.ew_mask(c, b, false, |a, b, _| a <= b),
                    0b011101 => self.ew_mask(c, b, false, |a, b, _| ss(a) <= ss(b)),
                    0b011110 => self.ew_mask(c, b, false, |a, b, _| a > b),
                    _ => self.ew_mask(c, b, false, |a, b, _| ss(a) > ss(b)),
                }
                self.plan_mask_result(c, sew, vv, OpClass::VecAlu);
            }
            // vadc / vsbc (vm = 0, carry in v0).
            0b010000 | 0b010010 => {
                c.aligned(c.vd, sew)?;
                c.aligned(c.vs2, sew)?;
                if vv {
                    c.aligned(c.vs1, sew)?;
                }
                if c.vd == 0 {
                    return Err(c.ill());
                }
                let sub = c.f6 == 0b010010;
                for i in c.vstart..c.vl {
                    let cin = self.v.mbit(0, i) as u64;
                    let a = self.v.get(c.vs2, i, sew);
                    let bb = b.get(&self.v, i);
                    let r =
                        if sub { a.wrapping_sub(bb).wrapping_sub(cin) } else { a.wrapping_add(bb).wrapping_add(cin) };
                    self.v.set(c.vd, i, sew, r);
                }
                let g = |r| c.group(r, sew);
                let s1 = vv.then(|| g(c.vs1));
                self.plan(
                    c,
                    OpClass::VecAlu,
                    g(c.vd),
                    [Some(g(c.vs2)), s1, None],
                    Self::scalar_reg(c),
                    Dst::Group(g(c.vd)),
                    None,
                );
                if let VPlan::Beats(bt) = &mut self.vplan {
                    bt.mask = true;
                    // v0 selects or carries: every element is written.
                    bt.keep_inactive = false;
                }
            }
            // vmadc / vmsbc: carry/borrow out as a mask (carry in when vm = 0).
            0b010001 | 0b010011 => {
                c.aligned(c.vs2, sew)?;
                if vv {
                    c.aligned(c.vs1, sew)?;
                }
                // The destination may only overlap a source at its lowest register.
                self.mask_dst_ok(&Ctx { vm: true, ..*c }, vv)?;
                let sub = c.f6 == 0b010011;
                let use_cin = !c.vm;
                self.ew_mask(c, b, true, |a, b, cin| {
                    let cin = (cin && use_cin) as u128;
                    if sub {
                        (a as u128) < b as u128 + cin
                    } else {
                        (a as u128 + b as u128 + cin) >> sew != 0
                    }
                });
                self.plan_mask_result(c, sew, vv, OpClass::VecAlu);
                if let VPlan::Beats(bt) = &mut self.vplan {
                    bt.mask = use_cin;
                }
            }
            // vmerge / vmv.v.*
            0b010111 => {
                c.aligned(c.vd, sew)?;
                if vv {
                    c.aligned(c.vs1, sew)?;
                }
                if c.vm {
                    // vmv.v.v / vmv.v.x / vmv.v.i
                    for i in c.vstart..c.vl {
                        let v = b.get(&self.v, i);
                        self.v.set(c.vd, i, sew, v);
                    }
                    let g = c.group(c.vd, sew);
                    let s1 = vv.then(|| c.group(c.vs1, sew));
                    self.plan(c, OpClass::VecAlu, g, [s1, None, None], Self::scalar_reg(c), Dst::Group(g), None);
                } else {
                    c.aligned(c.vs2, sew)?;
                    if c.vd == 0 {
                        return Err(c.ill());
                    }
                    for i in c.vstart..c.vl {
                        let v = if self.v.mbit(0, i) { b.get(&self.v, i) } else { self.v.get(c.vs2, i, sew) };
                        self.v.set(c.vd, i, sew, v);
                    }
                    let g = |r| c.group(r, sew);
                    let s1 = vv.then(|| g(c.vs1));
                    self.plan(
                        c,
                        OpClass::VecAlu,
                        g(c.vd),
                        [Some(g(c.vs2)), s1, None],
                        Self::scalar_reg(c),
                        Dst::Group(g(c.vd)),
                        None,
                    );
                    if let VPlan::Beats(bt) = &mut self.vplan {
                        bt.mask = true;
                        // v0 selects or carries: every element is written.
                        bt.keep_inactive = false;
                    }
                }
            }
            // vrgather / vrgatherei16 / slides.
            0b001100 => self.vrgather(c, b, sew)?,
            0b001110 if vv => self.vrgather(c, B::V(c.vs1, 16), 16)?,
            0b001110 | 0b001111 => {
                c.aligned(c.vd, sew)?;
                c.aligned(c.vs2, sew)?;
                c.v0_ok()?;
                let off = match b {
                    B::S(_) if c.f3 == 4 => self.x[c.vs1 as usize],
                    B::S(v) => v,
                    B::V(..) => unreachable!(),
                };
                let up = c.f6 == 0b001110;
                if up && overlaps(c.vd, c.regs(sew), c.vs2, c.regs(sew)) {
                    return Err(c.ill());
                }
                for i in c.vstart..c.vl {
                    if !c.vm && !self.v.mbit(0, i) {
                        continue;
                    }
                    if up {
                        if (i as u64) >= off {
                            let v = self.v.get(c.vs2, i - off as usize, sew);
                            self.v.set(c.vd, i, sew, v);
                        }
                    } else {
                        let j = (i as u64).checked_add(off).filter(|&j| j < c.vlmax as u64);
                        let v = j.map(|j| self.v.get(c.vs2, j as usize, sew)).unwrap_or(0);
                        self.v.set(c.vd, i, sew, v);
                    }
                }
                let g = |r| c.group(r, sew);
                self.plan(
                    c,
                    OpClass::VecPerm,
                    g(c.vd),
                    [Some(g(c.vs2)), None, None],
                    Self::scalar_reg(c),
                    Dst::Group(g(c.vd)),
                    Some(g(c.vs2)),
                );
                // vslideup leaves the elements below the offset unchanged.
                if let VPlan::Beats(bt) = &mut self.vplan {
                    bt.keep_inactive |= up && off > c.vstart as u64;
                }
            }
            // Widening integer reductions: vd[0] (2*SEW) = vs1[0] + sum(vs2).
            0b110000 | 0b110001 => {
                let w = 2 * sew;
                if w > 64 {
                    return Err(c.ill());
                }
                c.vstart0()?;
                c.aligned(c.vs2, sew)?;
                let signed = c.f6 == 0b110001;
                let mut acc = self.v.get(c.vs1, 0, w);
                for i in 0..c.vl {
                    if !c.vm && !self.v.mbit(0, i) {
                        continue;
                    }
                    let a = self.v.get(c.vs2, i, sew);
                    let a = if signed { sx(a, sew) as u64 } else { a };
                    acc = acc.wrapping_add(a);
                }
                if c.vl > 0 {
                    self.v.set(c.vd, 0, w, acc);
                }
                self.plan_reduction(c, OpClass::VecAlu, sew, w, false);
            }
            _ => return Err(Self::unsupported_vector(c.pc, c.raw)),
        }
        let _ = m;
        Ok(())
    }

    /// Checks for an instruction writing a mask from SEW-wide sources.
    fn mask_dst_ok(&self, c: &Ctx, vv: bool) -> SimResult<()> {
        let n = c.regs(c.sew);
        let ok = |s: u8| overlap_ok((c.vd, 1, 1), (s, n, c.sew), true);
        if !ok(c.vs2) || (vv && !ok(c.vs1)) {
            return Err(c.ill());
        }
        Ok(())
    }

    fn plan_mask_result(&mut self, c: &Ctx, eew: u32, vv: bool, class: OpClass) {
        let g = |r| c.group(r, eew);
        let s1 = vv.then(|| g(c.vs1));
        let dst = Dst::One(super::vuops::vreg(c.vd));
        self.plan(c, class, g(c.vs2), [Some(g(c.vs2)), s1, None], Self::scalar_reg(c), dst, None);
    }

    /// Reduction plan: beats over vs2 (SEW), vs1[0] and vd[0] at `deew`.
    fn plan_reduction(&mut self, c: &Ctx, class: OpClass, seew: u32, deew: u32, ordered: bool) {
        if c.vl == 0 {
            self.vplan = VPlan::Nop;
            return;
        }
        let drv = c.group(c.vs2, seew);
        self.vplan = VPlan::Beats(Beats {
            class,
            driver: drv,
            start: 0,
            end: c.vl as u32,
            srcs: [Some(drv), Some(Group::new(c.vs1, 1, deew)), None],
            whole: None,
            scalar: REG_NONE,
            mask: !c.vm,
            dst: Dst::One(super::vuops::vreg(c.vd)),
            chain: ordered,
            keep_inactive: false,
            keep_tail: false,
        });
    }

    fn vrgather(&mut self, c: &Ctx, b: B, ieew: u32) -> SimResult<()> {
        let sew = c.sew;
        c.aligned(c.vd, sew)?;
        c.aligned(c.vs2, sew)?;
        c.v0_ok()?;
        let n = c.regs(sew);
        if overlaps(c.vd, n, c.vs2, n) {
            return Err(c.ill());
        }
        let vv = matches!(b, B::V(..));
        if vv {
            c.aligned(c.vs1, ieew)?;
            if overlaps(c.vd, n, c.vs1, c.regs(ieew)) {
                return Err(c.ill());
            }
        }
        let scalar_idx = match b {
            B::S(_) if c.f3 == 4 => Some(self.x[c.vs1 as usize]),
            B::S(v) => Some(v),
            _ => None,
        };
        for i in c.vstart..c.vl {
            if !c.vm && !self.v.mbit(0, i) {
                continue;
            }
            let idx = scalar_idx.unwrap_or_else(|| b.get(&self.v, i));
            let v = if idx < c.vlmax as u64 { self.v.get(c.vs2, idx as usize, sew) } else { 0 };
            self.v.set(c.vd, i, sew, v);
        }
        let g = c.group(c.vd, sew);
        let s1 = vv.then(|| c.group(c.vs1, ieew));
        self.plan(
            c,
            OpClass::VecPerm,
            g,
            [s1, None, None],
            Self::scalar_reg(c),
            Dst::Group(g),
            Some(c.group(c.vs2, sew)),
        );
        Ok(())
    }

    /// vmv<nr>r.v: copy whole registers (independent of vtype and vl).
    fn vmv_nr(&mut self, raw: u32, pc: u64) -> SimResult<()> {
        let nr = ((raw >> 15) & 31) as usize + 1;
        let vd = ((raw >> 7) & 31) as usize;
        let vs2 = ((raw >> 20) & 31) as usize;
        if !matches!(nr, 1 | 2 | 4 | 8) || !vd.is_multiple_of(nr) || !vs2.is_multiple_of(nr) {
            return Err(SimError::IllegalInstruction { pc, raw: raw as u64 });
        }
        let vlenb = self.v.vlenb;
        let sew = self.v.vtype().map(|t| t.sew).unwrap_or(8) as usize;
        let start = (self.v.vstart as usize * sew / 8).min(nr * vlenb);
        let (d, s) = (vd * vlenb, vs2 * vlenb);
        self.v.regs.copy_within(s + start..s + nr * vlenb, d + start);
        self.v.vstart = 0;
        let g = |r: usize| Group::new(r as u8, nr as u8, 8);
        let evl = (nr * vlenb) as u32;
        self.vplan = if start as u32 >= evl {
            VPlan::Nop
        } else {
            VPlan::Beats(Beats {
                class: OpClass::VecAlu,
                driver: g(vd),
                start: start as u32,
                end: evl,
                srcs: [Some(g(vs2)), None, None],
                whole: None,
                scalar: REG_NONE,
                mask: false,
                dst: Dst::Group(g(vd)),
                chain: false,
                keep_inactive: false,
                keep_tail: false,
            })
        };
        Ok(())
    }

    // --------------------------------------------------------------- OPM

    fn opm(&mut self, c: &Ctx) -> SimResult<()> {
        let sew = c.sew;
        let vv = c.f3 == 2;
        let b = self.int_b(c, sew, false);
        let xrm = self.v.vxrm;
        match c.f6 {
            // Single-width reductions.
            0b000000..=0b000111 => {
                c.vstart0()?;
                c.aligned(c.vs2, sew)?;
                let mut acc = self.v.get(c.vs1, 0, sew);
                let f6 = c.f6;
                for i in 0..c.vl {
                    if !c.vm && !self.v.mbit(0, i) {
                        continue;
                    }
                    let a = self.v.get(c.vs2, i, sew);
                    acc = match f6 {
                        0 => acc.wrapping_add(a),
                        1 => acc & a,
                        2 => acc | a,
                        3 => acc ^ a,
                        4 => acc.min(a),
                        5 => {
                            if sx(a, sew) < sx(acc, sew) {
                                a
                            } else {
                                acc
                            }
                        }
                        6 => acc.max(a),
                        _ => {
                            if sx(a, sew) > sx(acc, sew) {
                                a
                            } else {
                                acc
                            }
                        }
                    };
                }
                if c.vl > 0 {
                    self.v.set(c.vd, 0, sew, acc);
                }
                self.plan_reduction(c, OpClass::VecAlu, sew, sew, false);
            }
            // Averaging add/subtract.
            0b001000..=0b001011 => {
                self.ew_setup(c, OpClass::VecAlu, vv)?;
                match c.f6 {
                    0b001000 => self.ew2(c, b, |a, b| round_u(a as u128 + b as u128, 1, xrm) as u64),
                    0b001001 => self.ew2(c, b, |a, b| round_s(sx(a, sew) as i128 + sx(b, sew) as i128, 1, xrm) as u64),
                    0b001010 => self.ew2(c, b, |a, b| round_s(a as i128 - b as i128, 1, xrm) as u64),
                    _ => self.ew2(c, b, |a, b| round_s(sx(a, sew) as i128 - sx(b, sew) as i128, 1, xrm) as u64),
                }
            }
            // vslide1up.vx / vslide1down.vx
            0b001110 | 0b001111 => {
                let x = self.x[c.vs1 as usize] & mask(sew);
                self.slide1(c, x, c.f6 == 0b001110)?;
            }
            // vmv.x.s / vcpop.m / vfirst.m ; vmv.s.x
            0b010000 => {
                if vv {
                    match c.vs1 {
                        0 => {
                            let v = sx(self.v.get(c.vs2, 0, sew), sew) as u64;
                            self.wr_x(c.vd, v);
                            self.vplan = VPlan::Single {
                                class: OpClass::VecPerm,
                                srcs: [super::vuops::vreg(c.vs2), REG_NONE, REG_NONE],
                                dst: xreg(c.vd),
                            };
                        }
                        _ => {
                            c.vstart0()?;
                            let first = c.vs1 == 0b10001;
                            let mut cnt = 0u64;
                            let mut pos: Option<usize> = None;
                            for i in 0..c.vl {
                                if (!c.vm && !self.v.mbit(0, i)) || !self.v.mbit(c.vs2, i) {
                                    continue;
                                }
                                cnt += 1;
                                pos.get_or_insert(i);
                            }
                            let r = if first { pos.map(|p| p as u64).unwrap_or(u64::MAX) } else { cnt };
                            self.wr_x(c.vd, r);
                            let mut srcs = [super::vuops::vreg(c.vs2), REG_NONE, REG_NONE];
                            if !c.vm {
                                srcs[1] = super::vuops::vreg(0);
                            }
                            self.vplan = VPlan::Single { class: OpClass::VecAlu, srcs, dst: xreg(c.vd) };
                        }
                    }
                } else {
                    // vmv.s.x
                    if c.vstart < c.vl {
                        let x = self.x[c.vs1 as usize];
                        self.v.set(c.vd, 0, sew, x);
                        self.vplan = VPlan::Single {
                            class: OpClass::VecPerm,
                            srcs: [xreg(c.vs1), REG_NONE, REG_NONE],
                            dst: super::vuops::vreg(c.vd),
                        };
                    } else {
                        self.vplan = VPlan::Nop;
                    }
                }
            }
            // vzext / vsext.
            0b010010 => {
                let (frac, signed) = match c.vs1 {
                    2 => (8, false),
                    3 => (8, true),
                    4 => (4, false),
                    5 => (4, true),
                    6 => (2, false),
                    _ => (2, true),
                };
                let seew = sew / frac;
                if seew < 8 {
                    return Err(c.ill());
                }
                c.aligned(c.vd, sew)?;
                c.aligned(c.vs2, seew)?;
                c.v0_ok()?;
                if !overlap_ok((c.vd, c.regs(sew), sew), (c.vs2, c.regs(seew), seew), c.emul(seew) >= 0) {
                    return Err(c.ill());
                }
                for i in c.vstart..c.vl {
                    if !c.vm && !self.v.mbit(0, i) {
                        continue;
                    }
                    let a = self.v.get(c.vs2, i, seew);
                    let r = if signed { sx(a, seew) as u64 } else { a };
                    self.v.set(c.vd, i, sew, r);
                }
                let g = c.group(c.vd, sew);
                self.plan(
                    c,
                    OpClass::VecAlu,
                    g,
                    [Some(c.group(c.vs2, seew)), None, None],
                    REG_NONE,
                    Dst::Group(g),
                    None,
                );
            }
            // vmsbf / vmsof / vmsif / viota / vid
            0b010100 => self.vmunary(c)?,
            // vcompress.vm
            0b010111 => {
                c.vstart0()?;
                c.aligned(c.vd, sew)?;
                c.aligned(c.vs2, sew)?;
                let n = c.regs(sew);
                if overlaps(c.vd, n, c.vs2, n) || overlaps(c.vd, n, c.vs1, 1) {
                    return Err(c.ill());
                }
                let mut k = 0;
                for i in 0..c.vl {
                    if self.v.mbit(c.vs1, i) {
                        let v = self.v.get(c.vs2, i, sew);
                        self.v.set(c.vd, k, sew, v);
                        k += 1;
                    }
                }
                let g = c.group(c.vd, sew);
                let m1 = Group::new(c.vs1, 1, 1);
                self.plan(
                    c,
                    OpClass::VecPerm,
                    g,
                    [Some(m1), None, None],
                    REG_NONE,
                    Dst::Group(g),
                    Some(c.group(c.vs2, sew)),
                );
            }
            // Mask logical operations (vl bits).
            0b011000..=0b011111 => {
                let f6 = c.f6;
                for i in c.vstart..c.vl {
                    let a = self.v.mbit(c.vs2, i);
                    let bb = self.v.mbit(c.vs1, i);
                    let r = match f6 {
                        0b011000 => a & !bb,
                        0b011001 => a & bb,
                        0b011010 => a | bb,
                        0b011011 => a ^ bb,
                        0b011100 => a | !bb,
                        0b011101 => !(a & bb),
                        0b011110 => !(a | bb),
                        _ => !(a ^ bb),
                    };
                    self.v.set_mbit(c.vd, i, r);
                }
                let m = |r| Group::new(r, 1, 1);
                self.plan(
                    c,
                    OpClass::VecAlu,
                    m(c.vd),
                    [Some(m(c.vs2)), Some(m(c.vs1)), None],
                    REG_NONE,
                    Dst::One(super::vuops::vreg(c.vd)),
                    None,
                );
            }
            // Divide.
            0b100000..=0b100011 => {
                self.ew_setup(c, OpClass::VecDiv, vv)?;
                match c.f6 {
                    0b100000 => self.ew2(c, b, |a, b| a.checked_div(b).unwrap_or(mask(sew))),
                    0b100001 => self.ew2(c, b, |a, b| {
                        let (x, y) = (sx(a, sew), sx(b, sew));
                        if y == 0 {
                            mask(sew)
                        } else if y == -1 {
                            x.wrapping_neg() as u64
                        } else {
                            (x / y) as u64
                        }
                    }),
                    0b100010 => self.ew2(c, b, |a, b| if b == 0 { a } else { a % b }),
                    _ => self.ew2(c, b, |a, b| {
                        let (x, y) = (sx(a, sew), sx(b, sew));
                        if y == 0 {
                            a
                        } else if y == -1 {
                            0
                        } else {
                            (x % y) as u64
                        }
                    }),
                }
            }
            // Multiply.
            0b100100..=0b100111 => {
                self.ew_setup(c, OpClass::VecMul, vv)?;
                match c.f6 {
                    0b100100 => self.ew2(c, b, |a, b| ((a as u128 * b as u128) >> sew) as u64),
                    0b100101 => self.ew2(c, b, |a, b| a.wrapping_mul(b)),
                    0b100110 => self.ew2(c, b, |a, b| ((sx(a, sew) as i128 * b as i128) >> sew) as u64),
                    _ => self.ew2(c, b, |a, b| ((sx(a, sew) as i128 * sx(b, sew) as i128) >> sew) as u64),
                }
            }
            // Multiply-add: vmadd, vnmsub, vmacc, vnmsac.
            0b101001 | 0b101011 | 0b101101 | 0b101111 => {
                self.ew_setup(c, OpClass::VecMul, vv)?;
                if let VPlan::Beats(bt) = &mut self.vplan {
                    bt.srcs[2] = Some(c.group(c.vd, sew));
                }
                let f6 = c.f6;
                for i in c.vstart..c.vl {
                    if !c.vm && !self.v.mbit(0, i) {
                        continue;
                    }
                    let s2 = self.v.get(c.vs2, i, sew);
                    let s1 = b.get(&self.v, i);
                    let d = self.v.get(c.vd, i, sew);
                    let r = match f6 {
                        0b101001 => s1.wrapping_mul(d).wrapping_add(s2),
                        0b101011 => s2.wrapping_sub(s1.wrapping_mul(d)),
                        0b101101 => s1.wrapping_mul(s2).wrapping_add(d),
                        _ => d.wrapping_sub(s1.wrapping_mul(s2)),
                    };
                    self.v.set(c.vd, i, sew, r);
                }
            }
            // Widening add/subtract/multiply/multiply-add.
            0b110000..=0b111111 => self.widening_int(c, b)?,
            _ => return Err(Self::unsupported_vector(c.pc, c.raw)),
        }
        Ok(())
    }

    fn wr_x(&mut self, rd: u8, v: u64) {
        if rd != 0 {
            self.x[rd as usize] = v;
        }
    }

    /// vslide1up / vslide1down (and the FP forms) with scalar `x`.
    fn slide1(&mut self, c: &Ctx, x: u64, up: bool) -> SimResult<()> {
        let sew = c.sew;
        c.aligned(c.vd, sew)?;
        c.aligned(c.vs2, sew)?;
        c.v0_ok()?;
        if up && overlaps(c.vd, c.regs(sew), c.vs2, c.regs(sew)) {
            return Err(c.ill());
        }
        for i in c.vstart..c.vl {
            if !c.vm && !self.v.mbit(0, i) {
                continue;
            }
            let v = if up {
                if i == 0 {
                    x
                } else {
                    self.v.get(c.vs2, i - 1, sew)
                }
            } else if i + 1 == c.vl {
                x
            } else {
                self.v.get(c.vs2, i + 1, sew)
            };
            self.v.set(c.vd, i, sew, v);
        }
        let g = |r| c.group(r, sew);
        self.plan(
            c,
            OpClass::VecPerm,
            g(c.vd),
            [Some(g(c.vs2)), None, None],
            Self::scalar_reg(c),
            Dst::Group(g(c.vd)),
            None,
        );
        Ok(())
    }

    /// vmsbf.m, vmsof.m, vmsif.m, viota.m, vid.v.
    fn vmunary(&mut self, c: &Ctx) -> SimResult<()> {
        let sew = c.sew;
        match c.vs1 {
            0b10001 => {
                // vid.v
                c.aligned(c.vd, sew)?;
                c.v0_ok()?;
                for i in c.vstart..c.vl {
                    if c.vm || self.v.mbit(0, i) {
                        self.v.set(c.vd, i, sew, i as u64);
                    }
                }
                let g = c.group(c.vd, sew);
                self.plan(c, OpClass::VecAlu, g, [None, None, None], REG_NONE, Dst::Group(g), None);
            }
            0b10000 => {
                // viota.m
                c.vstart0()?;
                c.aligned(c.vd, sew)?;
                c.v0_ok()?;
                let n = c.regs(sew);
                if overlaps(c.vd, n, c.vs2, 1) || (!c.vm && overlaps(c.vd, n, 0, 1)) {
                    return Err(c.ill());
                }
                let mut cnt = 0u64;
                for i in 0..c.vl {
                    if !c.vm && !self.v.mbit(0, i) {
                        continue;
                    }
                    self.v.set(c.vd, i, sew, cnt);
                    if self.v.mbit(c.vs2, i) {
                        cnt += 1;
                    }
                }
                let g = c.group(c.vd, sew);
                self.plan(
                    c,
                    OpClass::VecAlu,
                    g,
                    [None, None, None],
                    REG_NONE,
                    Dst::Group(g),
                    Some(Group::new(c.vs2, 1, 1)),
                );
            }
            _ => {
                // vmsbf (1), vmsof (2), vmsif (3)
                c.vstart0()?;
                if c.vd == c.vs2 || (!c.vm && c.vd == 0) {
                    return Err(c.ill());
                }
                let mut found = false;
                for i in 0..c.vl {
                    if !c.vm && !self.v.mbit(0, i) {
                        continue;
                    }
                    let bit = self.v.mbit(c.vs2, i);
                    let r = match c.vs1 {
                        1 => !found && !bit,
                        2 => !found && bit,
                        _ => !found,
                    };
                    if bit {
                        found = true;
                    }
                    self.v.set_mbit(c.vd, i, r);
                }
                let m = Group::new(c.vs2, 1, 1);
                self.plan(
                    c,
                    OpClass::VecAlu,
                    Group::new(c.vd, 1, 1),
                    [Some(m), None, None],
                    REG_NONE,
                    Dst::One(super::vuops::vreg(c.vd)),
                    None,
                );
            }
        }
        Ok(())
    }

    /// OPM widening integer instructions (f6 0b110000..=0b111111).
    fn widening_int(&mut self, c: &Ctx, b: B) -> SimResult<()> {
        let sew = c.sew;
        let w = 2 * sew;
        if w > 64 {
            return Err(c.ill());
        }
        let vv = c.f3 == 2;
        let f6 = c.f6;
        // .w forms: vs2 is already 2*SEW.
        let wide_a = matches!(f6, 0b110100..=0b110111);
        let madd = f6 >= 0b111100;
        if matches!(f6, 0b111001) || (f6 == 0b111110 && vv) {
            return Err(c.ill());
        }
        let aeew = if wide_a { w } else { sew };
        c.aligned(c.vd, w)?;
        c.aligned(c.vs2, aeew)?;
        if vv {
            c.aligned(c.vs1, sew)?;
        }
        c.v0_ok()?;
        let dg = (c.vd, c.regs(w), w);
        let src_ok = |s: u8, eew: u32| overlap_ok(dg, (s, c.regs(eew), eew), c.emul(eew) >= 0);
        if !src_ok(c.vs2, aeew) || (vv && !src_ok(c.vs1, sew)) {
            return Err(c.ill());
        }
        let zx = |v: u64| v as u128;
        let sxw = |v: u64| sx(v, sew) as i128 as u128;
        for i in c.vstart..c.vl {
            if !c.vm && !self.v.mbit(0, i) {
                continue;
            }
            let a = self.v.get(c.vs2, i, aeew);
            let bb = b.get(&self.v, i);
            let r: u128 = match f6 {
                0b110000 => zx(a).wrapping_add(zx(bb)),
                0b110001 => sxw(a).wrapping_add(sxw(bb)),
                0b110010 => zx(a).wrapping_sub(zx(bb)),
                0b110011 => sxw(a).wrapping_sub(sxw(bb)),
                0b110100 => zx(a).wrapping_add(zx(bb)),
                0b110101 => (sx(a, w) as i128 as u128).wrapping_add(sxw(bb)),
                0b110110 => zx(a).wrapping_sub(zx(bb)),
                0b110111 => (sx(a, w) as i128 as u128).wrapping_sub(sxw(bb)),
                0b111000 => zx(a).wrapping_mul(zx(bb)),
                0b111010 => sxw(a).wrapping_mul(zx(bb)),
                0b111011 => sxw(a).wrapping_mul(sxw(bb)),
                _ => {
                    let d = self.v.get(c.vd, i, w) as u128;
                    // vs1/rs1 is `bb`, vs2 is `a`.
                    let p = match f6 {
                        0b111100 => zx(bb).wrapping_mul(zx(a)),
                        0b111101 => sxw(bb).wrapping_mul(sxw(a)),
                        0b111110 => zx(bb).wrapping_mul(sxw(a)),
                        _ => sxw(bb).wrapping_mul(zx(a)),
                    };
                    d.wrapping_add(p)
                }
            };
            self.v.set(c.vd, i, w, r as u64);
        }
        let class = if f6 >= 0b111000 { OpClass::VecMul } else { OpClass::VecAlu };
        let dgr = c.group(c.vd, w);
        let s1 = vv.then(|| c.group(c.vs1, sew));
        let s3 = madd.then_some(dgr);
        self.plan(c, class, dgr, [Some(c.group(c.vs2, aeew)), s1, s3], Self::scalar_reg(c), Dst::Group(dgr), None);
        Ok(())
    }

    // --------------------------------------------------------------- OPF

    /// The dynamic rounding mode, or an illegal-instruction error if frm
    /// holds a reserved value.
    fn vrm(&self, c: &Ctx) -> SimResult<u8> {
        let rm = ((self.fcsr >> 5) & 7) as u8;
        if rm > 4 {
            return Err(c.ill());
        }
        Ok(rm)
    }

    fn opf(&mut self, c: &Ctx) -> SimResult<()> {
        let sew = c.sew;
        let vv = c.f3 == 1;
        let f6 = c.f6;
        let fmt = Fmt::of_sew(sew);
        // Widening/narrowing conversions are checked separately.
        let need_fp = !matches!(f6, 0b010010) && !matches!(f6, 0b010000 if vv);
        let Some(fmt) = fmt.or(if need_fp { None } else { Some(Fmt::S) }) else { return Err(c.ill()) };
        let b = if vv { B::V(c.vs1, sew) } else { B::S(self.fp_scalar(c.vs1, sew)) };
        let mut flags = 0u32;
        match f6 {
            // Same-width arithmetic.
            0b000000 | 0b000010 | 0b100000 | 0b100001 | 0b100100 | 0b100111 => {
                self.ew_setup(
                    c,
                    if (0b100000..0b100100).contains(&f6) { OpClass::VecDiv } else { OpClass::VecFp },
                    vv,
                )?;
                let rm = self.vrm(c)?;
                let op = |a: u64, b: u64, fl: &mut u32| -> u64 {
                    let sn = fpu::is_snan_bits(a, fmt) || fpu::is_snan_bits(b, fmt);
                    let (x, y) = (fpu::to_f64(a, fmt), fpu::to_f64(b, fmt));
                    let (r, f) = match f6 {
                        0b000000 => fpu::add(x, y, sn, fmt, rm),
                        0b000010 => fpu::add(x, -y, sn, fmt, rm),
                        0b100000 => fpu::div(x, y, sn, fmt, rm),
                        0b100001 => fpu::div(y, x, sn, fmt, rm),
                        0b100100 => fpu::mul(x, y, sn, fmt, rm),
                        _ => fpu::add(y, -x, sn, fmt, rm),
                    };
                    *fl |= f;
                    r
                };
                self.ew2(c, b, |a, b| op(a, b, &mut flags));
            }
            // Min/max and sign injection.
            0b000100 | 0b000110 | 0b001000..=0b001010 => {
                self.ew_setup(c, OpClass::VecFp, vv)?;
                let sb = fmt.sign_bit();
                match f6 {
                    0b000100 | 0b000110 => self.ew2(c, b, |a, b| {
                        let (r, f) = fpu::minmax_bits(a, b, fmt, f6 == 0b000110);
                        flags |= f;
                        r
                    }),
                    0b001000 => self.ew2(c, b, |a, b| (a & !sb) | (b & sb)),
                    0b001001 => self.ew2(c, b, |a, b| (a & !sb) | (!b & sb)),
                    _ => self.ew2(c, b, |a, b| a ^ (b & sb)),
                }
            }
            // Reductions.
            0b000001 | 0b000011 | 0b000101 | 0b000111 if vv => {
                c.vstart0()?;
                c.aligned(c.vs2, sew)?;
                let rm = if f6 & 0b100 == 0 { self.vrm(c)? } else { 0 };
                let mut acc = self.v.get(c.vs1, 0, sew);
                for i in 0..c.vl {
                    if !c.vm && !self.v.mbit(0, i) {
                        continue;
                    }
                    let a = self.v.get(c.vs2, i, sew);
                    let (r, f) = if f6 & 0b100 == 0 {
                        let sn = fpu::is_snan_bits(a, fmt) || fpu::is_snan_bits(acc, fmt);
                        fpu::add(fpu::to_f64(acc, fmt), fpu::to_f64(a, fmt), sn, fmt, rm)
                    } else {
                        fpu::minmax_bits(acc, a, fmt, f6 == 0b000111)
                    };
                    flags |= f;
                    acc = r;
                }
                if c.vl > 0 {
                    self.v.set(c.vd, 0, sew, acc);
                }
                self.plan_reduction(c, OpClass::VecFp, sew, sew, f6 == 0b000011);
            }
            // vfslide1up / vfslide1down
            0b001110 | 0b001111 if !vv => {
                let x = self.fp_scalar(c.vs1, sew);
                self.slide1(c, x, f6 == 0b001110)?;
            }
            // vfmv.f.s / vfmv.s.f
            0b010000 => {
                if vv {
                    let Some(fmt) = Fmt::of_sew(sew) else { return Err(c.ill()) };
                    let e = self.v.get(c.vs2, 0, sew);
                    self.f[c.vd as usize] = match fmt {
                        Fmt::D => e,
                        _ => e | !mask(sew),
                    };
                    self.vplan = VPlan::Single {
                        class: OpClass::VecPerm,
                        srcs: [super::vuops::vreg(c.vs2), REG_NONE, REG_NONE],
                        dst: FREG_BASE + c.vd as ArchReg,
                    };
                } else if c.vstart < c.vl {
                    let x = self.fp_scalar(c.vs1, sew);
                    self.v.set(c.vd, 0, sew, x);
                    self.vplan = VPlan::Single {
                        class: OpClass::VecPerm,
                        srcs: [FREG_BASE + c.vs1 as ArchReg, REG_NONE, REG_NONE],
                        dst: super::vuops::vreg(c.vd),
                    };
                } else {
                    self.vplan = VPlan::Nop;
                }
            }
            0b010010 => self.fcvt(c, &mut flags)?,
            // vfsqrt / vfrsqrt7 / vfrec7 / vfclass
            0b010011 => {
                c.aligned(c.vd, sew)?;
                c.aligned(c.vs2, sew)?;
                c.v0_ok()?;
                match c.vs1 {
                    0 => {
                        let rm = self.vrm(c)?;
                        self.ew2(c, B::S(0), |a, _| {
                            let (r, f) = fpu::sqrt(fpu::to_f64(a, fmt), fpu::is_snan_bits(a, fmt), fmt, rm);
                            flags |= f;
                            r
                        });
                        let g = c.group(c.vd, sew);
                        self.plan(
                            c,
                            OpClass::VecDiv,
                            g,
                            [Some(c.group(c.vs2, sew)), None, None],
                            REG_NONE,
                            Dst::Group(g),
                            None,
                        );
                    }
                    0b10000 => {
                        self.ew2(c, B::S(0), |a, _| fpu::fclass_bits(a, fmt));
                        let g = c.group(c.vd, sew);
                        self.plan(
                            c,
                            OpClass::VecFp,
                            g,
                            [Some(c.group(c.vs2, sew)), None, None],
                            REG_NONE,
                            Dst::Group(g),
                            None,
                        );
                    }
                    _ => return Err(Self::unsupported_vector(c.pc, c.raw)),
                }
            }
            // vfmerge.vfm / vfmv.v.f
            0b010111 if !vv => {
                c.aligned(c.vd, sew)?;
                let x = self.fp_scalar(c.vs1, sew);
                if c.vm {
                    for i in c.vstart..c.vl {
                        self.v.set(c.vd, i, sew, x);
                    }
                    let g = c.group(c.vd, sew);
                    self.plan(c, OpClass::VecAlu, g, [None, None, None], Self::scalar_reg(c), Dst::Group(g), None);
                } else {
                    c.aligned(c.vs2, sew)?;
                    if c.vd == 0 {
                        return Err(c.ill());
                    }
                    for i in c.vstart..c.vl {
                        let v = if self.v.mbit(0, i) { x } else { self.v.get(c.vs2, i, sew) };
                        self.v.set(c.vd, i, sew, v);
                    }
                    let g = |r| c.group(r, sew);
                    self.plan(
                        c,
                        OpClass::VecAlu,
                        g(c.vd),
                        [Some(g(c.vs2)), None, None],
                        Self::scalar_reg(c),
                        Dst::Group(g(c.vd)),
                        None,
                    );
                    if let VPlan::Beats(bt) = &mut self.vplan {
                        bt.mask = true;
                        // v0 selects or carries: every element is written.
                        bt.keep_inactive = false;
                    }
                }
            }
            // Compares.
            0b011000 | 0b011001 | 0b011011 | 0b011100 | 0b011101 | 0b011111 => {
                c.aligned(c.vs2, sew)?;
                if vv {
                    c.aligned(c.vs1, sew)?;
                }
                self.mask_dst_ok(c, vv)?;
                let cmp = |a: u64, b: u64, fl: &mut u32| -> bool {
                    let (r, f) = match f6 {
                        0b011000 => fpu::compare_bits(a, b, fmt, Cmp::Eq),
                        0b011001 => fpu::compare_bits(a, b, fmt, Cmp::Le),
                        0b011011 => fpu::compare_bits(a, b, fmt, Cmp::Lt),
                        0b011100 => {
                            let (r, f) = fpu::compare_bits(a, b, fmt, Cmp::Eq);
                            (!r, f)
                        }
                        0b011101 => fpu::compare_bits(b, a, fmt, Cmp::Lt),
                        _ => fpu::compare_bits(b, a, fmt, Cmp::Le),
                    };
                    *fl |= f;
                    r
                };
                let fl = std::cell::Cell::new(0u32);
                self.ew_mask(c, b, false, |a, b, _| {
                    let mut f = fl.get();
                    let r = cmp(a, b, &mut f);
                    fl.set(f);
                    r
                });
                flags |= fl.get();
                self.plan_mask_result(c, sew, vv, OpClass::VecFp);
            }
            // Fused multiply-add family.
            0b101000..=0b101111 => {
                self.ew_setup(c, OpClass::VecFp, vv)?;
                if let VPlan::Beats(bt) = &mut self.vplan {
                    bt.srcs[2] = Some(c.group(c.vd, sew));
                }
                let rm = self.vrm(c)?;
                for i in c.vstart..c.vl {
                    if !c.vm && !self.v.mbit(0, i) {
                        continue;
                    }
                    let s2 = self.v.get(c.vs2, i, sew);
                    let s1 = b.get(&self.v, i);
                    let d = self.v.get(c.vd, i, sew);
                    let (r, f) = fma_op(f6, s1, s2, d, fmt, fmt, rm);
                    flags |= f;
                    self.v.set(c.vd, i, sew, r);
                }
            }
            // Widening FP.
            0b110000 | 0b110010 | 0b110100 | 0b110110 | 0b111000 | 0b111100..=0b111111 => {
                self.widening_fp(c, b, &mut flags)?;
            }
            // Widening reductions.
            0b110001 | 0b110011 if vv => {
                let w = 2 * sew;
                let Some(wf) = Fmt::of_sew(w) else { return Err(c.ill()) };
                c.vstart0()?;
                c.aligned(c.vs2, sew)?;
                let rm = self.vrm(c)?;
                let mut acc = self.v.get(c.vs1, 0, w);
                for i in 0..c.vl {
                    if !c.vm && !self.v.mbit(0, i) {
                        continue;
                    }
                    let a = self.v.get(c.vs2, i, sew);
                    let sn = fpu::is_snan_bits(a, fmt) || fpu::is_snan_bits(acc, wf);
                    let (r, f) = fpu::add(fpu::to_f64(acc, wf), fpu::to_f64(a, fmt), sn, wf, rm);
                    flags |= f;
                    acc = r;
                }
                if c.vl > 0 {
                    self.v.set(c.vd, 0, w, acc);
                }
                self.plan_reduction(c, OpClass::VecFp, sew, w, f6 == 0b110011);
            }
            _ => return Err(Self::unsupported_vector(c.pc, c.raw)),
        }
        self.fcsr |= flags;
        Ok(())
    }

    /// Widening FP add/sub/mul/multiply-add (.vv/.vf and .wv/.wf).
    fn widening_fp(&mut self, c: &Ctx, b: B, flags: &mut u32) -> SimResult<()> {
        let sew = c.sew;
        let w = 2 * sew;
        let (Some(nf), Some(wf)) = (Fmt::of_sew(sew), Fmt::of_sew(w)) else { return Err(c.ill()) };
        let vv = c.f3 == 1;
        let f6 = c.f6;
        let wide_a = matches!(f6, 0b110100 | 0b110110);
        let madd = f6 >= 0b111100;
        let aeew = if wide_a { w } else { sew };
        c.aligned(c.vd, w)?;
        c.aligned(c.vs2, aeew)?;
        if vv {
            c.aligned(c.vs1, sew)?;
        }
        c.v0_ok()?;
        let dg = (c.vd, c.regs(w), w);
        let src_ok = |s: u8, eew: u32| overlap_ok(dg, (s, c.regs(eew), eew), c.emul(eew) >= 0);
        if !src_ok(c.vs2, aeew) || (vv && !src_ok(c.vs1, sew)) {
            return Err(c.ill());
        }
        let rm = self.vrm(c)?;
        let afmt = if wide_a { wf } else { nf };
        for i in c.vstart..c.vl {
            if !c.vm && !self.v.mbit(0, i) {
                continue;
            }
            let a = self.v.get(c.vs2, i, aeew);
            let bb = b.get(&self.v, i);
            let (r, f) = if madd {
                let d = self.v.get(c.vd, i, w);
                // Fused: the narrow product is exact at 2*SEW.
                fma_op(f6 - 0b111100 + 0b101100, bb, a, d, nf, wf, rm)
            } else {
                let sn = fpu::is_snan_bits(a, afmt) || fpu::is_snan_bits(bb, nf);
                let (x, y) = (fpu::to_f64(a, afmt), fpu::to_f64(bb, nf));
                match f6 {
                    0b110000 | 0b110100 => fpu::add(x, y, sn, wf, rm),
                    0b110010 | 0b110110 => fpu::add(x, -y, sn, wf, rm),
                    _ => fpu::mul(x, y, sn, wf, rm),
                }
            };
            *flags |= f;
            self.v.set(c.vd, i, w, r);
        }
        let class = OpClass::VecFp;
        let dgr = c.group(c.vd, w);
        let s1 = vv.then(|| c.group(c.vs1, sew));
        let s3 = madd.then_some(dgr);
        self.plan(c, class, dgr, [Some(c.group(c.vs2, aeew)), s1, s3], Self::scalar_reg(c), Dst::Group(dgr), None);
        Ok(())
    }

    /// VFUNARY0: single-width, widening and narrowing conversions.
    fn fcvt(&mut self, c: &Ctx, flags: &mut u32) -> SimResult<()> {
        let sew = c.sew;
        let op = c.vs1;
        // (source EEW, dest EEW)
        let (seew, deew) = match op >> 3 {
            0 => (sew, sew),
            1 => (sew, 2 * sew),
            _ => (2 * sew, sew),
        };
        if seew > 64 || deew > 64 {
            return Err(c.ill());
        }
        let k = op & 7;
        // Which side is floating point: f->x (0,1,6,7), x->f (2,3), f->f (4,5).
        let (src_fp, dst_fp) = match k {
            0 | 1 | 6 | 7 => (true, false),
            2 | 3 => (false, true),
            _ => (true, true),
        };
        if (op >> 3 == 0 && (4..6).contains(&k)) || (op >> 3 == 1 && k == 5) {
            return Err(c.ill());
        }
        let sf = Fmt::of_sew(seew);
        let df = Fmt::of_sew(deew);
        if (src_fp && sf.is_none()) || (dst_fp && df.is_none()) {
            return Err(c.ill());
        }
        c.aligned(c.vd, deew)?;
        c.aligned(c.vs2, seew)?;
        c.v0_ok()?;
        if !overlap_ok((c.vd, c.regs(deew), deew), (c.vs2, c.regs(seew), seew), c.emul(seew) >= 0) {
            return Err(c.ill());
        }
        let rm = match k {
            6 | 7 => 1,
            4 if op >> 3 == 1 => 0, // widening f->f is exact
            _ => self.vrm(c)?,
        };
        for i in c.vstart..c.vl {
            if !c.vm && !self.v.mbit(0, i) {
                continue;
            }
            let a = self.v.get(c.vs2, i, seew);
            let (r, f) = match k {
                0 | 1 | 6 | 7 => {
                    let sfm = sf.unwrap();
                    fpu::to_int_w(fpu::to_f64(a, sfm), rm, k & 1 == 1, deew)
                }
                2 | 3 => {
                    let v = if k == 3 { sx(a, seew) as i128 } else { a as i128 };
                    fpu::from_int(v, df.unwrap(), rm)
                }
                _ => {
                    let (sfm, dfm) = (sf.unwrap(), df.unwrap());
                    let x = fpu::to_f64(a, sfm);
                    let sn = fpu::is_snan_bits(a, sfm);
                    if op >> 3 == 1 {
                        // Widening: exact; NaNs become canonical.
                        if fpu::is_nan_bits(a, sfm) {
                            (dfm.cnan(), if sn { FLAG_NV } else { 0 })
                        } else {
                            fpu::narrow_to(x, false, dfm, 0)
                        }
                    } else if k == 5 {
                        fpu::narrow_odd(x, sn, dfm)
                    } else {
                        fpu::narrow_to(x, sn, dfm, rm)
                    }
                }
            };
            *flags |= f;
            self.v.set(c.vd, i, deew, r & mask(deew));
        }
        let drv = if deew >= seew { c.group(c.vd, deew) } else { c.group(c.vs2, seew) };
        self.plan(
            c,
            OpClass::VecFp,
            drv,
            [Some(c.group(c.vs2, seew)), None, None],
            REG_NONE,
            Dst::Group(c.group(c.vd, deew)),
            None,
        );
        Ok(())
    }
}

/// FP fused multiply-add family (f6 0b101000..=0b101111) on bits: `s1`
/// (vs1 or f[rs1]), `s2` (vs2), `d` (vd). Operands in `nf`, result in `rf`
/// (wider for the widening forms, whose product is exact).
fn fma_op(f6: u32, s1: u64, s2: u64, d: u64, nf: Fmt, rf: Fmt, rm: u8) -> (u64, u32) {
    let sn = fpu::is_snan_bits(s1, nf) || fpu::is_snan_bits(s2, nf);
    let (x1, x2) = (fpu::to_f64(s1, nf), fpu::to_f64(s2, nf));
    let (dd, sd) = (fpu::to_f64(d, rf), fpu::is_snan_bits(d, rf));
    let sn = sn || sd;
    match f6 {
        // vfmadd: +(vs1*vd)+vs2 ; vfnmadd: -(vs1*vd)-vs2 ; vfmsub: +(vs1*vd)-vs2 ; vfnmsub: -(vs1*vd)+vs2
        0b101000 => fpu::fma(x1, dd, x2, sn, rf, rm),
        0b101001 => fpu::fma(-x1, dd, -x2, sn, rf, rm),
        0b101010 => fpu::fma(x1, dd, -x2, sn, rf, rm),
        0b101011 => fpu::fma(-x1, dd, x2, sn, rf, rm),
        // vfmacc: +(vs1*vs2)+vd ; vfnmacc: -(vs1*vs2)-vd ; vfmsac: +(vs1*vs2)-vd ; vfnmsac: -(vs1*vs2)+vd
        0b101100 => fpu::fma(x1, x2, dd, sn, rf, rm),
        0b101101 => fpu::fma(-x1, x2, -dd, sn, rf, rm),
        0b101110 => fpu::fma(x1, x2, -dd, sn, rf, rm),
        _ => fpu::fma(-x1, x2, dd, sn, rf, rm),
    }
}
