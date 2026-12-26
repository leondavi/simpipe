//! RISC-V "V" vector extension 1.0: architectural state, configuration
//! (`vsetvli`, `vsetivli`, `vsetvl`), vector CSRs, loads and stores. The
//! arithmetic instructions are in `valu.rs`, their micro-ops in `vuops.rs`.
//!
//! VLEN is configurable (`vector.vlen`, 128 to 1024 bits; default 128) and
//! ELEN is 64. Every SEW and LMUL (including fractional LMUL) is supported,
//! with vstart. Agnostic tail and mask elements are left undisturbed, which
//! the specification allows. Half-precision vector arithmetic (Zvfh) uses
//! the same exact rounding as the scalar Zfh instructions.
//!
//! The vector registers live in the same frontend struct as the integer and
//! FP registers ([`RiscvFrontend::v`]), so a snapshot of the frontend covers
//! the whole architectural state.

use super::decode::Inst;
use super::vtable::{Vm, VOPS};
use super::vuops::{Mem, VAccess, VPlan, NA};
use super::RiscvFrontend;
use crate::types::*;

/// Unified-arch-register index of vector register v0 (v0..v31 at 64..95).
pub const VREG_BASE: ArchReg = 64;
/// Default VLEN in bits.
pub const DEFAULT_VLEN: u32 = 128;
/// vtype.vill (XLEN-1).
pub const VILL: u64 = 1 << 63;

/// Vector CSR numbers.
pub mod csr {
    pub const VSTART: u16 = 0x008;
    pub const VXSAT: u16 = 0x009;
    pub const VXRM: u16 = 0x00a;
    pub const VCSR: u16 = 0x00f;
    pub const VL: u16 = 0xc20;
    pub const VTYPE: u16 = 0xc21;
    pub const VLENB: u16 = 0xc22;
}

/// Vector architectural state.
#[derive(Clone, Debug)]
pub struct VState {
    /// VLEN / 8.
    pub vlenb: usize,
    /// v0..v31, `vlenb` bytes each, little-endian element order.
    pub regs: Vec<u8>,
    pub vl: u64,
    pub vtype: u64,
    pub vstart: u64,
    pub vxrm: u8,
    pub vxsat: bool,
}

/// Decoded (legal) vtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VType {
    pub sew: u32,
    /// log2(LMUL), -3..=3.
    pub lmul: i32,
}

impl VType {
    /// Decode a vtype value; `None` if vill is set or the setting is
    /// reserved or unsupported (SEW > ELEN, LMUL < SEW/ELEN).
    pub fn decode(vtype: u64) -> Option<VType> {
        if vtype >> 8 != 0 {
            return None;
        }
        let vlmul = (vtype & 7) as i32;
        let vsew = ((vtype >> 3) & 7) as i32;
        if vlmul == 4 || vsew > 3 {
            return None;
        }
        let lmul = if vlmul < 4 { vlmul } else { vlmul - 8 };
        // ELEN = 64: LMUL >= SEW / 64.
        if lmul < vsew + 3 - 6 {
            return None;
        }
        Some(VType { sew: 8 << vsew, lmul })
    }
    /// Elements per register group for VLEN/8 = `vlenb`.
    pub fn vlmax(&self, vlenb: usize) -> usize {
        (((vlenb * 8) << (self.lmul + 3) as u32) / self.sew as usize) >> 3
    }
    /// Registers in a group of `eew`-bit elements at this SEW/LMUL (EMUL),
    /// as log2 (may be negative). `None` if EMUL is outside 1/8..8.
    pub fn emul(&self, eew: u32) -> Option<i32> {
        let e = self.lmul + eew.trailing_zeros() as i32 - self.sew.trailing_zeros() as i32;
        (-3..=3).contains(&e).then_some(e)
    }
}

/// Registers occupied by a group with log2(EMUL) `e`.
#[inline]
pub fn nregs(e: i32) -> u8 {
    if e <= 0 {
        1
    } else {
        1 << e
    }
}

impl VState {
    pub fn new(vlen: u32) -> Self {
        let vlenb = (vlen / 8) as usize;
        // Reset state: vtype.vill set, vl = 0 (as at process start).
        VState { vlenb, regs: vec![0; 32 * vlenb], vl: 0, vtype: VILL, vstart: 0, vxrm: 0, vxsat: false }
    }

    #[inline]
    fn off(&self, reg: u8, i: usize, eew: u32) -> usize {
        reg as usize * self.vlenb + i * (eew as usize / 8)
    }

    /// Element `i` of the group starting at `reg` (zero-extended).
    #[inline]
    pub fn get(&self, reg: u8, i: usize, eew: u32) -> u64 {
        let o = self.off(reg, i, eew);
        let r = &self.regs;
        match eew {
            8 => r[o] as u64,
            16 => u16::from_le_bytes([r[o], r[o + 1]]) as u64,
            32 => u32::from_le_bytes([r[o], r[o + 1], r[o + 2], r[o + 3]]) as u64,
            _ => u64::from_le_bytes(r[o..o + 8].try_into().unwrap()),
        }
    }

    #[inline]
    pub fn set(&mut self, reg: u8, i: usize, eew: u32, v: u64) {
        let o = self.off(reg, i, eew);
        let n = eew as usize / 8;
        self.regs[o..o + n].copy_from_slice(&v.to_le_bytes()[..n]);
    }

    /// Mask bit `i` of register `reg`.
    #[inline]
    pub fn mbit(&self, reg: u8, i: usize) -> bool {
        (self.regs[reg as usize * self.vlenb + i / 8] >> (i % 8)) & 1 != 0
    }

    #[inline]
    pub fn set_mbit(&mut self, reg: u8, i: usize, b: bool) {
        let o = reg as usize * self.vlenb + i / 8;
        let bit = 1u8 << (i % 8);
        if b {
            self.regs[o] |= bit;
        } else {
            self.regs[o] &= !bit;
        }
    }

    pub fn vtype(&self) -> Option<VType> {
        VType::decode(self.vtype)
    }
}

/// Mnemonic of an OP-V instruction word, if it is in the RVV 1.0 table.
pub fn opv_name(raw: u32) -> Option<&'static str> {
    lookup_def(raw).map(|d| d.name)
}

/// The OP-V table entry of an instruction word (None: reserved encoding).
pub fn lookup_def(raw: u32) -> Option<&'static super::vtable::VDef> {
    use std::sync::OnceLock;
    // Table indices bucketed by (funct3, funct6).
    static INDEX: OnceLock<Vec<Vec<u16>>> = OnceLock::new();
    let index = INDEX.get_or_init(|| {
        let mut v = vec![Vec::new(); 8 * 64];
        for (k, d) in VOPS.iter().enumerate() {
            v[((d.f3 as usize) << 6) | d.f6 as usize].push(k as u16);
        }
        v
    });
    let f3 = ((raw >> 12) & 7) as usize;
    let f6 = (raw >> 26) as usize;
    let vm = (raw >> 25) & 1;
    let vs1 = ((raw >> 15) & 31) as u8;
    let vs2 = ((raw >> 20) & 31) as u8;
    index[(f3 << 6) | f6].iter().map(|&k| &VOPS[k as usize]).find(|d| {
        (match d.vm {
            Vm::Opt => true,
            Vm::One => vm == 1,
            Vm::Zero => vm == 0,
        }) && (d.vs1 == super::vtable::NA || d.vs1 == vs1)
            && (d.vs2 == super::vtable::NA || d.vs2 == vs2)
    })
}

/// Fields of a vector load/store word.
#[derive(Clone, Copy, Debug)]
pub struct MemFields {
    pub nf: u32,
    pub mew: bool,
    pub mop: u32,
    pub vm: bool,
    pub lumop: u32,
    pub eew: u32,
    pub vd: u8,
    pub rs1: u8,
    pub rs2: u8,
}

impl MemFields {
    pub fn of(raw: u32) -> MemFields {
        MemFields {
            nf: (raw >> 29) + 1,
            mew: (raw >> 28) & 1 == 1,
            mop: (raw >> 26) & 3,
            vm: (raw >> 25) & 1 == 1,
            lumop: (raw >> 20) & 31,
            eew: match (raw >> 12) & 7 {
                0 => 8,
                5 => 16,
                6 => 32,
                _ => 64,
            },
            vd: ((raw >> 7) & 31) as u8,
            rs1: ((raw >> 15) & 31) as u8,
            rs2: ((raw >> 20) & 31) as u8,
        }
    }
}

/// Assembly name of a vector load or store (None if reserved).
pub fn mem_name(raw: u32, store: bool) -> Option<String> {
    let m = MemFields::of(raw);
    if m.mew {
        return None;
    }
    let ls = if store { "s" } else { "l" };
    let seg = if m.nf > 1 { format!("seg{}", m.nf) } else { String::new() };
    Some(match m.mop {
        0 => match m.lumop {
            0 => format!("v{ls}{seg}e{}.v", m.eew),
            8 if m.vm && m.nf.is_power_of_two() => {
                if store {
                    format!("vs{}r.v", m.nf)
                } else {
                    format!("vl{}re{}.v", m.nf, m.eew)
                }
            }
            11 if m.vm && m.nf == 1 && m.eew == 8 => format!("v{ls}m.v"),
            16 if !store => format!("vl{seg}e{}ff.v", m.eew),
            _ => return None,
        },
        1 => format!("v{ls}ux{seg}ei{}.v", m.eew),
        2 => format!("v{ls}s{seg}e{}.v", m.eew),
        _ => format!("v{ls}ox{seg}ei{}.v", m.eew),
    })
}

impl RiscvFrontend {
    pub(super) fn unsupported_vector(pc: u64, raw: u32) -> SimError {
        let name = opv_name(raw).unwrap_or("?");
        SimError::Unsupported { pc, what: format!("vector instruction {name} (0x{raw:08x})") }
    }

    /// Read a vector CSR (None: not a vector CSR).
    pub(super) fn vcsr_read(&self, c: u16) -> Option<u64> {
        let v = &self.v;
        Some(match c {
            csr::VSTART => v.vstart,
            csr::VXSAT => v.vxsat as u64,
            csr::VXRM => v.vxrm as u64,
            csr::VCSR => ((v.vxrm as u64) << 1) | v.vxsat as u64,
            csr::VL => v.vl,
            csr::VTYPE => v.vtype,
            csr::VLENB => v.vlenb as u64,
            _ => return None,
        })
    }

    /// Write a vector CSR; returns false if `c` is not a writable vector CSR.
    pub(super) fn vcsr_write(&mut self, c: u16, val: u64) -> bool {
        let v = &mut self.v;
        match c {
            // vstart holds element indices below VLMAX for SEW = 8, LMUL = 8.
            csr::VSTART => v.vstart = val & (v.vlenb as u64 * 8 - 1),
            csr::VXSAT => v.vxsat = val & 1 != 0,
            csr::VXRM => v.vxrm = (val & 3) as u8,
            csr::VCSR => {
                v.vxsat = val & 1 != 0;
                v.vxrm = ((val >> 1) & 3) as u8;
            }
            _ => return false,
        }
        true
    }

    /// vsetvli / vsetivli / vsetvl. Returns the new vl (written to rd).
    pub(super) fn exec_vset(&mut self, i: &Inst) -> u64 {
        use super::decode::Op;
        let raw = i.raw;
        let (vtype, avl_src) = match i.op {
            Op::VSETVLI => ((raw >> 20) as u64 & 0x7ff, Some(i.rs1)),
            Op::VSETIVLI => ((raw >> 20) as u64 & 0x3ff, None),
            _ => (self.x[i.rs2 as usize], Some(i.rs1)),
        };
        let avl = match avl_src {
            None => i.rs1 as u64, // uimm5
            Some(0) if i.rd != 0 => u64::MAX,
            Some(0) => self.v.vl, // keep vl
            Some(r) => self.x[r as usize],
        };
        let vl = match VType::decode(vtype) {
            Some(vt) => {
                self.v.vtype = vtype;
                avl.min(vt.vlmax(self.v.vlenb) as u64)
            }
            None => {
                self.v.vtype = VILL;
                0
            }
        };
        self.v.vl = vl;
        self.v.vstart = 0;
        let (s1, s2) = match i.op {
            Op::VSETVLI => (avl_src.unwrap_or(0), 0),
            Op::VSETIVLI => (0, 0),
            _ => (i.rs1, i.rs2),
        };
        self.vplan = VPlan::Single { class: OpClass::IntAlu, srcs: [xreg(s1), xreg(s2), REG_NONE], dst: xreg(i.rd) };
        vl
    }

    /// Vector loads and stores (unit-stride, strided, indexed, segment,
    /// fault-only-first, whole-register and mask).
    pub(super) fn exec_vmem(&mut self, i: &Inst, pc: u64, store: bool) -> SimResult<()> {
        let raw = i.raw;
        let m = MemFields::of(raw);
        let illegal = || SimError::IllegalInstruction { pc, raw: raw as u64 };
        if m.mew {
            return Err(illegal());
        }
        let vlenb = self.v.vlenb;
        let base = self.x[m.rs1 as usize];
        self.vacc.clear();
        // Whole-register and mask loads/stores.
        if m.mop == 0 && (m.lumop == 8 || m.lumop == 11) {
            if !m.vm {
                return Err(illegal());
            }
            let (nr, eew, evl) = if m.lumop == 8 {
                if !m.nf.is_power_of_two() || !(m.vd as u32).is_multiple_of(m.nf) {
                    return Err(illegal());
                }
                // vs<nr>r.v stores move bytes; the EEW only names loads.
                let eew = if store { 8 } else { m.eew };
                (m.nf, eew, m.nf as usize * vlenb * 8 / eew as usize)
            } else {
                if m.nf != 1 || m.eew != 8 {
                    return Err(illegal());
                }
                let vt = self.v.vtype().ok_or_else(illegal)?;
                let _ = vt;
                (1, 8, (self.v.vl as usize).div_ceil(8))
            };
            let eb = eew as usize / 8;
            let start = self.v.vstart as usize;
            for e in start..evl {
                let a = base.wrapping_add((e * eb) as u64);
                let reg = m.vd + ((e * eb) / vlenb) as u8;
                if store {
                    let val = self.v.get(m.vd, e, eew);
                    self.store(a, eb as u8, val);
                } else {
                    let val = self.mem.read_sized(a, eb as u8);
                    self.v.set(m.vd, e, eew, val);
                }
                self.vacc.push(VAccess { addr: a, size: eb as u8, reg, idx: NA });
            }
            let _ = nr;
            self.v.vstart = 0;
            self.vplan =
                VPlan::Mem(Mem { store, addr_srcs: [xreg(m.rs1), REG_NONE], mask: false, keep_inactive: false });
            return Ok(());
        }
        let vt = self.v.vtype().ok_or_else(illegal)?;
        let sew = vt.sew;
        let indexed = m.mop & 1 == 1;
        // Data EEW/EMUL: the encoded EEW for unit-stride and strided, SEW for
        // indexed (whose index EEW is the encoded one).
        let (deew, demul) = if indexed { (sew, vt.lmul) } else { (m.eew, vt.emul(m.eew).ok_or_else(illegal)?) };
        let dregs = nregs(demul) as u32;
        if dregs * m.nf > 8 || !(m.vd as u32).is_multiple_of(dregs) || m.vd as u32 + dregs * m.nf > 32 {
            return Err(illegal());
        }
        // A masked destination may not overlap v0 (RVV 5.3); a store's vs3
        // is a source, so a masked store of v0 is legal.
        if !store && !m.vm && m.vd == 0 {
            return Err(illegal());
        }
        let (ieew, iemul) = if indexed {
            let e = vt.emul(m.eew).ok_or_else(illegal)?;
            if !m.rs2.is_multiple_of(nregs(e)) {
                return Err(illegal());
            }
            (m.eew, e)
        } else {
            (0, 0)
        };
        if indexed && !store {
            // The destination may overlap the index group only as allowed for
            // differing EEWs (and not at all for segment loads).
            let d = (m.vd, (dregs * m.nf) as u8, deew);
            let s = (m.rs2, nregs(iemul), ieew);
            if (m.nf > 1 && overlaps(d.0, d.1, s.0, s.1)) || !overlap_ok(d, s, iemul >= 0) {
                return Err(illegal());
            }
        }
        let vl = self.v.vl as usize;
        let start = self.v.vstart as usize;
        let ff = m.mop == 0 && m.lumop == 16;
        if m.mop == 0 && !(m.lumop == 0 || ff) {
            return Err(illegal());
        }
        if store && ff {
            return Err(illegal());
        }
        let stride = match m.mop {
            2 => self.x[m.rs2 as usize],
            _ => (m.nf * deew / 8) as u64,
        };
        let eb = (deew / 8) as u64;
        let mut new_vl = vl;
        'elems: for e in start..vl {
            if !m.vm && !self.v.mbit(0, e) {
                continue;
            }
            let (ebase, idx_reg) = if indexed {
                let off = self.v.get(m.rs2, e, ieew);
                (base.wrapping_add(off), m.rs2 + ((e * ieew as usize / 8) / vlenb) as u8)
            } else {
                (base.wrapping_add(stride.wrapping_mul(e as u64)), NA)
            };
            for f in 0..m.nf {
                let a = ebase.wrapping_add(f as u64 * eb);
                let greg = m.vd + (f * dregs) as u8;
                let reg = greg + ((e * eb as usize) / vlenb) as u8;
                let mapped = |mem: &crate::mem::GuestMemory, x: u64| mem.is_mapped(x) || mem.in_region(x);
                // Every byte of the element must be accessible: an element that
                // straddles into an unmapped page faults.
                if ff && e > 0 && !(mapped(&self.mem, a) && mapped(&self.mem, a.wrapping_add(eb - 1))) {
                    // Fault-only-first: a fault past element 0 trims vl.
                    new_vl = e;
                    break 'elems;
                }
                if store {
                    let val = self.v.get(greg, e, deew);
                    self.store(a, eb as u8, val);
                } else {
                    let val = self.mem.read_sized(a, eb as u8);
                    self.v.set(greg, e, deew, val);
                }
                self.vacc.push(VAccess { addr: a, size: eb as u8, reg, idx: idx_reg });
            }
        }
        if ff && new_vl < vl {
            // vl ends before the faulting element. No element past it is
            // loaded (the loop stops there), but for a segment load
            // (vlseg<nf>e<eew>ff) the fields of the trimmed element before
            // the faulting field have been written: RVV 1.0 (section 7.7)
            // allows destination elements past the new vl to be updated.
            self.v.vl = new_vl as u64;
        }
        self.v.vstart = 0;
        let stride_src = if m.mop == 2 { xreg(m.rs2) } else { REG_NONE };
        let keep_inactive = !m.vm && self.v.vtype & 0x80 == 0;
        self.vplan = VPlan::Mem(Mem { store, addr_srcs: [xreg(m.rs1), stride_src], mask: !m.vm, keep_inactive });
        Ok(())
    }
}

/// Integer register as a micro-op source/destination (x0 is none).
#[inline]
pub fn xreg(r: u8) -> ArchReg {
    if r == 0 {
        REG_NONE
    } else {
        r as ArchReg
    }
}

/// Register groups `[a, a+an)` and `[b, b+bn)` share a register.
#[inline]
pub fn overlaps(a: u8, an: u8, b: u8, bn: u8) -> bool {
    a < b + bn && b < a + an
}

/// RVV overlap rule for a destination group `d` and a source group `s`
/// (base, registers, EEW): legal if disjoint, same EEW, a narrower
/// destination in the lowest part of the source, or a wider destination
/// whose highest part holds the source (source EMUL >= 1).
pub fn overlap_ok(d: (u8, u8, u32), s: (u8, u8, u32), src_emul_ge1: bool) -> bool {
    if !overlaps(d.0, d.1, s.0, s.1) || d.2 == s.2 {
        return true;
    }
    if d.2 < s.2 {
        d.0 == s.0
    } else {
        src_emul_ge1 && s.0 + s.1 == d.0 + d.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vtype_decoding_and_vlmax() {
        // e32, m1 at VLEN 128: 4 elements; e8 m8: 128; e64 mf2 is reserved.
        let vt = VType::decode(0b010_000).unwrap();
        assert_eq!((vt.sew, vt.lmul, vt.vlmax(16)), (32, 0, 4));
        assert_eq!(VType::decode(0b000_011).unwrap().vlmax(16), 128);
        assert_eq!(VType::decode(0b011_111), None);
        // e8 mf8 is legal (2 elements at VLEN 128), e16 mf8 is not.
        assert_eq!(VType::decode(0b000_101).unwrap().vlmax(16), 2);
        assert_eq!(VType::decode(0b001_101), None);
        // Reserved LMUL, SEW > 64, vill and reserved high bits.
        assert_eq!(VType::decode(0b000_100), None);
        assert_eq!(VType::decode(0b100_000), None);
        assert_eq!(VType::decode(VILL), None);
        assert_eq!(VType::decode(1 << 8), None);
        // ta/ma bits are accepted.
        assert!(VType::decode(0b1100_0000).is_some());
        // EMUL of a 64-bit index at e8 mf2: 4 (log2 2).
        assert_eq!(VType::decode(0b000_111).unwrap().emul(64), Some(2));
        assert_eq!(VType::decode(0b000_011).unwrap().emul(16), None);
    }

    #[test]
    fn overlap_rules() {
        // Same EEW: anything goes.
        assert!(overlap_ok((8, 4, 32), (8, 4, 32), true));
        // Narrowing: only the lowest part of the source.
        assert!(overlap_ok((8, 1, 16), (8, 2, 32), true));
        assert!(!overlap_ok((9, 1, 16), (8, 2, 32), true));
        // Widening: only the highest part of the destination, source EMUL >= 1.
        assert!(overlap_ok((0, 8, 32), (6, 2, 8), true));
        assert!(!overlap_ok((0, 8, 32), (4, 2, 8), true));
        assert!(!overlap_ok((0, 2, 16), (1, 1, 8), false));
        assert!(overlap_ok((0, 2, 16), (2, 1, 8), false));
    }

    #[test]
    fn memory_names() {
        let w = |nf: u32, mop: u32, lumop: u32, width: u32| {
            (nf - 1) << 29 | mop << 26 | 1 << 25 | lumop << 20 | width << 12 | 7
        };
        assert_eq!(mem_name(w(1, 0, 0, 6), false).unwrap(), "vle32.v");
        assert_eq!(mem_name(w(2, 0, 0, 5), true).unwrap(), "vsseg2e16.v");
        assert_eq!(mem_name(w(1, 0, 16, 0), false).unwrap(), "vle8ff.v");
        assert_eq!(mem_name(w(4, 0, 8, 7), false).unwrap(), "vl4re64.v");
        assert_eq!(mem_name(w(2, 0, 8, 0), true).unwrap(), "vs2r.v");
        assert_eq!(mem_name(w(1, 0, 11, 0), false).unwrap(), "vlm.v");
        assert_eq!(mem_name(w(1, 2, 3, 6), false).unwrap(), "vlse32.v");
        assert_eq!(mem_name(w(3, 3, 3, 5), true).unwrap(), "vsoxseg3ei16.v");
        assert_eq!(mem_name(w(1, 1, 3, 7), false).unwrap(), "vluxei64.v");
        assert!(mem_name(w(1, 0, 16, 6), true).is_none());
        assert!(mem_name(w(3, 0, 8, 6), false).is_none());
    }
}
