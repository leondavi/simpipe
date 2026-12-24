//! Micro-ops of RISC-V vector instructions.
//!
//! The vector unit's functional model (`vector.rs`) describes each executed
//! instruction as a [`VPlan`]; this module turns the plan into the micro-op
//! stream the core models schedule. The timing model is deliberately small:
//!
//! - **Arithmetic** is split into *beats*. A beat processes
//!   `vector.datapath_bits` of one vector register, so an instruction over
//!   `n` active elements of `eew` bits in a register takes
//!   `ceil(n * eew / datapath_bits)` beats, and a register group (LMUL > 1)
//!   repeats that per register. Every beat is one micro-op of a vector class
//!   (`vec_alu`, `vec_mul`, `vec_fp`, `vec_div`, `vec_perm`), so the vector
//!   functional-unit pool's count, latency and issue interval give the
//!   chime: a pipelined unit finishes an instruction of `b` beats in
//!   `latency + b - 1` cycles and accepts the next one `b` cycles later.
//!   Only the last beat touching a destination register writes it, so a
//!   consumer waits for the whole register (chaining at register
//!   granularity) and each destination register takes one physical register.
//! - **Memory** instructions become one load or store micro-op per cache
//!   line (or 128-byte block of a longer line) and pair of vector registers
//!   whose active elements fall in it. A unit-stride access of a register
//!   group reads each line once per two registers it holds; a segment
//!   access, whose fields interleave registers within a line, takes one
//!   micro-op per line per pair of fields. Strided and indexed elements that
//!   share a line and a register pair share a micro-op. These go through the
//!   load/store queues and the caches like scalar accesses.
//! - Ordered floating-point reductions take one beat per element, each
//!   waiting for the previous one (a serial chain of `vec_fp` latencies).
//!
//! Under the undisturbed policies (`vma = 0` for masked instructions,
//! `vta = 0` for the register holding the last active element) a result
//! register also depends on its old value. A micro-op lists at most three
//! sources; when a beat has more (first registers of the vector sources,
//! the cross-element source, the scalar, the mask, the old destination,
//! second registers of the sources), the later ones in that list are
//! dropped. Loads list the base, index or stride, the mask and then the old
//! destination (masked, `vma = 0`); stores list their data registers, the
//! index or stride and then the base.

use super::vector::VREG_BASE;
use crate::types::*;

/// Most micro-ops one vector instruction produces (`uop_idx` is a u8).
pub const MAX_UOPS: usize = 256;

/// Not a register (`u8` register fields).
pub const NA: u8 = 0xff;

/// A vector register group: `nregs` registers from `base` holding `eew`-bit
/// elements (`eew` 1 for mask registers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub base: u8,
    pub nregs: u8,
    pub eew: u16,
}

impl Group {
    pub fn new(base: u8, nregs: u8, eew: u32) -> Self {
        Group { base, nregs: nregs.max(1), eew: eew as u16 }
    }
    /// Register holding element `e` (clamped to the group).
    #[inline]
    pub fn reg_of(&self, e: u32, vlenb: u32) -> u8 {
        let k = (e as u64 * self.eew as u64 / 8 / vlenb as u64).min(self.nregs as u64 - 1);
        self.base + k as u8
    }
    #[inline]
    pub fn last(&self) -> u8 {
        self.base + self.nregs - 1
    }
}

/// Where a beat sequence writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dst {
    None,
    /// A vector register group, each register written by its last beat.
    Group(Group),
    /// One register written by the final beat (a mask, a reduction result,
    /// an integer or FP register).
    One(ArchReg),
}

/// An arithmetic vector instruction as beats over its widest operand.
#[derive(Clone, Copy, Debug)]
pub struct Beats {
    pub class: OpClass,
    /// The group whose elements the beats walk (the widest operand).
    pub driver: Group,
    /// Active element range `[start, end)` of the driver.
    pub start: u32,
    pub end: u32,
    /// Vector sources read element by element (mapped by element index).
    pub srcs: [Option<Group>; 3],
    /// A source read across elements (gathers, slides, compress): every
    /// beat depends on its last register.
    pub whole: Option<Group>,
    /// Scalar operand (x or f register), or REG_NONE.
    pub scalar: ArchReg,
    /// Masked by v0.
    pub mask: bool,
    pub dst: Dst,
    /// Ordered reduction: one beat per element, each waiting for the last.
    pub chain: bool,
    /// Inactive (masked-off) elements keep the old destination (masked,
    /// mask-undisturbed): result registers depend on their old value.
    pub keep_inactive: bool,
    /// Tail elements keep the old destination (tail-undisturbed): the
    /// register holding the last active element depends on its old value.
    pub keep_tail: bool,
}

/// One element access of a vector load or store.
#[derive(Clone, Copy, Debug)]
pub struct VAccess {
    pub addr: u64,
    pub size: u8,
    /// Vector register holding the element's data.
    pub reg: u8,
    /// Vector register holding its index (indexed accesses), or NA.
    pub idx: u8,
}

/// A vector load or store; its element accesses are recorded separately.
#[derive(Clone, Copy, Debug)]
pub struct Mem {
    pub store: bool,
    /// Base address register and stride register (REG_NONE if none).
    pub addr_srcs: [ArchReg; 2],
    pub mask: bool,
    /// Masked load, mask-undisturbed: the destination keeps inactive
    /// elements, so it depends on its old value.
    pub keep_inactive: bool,
}

/// The timing description of one executed vector instruction.
#[derive(Clone, Copy, Debug)]
pub enum VPlan {
    /// No vector work (vl = 0, or every element masked off): one no-op.
    Nop,
    /// A single micro-op (vsetvl*, scalar moves, vcpop.m, ...).
    Single {
        class: OpClass,
        srcs: [ArchReg; 3],
        dst: ArchReg,
    },
    Beats(Beats),
    Mem(Mem),
}

/// Timing parameters of the vector unit and the data cache.
#[derive(Clone, Copy, Debug)]
pub struct VTiming {
    pub vlenb: u32,
    pub datapath_bits: u32,
    pub line_bytes: u32,
}

#[inline]
pub fn vreg(r: u8) -> ArchReg {
    VREG_BASE + r as ArchReg
}

/// Append the micro-ops of `plan` to `out`; `template` carries pc, seq and
/// the instruction length. Sets uop_idx and last_uop.
pub fn emit(plan: &VPlan, acc: &[VAccess], t: VTiming, template: MicroOp, out: &mut Vec<MicroOp>) {
    let first = out.len();
    match *plan {
        VPlan::Nop => out.push(MicroOp { class: OpClass::Nop, ..template }),
        VPlan::Single { class, srcs, dst } => {
            let mut u = MicroOp { class, ..template };
            for s in srcs {
                u.add_src(s);
            }
            u.add_dst(dst);
            out.push(u);
        }
        VPlan::Beats(b) => emit_beats(&b, t, template, out),
        VPlan::Mem(m) => emit_mem(&m, acc, t, template, out),
    }
    if out.len() == first {
        out.push(MicroOp { class: OpClass::Nop, ..template });
    }
    let n = out.len() - first;
    for (k, u) in out[first..].iter_mut().enumerate() {
        u.uop_idx = k as u8;
        u.last_uop = k + 1 == n;
    }
}

/// Element ranges `[e0, e1]` of the beats of `b`, in order.
fn beat_ranges(b: &Beats, t: VTiming, out: &mut Vec<(u32, u32)>) {
    out.clear();
    let eew = b.driver.eew as u32;
    let epr = t.vlenb * 8 / eew; // elements per register
    let epb = (t.datapath_bits / eew).max(1); // elements per beat
    if b.chain {
        // One beat per element (grouped when there are too many).
        let n = b.end.saturating_sub(b.start);
        let per = n.div_ceil(MAX_UOPS as u32).max(1);
        let mut e = b.start;
        while e < b.end {
            let e1 = (e + per).min(b.end);
            out.push((e, e1 - 1));
            e = e1;
        }
        return;
    }
    for k in 0..b.driver.nregs as u32 {
        let lo = (k * epr).max(b.start);
        let hi = ((k + 1) * epr).min(b.end);
        let mut e = lo;
        while e < hi {
            let e1 = (e + epb).min(hi);
            out.push((e, e1 - 1));
            e = e1;
        }
    }
    // Merge neighbours if a huge group would exceed the micro-op budget.
    while out.len() > MAX_UOPS {
        let merged: Vec<(u32, u32)> = out.chunks(2).map(|c| (c[0].0, c.last().unwrap().1)).collect();
        *out = merged;
    }
}

fn emit_beats(b: &Beats, t: VTiming, template: MicroOp, out: &mut Vec<MicroOp>) {
    let mut ranges = Vec::with_capacity(16);
    beat_ranges(b, t, &mut ranges);
    let vlenb = t.vlenb;
    let dst_reg = |e: u32| -> ArchReg {
        match b.dst {
            Dst::Group(g) => vreg(g.reg_of(e, vlenb)),
            _ => REG_NONE,
        }
    };
    for (k, &(e0, e1)) in ranges.iter().enumerate() {
        let mut u = MicroOp { class: b.class, ..template };
        // First registers of each source group, then the cross-element
        // source and the scalar, the mask, the second registers.
        for g in b.srcs.iter().flatten() {
            u.add_src(vreg(g.reg_of(e0, vlenb)));
        }
        if let Some(w) = b.whole {
            u.add_src(vreg(w.last()));
        }
        u.add_src(b.scalar);
        if b.chain {
            // Each step of an ordered reduction reads the running result.
            if let Dst::One(d) = b.dst {
                if k > 0 {
                    u.add_src(d);
                }
            }
        }
        if b.mask {
            u.add_src(vreg(0));
        }
        let last = k + 1 == ranges.len();
        // The beat writing a destination register reads its old value when
        // undisturbed elements remain in it.
        if let Dst::Group(g) = b.dst {
            let d = dst_reg(e1);
            let writes = last || dst_reg(ranges[k + 1].0) != d;
            let epr = vlenb * 8 / g.eew as u32;
            let reg_end = (d - vreg(g.base)) as u32 * epr + epr;
            if writes && (b.keep_inactive || (b.keep_tail && b.end < reg_end)) {
                u.add_src(d);
            }
        }
        for g in b.srcs.iter().flatten() {
            u.add_src(vreg(g.reg_of(e1, vlenb)));
        }
        match b.dst {
            Dst::None => {}
            Dst::One(d) => {
                if last || b.chain {
                    u.add_dst(d);
                }
            }
            Dst::Group(_) => {
                let d = dst_reg(e1);
                if last || dst_reg(ranges[k + 1].0) != d {
                    u.add_dst(d);
                }
            }
        }
        out.push(u);
    }
}

/// A run of element accesses timed as one cache access.
#[derive(Clone, Copy)]
struct Piece {
    lo: u64,
    hi: u64,
    regs: [u8; 2],
    idx: u8,
}

fn emit_mem(m: &Mem, acc: &[VAccess], t: VTiming, template: MicroOp, out: &mut Vec<MicroOp>) {
    // Blocks of a cache line, at most 128 bytes (MemInfo sizes are u8).
    let block = (t.line_bytes.max(8) as u64).min(128);
    let mut pieces: Vec<Piece> = Vec::with_capacity(8);
    // Pieces of each block, in creation order (pieces are emitted in the
    // order their first element appears, so the result is deterministic).
    let mut by_block: std::collections::HashMap<u64, Vec<usize>> = std::collections::HashMap::new();
    for a in acc {
        let b = a.addr / block;
        let list = by_block.entry(b).or_default();
        let found = list.iter().copied().find(|&k| {
            let p = &pieces[k];
            p.regs.contains(&a.reg) || p.regs[1] == NA
        });
        match found {
            Some(k) => {
                let p = &mut pieces[k];
                p.lo = p.lo.min(a.addr);
                p.hi = p.hi.max(a.addr + a.size as u64);
                if !p.regs.contains(&a.reg) {
                    p.regs[1] = a.reg;
                }
            }
            None => {
                list.push(pieces.len());
                pieces.push(Piece { lo: a.addr, hi: a.addr + a.size as u64, regs: [a.reg, NA], idx: a.idx });
            }
        }
    }
    // Over budget (very long gathers): each micro-op stands for several
    // pieces and accesses the first one's line.
    let per = pieces.len().div_ceil(MAX_UOPS).max(1);
    for chunk in pieces.chunks(per) {
        let p = chunk[0];
        let regs: Vec<u8> = {
            let mut r: Vec<u8> = Vec::with_capacity(2);
            for q in chunk {
                for &x in &q.regs {
                    if x != NA && !r.contains(&x) && r.len() < 2 {
                        r.push(x);
                    }
                }
            }
            r
        };
        let mut u = MicroOp {
            class: if m.store { OpClass::Store } else { OpClass::Load },
            mem: Some(MemInfo { addr: p.lo, size: (p.hi - p.lo) as u8 }),
            ..template
        };
        if m.store {
            for &r in &regs {
                u.add_src(vreg(r));
            }
            if p.idx != NA {
                u.add_src(vreg(p.idx));
            }
            u.add_src(m.addr_srcs[1]);
            u.add_src(m.addr_srcs[0]);
        } else {
            u.add_src(m.addr_srcs[0]);
            if p.idx != NA {
                u.add_src(vreg(p.idx));
            }
            u.add_src(m.addr_srcs[1]);
            for &r in &regs {
                u.add_dst(vreg(r));
            }
        }
        if m.mask {
            u.add_src(vreg(0));
        }
        if m.keep_inactive && !m.store {
            for &r in &regs {
                u.add_src(vreg(r));
            }
        }
        out.push(u);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(datapath_bits: u32) -> VTiming {
        VTiming { vlenb: 16, datapath_bits, line_bytes: 64 }
    }

    fn beats(driver: Group, start: u32, end: u32, dst: Dst) -> Beats {
        Beats {
            class: OpClass::VecAlu,
            driver,
            start,
            end,
            srcs: [Some(Group::new(16, driver.nregs, driver.eew as u32)), None, None],
            whole: None,
            scalar: REG_NONE,
            mask: false,
            dst,
            chain: false,
            keep_inactive: false,
            keep_tail: false,
        }
    }

    fn run(plan: VPlan, acc: &[VAccess], tm: VTiming) -> Vec<MicroOp> {
        let mut out = vec![];
        emit(&plan, acc, tm, MicroOp::new(0x1000, OpClass::Nop), &mut out);
        out
    }

    #[test]
    fn beats_follow_datapath_and_register_groups() {
        // VLEN 128, e32, LMUL 4, vl 16: 4 registers of 4 elements.
        let d = Group::new(8, 4, 32);
        let u = run(VPlan::Beats(beats(d, 0, 16, Dst::Group(d))), &[], t(128));
        assert_eq!(u.len(), 4);
        // Each beat writes its own register; sources map element-wise.
        for (k, x) in u.iter().enumerate() {
            assert_eq!(x.dsts[0], vreg(8 + k as u8));
            assert_eq!(x.srcs[0], vreg(16 + k as u8));
            assert_eq!(x.uop_idx as usize, k);
        }
        assert!(u[3].last_uop && !u[2].last_uop);
        // A 64-bit datapath takes two beats per register; only the second writes.
        let u = run(VPlan::Beats(beats(d, 0, 16, Dst::Group(d))), &[], t(64));
        assert_eq!(u.len(), 8);
        assert_eq!((u[0].dsts[0], u[1].dsts[0]), (REG_NONE, vreg(8)));
        // vl = 5: registers 2 and 3 hold only tail elements and are skipped.
        let u = run(VPlan::Beats(beats(d, 0, 5, Dst::Group(d))), &[], t(128));
        assert_eq!(u.len(), 2);
        // A mask result is written once, by the final beat.
        let u = run(VPlan::Beats(beats(d, 0, 16, Dst::One(vreg(0)))), &[], t(128));
        assert_eq!(u.iter().filter(|x| x.dsts[0] != REG_NONE).count(), 1);
        assert_eq!(u[3].dsts[0], vreg(0));
    }

    #[test]
    fn ordered_reductions_chain_through_the_result() {
        let d = Group::new(8, 1, 32);
        let mut b = beats(d, 0, 4, Dst::One(vreg(4)));
        b.chain = true;
        let u = run(VPlan::Beats(b), &[], t(128));
        assert_eq!(u.len(), 4);
        assert!(!u[0].srcs.contains(&vreg(4)));
        assert!(u[1..].iter().all(|x| x.srcs.contains(&vreg(4)) && x.dsts[0] == vreg(4)));
    }

    #[test]
    fn memory_pieces_split_at_lines_and_register_pairs() {
        // vle32 of 16 elements from 0x1000 into v8..v11 (16-byte registers):
        // one 64-byte line holds four registers: two pieces of two registers.
        let acc: Vec<VAccess> =
            (0..16).map(|i| VAccess { addr: 0x1000 + 4 * i, size: 4, reg: 8 + (i / 4) as u8, idx: NA }).collect();
        let m = Mem { store: false, addr_srcs: [10, REG_NONE], mask: false, keep_inactive: false };
        let u = run(VPlan::Mem(m), &acc, t(128));
        assert_eq!(u.len(), 2);
        assert_eq!(u[0].mem, Some(MemInfo { addr: 0x1000, size: 32 }));
        assert_eq!((u[0].dsts, u[1].dsts), ([vreg(8), vreg(9)], [vreg(10), vreg(11)]));
        // Misaligned by 8 bytes: the last register spills into the next line.
        let acc: Vec<VAccess> =
            (0..16).map(|i| VAccess { addr: 0x1008 + 4 * i, size: 4, reg: 8 + (i / 4) as u8, idx: NA }).collect();
        let u = run(VPlan::Mem(m), &acc, t(128));
        assert_eq!(u.len(), 3);
        assert_eq!(u[2].mem, Some(MemInfo { addr: 0x1040, size: 8 }));
        // A store reads its data registers and the base address.
        let s = Mem { store: true, ..m };
        let u = run(VPlan::Mem(s), &acc[..4], t(128));
        assert_eq!((u.len(), u[0].srcs), (1, [vreg(8), 10, REG_NONE]));
        assert_eq!(u[0].dsts, [REG_NONE; 2]);
    }

    #[test]
    fn segment_accesses_take_one_access_per_line_and_field_pair() {
        // vlseg8e8 with vl = 16: 128 contiguous bytes, field f of segment i
        // at 8i + f in register v8 + f. Two lines, four register pairs each.
        let acc: Vec<VAccess> =
            (0..128).map(|b| VAccess { addr: 0x2000 + b, size: 1, reg: 8 + (b % 8) as u8, idx: NA }).collect();
        let m = Mem { store: false, addr_srcs: [10, REG_NONE], mask: false, keep_inactive: false };
        let u = run(VPlan::Mem(m), &acc, t(128));
        assert_eq!(u.len(), 8);
        assert_eq!(u[0].dsts, [vreg(8), vreg(9)]);
        assert_eq!(u[0].mem, Some(MemInfo { addr: 0x2000, size: 58 }));
        assert_eq!(u[4].mem.unwrap().addr / 64, 0x2040 / 64);
        // vle8 with LMUL 8 over the same bytes: two pieces per line.
        let acc: Vec<VAccess> =
            (0..128).map(|b| VAccess { addr: 0x2000 + b, size: 1, reg: 8 + (b / 16) as u8, idx: NA }).collect();
        assert_eq!(run(VPlan::Mem(m), &acc, t(128)).len(), 4);
    }

    #[test]
    fn undisturbed_results_wait_for_the_old_destination() {
        let d = Group::new(8, 2, 32);
        // vl = 6 of 8 (tail in v9), tail-undisturbed: only v9's beat reads v9.
        let mut b = beats(d, 0, 6, Dst::Group(d));
        b.keep_tail = true;
        let u = run(VPlan::Beats(b), &[], t(128));
        assert_eq!((u[0].srcs, u[1].srcs), ([vreg(16), REG_NONE, REG_NONE], [vreg(17), vreg(9), REG_NONE]));
        // Masked, mask-undisturbed: every written register reads its old value.
        let mut b = beats(d, 0, 8, Dst::Group(d));
        b.mask = true;
        b.keep_inactive = true;
        let u = run(VPlan::Beats(b), &[], t(128));
        assert_eq!(u[0].srcs, [vreg(16), vreg(0), vreg(8)]);
        assert_eq!(u[1].srcs, [vreg(17), vreg(0), vreg(9)]);
        // A masked, mask-undisturbed load waits for its old destination.
        let acc: Vec<VAccess> = (0..4).map(|i| VAccess { addr: 0x1000 + 4 * i, size: 4, reg: 8, idx: NA }).collect();
        let m = Mem { store: false, addr_srcs: [10, REG_NONE], mask: true, keep_inactive: true };
        let u = run(VPlan::Mem(m), &acc, t(128));
        assert_eq!(u[0].srcs, [10, vreg(0), vreg(8)]);
    }

    #[test]
    fn nothing_to_do_is_one_nop() {
        let m = Mem { store: false, addr_srcs: [10, REG_NONE], mask: true, keep_inactive: false };
        let u = run(VPlan::Mem(m), &[], t(128));
        assert_eq!((u.len(), u[0].class, u[0].last_uop), (1, OpClass::Nop, true));
    }
}
