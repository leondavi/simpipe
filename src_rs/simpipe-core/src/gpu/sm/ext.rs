//! Execution of the bit-manipulation, 16-bit float, dot-product and matrix
//! instructions, named WG barriers, and the launch-time checks they need.

use super::*;
use crate::gpu::f16::{self, HalfOp};
use crate::gpu::matrix::{self, Frag};

/// Barrier ids per WG (`bar.sync 0` .. `bar.sync 15`).
pub(super) const NUM_BARRIERS: usize = 16;

/// One WG barrier.
#[derive(Clone, Copy, Default)]
pub(super) struct BarState {
    /// SGs that arrived (waiting at `bar.sync` or passed by `bar.arrive`).
    pub(super) arrived: u32,
    /// SGs the barrier waits for (0: every live SG of the WG).
    pub(super) need: u32,
}

/// True for the instructions this module computes (on the ALU).
#[inline]
pub(super) fn is_ext_alu(op: Opcode, ty: Ty) -> bool {
    use Opcode as O;
    matches!(op, O::Popc | O::Clz | O::Brev | O::Bfe | O::Bfi | O::Perm | O::Dot4)
        || (ty.is_packed() && !matches!(op, O::Mov | O::Selp | O::Cvt))
}

/// Bit-field position and length from two operands (each 0..=255; the
/// field is clipped to the register).
#[inline]
fn field(pos: u32, len: u32) -> (u32, u32) {
    let pos = pos & 0xff;
    let len = len & 0xff;
    if pos >= 32 {
        (32, 0)
    } else {
        (pos, len.min(32 - pos))
    }
}

/// One lane of an instruction for which `is_ext_alu` holds.
pub(super) fn alu(op: Opcode, ty: Ty, src_ty: Ty, a: u32, b: u32, c: u32, d: u32) -> u32 {
    use Opcode as O;
    match op {
        O::Popc => a.count_ones(),
        O::Clz => a.leading_zeros(),
        O::Brev => a.reverse_bits(),
        O::Bfe => {
            // Extract `len` bits at `pos`: zero-extended (.u32) or
            // sign-extended from the field's top bit (.s32). An empty field
            // gives 0; for .s32 a field starting past bit 31 gives the sign
            // of `a` in every bit.
            let (pos, len) = field(b, c);
            if pos >= 32 {
                return if ty == Ty::S32 { ((a as i32) >> 31) as u32 } else { 0 };
            }
            if len == 0 {
                return 0;
            }
            let v = (a >> pos) & ((1u64 << len) - 1) as u32;
            if ty == Ty::S32 && len < 32 && (v >> (len - 1)) & 1 == 1 {
                v | !(((1u64 << len) - 1) as u32)
            } else {
                v
            }
        }
        O::Bfi => {
            // The low `len` bits of `a` replace bits pos..pos+len of `b`.
            let (pos, len) = field(c, d);
            if len == 0 {
                return b;
            }
            let mask = (((1u64 << len) - 1) as u32) << pos;
            (b & !mask) | ((a << pos) & mask)
        }
        O::Perm => {
            // Byte i of the result is byte (sel nibble i & 7) of {b:a}
            // (bytes 0-3 from a, 4-7 from b); nibble bit 3 gives a zero byte.
            let src = (a as u64) | ((b as u64) << 32);
            let mut r = 0u32;
            for i in 0..4 {
                let n = (c >> (4 * i)) & 0xf;
                if n & 8 == 0 {
                    r |= (((src >> (8 * (n & 7))) & 0xff) as u32) << (8 * i);
                }
            }
            r
        }
        O::Dot4 => {
            // c + the four products of corresponding bytes of a and b.
            let byte = |x: u32, i: u32| -> i32 {
                let v = (x >> (8 * i)) as u8;
                if src_ty == Ty::S8 {
                    v as i8 as i32
                } else {
                    v as i32
                }
            };
            (0..4).fold(c as i32, |acc, i| acc.wrapping_add(byte(a, i).wrapping_mul(byte(b, i)))) as u32
        }
        _ => {
            let fmt = ty.half().expect("packed 16-bit float type");
            let hop = match op {
                O::Add => HalfOp::Add,
                O::Sub => HalfOp::Sub,
                O::Mul => HalfOp::Mul,
                O::Fma | O::Mad => HalfOp::Fma,
                O::Min => HalfOp::Min,
                O::Max => HalfOp::Max,
                O::Neg => HalfOp::Neg,
                O::Abs => HalfOp::Abs,
                _ => unreachable!("{op:?} on {ty:?} is rejected by the assembler"),
            };
            f16::packed_op(hop, fmt, a, b, c)
        }
    }
}

/// `cvt` with the 16-bit float types (to or from f32), or else the 32-bit
/// conversion. `b` is the second source of a packing conversion.
pub(super) fn cvt(a: u32, b: u32, to: Ty, from: Ty, rnd: Rnd) -> u32 {
    if let Some(fmt) = from.half() {
        return f16::to_f32_bits(a as u16, fmt);
    }
    match to.half() {
        Some(fmt) if to.is_packed() => {
            f16::from_f32_bits(a, fmt, rnd) as u32 | ((f16::from_f32_bits(b, fmt, rnd) as u32) << 16)
        }
        Some(fmt) => f16::from_f32_bits(a, fmt, rnd) as u32,
        None => super::cvt(a, to, from, rnd),
    }
}

/// The register range of a fragment operand.
fn frag_regs(o: &Operand) -> (usize, usize) {
    match *o {
        Operand::Vec { base, n } => (base as usize, n as usize),
        _ => unreachable!("tmac operands are register vectors"),
    }
}

/// Launch-time checks of the instructions whose validity depends on the
/// configuration: `tmac` needs a matrix unit, one SG per lane group (not
/// mimd), and fragments of the size its layout gives for the SG size.
pub(super) fn check_kernel(cfg: &GpuConfig, k: &Kernel) -> SimResult<()> {
    for ins in &k.instrs {
        let Opcode::Tmac(tile) = ins.op else { continue };
        let at = || format!("kernel `{}` line {}", k.name, ins.line);
        if cfg.exec_model == ExecModel::Mimd {
            return Err(SimError::Config(format!(
                "{}: tmac is an SG-wide instruction and is not available under exec_model = mimd",
                at()
            )));
        }
        if cfg.matrix.units == 0 {
            return Err(SimError::Config(format!("{}: tmac needs a matrix unit (matrix.units = 0)", at())));
        }
        let ws = cfg.warp_size as usize;
        for (o, frag, name) in [
            (&ins.dst, Frag::Acc, "D"),
            (&ins.srcs[0], Frag::A, "A"),
            (&ins.srcs[1], Frag::B, "B"),
            (&ins.srcs[2], Frag::Acc, "C"),
        ] {
            let want = matrix::regs_per_lane(tile, frag, ins.src_ty, ws);
            let (_, n) = frag_regs(o);
            if n != want {
                return Err(SimError::Config(format!(
                    "{}: the {name} fragment of tmac.{}.{}.{} takes {want} register(s) per lane with an SG of {ws} lanes, found {n}",
                    at(),
                    tile.name(),
                    ins.ty.name(),
                    ins.src_ty.name()
                )));
            }
        }
    }
    Ok(())
}

/// Execute a `tmac` for the SG `w` (every lane must be active): gather the
/// fragments, compute the tile and scatter D. Returns the cycles the matrix
/// unit is occupied.
pub(super) fn tmac(cfg: &GpuConfig, ins: &Instr, tile: Tile, w: &mut Warp, ws: usize) -> u64 {
    let gather = |w: &Warp, o: &Operand, frag: Frag| -> Vec<u32> {
        let (base, r) = frag_regs(o);
        let nw = matrix::words(tile, frag, ins.src_ty);
        (0..nw).map(|i| w.regs[(base + i % r) * ws + i / r]).collect()
    };
    let a = gather(w, &ins.srcs[0], Frag::A);
    let b = gather(w, &ins.srcs[1], Frag::B);
    let c = gather(w, &ins.srcs[2], Frag::Acc);
    let d = matrix::execute(tile, ins.ty, ins.src_ty, &a, &b, &c);
    let (base, r) = frag_regs(&ins.dst);
    for (i, v) in d.into_iter().enumerate() {
        w.regs[(base + i % r) * ws + i / r] = v;
    }
    let rate =
        if matches!(ins.src_ty, Ty::S8 | Ty::U8) { cfg.matrix.int8_macs_per_cycle } else { cfg.matrix.macs_per_cycle }
            as u64;
    matrix::macs(tile).div_ceil(rate.max(1))
}

/// Barrier id and thread count of a `bar.sync` / `bar.arrive`.
pub(super) fn barrier_operands(ins: &Instr) -> (u8, u32) {
    let imm = |o: &Operand| match *o {
        Operand::Imm(v) => v,
        _ => 0,
    };
    (imm(&ins.srcs[0]) as u8, imm(&ins.srcs[1]))
}

impl Sm {
    /// SG `wi` arrived at barrier `id` of its WG (waiting there unless
    /// `arrive`); release the barrier once all its SGs have arrived.
    pub(super) fn arrive_at_barrier(&mut self, wi: usize, id: u8, need: u32, arrive: bool, t: u64) {
        let bslot = self.warps[wi].block;
        if !arrive {
            self.warps[wi].at_barrier = true;
        }
        let blk = &mut self.blocks[bslot];
        let b = &mut blk.bars[id as usize];
        b.arrived += 1;
        if need > 0 {
            b.need = need;
        }
        let need = if b.need > 0 { b.need } else { blk.live_warps };
        if b.arrived >= need {
            self.release_barrier(bslot, id, t);
        }
    }

    /// An SG of WG `bslot` exited: barriers that wait for every live SG may
    /// now be complete.
    pub(super) fn recheck_barriers(&mut self, bslot: usize, t: u64) {
        for id in 0..NUM_BARRIERS {
            let blk = &self.blocks[bslot];
            let b = blk.bars[id];
            if b.arrived > 0 && b.need == 0 && b.arrived >= blk.live_warps {
                self.release_barrier(bslot, id as u8, t);
            }
        }
    }
}

/// The identity of a reduction: 0 for add, the largest value for min, the
/// smallest for max (the value an exclusive scan gives its first lane).
fn identity(op: AtomOp, ty: Ty) -> u32 {
    match (op, ty) {
        (AtomOp::Min, Ty::F32) => f32::INFINITY.to_bits(),
        (AtomOp::Max, Ty::F32) => f32::NEG_INFINITY.to_bits(),
        (AtomOp::Min, Ty::S32) => i32::MAX as u32,
        (AtomOp::Max, Ty::S32) => i32::MIN as u32,
        (AtomOp::Min, _) => u32::MAX,
        _ => 0,
    }
}

fn combine(op: AtomOp, ty: Ty, a: u32, b: u32) -> u32 {
    match (op, ty) {
        (AtomOp::Add, Ty::F32) => super::b(f(a) + f(b)),
        (AtomOp::Add, _) => a.wrapping_add(b),
        (AtomOp::Min, Ty::F32) => super::fminmax(a, b, true),
        (AtomOp::Max, Ty::F32) => super::fminmax(a, b, false),
        (AtomOp::Min, Ty::S32) => (a as i32).min(b as i32) as u32,
        (AtomOp::Max, Ty::S32) => (a as i32).max(b as i32) as u32,
        (AtomOp::Min, _) => a.min(b),
        _ => a.max(b),
    }
}

/// `sgreduce` / `sgscan` over the lanes of `gmask` (values in `v`, lane
/// order): every active lane's result in `out`. Floating-point sums are
/// accumulated in lane order, so results are reproducible.
pub(super) fn sg_collective(op: Opcode, ty: Ty, v: &[u32; 64], gmask: u64, out: &mut [u32; 64]) {
    let (aop, scan, excl) = match op {
        Opcode::SgReduce(a) => (a, false, false),
        Opcode::SgScan(a, e) => (a, true, e),
        _ => unreachable!(),
    };
    let mut acc: Option<u32> = None;
    let mut m = gmask;
    while m != 0 {
        let lane = m.trailing_zeros() as usize;
        m &= m - 1;
        let prev = acc;
        let next = match acc {
            Some(a) => combine(aop, ty, a, v[lane]),
            None => v[lane],
        };
        acc = Some(next);
        if scan {
            out[lane] = if excl { prev.unwrap_or_else(|| identity(aop, ty)) } else { next };
        }
    }
    if !scan {
        let r = acc.unwrap_or(0);
        let mut m = gmask;
        while m != 0 {
            let lane = m.trailing_zeros() as usize;
            m &= m - 1;
            out[lane] = r;
        }
    }
}

/// Latency of an SG collective reduction: a tree of log2(SG size) levels,
/// each as slow as a shuffle.
pub(super) fn sg_latency(cfg: &GpuConfig, ws: usize) -> u64 {
    cfg.shfl_latency as u64 * (ws.max(2) as u64).next_power_of_two().trailing_zeros() as u64
}
